"""Replay the registered pair at one simulation time, with each run's own terrain and returns."""
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools91.launch91 import ROOT, digest, read, require
from tools108.video108 import FPS, HEIGHT, NATIVE_HZ, WIDTH, encoder, rim_marks, verify_video
from tools110.course import assess
from tools111 import course as original_course
from tools112.surface_video import ground_line
from tools113.video import STOP_TICK, Track, load_track
from tools114.closed_results import parking_stop
from tools114.parking_video import END, ZERO, axle_motion_mm, marker
from tools116.score import lidar_effects
from tools116.video import cameras, first_tick
from tools119 import course as shifted_course
from tools119.compare import paired_timing, step_returns


SEED = 111101
STAGES = (f"parking_{SEED}", f"shift_{SEED}")
REFERENCE = ROOT / "reports/compound117" / STAGES[0]
CANDIDATE = ROOT / "reports/compound119" / STAGES[1]
NAME = "compound119.mp4"
DESKTOP_NAME = "D1_台阶前移8厘米_感知与停车对照_119.mp4"
PANELS = ("R117 原路　台沿 5.12 m", "R119 前移 8 cm　台沿 5.04 m")
COURSES = (original_course, shifted_course)
EDGE_COLORS = ((.44, .80, 1., 1.), (.86, .63, 1., 1.))
ACCENTS = ("#8cd8ff", "#dcc0ff")
TERRAIN_PHASES = ("approach", "step", "deck")


@dataclass
class Clip:
    track: Track
    signals: dict
    report: dict
    evidence: dict


def read_clip(folder, side):
    report_path, trace_path = folder / "report.json", folder / "trace.npz"
    report, guard = read(report_path), read(folder / "guard.json")
    row = report["result"]
    require(report["stage"] == STAGES[side] and report["status"] == row["status"] == guard["status"] == "COMPLETE"
            and guard["child_reaped"] and guard["returncode"] == 0 and not any(folder.glob("*partial*"))
            and row["seed"] == SEED and row["parking"] is True and row["arm"] == "both"
            and row["layout"] == "development", "incomplete or mismatched paired video source")
    track = load_track(trace_path)
    require(track.sha256 == row["trace_sha256"] == report["files"]["trace.npz"] and
            (track.last == END or track.end_reason != "记录结束"), "incorrect trace digest or terminal pose")
    bounds = COURSES[side].step_bounds("development")
    np.testing.assert_allclose(bounds, ((5.12, 5.88), (5.04, 5.80))[side], rtol=0., atol=1e-12)
    with np.load(trace_path, allow_pickle=False) as z:
        if side:
            np.testing.assert_array_equal(bounds, [row["step_start_m"], row["step_end_m"]])
            np.testing.assert_array_equal(bounds, z["platform_bounds_m"])
        motion = assess(z, "step")
        stop = parking_stop(track.pose, z["qvel"])
        effects = (lidar_effects, shifted_course.lidar_effects)[side](z, z["velocity_trim"])
        require(motion == row["motion"] and effects == row["lidar"] and stop == row["stop"],
                "archived motion, lidar, or stopping measurements disagree with native samples")
        signals = {k: z[k] for k in ("capture_tick", "capture_used", "range_m", "range_valid", "base_cmd")}
        signals["qpos"] = track.pose
        masked_input = (2. * (z["base_cmd"] + z["velocity_trim"])).astype(np.float32)
        signals["speed_change"] = .5 * (z["actor_frame_command"][:, 0].astype(float) - masked_input)
        signals["front_lift"] = z["applied_lift_fk"][:, :2]
        signals["top_contact"] = z["top_contact"]
        rear_clear = first_tick(np.all(z["wheels_xy"][:, 2:, 0] > bounds[1], axis=1))
    captures = signals["capture_tick"]
    latest = np.searchsorted(captures + 2, np.arange(track.last), side="right") - 1
    np.testing.assert_array_equal(signals["capture_used"], np.where(latest >= 0, captures[latest], -1))
    touch = effects["first_loaded_platform_touch_tick"]
    extent = effects["first_front_extent_tick"]
    first_top = [first_tick(wheel) for wheel in signals["top_contact"].T]
    if track.last > ZERO:
        require(signals["base_cmd"][ZERO - 1] > 0 and np.all(signals["base_cmd"][ZERO:] == 0),
                "driver zero does not match the measured clock")
    evidence = dict(stage=STAGES[side], bounds_m=list(bounds), report_sha256=digest(report_path),
                    trace_sha256=track.sha256, last_tick=track.last, end_reason=track.end_reason,
                    contact_interval=None if touch is None else [touch, touch + 1], rear_clear_tick=rear_clear,
                    front_extent_endpoint=None if extent is None else extent + 1,
                    top_load_endpoints=[None if k is None else k + 1 for k in first_top],
                    lidar=effects, stop=stop, ground_marker=marker(track), gate_pass=row["gate_pass"],
                    motion_failed=motion["failed"])
    return Clip(track, signals, row, evidence)


def sources(candidate_dir):
    clips = [read_clip(REFERENCE, 0), read_clip(Path(candidate_dir), 1)]
    left, right = clips
    plan = read(ROOT / "docs/experiments119/registration.json")
    for name in ("report.json", "trace.npz", "guard.json"):
        source = REFERENCE / name
        require(plan["reference_sha256"][str(source.relative_to(ROOT))] == digest(source), "changed R117 video source")
    require(plan["video_seed"] == SEED
            and right.report["reference_sha256"] == left.track.sha256 and all(left.report[k] == right.report[k]
            for k in ("gain", "actor_sha256", "actuator_config_sha256", "mujoco_version")), "unregistered video pair")
    timing = paired_timing(SEED, Path(candidate_dir) / "trace.npz", left.report, right.report)
    info = dict(seed=SEED, panels=list(PANELS), cases=[c.evidence for c in clips], paired_timing=timing,
                trace_sha256=[c.track.sha256 for c in clips], source_report_sha256=[c.evidence["report_sha256"] for c in clips],
                renderer_sha256=digest(Path(__file__)), compare_sha256=digest(ROOT / "tools119/compare.py"))
    return clips, info


def timeline(clips, pair):
    """Use the native clock for commands and packet arrivals. Contact is known within a 20 ms interval."""
    events, holds, exits = set(), {}, set()

    def event(tick, dwell=0):
        if tick is not None:
            events.add(tick)
            holds[tick] = max(holds.get(tick, 0), dwell)

    for clip, name in zip(clips, ("original", "shifted"), strict=True):
        e = clip.evidence
        packet = pair[name]["first_measured_step"]
        event(packet["capture_tick"])
        event(packet["delivery_tick"], FPS)
        event(e["lidar"]["speed_tick"], 12 if e["lidar"]["speed_active"] else 0)
        event(e["lidar"]["lift_servo_tick"], 12 if e["lidar"]["lift_active"] else 0)
        event(e["front_extent_endpoint"], 12)
        if e["contact_interval"]:
            event(e["contact_interval"][1], FPS)
        top = [k for k in e["top_load_endpoints"] if k is not None]
        if top:
            event(min(top), 15)
            event(max(top), 15)
        if e["rear_clear_tick"] is not None:
            exits.add(e["rear_clear_tick"])
    last = max(c.track.last for c in clips)
    require(events, "registered baseline has no measured approach or contact")
    start, finish = max(0, min(events) - 9), min(last, max(events | exits) + 5)
    changed = pair["first_different_tick"]["applied"]
    if changed is not None and start <= changed <= finish:
        event(changed, 18)
    touch_ends = [c.evidence["contact_interval"][1] for c in clips if c.evidence["contact_interval"]]
    edges = [c.evidence["front_extent_endpoint"] for c in clips if c.evidence["front_extent_endpoint"] is not None]
    edge_start, deck_start = min(edges or touch_ends or [start]) - 5, max(touch_ends or edges or [finish]) + 13
    phases = {k: ("approach" if k < edge_start else "step" if k < deck_start else "deck")
              for k in range(start, finish + 1)}
    for k in range(ZERO - 10, min(ZERO + 12, last) + 1, 2):
        phases[k] = "braking"
    for k in range(STOP_TICK, last + 1):
        phases[k] = "tail"
    for clip in clips:
        end = clip.track.last
        if end < END:
            for k in range(max(0, end - 4), end + 1):
                phases.setdefault(k, "terminal")
            holds[end] = FPS
    for k in (ZERO, STOP_TICK, last):
        if k in phases:
            holds[k] = 2 * FPS if k == last else FPS
    ticks, shots, frames = sorted(phases), [], 0
    for i, k in enumerate(ticks):
        phase = phases[k]
        stride = 2 if phase == "braking" else 1
        gap = min(stride, ticks[i + 1] - k) if i + 1 < len(ticks) else 1
        count = gap * (1 if phase == "braking" else 2) + holds.get(k, 0)
        shots.append(dict(phase=phase, tick=k, frames=count, first_frame=frames, hold_frames=holds.get(k, 0)))
        frames += count
    return shots


def captions(clip, packet, tick, phase):
    track, evidence, z = clip.track, clip.evidence, clip.signals
    if tick >= track.last and track.end_reason != "记录结束":
        return f"{track.last / NATIVE_HZ:.2f} 秒 · {track.end_reason}", "末个实测姿态" if tick == track.last else "该侧记录已结束"
    if phase == "tail":
        if tick == END:
            stop = evidence["stop"]
            delta = stop["forward_displacement_mm"]
            return (f"末半秒机身{'后移' if delta < 0 else '前移'} {abs(delta):.1f} mm",
                    f"水平速率峰值 {stop['peak_m_s']:.4f} m/s　·　停车{'达标' if not stop['endpoints_above_limit'] else '超限'}")
        offset = axle_motion_mm(track, tick, evidence["ground_marker"])
        motion = "前轴位于标线处" if abs(offset) < .5 else f"前轴相对标线{'后移' if offset < 0 else '前移'} {abs(offset):.1f} mm"
        return motion, "橙线固定在本车 11.50 秒时的前轴下方"
    if phase == "braking":
        return ("驾驶指令已归零" if z["base_cmd"][tick] == 0 else "驾驶员正在减速", "同一仿真时刻和地面坐标")
    if phase == "terminal":
        return "存档终止前的实际姿态", ""
    captured, delivered = packet["capture_tick"], packet["delivery_tick"]
    if delivered is not None and tick >= delivered:
        reading = f"首包台阶回波　{captured / NATIVE_HZ:.2f} 秒采样，{delivered / NATIVE_HZ:.2f} 秒送达"
    elif captured is not None and tick >= captured:
        reading = "已采到首包台阶回波，等待送达"
    else:
        reading = "尚无已送达的台阶回波"
    touch = evidence["contact_interval"]
    supported = [] if tick == 0 else [name for name, loaded in
            zip(("左前", "右前", "左后", "右后"), z["top_contact"][tick - 1], strict=True) if loaded]
    if touch is not None and tick == touch[1]:
        action = f"{touch[0] / NATIVE_HZ:.2f}～{touch[1] / NATIVE_HZ:.2f} 秒　前轮首次有载接触"
    elif tick == evidence["front_extent_endpoint"]:
        action = "前轮外缘已抵达台沿坐标"
    elif evidence["rear_clear_tick"] is not None and tick >= evidence["rear_clear_tick"]:
        action = "两后轮轮心均已越过后沿"
        if all(k is not None and k <= tick for k in evidence["top_load_endpoints"]):
            action += "，四轮均有台面承重记录"
    elif supported:
        action = f"刚结束的 20 ms 内，{'、'.join(supported)}轮有台面承重"
    elif touch is not None and tick > touch[1]:
        action = "前轮已有载接触记录"
    else:
        side = int(np.argmax(z["front_lift"][tick]))
        raised = 1000. * z["front_lift"][tick, side]
        action = f"速度输入调整 {z['speed_change'][tick]:+.3f} m/s　·　{'左' if side == 0 else '右'}前轮伺服抬高目标 {raised:.1f} mm"
    return reading, action


def clouds(clip):
    """Keep step hits even in the first packet that sees only one or two platform points."""
    table = {}
    for capture, points, hits in step_returns(clip.signals, clip.evidence["bounds_m"]):
        step_points = points[hits]
        table[capture] = (points[~hits][::12], step_points[::max(1, int(np.ceil(len(step_points) / 45)))])
    return table


def marks_for_step(mj, scene, edge, color):
    for y in np.arange(-.8, .81, .2):
        ground_line(mj, scene, (5., y), 0., .065)
        scene.geoms[scene.ngeom - 1].rgba[:] = (.88, .91, .92, 1.)
    ground_line(mj, scene, (edge, 0.), 0., .9)
    line = scene.geoms[scene.ngeom - 1]
    line.size[0], line.pos[2] = .004, .033
    line.rgba[:] = color


def panel_image(mj, render_context, clip, table, side, tick, phase, view):
    from PIL import Image
    from tools111.video import dots

    model, data, camera, wheels, renderer = render_context
    camera.lookat[:] = view["lookat_m"]
    camera.distance, camera.azimuth, camera.elevation = view["distance_m"], view["azimuth_deg"], view["elevation_deg"]
    data.qpos[:] = clip.track.pose[tick]
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    mj.mj_camlight(model, data)
    np.testing.assert_allclose(data.geom_xpos[wheels[:2], :2].mean(axis=0), clip.track.axle[tick], rtol=0., atol=1e-8)
    renderer.update_scene(data, camera=camera)
    scene = renderer.scene
    scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
    rim_marks(mj, scene, model, data, wheels)
    if phase in TERRAIN_PHASES:
        marks_for_step(mj, scene, clip.evidence["bounds_m"][0], EDGE_COLORS[side])
        if tick < clip.track.last:
            packet = int(clip.signals["capture_used"][tick])
            if packet >= 0:
                background, platform = table[packet]
                dots(mj, scene, background)
                first = scene.ngeom
                dots(mj, scene, platform)
                for index in range(first, scene.ngeom):
                    scene.geoms[index].rgba[:] = (.58, 1., .30, 1.)
                    scene.geoms[index].size[0] = .011
    if phase == "tail":
        mark = clip.evidence["ground_marker"]
        ground_line(mj, scene, mark["xy_m"], mark["yaw_rad"], .6)
    return Image.fromarray(renderer.render()).resize((WIDTH // 2 - 3, 458), Image.Resampling.BILINEAR)


def encode(movie, clips, info, shots, views, temp):
    import mujoco as mj
    from PIL import Image, ImageDraw
    from tools87.video87 import chinese_font
    from tools100.sensor100 import _wheel_cylinders
    from tools102.mesa_video102 import probe_cpu_egl

    driver = probe_cpu_egl(temp)
    tables = [clouds(c) for c in clips]
    big, medium, small = chinese_font(33, True), chinese_font(26), chinese_font(22)
    headings = dict(approach="台阶前移 8 厘米 · 雷达回波与动作", step="前轮到达台沿", deck="台面承重与后轮驶离",
                    braking="驶离台阶 · 驾驶员减速", tail="停车末半秒 · 前轮近景", terminal="轨迹终止前的运动")
    with ExitStack() as stack:
        contexts = []
        for side, course in enumerate(COURSES):
            directory = temp / STAGES[side]
            directory.mkdir()
            model = mj.MjModel.from_xml_path(str(course.make_scene(directory, "development")))
            course.install_heightfield(model, "development")
            geom = model.geom("platform111").id
            center, half = model.geom_pos[geom, 0], model.geom_size[geom, 0]
            np.testing.assert_allclose([center - half, center + half], clips[side].evidence["bounds_m"], rtol=0., atol=1e-12)
            if side:
                require(course.native_geometry(model) == clips[side].report["geometry"], "shifted render geometry differs")
            model.vis.global_.offwidth, model.vis.global_.offheight = 462, 332
            model.vis.quality.offsamples, model.vis.quality.shadowsize = 0, 128
            renderer = stack.enter_context(mj.Renderer(model, width=462, height=332))
            contexts.append((model, mj.MjData(model), mj.MjvCamera(), _wheel_cylinders(model, mj.mjtGeom.mjGEOM_CYLINDER), renderer))
        proc = encoder(movie)
        try:
            for shot in shots:
                k, phase = shot["tick"], shot["phase"]
                frame = Image.new("RGB", (WIDTH, HEIGHT), "#16252d")
                draw = ImageDraw.Draw(frame)
                timing = "定格" if shot["hold_frames"] else "0.5 倍" if phase == "braking" else "0.25 倍"
                draw.text((18, 8), headings[phase], font=big, fill="#f4f5ee")
                draw.text((WIDTH - 18, 14), f"仿真 {k / NATIVE_HZ:.2f} 秒　·　{timing}", anchor="ra", font=medium, fill="#e3eceb")
                for side, (clip, name) in enumerate(zip(clips, ("original", "shifted"), strict=True)):
                    x = side * WIDTH // 2
                    draw.text((x + 16, 59), PANELS[side], font=medium, fill=ACCENTS[side])
                    if k <= clip.track.last:
                        image = panel_image(mj, contexts[side], clip, tables[side], side, k, phase, views[phase][side])
                        frame.paste(image, (x, 103))
                    packet = info["paired_timing"][name]["first_measured_step"]
                    first, second = captions(clip, packet, k, phase)
                    draw.text((x + 16, 576), first, font=medium, fill="#f5e3b3")
                    draw.text((x + 16, 621), second, font=small, fill="#e0e8ea")
                note = "白虚线 5.00 m，彩线为台沿。金点为已送达回波，亮绿点落在台阶上。" if phase in TERRAIN_PHASES else (
                    "两侧近景倍率相同，橙线固定。" if phase == "tail" else "同一起点，两段原生闭环记录同步播放。")
                changed = info["paired_timing"]["first_different_tick"]
                if phase in TERRAIN_PHASES and k == changed["applied"]:
                    note = "两侧的伺服执行目标首次出现可分辨差异。金点和亮绿点均来自已送达回波。"
                elif phase in TERRAIN_PHASES and k == changed["preview_actor_vx"]:
                    note = "两侧由雷达调整的前进速度首次出现可分辨差异。亮绿点是落在台阶上的已送达回波。"
                draw.text((18, 676), f"MuJoCo 闭环存档 · 开发起点 {SEED}　　{note}", font=small, fill="#c7d7d8")
                pixels = frame.tobytes()
                for _ in range(shot["frames"]):
                    proc.stdin.write(pixels)
            proc.stdin.close()
            require(proc.wait(timeout=90) == 0, "paired replay encoder failed")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return driver


def replay_plan(candidate_dir):
    clips, info = sources(candidate_dir)
    shots = timeline(clips, info["paired_timing"])
    views = cameras([c.track for c in clips], shots, [c.evidence["ground_marker"] for c in clips])
    return clips, dict(**info, shots=shots, cameras=views, frames=sum(s["frames"] for s in shots), fps=FPS,
                       native_hz=NATIVE_HZ, driver_zero_tick=ZERO, tail_endpoints=[STOP_TICK, END],
                       physics=0, ray_queries=0, cover_frames=0)


def verify(record, movie, candidate_dir=CANDIDATE):
    """Rebuild the measured timings and views and check the exact H.264 file against the rendering receipt."""
    movie = Path(movie)
    _, plan = replay_plan(candidate_dir)
    frames = plan["frames"]
    size = movie.stat().st_size
    expected = dict(status="COMPLETE", filename=NAME, desktop_filename=DESKTOP_NAME, **plan, bytes=size,
                    duration_s=frames / FPS, sha256=digest(movie))
    stream = record["stream"]
    require(all(record[k] == v for k, v in expected.items()) and 0 < size <= 5_000_000
            and "llvmpipe" in record["driver"]["renderer"].lower()
            and (stream["width"], stream["height"], stream["codec_name"], stream["pix_fmt"], stream["r_frame_rate"])
            == (WIDTH, HEIGHT, "h264", "yuv420p", f"{FPS}/1") and int(stream["nb_read_frames"]) == frames
            and abs(float(stream["duration"]) - frames / FPS) <= .001, "paired replay failed readback")
    return record


def run(out: Path, candidate_dir=CANDIDATE) -> dict:
    movie = Path(out) / NAME
    require(movie.parent.is_dir() and not movie.exists(), "expected an existing worker directory and fresh movie")
    clips, plan = replay_plan(candidate_dir)
    with TemporaryDirectory(prefix="d1-step119-film-") as directory:
        driver = encode(movie, clips, plan, plan["shots"], plan["cameras"], Path(directory))
    stream = verify_video(movie, plan["frames"])
    record = dict(status="COMPLETE", filename=NAME, desktop_filename=DESKTOP_NAME, **plan,
                  duration_s=float(stream["duration"]), bytes=movie.stat().st_size, sha256=digest(movie),
                  stream=stream, driver=driver)
    return verify(record, movie, candidate_dir)
