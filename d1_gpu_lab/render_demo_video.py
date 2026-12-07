"""Render the archived seed-42 D1 comparisons in native headless MuJoCo."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess

# Choose offscreen rendering before importing MuJoCo.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .assets import LANE_SPACING, TerrainConfig, make_model, model_ids
from .contract_spec import POLICY_DT
from .eval_hard_cpu import SCENES, session_for
from .native_replay import record_replay
from .policy_io import digest, write_json


RUNS = Path(__file__).resolve().parent / "runs"
RESULTS = RUNS.parent / "results"
WIDTH, HEIGHT, FPS = 1280, 720, 24
PANEL_W, PANEL_H, PANEL_Y = 610, 426, 146
PANEL_X = (22, 648)
INK, MUTED, DARK = "#ecf4fc", "#9eb1c4", "#101b29"
TEAL, AMBER = "#79e2ca", "#ffbc76"
R4 = "v3-ame2-42-r4"
BLIND = "v3-blind42-r3"
R4_REPORT = RESULTS / "v3_seed42_hard_eval_r4.json"


@dataclass(frozen=True)
class Trial:
    run: str
    terrain: str
    x_start: float
    label: str
    blackout: bool = False


@dataclass(frozen=True)
class Clip:
    title: str
    subtitle: str
    trials: tuple[Trial, Trial]
    start_s: float
    end_s: float
    playback: float


def demo_clips(benchmark):
    terrain = "step_140_mm"
    scores = benchmark["metrics"]
    best = max((row for row in benchmark["trajectories"]["blackout"] if row["terrain"] == terrain),
               key=lambda row: (row["fallen"], row["nonwheel_contact_steps"]))
    blackout_start = best["x_start_m"]
    flat_start = max((row for row in benchmark["trajectories"]["ame2_map"] if row["terrain"] == "flat"),
                     key=lambda row: row["parking_rollback_m"])["x_start_m"]
    normal, blackout = (scores[arm][terrain] for arm in ("ame2_map", "blackout"))
    return (
        Clip("140 mm 超轮半径台阶", "同一起点 +0.15 m  ·  原生 MuJoCo 闭环回放  ·  0.33× 慢放",
             (Trial(R4, terrain, .15, "AME-2 高程图 · r4"),
              Trial(BLIND, terrain, .15, "纯盲控 · r3")), .55, 4.45, .33),
        Clip("140 mm 台阶 · 同权重雷达黑屏对照",
             f"起点 {blackout_start:+.2f} m  ·  雷达正常 {normal['passes']}/{normal['total']}  "
             f"·  雷达黑屏 {blackout['passes']}/{blackout['total']}  ·  0.35× 慢放",
             (Trial(R4, terrain, blackout_start, "雷达正常 · r4"),
              Trial(R4, terrain, blackout_start, "雷达黑屏 · r4", blackout=True)), .65, 6.00, .35),
        Clip("两级 80 mm 楼梯与平地驻车",
             "同一份 r4 感知权重  ·  左侧四轮上楼，右侧完成减速驻停  ·  0.36× 慢放",
             (Trial(R4, "stairs_2x80_mm", flat_start, "两级 80 mm 楼梯 · r4"),
              Trial(R4, "flat", flat_start, "平地减速 · r4")), .85, 6.00, .36),
    )


@lru_cache(maxsize=32)
def font(size, bold=False):
    variant = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{variant}.ttc", size, index=2)


def replay(model, trial, archive, source):
    scene = next(row for row in SCENES if row[0] == trial.terrain)
    path = RUNS / trial.run / "actor.onnx"
    mode = "blind" if trial.run == BLIND else "ame2_map"
    session, scale = session_for(path, mode)
    arm = "blackout" if trial.blackout else mode
    checkpoint = digest(path)
    if checkpoint != archive["arm_onnx_sha256"][arm]:
        raise ValueError("Demo policy does not match the scored ONNX")
    expected = next(row for row in archive["trajectories"][arm]
                    if (row["terrain"], row["x_start_m"]) == (trial.terrain, trial.x_start))
    frames, observed = record_replay(model, session, scale, scene, trial.x_start,
                                     perceptive=mode == "ame2_map", blackout=trial.blackout)
    keys = ("initial_state_sha256", "physics_steps", "fallen", "nonwheel_contact_steps", "wheels_far_side",
            "cruise_mean_m_s", "net_forward_m")
    if trial.terrain == "flat":
        keys += ("parking_peak_m_s", "parking_rollback_m")
    for key in keys:
        a, b = observed[key], expected[key]
        if not (math.isclose(a, b, rel_tol=0., abs_tol=1e-9) if isinstance(b, float) else a == b):
            raise ValueError(f"Demo replay diverged from the archive in {key}: {trial}")
    if trial.blackout and any(frame.elevation[2].any() for frame in frames):
        raise ValueError("Blackout trace has observed cells")
    return frames, dict(actor=trial.run, actor_sha256=checkpoint, source=source.name, arm=arm, row=expected)


class NativeView:
    def __init__(self):
        self.model = make_model(TerrainConfig("hard_course", seed=42, course_anchor=True))
        self.data = mj.MjData(self.model)
        self.ids = model_ids(self.model)
        self.renderer = mj.Renderer(self.model, height=PANEL_H, width=PANEL_W)
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 91., -19., 2.55
        self.options = mj.MjvOption()
        self.options.geomgroup[:] = 1
        self.model.vis.headlight.ambient[:] = [.37, .38, .40]
        self.model.vis.headlight.diffuse[:] = [.78, .79, .84]
        self.base_colours = self.model.geom_rgba.copy()
        self.lane = None

    def shade(self, lane):
        self.model.geom_rgba[:] = self.base_colours
        for i in self.ids.terrain_geoms:
            name = self.model.geom(i).name
            if not name.startswith(f"platform_hard_{lane}_"):
                self.model.geom_rgba[i, 3] = 0.
                continue
            section = int(name.rsplit("_", 1)[1])
            colour = (.36, .44, .50, 1.) if section == 0 else (.38, .55, .60, 1.)
            self.model.geom_rgba[i] = (.27, .16, .12, 1.) if lane == 8 and section == 1 else colour
        for i, g in enumerate(self.ids.wheel_geoms):
            self.model.geom_rgba[g] = (.11, .20, .25, 1.) if i < 2 else (.14, .16, .19, 1.)
        for g in np.flatnonzero(self.model.geom_bodyid == self.ids.base_body):
            self.model.geom_rgba[g] = (.78, .85, .91, 1.)
        self.lane = lane

    def draw(self, frame, lane):
        if self.lane != lane:
            self.shade(lane)
        self.data.qpos[:] = frame.qpos
        self.data.qvel[:] = frame.qvel
        self.data.mocap_pos[0, 1] = -LANE_SPACING * lane
        mj.mj_forward(self.model, self.data)
        self.camera.lookat[:] = (frame.qpos[0] + .37, frame.qpos[1] * .70, .21)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
        # Render-only distance ticks make the robot's translation visible in the tracking shot.
        for g in self.ids.platform_geoms:
            name = self.model.geom(g).name
            if not name.startswith(f"platform_hard_{lane}_") or (lane == 8 and name.endswith("_1")):
                continue
            center = self.data.geom_xpos[g]
            half = self.model.geom_size[g]
            left, right = center[0] - half[0], center[0] + half[0]
            first = math.ceil(2 * max(left + .04, frame.qpos[0] - 2.))
            last = math.floor(2 * min(right - .04, frame.qpos[0] + 3.))
            z = center[2] + half[2] + .0015
            for mark in range(first, last + 1):
                for y in (-.58, .58):
                    self.road_mark((mark / 2., y, z), (.006, .055, .001), (.62, .74, .76, 1.))
            if name.endswith(("_1", "_2")):
                self.road_mark((left + .02, 0., z), (.009, .61, .001), (.77, .58, .30, 1.))
            if lane == 8 and name.endswith("_0"):
                self.road_mark((right - .02, 0., z), (.009, .61, .001), (.77, .58, .30, 1.))
        return Image.fromarray(self.renderer.render())

    def road_mark(self, pos, size, colour):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            raise ValueError("No room for render-only road markings")
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_BOX, np.asarray(size), np.asarray(pos),
                        np.eye(3).ravel(), np.asarray(colour, dtype=np.float32))
        scene.ngeom += 1

    def close(self):
        self.renderer.close()


def heatmaps(draw, grid, at):
    x, y = at
    draw.rounded_rectangle((x, y, x + 337, y + 112), radius=8, fill="#111f2b", outline="#435763")
    for channel, title in ((0, "随动高程  −30 → +30 cm"), (1, "不确定度  低 → 高")):
        left = x + 9 + channel * 166
        draw.text((left, y + 4), title, fill=INK, font=font(13))
        for i in range(15):
            for j in range(7):
                value = grid[channel, i, j]
                if not grid[2, i, j]:
                    colour = (45, 56, 69)
                elif channel == 0:
                    ends = ((213, 222, 222), (235, 114, 54) if value > 0 else (56, 109, 210))
                    colour = tuple(round(a + abs(float(value)) * (b - a)) for a, b in zip(*ends))
                else:
                    colour = tuple(round(a + float(value) * (b - a)) for a, b in zip((37, 188, 152), (249, 165, 69)))
                dx, dy = left + i * 10, y + 25 + (6 - j) * 10
                draw.rectangle((dx, dy, dx + 8, dy + 8), fill=colour)
    draw.text((x + 9, y + 94), "后轮方向                                       车头 →", fill=MUTED, font=font(12))


def compose(view, clip, ticks, pair):
    image = Image.new("RGB", (WIDTH, HEIGHT), DARK)
    draw = ImageDraw.Draw(image)
    draw.text((22, 14), clip.title, font=font(36, True), fill=INK)
    draw.text((24, 68), clip.subtitle, font=font(19), fill=MUTED)
    for i, (trial, recording, tick) in enumerate(zip(clip.trials, pair, ticks)):
        frames, proof = recording
        frame = frames[tick]
        row = proof["row"]
        x, accent = PANEL_X[i], (TEAL, AMBER)[i]
        image.paste(view.draw(frame, row["lane"]), (x, PANEL_Y))
        draw.rectangle((x, 103, x + PANEL_W - 1, PANEL_Y - 1), fill="#1c3041")
        draw.rectangle((x, 103, x + 4, PANEL_Y - 1), fill=accent)
        draw.text((x + 16, 109), trial.label, font=font(23, True), fill=accent)
        seen = 0 if frame.elevation is None else int(frame.elevation[2].sum())
        if i == 0 and frame.elevation is not None:
            heatmaps(draw, frame.elevation, (x + 12, PANEL_Y + PANEL_H - 123))
        if i == 1 and trial.blackout:
            draw.rounded_rectangle((x + 12, PANEL_Y + PANEL_H - 50, x + 180, PANEL_Y + PANEL_H - 12),
                                   radius=7, fill="#271e25")
            draw.text((x + 22, PANEL_Y + PANEL_H - 47), "雷达输入已屏蔽", font=font(18), fill=AMBER)
        hud = f"{tick * POLICY_DT:4.2f} s    速度 {frame.forward_speed:5.2f} m/s    非轮触地 {frame.nonwheel_steps}    已观测 {seen}/105"
        draw.text((x + 8, 588), hud, fill=INK, font=font(18))
        if trial.terrain == "flat":
            detail = f"末半秒峰速 {row['parking_peak_m_s']:.3f} m/s · 回退 {row['parking_rollback_m']*1000:.1f} mm"
            state = "驻车通过" if row["passed"] else "驻车未通过"
        else:
            detail = f"巡航均速 {row['cruise_mean_m_s']:.2f} m/s · 四轮通过 {sum(frame.wheels_far_side)}/4"
            state = "已跌倒" if frame.fallen else "越障通过" if all(frame.wheels_far_side) and row["passed"] else ""
            if not state and not row["passed"] and tick >= 190:
                state = "未通过障碍"
        draw.text((x + 8, 628), detail, fill=MUTED, font=font(17))
        if state and (trial.terrain != "flat" or tick >= 275):
            draw.text((x + 8, 665), state, fill=TEAL if row["passed"] else AMBER, font=font(18, True))
    return image


def end_card(c1, benchmark):
    image = Image.new("RGB", (WIDTH, HEIGHT), DARK)
    draw = ImageDraw.Draw(image)
    draw.text((72, 52), "D1   ·   原生越障与驻车", fill=INK, font=font(49, True))
    scores = benchmark["metrics"]
    draws = len(benchmark["starts_m"])
    draw.text((74, 136), f"seed {benchmark['seed']} / v3-r4    {len(scores['ame2_map'])} 个场景 × {draws} 起点",
              fill=MUTED, font=font(26))
    for x, arm, title, colour in ((74, "blind", "纯盲控", MUTED), (446, "ame2_map", "AME-2 感知", TEAL),
                                 (818, "blackout", "同权重黑屏", AMBER)):
        count = sum(row["passes"] for row in scores[arm].values())
        total = sum(row["total"] for row in scores[arm].values())
        draw.rounded_rectangle((x, 211, x + 338, 406), radius=12, fill="#1a2b3b")
        draw.text((x + 25, 227), title, fill=colour, font=font(25, True))
        draw.text((x + 24, 275), f"{count} / {total}", fill=INK, font=font(58, True))
    value = c1["benchmark"]["timings"]["total_us"]["p99"]
    draw.text((74, 474), f"C++17  ·  50 Hz  ·  端到端 P99   {value:.1f} μs", fill=TEAL, font=font(33, True))
    flat = scores["ame2_map"]["flat"]
    contacts = sum(row["nonwheel_contact_steps"] for row in scores["ame2_map"].values())
    draw.text((75, 548), f"感知组非轮触地 {contacts} 步  ·  平地巡航 {flat['mean_cruise_speed_m_s']:.2f} m/s  "
              f"·  停车峰速 {flat['max_parking_peak_m_s']:.3f} m/s  ·  最大回退 {flat['max_parking_rollback_m']*1000:.1f} mm",
              fill=MUTED, font=font(21))
    draw.text((75, 604), "MuJoCo 原生 CPU 闭环  ·  C++17 工作站单线程实测", fill=MUTED, font=font(19))
    return image


def clip_ticks(clip, hold_tick):
    frames = round((clip.end_s - clip.start_s) / clip.playback * FPS)
    indices = [min(300, round((clip.start_s + i * clip.playback / FPS) / POLICY_DT)) for i in range(frames)]
    where = min(range(len(indices)), key=lambda i: abs(indices[i] - hold_tick))
    indices[where:where] = [hold_tick] * round(1.75 * FPS)
    return indices


def render(output, c1_path, benchmark_path=R4_REPORT):
    if mj.__version__ != "3.12.0" or os.environ["MUJOCO_GL"] not in ("egl", "osmesa"):
        raise ValueError("Use native MuJoCo 3.12.0 with EGL or OSMesa")
    os.environ.setdefault("D1_MJCF_DIR", str(RUNS / "checks/phase_a_v3_vendor"))
    output.mkdir(parents=True, exist_ok=True)
    movie = output / "d1_ame2_perceptive_demo.mp4"
    collage = output / "d1_ame2_keyframes.png"
    receipt = output / "d1_ame2_demo.json"
    if any(path.exists() for path in (movie, collage, receipt)):
        raise FileExistsError("Provide a fresh demo directory")
    c1 = json.loads(c1_path.read_text())
    benchmark = json.loads(benchmark_path.read_text())
    actor_sha = digest(RUNS / R4 / "actor.onnx")
    if (c1["status"] != "PASS" or benchmark["status"] != "COMPLETE" or
            not actor_sha == c1["actor_sha256"] == benchmark["arm_onnx_sha256"]["ame2_map"]
            == benchmark["arm_onnx_sha256"]["blackout"]):
        raise ValueError("Demo, paired evaluation and C1 must use the same verified r4 actor")
    clips = demo_clips(benchmark)
    model = make_model(TerrainConfig("hard_course", seed=42, course_anchor=True))
    records = [tuple(replay(model, trial, benchmark, benchmark_path) for trial in clip.trials) for clip in clips]
    for left, right in records[:2]:
        if left[1]["row"]["initial_state_sha256"] != right[1]["row"]["initial_state_sha256"]:
            raise ValueError("Compared replay starts differ")
    events = (next(i for i, frame in enumerate(records[0][0][0]) if all(frame.wheels_far_side)),
              min(300, next(i for i, frame in enumerate(records[1][1][0]) if frame.fallen) + 5), 289)
    stair_tick = next(i for i, frame in enumerate(records[2][0][0]) if all(frame.wheels_far_side[:2]))
    keyframes = ((events[0], events[0]), (events[1], events[1]), (stair_tick, events[2]))
    ffmpeg = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
              "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20", "-maxrate", "1250k", "-bufsize", "2500k",
              "-threads", "1", "-filter_threads", "1", "-movflags", "+faststart", str(movie)]
    view = NativeView()
    sheet = Image.new("RGB", (WIDTH, HEIGHT * len(clips)), DARK)
    encoded = 0
    try:
        with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as encoder:
            try:
                for i, (clip, pair, event, key_ticks) in enumerate(zip(clips, records, events, keyframes)):
                    previous = None
                    for tick in clip_ticks(clip, event):
                        if tick != previous:
                            frame = compose(view, clip, (tick, tick), pair)
                            rendered = frame.tobytes()
                            previous = tick
                        encoder.stdin.write(rendered)
                        encoded += 1
                    sheet.paste(compose(view, clip, key_ticks, pair), (0, i * HEIGHT))
                    print(f"Rendered {clip.title} ({encoded} frames so far)", flush=True)
                card = end_card(c1, benchmark).tobytes()
                for _ in range(6 * FPS):
                    encoder.stdin.write(card)
                    encoded += 1
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg did not finish the H.264 encode")
    finally:
        view.close()
    # The score metadata is useful for tracing the scene and checkpoint shown on each side.
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_name,width,height,r_frame_rate:format=duration,size", "-of", "json", str(movie)],
                           check=True, capture_output=True, text=True)
    metadata = json.loads(probe.stdout)
    stream, = metadata["streams"]
    duration = float(metadata["format"]["duration"])
    if not (stream["codec_name"] == "h264" and 45 <= duration <= 60 and movie.stat().st_size < 10_000_000):
        raise ValueError("Demo did not meet the video delivery limits")
    with collage.open("xb") as file:
        sheet.save(file, format="PNG", optimize=True)
    steps = sum(proof["row"]["physics_steps"] for pair in records for _, proof in pair)
    write_json(receipt, dict(status="PASS", training_updates=0, native_physics_steps=steps, backend=os.environ["MUJOCO_GL"],
                             movie=str(movie.resolve()), keyframes=str(collage.resolve()), video=metadata,
                             keyframes_size=list(sheet.size), frames=encoded, c1_receipt_sha256=digest(c1_path),
                             evaluation_sha256=digest(benchmark_path),
                             chapters=[dict(title=clip.title, hold_tick=event, keyframe_ticks=list(key_ticks),
                                            sources=[part[1] for part in pair])
                                       for clip, event, key_ticks, pair in zip(clips, events, keyframes, records)]))
    return movie, collage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS / "demo-r4")
    parser.add_argument("--c1", type=Path, default=RESULTS / "phase_c1_cpp_runtime.json")
    parser.add_argument("--benchmark", type=Path, default=R4_REPORT)
    args = parser.parse_args()
    for artifact in render(args.output, args.c1, args.benchmark):
        print(artifact)
