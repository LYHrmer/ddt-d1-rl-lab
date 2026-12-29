"""Detached replay of Cedar using only a D1 sensor bus and deployment weights."""
import ast
import gc
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from .jump_vision import _ROI
from .cedar_policy import Cedar
from .cedar_trial import run, compact
from .span_stop import sustain, stopped
from .test_span_sensor import deployment as span_weights
from .test_pivot_sensor import VISION_FIELDS, fixture, stream, _deployment_sources as reference_sources
from .test_vault_sensor import SensorLog

HERE = Path(__file__).parent
WEB = ('cedar_policy','cedar_value','pivot_policy','pivot_value', 'span_policy', 'span_value', 'prism_policy',
       'prism_value', 'vault_gap', 'vault_policy', 'keel_policy', 'axis_policy',
       'flux_policy', 'cedar_io', 'keel_io', 'keel_sensor', 'axis_sensor', 'axis_vision', 'axis_io')


def deployment():
    # No training histories, branch return templates, or calibration labels.
    raw = dict(span_weights(), cedar=json.loads((HERE / 'results/cedar/actor.json').read_bytes()))

    def keep(obj, *names):
        return {name:obj[name] for name in names}

    def heads(items):
        return [keep(m, 'mu', 'std', 'layers') for m in items]

    result = keep(raw, 'motor', 'balance', 'flow', 'axis', 'keel', 'vault', 'goal', 'edges', 'scale', 'fk')
    result['gap'] = keep(raw['gap'], 'basis', 'bias', 'weights', 'mean')
    prism = raw['prism']
    result['prism'] = dict(weights=prism['weights'],
                           ensemble=[keep(m, 'mu', 'scale', 'layers') for m in prism['ensemble']])
    result['span'] = dict(keep(raw['span'], 'weights','bias','reserve'),
                          models=heads(raw['span']['models']))
    result['cedar'] = keep(raw['cedar'],'model','predict')
    return result


def _deployment_sources(target, net):
    # Use the same frozen camera calibration, sensor decoder and PD code as
    # the reference. No training scripts, model weights or simulator sources.
    import shutil
    reference_sources(target, net)
    for name in ('cedar_policy.py', 'cedar_value.py'):
        shutil.copyfile(HERE/name, target/name)


def detached_python(tape, net, scale, limits):
    """No physics process, estimated state, true state, control targets or labels are input."""
    src = """
import json, sys
import numpy as np
sys.path.insert(0, '.')
sys.modules['mujoco'] = None
from d1_mac.cedar_policy import Cedar
from d1_mac.keel_sensor import Estimator
from d1_mac.axis_motor import queue, servo
from d1_gpu_lab.native_io import NativeDeployIO
net, imu, encoders, scans, scale, limits = json.load(sys.stdin)
scale, limits = np.asarray(scale), np.asarray(limits)
p = Cedar(net, net['goal'])
e, io = Estimator(), NativeDeployIO()
commands, torques = [], []
scans = iter(scans)
def read(rays):
    raw = np.array(next(scans), dtype=float).reshape(rays.shape[:-1])
    raw[raw==0] = np.nan
    return raw/1000.
for step in range(len(imu)//10):
    cmd = np.zeros(6), np.zeros((4,3)), 0.
    if step>=10:
        view = e.observe(read) if (step-10)%3==0 and not p.veto else None
        p.lateral = (float(e.travel[1]),float(e.velocity[1]))
        cmd = p.update(view, float(e.travel[0]), e.speed, e.rot, e.gyro, e.q, e.rate)
    commands.append(np.r_[cmd[0], cmd[1].ravel(), cmd[2]].tolist())
    _, q, rate = queue(io, scale, *cmd)
    for j in range(5):
        index = step*5+j
        torques.append(servo(q, rate, tuple(map(np.array, encoders[index])), limits).tolist())
        for k in range(2):
            e.integrate(tuple(map(np.array, imu[2*index+k])))
assert next(scans, None) is None
assert all(not k.startswith('d1_mac.') or not k.endswith(('_trial', '_course', '_eval',
           '_fit', '_data', '_returns')) for k in sys.modules)
json.dump([commands, torques, p.plans, p.effects, p.stop_trace, e.fixes, e.rolls],
          sys.stdout,
          default=lambda x: x.tolist(), allow_nan=False)
"""
    with TemporaryDirectory() as folder:
        _deployment_sources(Path(folder)/'d1_mac', net)
        scans = [np.floor(np.nan_to_num(z).ravel()*1000+.5).astype(int) for _, z in tape.scans]
        payload = [net, tape.imu, tape.feedback, scans, scale, limits]
        raw = subprocess.check_output([sys.executable, '-I', '-B', '-c', src], cwd=folder,
                                      text=True, input=stream(payload))
    commands, torques, plans, effects, stopping, fixes, rolls = json.loads(raw)
    np.testing.assert_array_equal(commands, tape.commands)
    np.testing.assert_array_equal(torques, tape.torques)
    return plans, effects, stopping, fixes, rolls


def execute_js(code, payload):
    from . import keel_build, vault_build, prism_build, span_build, lever_build, pivot_build, cedar_build
    builders = (keel_build, vault_build, prism_build, span_build, lever_build, pivot_build, cedar_build)
    files = ['axis_driver.js', 'drive_adapter.js', 'axis_vision.js', 'axis_io.js',
             'axis_sensor.js', 'axis_policy.js', 'flux_policy.js']
    for builder in builders:
        files.extend(builder.MODULES)
    sources = {name: (HERE / name).read_text() for name in files}
    for builder in builders:
        builder.extend(sources)
    with TemporaryDirectory() as folder:
        target = Path(folder)
        # Exclude the simulator drivers, UI, course selectors and build tools.
        for stem in WEB:
            name = stem + '.js'
            (target / name).write_text(sources[name])
        (target / 'package.json').write_text('{"type":"module"}')
        result = subprocess.run(['node', '--input-type=module', '-e', code, target.as_uri()],
                                cwd=target, input=stream(payload), text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr[:1800])
    return json.loads(result.stdout)


def detached_js(tape, net):
    """Independent estimator replay from calibrated ADC, encoder and optical-Z rows."""
    src = """
import fs from 'node:fs';
const {CedarController}=await import(process.argv[1]+'/cedar_io.js');
const {targets,servo}=await import(process.argv[1]+'/axis_io.js');
const {net,imu,encoders,scans}=JSON.parse(fs.readFileSync(0,'utf8'));
const c=new CedarController(net),commands=[],torques=[],path=[];
let pending=targets(),index=0;
function read(spec){
    const [first,last,mm]=scans[index++];
    if(mm.length!==spec.length.length)throw Error('Unexpected depth count');
    for(let i=0;i<3;i++){
        if(Math.abs(first[i]-spec.xyz[i])>1e-12||Math.abs(last[i]-spec.xyz.at(i-3))>1e-12)
            throw Error('Mismatched Z16 scanline');
    }
    return mm.map(z=>z?z/1000:NaN);
}
for(let step=0;step<imu.length/10;step++){
    const u=pending;
    if(step>=10){
        const cmd=c.command(read),p=c.policy;
        path.push([p.early.length,p.preview.length,p.track.length,Number(p.verified)]);
        commands.push([...cmd.delta,...cmd.legs,cmd.steer]);
        pending=targets(cmd);
    }
    for(let j=0;j<5;j++){
        const [q,rate]=encoders[step*5+j];
        torques.push(Array.from(servo([0,0,0,0,0,0,...q,...rate],u)));
        for(let k=0;k<2;k++)c.est.integrate(imu[step*10+2*j+k]);
    }
}
if(index!==scans.length)throw Error('Unconsumed depth data');
const {events,plans,effects,stopTrace,reason,braking}=c.policy;
console.log(JSON.stringify({commands,torques,path,events,plans,effects,stopTrace,reason,braking,
                            fixes:c.est.fixes,rolls:c.est.rolls}));
"""
    scans = []
    for rays, depth in tape.scans:
        lines = rays.reshape(-1, 3)
        mm = np.floor(np.nan_to_num(depth).ravel()*1000+.5).astype(int)
        scans.append((lines[0], lines[-1], mm))
    js = execute_js(src, dict(net=net, imu=tape.imu, encoders=tape.feedback, scans=scans))
    np.testing.assert_array_equal(js['path'], tape.path)
    np.testing.assert_allclose(js['commands'], tape.commands[10:], atol=1e-10, rtol=0)
    np.testing.assert_allclose(js['torques'], tape.torques, atol=1e-9, rtol=0)
    return js


# Express a command in motor order, before the command limiter. These
# independent constants describe the existing Axis physical interface.
SCALE = np.tile([.25,.25,.40,34.],4)
REST = np.tile([0.,.8,-1.5,0.],4)
CAP = np.tile([80.,80.,80.,4.],4)
GAIN = np.tile([450.,450.,450.,.5],4)
P = np.tile([450.,450.,450.,0.],4)
D = np.tile([12.,12.,12.,.5],4)
EPS = 1.e-9


def physical_commands(commands):
    cmd = np.asarray(commands)
    packet = np.empty((len(cmd), 4, 4))
    packet[:, :, :3] = cmd[:, 6:18].reshape(-1, 4, 3)
    packet[:, :, 3] = np.repeat(cmd[:, 2:6:3], 2, axis=1) + cmd[:, -1:] * [-1,1,-1,1]
    return packet.reshape(-1,16)


def neutral_position(q, rate):
    # Solves 450 * (q0 + offset - q) - 12 * rate = 0 for the legs
    # and .5 * (target_velocity - rate) = 0 for the wheels.
    return (P * (np.asarray(q)-REST) + D * rate) / GAIN


def servo_audit(tape, effects):
    """One-step command effects at the measured encoder state, without a physics handle.

    The alternative is the unmodified reference target for this exact prefix,
    evaluated on the same feedback. This does not simulate a second trajectory.
    """
    raw = physical_commands(tape.commands)
    if not np.isfinite(raw).all():
        raise AssertionError('non-finite command')
    # Verify the actual FIFO and all 250 Hz PD commands independently.
    sent = np.clip(raw/SCALE,-1.,1.) * SCALE
    delayed = np.vstack([np.zeros((1,16)),sent[:-1]])
    q, rate = np.asarray(tape.feedback).transpose(1,0,2)
    neutral = neutral_position(q,rate).reshape(-1,5,16)
    expected = np.clip((delayed[:,None,:]-neutral)*GAIN,-CAP,CAP)
    actual = np.asarray(tape.torques).reshape(-1,5,16)
    np.testing.assert_allclose(actual,expected,atol=1.e-12,rtol=0)
    np.testing.assert_array_less(np.max(abs(actual),axis=(0,1)),CAP+EPS)
    # Ten quiet warm-up packets. Exclude a final command that never
    # leaves the FIFO. Stopping already has its own six-second check.
    data = [v for v in effects if v['stage']!='brake']
    idx = np.array([9+v['tick'] for v in data],dtype=int)
    if len(set(idx)) != len(idx) or any(j<10 or j>=len(sent) for j in idx):
        raise AssertionError('bad command clock')
    arr = lambda key:np.asarray([v[key] for v in data]).reshape(-1,16)
    base, issued, prediction = arr('base'), arr('issued'), arr('neutral')
    np.testing.assert_allclose(issued,sent[idx],atol=1.e-11,rtol=0)
    np.testing.assert_array_less(np.maximum(abs(issued),abs(base)),np.broadcast_to(SCALE+EPS,base.shape))
    if not np.isfinite(prediction).all():
        raise AssertionError('non-finite predicted zero-torque point')
    keep = idx+1<len(sent)
    can = idx[keep]
    moved = abs(issued[keep]-base[keep])>EPS
    if np.any(moved & (abs(sent[can]-raw[can])>EPS)):
        raise AssertionError('extra command clipped by the firmware')
    feedback = neutral[can+1]
    ref = np.clip((base[keep,None]-feedback)*GAIN,-CAP,CAP)
    effect = abs(actual[can+1]-ref)
    change = effect>EPS
    max_effect = effect.max(axis=1)
    if np.any(change.any(axis=1) & ((abs(issued[keep]-base[keep])*GAIN)<EPS*.5)):
        raise AssertionError('force changed without target change')
    # Comparing a predicted drive with a newly recorded encoder sample
    # distinguishes target saturation from saturation inside the PD loop.
    active = change.any(axis=1) & moved
    qualified = abs(issued[keep]-base[keep])>1.e-6
    actual_first = qualified & (effect[:,0]>1.e-6)
    actual_any = qualified & (max_effect>1.e-6)
    first = change[:,0] & moved
    predicted = (abs(np.clip((issued[keep]-prediction[keep])*GAIN,-CAP,CAP)-
                     np.clip((base[keep]-prediction[keep])*GAIN,-CAP,CAP))>EPS) & moved
    measured = neutral_position(*np.asarray([v[2:] for v in tape.imu]).transpose(1,0,2)[:,10*can-1])
    lag_error = abs((measured-feedback[:,0])*GAIN)
    forecast_error = abs((prediction[keep]-feedback[:,0])*GAIN)

    def count(mask):
        def row(b):
            return dict(ticks=int(b.any(axis=1).sum()), channels=int(b.sum()),
                        byJoint=np.sum(b,axis=0).tolist())
        return dict(n=int(mask.sum()),target=row(moved[mask]),expected=row(predicted[mask]),
                    first=row(first[mask]),anyOfFive=row(active[mask]),
                    queuedAt1em6=row(qualified[mask]),
                    firstAt1em6=row(actual_first[mask]),
                    anyAt1em6=row(actual_any[mask]),
                    over1pct=row((moved & (max_effect>=.01*CAP))[mask]),
                    over5pct=row((moved & (max_effect>=.05*CAP))[mask]),
                    noEffect=row((moved&~active)[mask]),
                    lostTicks=int((moved[mask].any(axis=1)&~active[mask].any(axis=1)).sum()),
                    predictedButLost=row((predicted&~active)[mask]))
    stages = np.array([v['stage'] for v in data],dtype=str)[keep]
    return dict(commands=len(sent)-10, samples=len(tape.imu), scans=len(tape.scans),
                exposures=sum(np.array_equal(ray,_ROI) for ray,_ in tape.scans),
                servos=5*len(sent), peak=np.max(abs(actual),axis=(0,1)).tolist(),
                saturated=(abs(actual)>=CAP-EPS).sum(axis=(0,1)).tolist(),
                clipped=(abs(sent-raw)>EPS).sum(axis=0).tolist(),
                withheld=int((~keep).sum()), n=len(can), forecastL1Nm=forecast_error.sum(0).tolist(),
                holdL1Nm=lag_error.sum(0).tolist(), total=count(np.ones(len(can),dtype=bool)),
                stages={stage:count(stages==stage) for stage in sorted(set(stages.tolist()))})


class CedarSensorTest(unittest.TestCase):
    def test_boundary(self):
        denied = {'qpos','qvel','qacc','xmat','xpos','geom_xpos','geom_xmat','ncon','contact',
                  'contacts','qfrc_constraint','subtree_com','xfrc_applied','actuator_force',
                  'mocap_pos','mocap_quat','sensordata','motions','trajectory','bodyMin','wheelMin'}
        # Check the actual isolated tree, including optical decoding and the
        # native motor adapter after excluding the simulator-only camera.
        with TemporaryDirectory() as folder:
            base = Path(folder)
            _deployment_sources(base/'d1_mac', dict(fk={}))
            trees = {str(path.relative_to(base)):ast.parse(path.read_text())
                     for path in base.rglob('*.py')}
        for name, tree in trees.items():
            attrs = {k.attr for k in ast.walk(tree) if isinstance(k, ast.Attribute)}
            keys = {k.value for k in ast.walk(tree) if isinstance(k, ast.Constant)
                    and isinstance(k.value, str)}
            self.assertFalse((attrs | keys) & denied, name)
            modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
            modules.update(a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                           for a in n.names)
            self.assertFalse({m for m in modules if m.startswith('mujoco') or
                              m.endswith(('_returns','_eval','_trial','_course','_fit','_data'))}, name)
        for name in WEB:
            source = (HERE / (name+'.js')).read_text()
            source = '\n'.join(line for line in source.splitlines() if not line.lstrip().startswith('//'))
            self.assertNotRegex(source, r'\b(?:'+'|'.join(sorted(denied))+r'|mj_[a-zA-Z]+)\b', name)

    def test_brake(self):
        self._check([.18])

    def test_brake_extra_meter(self):
        # Same moving rail and motion phase, one metre farther down the lane.
        # Supplemental measurement only. Keep the original fixture above.
        self._check([.18], extra_meter=True)
        self.assertGreater(self.audit['exposures'],20)

    def test_crossing_replay(self):
        # Replay the entire trace, including a terminal collision if it occurs.
        self._check([.11, .11])

    def test_crossing_strict(self):
        # This fixture and its thresholds predate Cedar. A reproducible
        # failure is still a failure, even when both replays match exactly.
        row = fixture([.11, .11])
        r = run(row, deployment()['cedar'], detail=True)
        self._passed(r, 2)

    def _passed(self, r, count):
        self.assertEqual(r['state'], 'finish', (r['end'], r['contacts'], r['brake']))
        self.assertEqual(len(r['actions']), count)
        self.assertTrue(r['fast'])
        self.assertTrue(all(e['updates'] > 0 for e in r['actions']))

    def test_brake_after_first_jump(self):
        self._check([.11, .20])

    def test_demo(self):
        self._check(None)

    def _check(self, heights, extra_meter=False):
        net = deployment()
        if heights is None:
            from .flux_trial import demo
            row = demo()
            heights = [b['h'] for b in row['sequence']]
            self.assertEqual(heights,[.11,.09,.11])
        else:
            row = fixture(heights)
            if extra_meter:
                row['sequence'][0]['x']+=1.
                row['motions'][0][0]+=1.
        world = []

        def capture(s, actor, first):
            if first:
                world.extend((s, actor))

        def collect():
            r = run(row, net['cedar'], trace=capture, detail=True)
            actor = world.pop()
            if heights[-1] > .14:
                # Keep recording the same plant for another four seconds.
                self.assertEqual(actor.braking, 100)
                hold = sustain(world[0], actor, r)
                case = dict(scene=row, runs={'cedar':r}, holds={'cedar':hold})
                self.hold=hold
                self.assertTrue(stopped(case, 'cedar', len(heights)==2), hold)
                self.assertEqual(hold['seconds'], 6.)
            return r

        tape = SensorLog()
        r = tape.collect(collect)
        steps = round(r['end']['t']*50)+(200 if r['brake'] else 0)
        self.assertEqual(len(tape.imu), 10*(steps+10))
        self.assertEqual(len(tape.commands), steps+10)
        self.assertEqual(len(tape.torques), 5*(steps+10))
        if heights[-1] > .14:
            self.assertIn(r['reason'], ('envelope', 'forecast'))
            self.assertEqual(r['state'], 'veto')
            self.assertTrue(r['brake']['safe'])
            self.assertEqual(len(r['actions']), len(heights)-1)
        elif heights != [.11,.11]:
            self._passed(r, len(heights))
        # Check that motor limits and gain scales are static across fixtures.
        np.testing.assert_array_equal(world[0].p.scale, [.25,.25,.4,34.]*4)
        np.testing.assert_array_equal(world[0].p.limits, [80.,80.,80.,4.]*4)
        # Poison the original buffers and release the plant. Neither detached
        # subprocess receives the scene, driver outputs or evaluation labels.
        s = world.pop()
        ref = weakref.ref(s)
        scale, limits = s.p.scale.copy(), s.p.limits.copy()
        estimate_counts = s.est.fixes, s.est.rolls
        for key in ('xmat','xpos','qpos','qvel','sensordata','geom_xpos','mocap_pos'):
            getattr(s.p.d, key).fill(np.nan)
        del s, row
        gc.collect()
        self.assertIsNone(ref())
        actor = Cedar(net, net['goal'])
        update = actor.update

        observed = {}
        states = []
        actor.collect=lambda x,y:states.append((x.copy(),y.copy()))

        def record(view, pos, v, rot, gyro, q, rate):
            if view is not None:
                self.assertEqual(set(view), VISION_FIELDS)
                observed[actor.tick+1] = view
            return update(view, pos, v, rot, gyro, q, rate)

        with patch.object(actor, 'update', record):
            native = tape.native(actor, scale, limits)
        self.assertEqual((native.fixes, native.rolls), estimate_counts)
        self.assertEqual(actor.events, r['actions'])
        self.assertEqual(actor.plans, [])
        self.assertEqual(compact(actor.effects[:round(r['end']['t']*50)]), r['effects'])
        self._decisions(actor, observed, tape, states)
        self.audit=servo_audit(tape,actor.effects)
        self.audit.update(state=r['state'],reason=r['reason'],hold=getattr(self,'hold',None))
        self.assertEqual(actor.reason, r['reason'])
        self.assertEqual(actor.braking, 300 if r['brake'] else 0)
        n_feedback = 300 if actor.reason=='forecast' else 0
        self.assertEqual(len(actor.stop_trace), n_feedback)
        self.assertEqual(actor.stop_trace[:100], r['stopTrace'])
        plans, effects, stopping, fixes, rolls = detached_python(tape, net, scale, limits)
        self.assertEqual((fixes, rolls), (native.fixes, native.rolls))
        self.assertEqual(plans, json.loads(stream(actor.plans)))
        self.assertEqual(effects, json.loads(stream(actor.effects)))
        self.assertEqual(stopping, actor.stop_trace)
        js = detached_js(tape, net)
        self.assertEqual((js['fixes'],js['rolls']), (native.fixes,native.rolls))
        self.assertEqual((js['reason'],js['braking']), (actor.reason,actor.braking))
        for event, other in zip(actor.events, js['events'], strict=True):
            for key in ('early','decision'):
                self.assertEqual(event[key]['index'], other[key]['index'])
                np.testing.assert_allclose(event[key]['pred'], other[key]['pred'], atol=5.1e-9, rtol=0)
        self._forecasts(actor, js)
        # Distinguish a controller discrepancy from small differences between
        # two independent physics rollouts. Recount all activation thresholds
        # on the same feedback stream using the JS commands and torques.
        replay = SensorLog()
        replay.imu, replay.scans, replay.feedback = tape.imu, tape.scans, tape.feedback
        replay.commands = [[0.]*19 for _ in range(10)] + js['commands']
        replay.torques = js['torques']
        other = servo_audit(replay,js['effects'])
        for k in ('total','stages','clipped','saturated','withheld'):
            self.assertEqual(other[k],self.audit[k],k)
        self.audit['jsMaxTorqueErrorNm']=float(np.max(abs(np.asarray(js['torques'])-tape.torques)))
        self.audit['jsMaxCommandError']=float(np.max(abs(np.asarray(js['commands'])-tape.commands[10:])))
        if heights[-1] <= .14:
            self.assertEqual(actor.plans,[])
            # Test first and last pre-launch, load, recovery and repeat jump.
            starts = [1+round(e['t']*50) for e in actor.events]
            ticks = [1] + [n+dt for n in starts for dt in (-1,0,8,26,38) if n+dt<=steps]
            for tick in sorted(set(ticks)):
                with self.subTest(tick=tick):
                    self._prefix(tape, actor, scale, limits, tick)
        # A very early stop can leave too short a camera recording. Preserve
        # the inherited criterion even if all samples above were reproduced.
        with self.subTest(coverage='D435'):
            self.assertGreater(len(tape.scans), 20)

    def _prefix(self, tape, actor, scale, limits, tick):
        # Do not give either replay the episode duration or the next image.
        n = 10 + tick
        log = SensorLog()
        log.imu = tape.imu[:10*n]
        log.commands = tape.commands[:n]
        log.feedback = tape.feedback[:5*n]
        log.torques = tape.torques[:5*n]
        starts = [i for i,(rays,_) in enumerate(tape.scans) if np.array_equal(rays, _ROI)]
        log.scans = tape.scans[:(starts+[len(tape.scans)])[(tick+2)//3]]
        net = deployment()
        a = Cedar(net, net['goal'])
        log.native(a, scale, limits)
        self.assertEqual(a.plans, [p for p in actor.plans if p['tick'] <= tick])
        self.assertEqual(a.effects, [p for p in actor.effects if p['tick'] <= tick])
        self._forecasts(a, detached_js(log, net))

    def test_only_next_bar_changes(self):
        # Change an object beyond the first rail, not the speed command, sensor
        # stream's noise seed or physical robot. Compare the buses themselves,
        # before decoding camera pixels. Neither episode length is a policy input.
        net = deployment()
        tapes = []
        for height in (.11, .20):
            tape = SensorLog()
            row = fixture([.11, height])
            tape.collect(lambda: run(row, net['cedar'], detail=True))
            tapes.append(tape)
        left, right = tapes

        def first(a, b):
            return next((i for i,(u,v) in enumerate(zip(a,b))
                         if not np.array_equal(u,v,equal_nan=True)), min(len(a),len(b)))

        changed = first([z for _,z in left.scans], [z for _,z in right.scans])
        self.assertLess(changed, min(len(left.scans),len(right.scans)))
        for i in range(changed+1):
            np.testing.assert_array_equal(left.scans[i][0], right.scans[i][0])
        # Every exposure starts with the same ROI. Auxiliary rows are read
        # from that same frame. Startup includes ten neutral control packets.
        exposures = sum(np.array_equal(r,_ROI) for r,_ in left.scans[:changed+1])
        self.assertGreater(exposures, 1)
        frame = 10 + (exposures-1)*3
        command = first(left.commands, right.commands)
        pd = first(left.torques, right.torques)
        imu = first([np.concatenate(v) for v in left.imu],
                    [np.concatenate(v) for v in right.imu])
        self.assertGreaterEqual(command, frame)
        self.assertLess(command, min(len(left.commands),len(right.commands)))
        self.assertGreaterEqual(pd, (command+1)*5)  # One control packet of FIFO delay
        self.assertLess(pd, min(len(left.torques),len(right.torques)))
        self.assertGreaterEqual(imu, pd*2)

    def _decisions(self, actor, observed, tape, states):
        from .cedar_value import NH, NX, estimate, step
        h = np.zeros(NH)
        last = np.zeros((4,4))
        previous_gate = 0.
        self.assertEqual(len(actor.effects),len(tape.commands)-10)
        for tick, (e,(x,y)) in enumerate(zip(actor.effects,states,strict=True),1):
            self.assertEqual(e['tick'],tick)
            self.assertEqual(len(x),NX)
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(len(e['u']),8)
            self.assertEqual(len(e['raw']),8)
            self.assertEqual(x[35],previous_gate)
            self.assertEqual(bool(x[23]),e['visible'])
            # A valid optical feature must originate in the already acquired
            # camera bank. The bank expires after 12 ticks.
            if e['visible']:
                candidates = [np.clip([.02*(tick-k)*7,(view['height']-.1)*16,
                                      (view['depth']-.11)*10,float(view['landing']!='clear')],
                                      -1.5,1.5).tolist()
                              for k,view in observed.items() if 0<=tick-k<=12]
                self.assertIn(x[[24,26,27,30]].tolist(),candidates)
            h,output=step(actor.model_c, x, h)
            np.testing.assert_array_equal(y,output)
            gate = min(1., max(0.,float(output[0])*2.))
            self.assertEqual(e['gate'],0. if e['stage']=='brake' else gate)
            previous_gate=e['gate']
            if not e['gate'] and e['index']!=1:
                np.testing.assert_array_equal(e['issued'],e['base'])
                np.testing.assert_array_equal(e['u'],np.zeros(8))
            self.assertAlmostEqual(e['q'][1],float(output[12]),places=12)
            # Last available encoder sample precedes this command, never
            # the one at which the queued target takes physical effect.
            _,_,q,rate=tape.imu[10*(tick+9)-1]
            center=estimate(actor.pred,q,rate,last)
            np.testing.assert_array_equal(e['neutral'],center)
            last=np.array(e['issued'])
            self._bounds(np.array(e['base']),last,center)
        np.testing.assert_array_equal(h,actor.latent)
        np.testing.assert_array_equal(last,actor.latest)

    def _bounds(self, base, issued, center):
        # An inherited nominal target may already require saturation.
        # Only axes with headroom may receive a new correction.
        new = abs(issued-base)>EPS
        self.assertFalse(np.any(new[:,0]))  # hip remains reference-controlled
        self.assertTrue(np.all(abs(issued.ravel())<=SCALE+EPS))
        for point in (issued,base):
            torque=abs((point-center).ravel())*GAIN
            self.assertTrue(np.all((torque<=CAP+EPS)|~new.ravel()))

    def _forecasts(self,actor,js):
        self.assertEqual(js['plans'],[])
        np.testing.assert_allclose(js['stopTrace'], actor.stop_trace, atol=1.e-10, rtol=0)
        for a,b in zip(actor.effects,js['effects'],strict=True):
            for key in ('tick','stage','visible','index','limited'):
                self.assertEqual(a[key],b[key])
            for key in ('gate','lead','pre','q','u','raw','base','issued','neutral'):
                np.testing.assert_allclose(np.ravel(a[key]),np.ravel(b[key]),atol=1.e-10,rtol=0)

    def test_authority(self):
        from .cedar_value import AMPLITUDE, project
        # Five independent leg directions and three wheel directions on a
        # free reference target. Check the *delivered* 16-axis target.
        base=(np.zeros(6),np.zeros((4,3)),0.)
        center=np.zeros((4,4))
        basis=[]
        for z in np.eye(8):
            _,ref,issued,_,_=project(base,center,z,AMPLITUDE)
            basis.append((issued-ref).ravel())
        self.assertEqual(np.linalg.matrix_rank(basis),8)
        # A knee at its lower position limit can still move outward.
        base[1][2:,2]=-.4
        center[2:,2]=-.4
        for sign in (-1,1):
            _,ref,target,_,_=project(base,center,np.eye(8)[3]*sign,AMPLITUDE)
            self.assertEqual(bool(np.all(target[2:,2]>ref[2:,2])),sign==1)
        # A saturated reference must not accept a spurious offset.
        center[2:,2]=0.
        _,ref,target,_,_=project(base,center,np.eye(8)[3],AMPLITUDE)
        np.testing.assert_array_equal(ref,target)

    def test_actuator_randomized(self):
        from .cedar_value import AMPLITUDE, estimate, neutral, project
        rng = np.random.default_rng(1600139)
        weights=deployment()['cedar']['predict']
        expected=[]
        samples=[]
        for i in range(192):
            q = REST+rng.uniform(-.55,.55,16)
            rate = rng.uniform(-12,12,16)
            rate[3::4] = rng.uniform(-43,43,4)
            last = rng.uniform(-1.,1.,16)*SCALE
            a,legs,yaw=rng.uniform(-1.,1.,6),rng.uniform(-.5,.5,(4,3)),float(rng.uniform(-4.,4.))
            a[2::3]=rng.uniform(-36.,36.,2)
            cmd=a,legs,yaw
            raw = physical_commands([np.r_[a,legs.ravel(),yaw]])[0]
            wanted = np.clip(raw,-SCALE,SCALE)
            now = neutral(q,rate)
            np.testing.assert_allclose(now.ravel(),neutral_position(q,rate),rtol=0,atol=1.e-14)
            center=estimate(weights,q,rate,last.reshape(4,4))
            # Include fully mobile, partially saturated and no-headroom states.
            if i%3==0:center=wanted.reshape(4,4).copy()
            if i%3==1:center=(wanted+rng.uniform(-1.,1.,16)*(CAP/GAIN)).reshape(4,4)
            levels=rng.uniform(-1.,1.,8) if i%8 else np.zeros(8)
            result,ref,issued,signal,u=project(cmd,center,levels,AMPLITUDE)
            self._bounds(ref,issued,center)
            np.testing.assert_array_equal(ref.ravel(),wanted)
            if not any(levels):np.testing.assert_array_equal(ref,issued)
            out=physical_commands([np.r_[result[0],result[1].ravel(),result[2]]])[0]
            np.testing.assert_allclose(np.clip(out,-SCALE,SCALE),issued.ravel(),rtol=0,atol=1.e-12)
            changed=abs(issued.ravel()-wanted)>EPS
            self.assertFalse(np.any((abs(out)>SCALE+EPS)&changed))
            self.assertLessEqual(abs(result[2]),4.+EPS)
            samples.append([q,rate,last,dict(delta=a,legs=legs.ravel(),steer=yaw),center.ravel(),levels])
            expected.append(np.r_[now.ravel(),estimate(weights,q,rate,last.reshape(4,4)).ravel(),
                                  ref.ravel(),issued.ravel(),signal,u,out])
        src="""
import fs from 'node:fs';
const {neutral,estimate,project}=await import(process.argv[1]+'/cedar_value.js');
const [weights,amplitude,samples]=JSON.parse(fs.readFileSync(0,'utf8'));
const result=samples.map(([q,rate,last,cmd,center,levels])=>{
  const z=project(cmd,center,levels,amplitude);
  let packet=[];
  for(let i=0;i<4;i++){
    packet.push(...z.cmd.legs.slice(i*3,i*3+3),z.cmd.delta[i<2?2:5]+(i%2?1:-1)*z.cmd.steer);
  }
  return [...neutral(q,rate),...estimate(weights,q,rate,last),
          ...z.base,...z.issued,...z.raw,...z.u,...packet];
});
console.log(JSON.stringify(result));
"""
        actual=execute_js(src,[weights,AMPLITUDE,samples])
        np.testing.assert_allclose(actual,expected,atol=1.e-11,rtol=0)

    def test_fresh_gate_and_veto(self):
        from .cedar_value import NH, NX, NY
        from .span_policy import Span
        # A controlled test of the architecture's ability to open and close
        # the next command. This is not a performance claim about learned weights.
        net=deployment()
        a,b,c=np.zeros((NH,NX)),np.zeros((NH,NH)),np.zeros((NY,NX+NH))
        c[0,10]=1.             # gate follows measured pitch
        c[3:11,0]=.5         # nonzero independent commands, even on approach
        c[12,0]=-1.
        net['cedar']=dict(net['cedar'],model=[a.tolist(),b.tolist(),c.tolist()],
                          predict=np.zeros((4,16)).tolist())
        actor=Cedar(net,net['goal'])
        actor.lateral=(0.,0.)
        q=REST.copy()
        rate=np.zeros(16)
        for i in range(10):
            angle=.09*(-1)**i
            s,co=np.sin(angle),np.cos(angle)
            rot=np.array([co,0.,s,0.,1.,0.,-s,0.,co])
            actor.update(None,0.,0.,rot,np.zeros(3),q,rate)
            record=actor.effects[-1]
            self.assertEqual(record['gate'],float(i%2==0))
            self.assertEqual(bool(np.any(record['u'])),i%2==0)
        for reason in ('manual','envelope','speed','late','landing'):
            p,ref=Cedar(net,net['goal']),Span(net,net['goal'])
            for controller in p,ref:
                controller.lateral=(0.,0.)
                controller.reason=reason
            for i in range(32):
                packet=(None,0.,max(0.,2.1-.087*i),rot,np.array([.4,-.2,.1]),q,rate)
                result=p.update(*packet)
                original=ref.update(*packet)
                self.assertTrue(p.veto)
                self.assertEqual((p.reason,p.braking),(reason,i+1))
                self.assertEqual(p.effects[-1]['gate'],0.)
                self.assertFalse(p.stop_trace)
                for value,target in zip(result,original,strict=True):
                    np.testing.assert_array_equal(value,target)
        # Negative learned hazard and a fully open gate must never veto
        # a hard close-range guard. Supply two fresh invalid Z16 detections.
        p,ref=Cedar(net,net['goal']),Span(net,net['goal'])
        for controller in p,ref:
            controller.lateral=(0.,0.)
            if controller is p:
                controller.model_c[2][0,0]=1.
        obstacle=dict(front=1.85,distance=1.85,height=.18,depth=.04,width=1.52,
                      lateral=0.,clipped=False,landing='clear')
        for i in range(12):
            packet=(obstacle if i in (0,3) else None,0.,2.1,np.eye(3).ravel(),np.zeros(3),q,rate)
            result=p.update(*packet)
            original=ref.update(*packet)
            self.assertEqual(p.effects[-1]['q'][1],-1.)
            if i<3:
                self.assertFalse(p.veto)
            else:
                self.assertTrue(p.veto)
                self.assertEqual(p.reason,'envelope')
                self.assertEqual(p.effects[-1]['gate'],0.)
                for value,target in zip(result,original,strict=True):
                    np.testing.assert_array_equal(value,target)

    def test_recurrent_values(self):
        from .cedar_value import NX, NH, step, weights
        # Challenge all hidden coordinates with 12.8 seconds of bounded
        # inputs, and exercise slow memory past more than one flight.
        rng=np.random.default_rng(208703)
        net=deployment()['cedar']
        model=weights(net)
        packet=rng.uniform(-1.5,1.5,(640,NX))
        packet[:,0]=1.
        h=np.zeros(NH)
        expected=[]
        for x in packet:
            h,y=step(model,x,h)
            expected.append(np.r_[h,y])
        src="""
import fs from 'node:fs';
const {weights,step,NH}=await import(process.argv[1]+'/cedar_value.js');
const [net,packet]=JSON.parse(fs.readFileSync(0,'utf8'));
const model=weights(net);
let h=Array(NH).fill(0);
const result=packet.map(x=>{
    const [state,y]=step(model,x,h);
    h=state;
    return [...state,...y];
});
console.log(JSON.stringify(result));
"""
        np.testing.assert_allclose(execute_js(src,[net,packet]),expected,atol=1.e-11,rtol=0)


FIXTURES=('brake','brake_after_first_jump','crossing_replay','demo')


EXTRA='brake_extra_meter'


def write_report(audits):
    """Write once per complete four-fixture replay using the frozen actor."""
    import hashlib
    from .cedar_data import ROOT,read,save
    sha=hashlib.sha256((ROOT/'actor.json').read_bytes()).hexdigest()
    if sha!=read('lock')['sha']['results/cedar/actor.json'] or set(audits)!={*FIXTURES,EXTRA}:
        raise ValueError('Require the frozen actor and all four sensor tapes plus the extra coverage case')
    rows=[audits[k] for k in FIXTURES]
    totals=[r['total'] for r in rows]

    def merge(group):
        out={}
        for key,value in group[0].items():
            items=[r[key] for r in group]
            if isinstance(value,dict):
                out[key]=merge(items)
            elif isinstance(value,list):
                out[key]=np.sum(items,axis=0).tolist()
            else:
                out[key]=sum(items)
        return out

    all_ticks=merge(totals)
    summary={k:sum(r[k] for r in rows) for k in ('commands','samples','scans','exposures','servos','withheld','n')}
    summary['total']=all_ticks
    summary['stages']={k:merge([r['stages'][k] for r in rows if k in r['stages']])
                       for k in sorted({s for r in rows for s in r['stages']})}
    summary['peak']=np.max([r['peak'] for r in rows],axis=0).tolist()
    for key in ('saturated','clipped','forecastL1Nm','holdL1Nm'):
        summary[key]=np.sum([r[key] for r in rows],axis=0).tolist()
    for key in ('forecast','hold'):
        summary[key+'MAENm']=(np.array(summary[key+'L1Nm'])/all_ticks['n']).tolist()

    save('servo',dict(actorSha256=sha,
        source='Four public simulation fixtures. No independent test data.',
        jsReplay='Same measured stream, all counts checked for exact parity. Independent WASM rollouts may diverge.',
        scope='Pointwise replay at the same recorded encoder feedback, not a second trajectory.',
        order='FL FR RL RR, hip thigh knee wheel. Commands in rad relative to rest or wheel rad/s.',
        samples='500 Hz measured rows. servos = 250 Hz samples including warmup and braking.',
        commands='50 Hz excluding ten warmup commands. n excludes brakes and incomplete FIFO.',
        delta='vs unmodified firmware-limited reference. Epochs and channels counted above 1e-9.',
        expected='Predicted first servo torque difference from the onboard zero-torque estimate.',
        first='Torque changed at the first 4 ms sample after the 20 ms FIFO.',
        anyOfFive='Torque changed at any of the five samples before the following command.',
        auditThreshold='Fields ending At1em6 use >1e-6 both on target and torque, as in cedar_audit.',
        over1pct='Peak torque change >=1% (over5pct >=5%) of that joint limit across five samples.',
        lostTicks='At least one changed target and no changed torque at any sample.',
        noEffect='Changed target channels with no changed torque, grouped by tick and joint.',
        errors='Absolute error of unclipped torque at FIFO exit, forecast vs hold last encoder.',
        clipped='Pre-existing nominal target clipping. All new changes checked against raw commands.',
        saturated='Samples at the final torque limits. Includes the reference action and braking.',
        exposures='One ROI per D435 exposure. Scans include auxiliary rows from the same frame.',
        summary=summary,fixtures={k:audits[k] for k in FIXTURES},
        supplement='18cm rail displaced +1 m, excluded from summary. Original fixture retained.',
        extraMeter=audits[EXTRA]))


if __name__=='__main__':
    if sys.argv[1:]==['servo']:
        fixtures=(*FIXTURES,EXTRA)
        cases=[CedarSensorTest('test_'+k) for k in fixtures]
        result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(cases))
        if all(hasattr(c,'audit') for c in cases):
            write_report({k:c.audit for k,c in zip(fixtures,cases,strict=True)})
        raise SystemExit(not result.wasSuccessful())
    else:
        unittest.main()
