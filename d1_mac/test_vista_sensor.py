"""Detached replay of Vista using only a D1 sensor bus and deployment weights."""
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
from .vista_continuous import Continuous as Vista
from .vista_trial import run, compact
from .span_stop import sustain, stopped
from .test_span_sensor import deployment as span_weights
from .test_pivot_sensor import VISION_FIELDS, fixture, stream, _deployment_sources as reference_sources
from .test_vault_sensor import SensorLog

HERE = Path(__file__).parent
WEB = ('vista_policy','vista_io','cedar_policy','cedar_value','pivot_policy','pivot_value', 'span_policy', 'span_value', 'prism_policy',
       'prism_value', 'vault_gap', 'vault_policy', 'keel_policy', 'axis_policy',
       'flux_policy', 'cedar_io', 'keel_io', 'keel_sensor', 'axis_sensor', 'axis_vision', 'axis_io')



from .test_cedar_sensor import deployment as cedar_weights,servo_audit
from .vista_data import read


def deployment():
    net=cedar_weights()
    actor=read('actor')
    assert net['cedar']=={k:actor['motor'][k] for k in ('model','predict')}
    net['cedar']['model']=actor['free']['model']
    net['vista']=dict(free=actor['free'],reach=actor['reach'],heads=dict(stop=actor['heads']['stop']))
    return net


def _deployment_sources(target, net):
    # Use the same frozen camera calibration, sensor decoder and PD code as
    # the reference. No training scripts, model weights or simulator sources.
    import shutil
    reference_sources(target, net)
    for name in ('vista_continuous.py','vista_policy.py', 'cedar_policy.py', 'cedar_value.py'):
        shutil.copyfile(HERE/name, target/name)


def detached_python(tape, net, scale, limits):
    """No physics process, estimated state, true state, control targets or labels are input."""
    src = """
import json, sys
import numpy as np
sys.path.insert(0, '.')
sys.modules['mujoco'] = None
from d1_mac.vista_continuous import Continuous as Vista
from d1_mac.keel_sensor import Estimator
from d1_mac.axis_motor import queue, servo
from d1_gpu_lab.native_io import NativeDeployIO
net, imu, encoders, scans, scale, limits = json.load(sys.stdin)
scale, limits = np.asarray(scale), np.asarray(limits)
p = Vista(net, net['goal'])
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
    from . import keel_build, vault_build, prism_build, span_build, lever_build, pivot_build, cedar_build, vista_build
    builders = (keel_build, vault_build, prism_build, span_build, lever_build, pivot_build, cedar_build, vista_build)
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
const {VistaController}=await import(process.argv[1]+'/vista_io.js');
const {targets,servo}=await import(process.argv[1]+'/axis_io.js');
const {net,imu,encoders,scans}=JSON.parse(fs.readFileSync(0,'utf8'));
const c=new VistaController(net),commands=[],torques=[],path=[];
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



class VistaSensors(unittest.TestCase):
    def test_features(self):
        code=ast.parse((HERE/'vista_policy.py').read_text()+'\n'+(HERE/'vista_continuous.py').read_text())
        deny={'mujoco','scene','world','geom_xpos','xmat','qpos','qvel','contacts','bodyMin','sequence',
              'surfaces','impulses','noise','miss','group','mocap_pos','motions','collision','energy','sensors'}
        for node in ast.walk(code):
            if isinstance(node,ast.Attribute):self.assertNotIn(node.attr,deny)
            if isinstance(node,ast.Constant) and isinstance(node.value,str):self.assertNotIn(node.value,deny)
        self.assertEqual(set(deployment()['vista']),{'heads','reach','free'})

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
        r = run(row, read('actor'), detail=True)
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
            r = run(row, read('actor'), trace=capture, detail=True)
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
        actor = Vista(net, net['goal'])
        update = actor.update

        observed = {}
        states = []
        actor.record=lambda x,y:states.append((x.copy(),y.copy()))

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
        self.assertEqual(actor.choices,r['choices'])
        self.assertEqual(actor.rhythm,r['rhythm'])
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
        for a,b in zip(actor.effects,js['effects'],strict=True):
            np.testing.assert_allclose(a['q'],b['q'],atol=1.e-9,rtol=0)
            np.testing.assert_allclose(a['lead'],b['lead'],atol=1.e-9,rtol=0)
        for tick,kind,q,*rest in actor.choices:
            # Jump comparison is evaluated inside observe after tick advance.
            j=tick if kind=='stop' else tick-1
            self.assertLess(abs(js['effects'][j][kind+'Q']-q),.0000051)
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
        print('sensor replay',heights,len(tape.scans),self.audit['jsMaxCommandError'],self.audit['jsMaxTorqueErrorNm'],flush=True)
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
        a = Vista(net, net['goal'])
        log.native(a, scale, limits)
        self.assertEqual(a.plans, [p for p in actor.plans if p['tick'] <= tick])
        self.assertEqual(a.effects, [p for p in actor.effects if p['tick'] <= tick])
        detached_js(log,net)
