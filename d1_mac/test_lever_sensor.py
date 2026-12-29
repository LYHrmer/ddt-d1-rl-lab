"""Detached replay of Lever using only a D1 sensor bus and deployment weights."""
import ast
from copy import deepcopy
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
from .lever_policy import Lever
from .lever_trial import run
from .pulse_env import example
from .test_span_sensor import deployment as span_weights
from .test_vault_sensor import SensorLog

HERE = Path(__file__).parent
COMMON = ('lever_policy', 'lever_value', 'span_policy', 'span_value', 'prism_policy',
          'prism_value', 'vault_gap', 'vault_policy', 'keel_policy', 'axis_policy',
          'flux_policy')
PYTHON = COMMON + ('pulse_policy', 'pulse_balance', 'span_rules')
VISION_FIELDS = {'front', 'distance', 'height', 'depth', 'width', 'lateral',
                 'clipped', 'landing'}


def deployment():
    # No training histories, branch return templates, or calibration labels.
    raw = dict(span_weights(), lever=json.loads((HERE / 'results/lever/actor.json').read_bytes()))

    def keep(obj, *names):
        return {name:obj[name] for name in names}

    def heads(items):
        return [keep(m, 'mu', 'std', 'layers') for m in items]

    result = keep(raw, 'motor', 'balance', 'flow', 'axis', 'keel', 'vault', 'goal', 'edges', 'scale', 'fk')
    result['gap'] = keep(raw['gap'], 'basis', 'bias', 'weights', 'mean')
    prism = raw['prism']
    result['prism'] = dict(weights=prism['weights'],
                           ensemble=[keep(m, 'mu', 'scale', 'layers') for m in prism['ensemble']])
    for key in ('span', 'lever'):
        result[key] = dict(keep(raw[key], 'weights', 'bias', 'reserve'), models=heads(raw[key]['models']))
    result['lever'].update(stop=raw['lever']['stop'], brakes=heads(raw['lever']['brakes']))
    return result


def stream(packet):
    return json.dumps(packet, default=lambda x: x.tolist(), allow_nan=False)


def detached_python(samples, net):
    """Only policy files, FK calibration and decoded observations in this process."""
    src = """
import json, sys
import numpy as np
sys.path.insert(0, '.')
sys.modules['mujoco'] = None
from d1_mac.lever_policy import Lever
net, samples = json.load(sys.stdin)
p = Lever(net, net['goal'])
commands = []
for features, pos, speed, rot, gyro, q, rate, lateral in samples:
    p.lateral = tuple(lateral)
    u, legs, steer = p.update(features, pos, speed, np.array(rot), np.array(gyro),
                              np.array(q), np.array(rate))
    commands.append(np.r_[u, legs.ravel(), steer].tolist())
assert all(not k.startswith('d1_mac.') or not k.endswith(('_trial', '_course', '_eval',
           '_fit', '_data', '_returns')) for k in sys.modules)
json.dump([commands, p.plans, p.effects], sys.stdout,
          default=lambda x: x.tolist(), allow_nan=False)
"""
    with TemporaryDirectory() as folder:
        target = Path(folder) / 'd1_mac'
        calibration = target / 'results/pulse/kinematics.json'
        calibration.parent.mkdir(parents=True)
        calibration.write_text(stream(net['fk']))
        (target / '__init__.py').touch()
        for name in PYTHON:
            filename = name + '.py'
            (target / filename).write_bytes((HERE / filename).read_bytes())
        raw = subprocess.check_output([sys.executable, '-I', '-B', '-c', src], cwd=folder,
                                      text=True, input=stream([net, samples]))
    return json.loads(raw)


def execute_js(code, payload):
    from . import keel_build, vault_build, prism_build, span_build, lever_build
    builders = (keel_build, vault_build, prism_build, span_build, lever_build)
    files = ['axis_driver.js', 'drive_adapter.js', 'axis_vision.js', 'axis_io.js',
             'axis_sensor.js', 'axis_policy.js', 'flux_policy.js']
    for builder in builders:
        files.extend(builder.MODULES)
    sources = {name: (HERE / name).read_text() for name in files}
    for builder in builders:
        builder.extend(sources)
    with TemporaryDirectory() as folder:
        target = Path(folder)
        for name, source in sources.items():
            (target / name).write_text(source)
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
const {LeverController}=await import(process.argv[1]+'/lever_io.js');
const {targets,servo}=await import(process.argv[1]+'/axis_io.js');
const {net,imu,encoders,scans}=JSON.parse(fs.readFileSync(0,'utf8'));
const c=new LeverController(net),commands=[],torques=[],path=[];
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
const {events,plans,effects,reason,braking}=c.policy;
console.log(JSON.stringify({commands,torques,path,events,plans,effects,reason,braking,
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


def fixture(heights):
    # Synthetic repeatable routes, fixed before independent evaluation.
    row = example(x=3.86, n=len(heights))
    for j, b in enumerate(row['sequence']):
        b['x'] -= .35*j
        b['h'] = heights[j]
    row.update(noise=2026, bias=[.009,-.004,.006,.0008,.001,-.0003],
               drift=[.01,-.008,.009,.001,-.0007,-.0009],
               motions=[[b['x'],.081,1.83,2.58+k] for k,b in enumerate(row['sequence'])])
    return row


class LeverSensorTest(unittest.TestCase):
    def test_boundary(self):
        denied = {'qpos','qvel','qacc','xmat','xpos','geom_xpos','geom_xmat','ncon','contact',
                  'contacts','qfrc_constraint','subtree_com','xfrc_applied','actuator_force',
                  'mocap_pos','mocap_quat','sensordata','motions','trajectory','bodyMin','wheelMin'}
        for name in PYTHON + ('keel_sensor', 'axis_sensor'):
            tree = ast.parse((HERE / (name+'.py')).read_text())
            attrs = {k.attr for k in ast.walk(tree) if isinstance(k, ast.Attribute)}
            keys = {k.value for k in ast.walk(tree) if isinstance(k, ast.Constant)
                    and isinstance(k.value, str)}
            self.assertFalse((attrs | keys) & denied, name)
            modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
            modules.update(a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                           for a in n.names)
            self.assertFalse({m for m in modules if m.startswith('mujoco') or
                              m.endswith(('_returns','_eval','_trial','_course','_fit','_data'))}, name)
        for name in COMMON + ('lever_io','span_io','prism_io','keel_io','keel_sensor','axis_sensor'):
            source = (HERE / (name+'.js')).read_text()
            source = '\n'.join(line for line in source.splitlines() if not line.lstrip().startswith('//'))
            self.assertNotRegex(source, r'\b(?:'+'|'.join(sorted(denied))+r'|mj_[a-zA-Z]+)\b', name)

    def test_brake(self):
        self._check([.18])

    def test_crossing(self):
        self._check([.11, .11])

    def test_brake_after_first_jump(self):
        self._check([.11, .20])

    def _check(self, heights):
        net = deployment()
        row = fixture(heights)
        world = []

        def capture(s, actor, first):
            if first:
                world.append(s)

        tape = SensorLog()
        r = tape.collect(lambda: run(row, net['lever'], trace=capture, detail=True))
        steps = round(r['end']['t']*50)
        self.assertEqual(len(tape.imu), 10*(steps+10))
        self.assertEqual(len(tape.commands), steps+10)
        self.assertEqual(len(tape.torques), 5*(steps+10))
        self.assertGreater(len(tape.scans), 20)
        if heights[-1] > .14:
            self.assertIn(r['reason'], ('envelope', 'forecast'))
            self.assertEqual(r['state'], 'veto')
            self.assertTrue(r['brake']['safe'])
            self.assertEqual(len(r['actions']), len(heights)-1)
        else:
            self.assertEqual(len(r['actions']), 2)
            self.assertTrue(r['fast'])
            self.assertTrue(all(e['updates'] > 0 for e in r['actions']))
        # Poison the original buffers and release the plant. Neither detached
        # subprocess receives the scene, driver outputs or evaluation labels.
        s = world.pop()
        ref = weakref.ref(s)
        scale, limits = s.p.scale.copy(), s.p.limits.copy()
        for key in ('xmat','xpos','qpos','qvel','sensordata','geom_xpos','mocap_pos'):
            getattr(s.p.d, key).fill(np.nan)
        del s, row
        gc.collect()
        self.assertIsNone(ref())
        actor = Lever(net, net['goal'])
        update, samples = actor.update, []

        def record(view, pos, v, rot, gyro, q, rate):
            if view is not None:
                self.assertEqual(set(view), VISION_FIELDS)
            samples.append(deepcopy((view, pos, v, rot, gyro, q, rate, actor.lateral)))
            return update(view, pos, v, rot, gyro, q, rate)

        with patch.object(actor, 'update', record):
            native = tape.native(actor, scale, limits)
        self.assertEqual((native.fixes, native.rolls), (r['fixes'], r['rolls']))
        self.assertEqual(actor.events, r['actions'])
        self.assertEqual([{k:v for k,v in p.items() if k not in ('x','path')} for p in actor.plans],
                         r['plans'])
        self.assertEqual([{k:v for k,v in p.items() if k != 'x'} for p in actor.effects],
                         r['effects'])
        # A load comparison uses the last 160 ms of real feedback. A brake
        # comparison must coincide with a fresh optical approach proposal.
        self.assertEqual([z['tick'] for z in actor.effects if z['stage']=='load'],
                         [1+round(e['t']*50)+8 for e in actor.events])
        self.assertEqual([z['tick'] for z in actor.effects if z['stage']=='brake'],
                         [p['tick'] for p in actor.plans if p['stage']=='approach'])
        for d in actor.effects:
            if d['stage'] != 'brake':
                continue
            self.assertGreaterEqual(d['x'][16], 2)
            self.assertEqual(d['index']==2, d['option']==6)
            if d['index']==1:
                self.assertEqual(d['option'],5)
        self.assertEqual(actor.reason, r['reason'])
        self.assertEqual(actor.braking, 100 if r['brake'] else 0)
        commands, plans, effects = detached_python(samples, net)
        np.testing.assert_array_equal(commands, tape.commands[10:])
        self.assertEqual(plans, actor.plans)
        self.assertEqual(effects, actor.effects)
        js = detached_js(tape, net)
        self.assertEqual((js['fixes'],js['rolls']), (native.fixes,native.rolls))
        self.assertEqual((js['reason'],js['braking']), (actor.reason,actor.braking))
        for event, other in zip(actor.events, js['events'], strict=True):
            for key in ('early','decision'):
                self.assertEqual(event[key]['index'], other[key]['index'])
                np.testing.assert_allclose(event[key]['pred'], other[key]['pred'], atol=5.1e-9, rtol=0)
        self._forecasts(actor, js)
        if heights == [.11,.11]:
            self.assertEqual({p['stage'] for p in actor.plans}, {'approach','air','land'})
            self.assertEqual({d['stage'] for d in actor.effects}, {'load', 'brake'})
            for stage in ('air','land'):
                tick = next(p['tick'] for p in actor.plans if p['stage'] == stage)
                with self.subTest(stage=stage):
                    self._prefix(tape, actor, scale, limits, tick)
            loads = [d['tick'] for d in actor.effects if d['stage']=='load']
            brakes = [d['tick'] for d in actor.effects if d['stage']=='brake']
            second = next(t for t in brakes if t > loads[0])
            for tick in [brakes[0], loads[0], second, loads[1]]:
                with self.subTest(tick=tick):
                    self._prefix(tape, actor, scale, limits, tick)

    def _forecasts(self, actor, js):
        for a, b in zip(actor.plans, js['plans'], strict=True):
            for key in ('tick', 'stage', 'index'):
                self.assertEqual(a[key], b[key])
            self.assertEqual(len(a['x']), 87)
            np.testing.assert_allclose(a['x'], b['x'], atol=1e-10, rtol=0)
            self.assertEqual(np.shape(a['path']), (24,24))
            self.assertEqual(np.shape(a['pred']), (7,15))
            for key in ('path','pred'):
                np.testing.assert_allclose(a[key], b[key], atol=5.1e-8, rtol=0)
        for a, b in zip(actor.effects, js['effects'], strict=True):
            for key in ('tick','stage','index'):
                self.assertEqual(a[key], b[key])
            if a['stage']=='brake':
                self.assertEqual(a['option'], b['option'])
            obs, shape, col = {'brake':(20,(3,4),3), 'load':(72,(7,17),10)}[a['stage']]
            self.assertEqual(len(a['x']), obs)
            self.assertEqual(np.shape(a['pred']), shape)
            self.assertGreaterEqual(a['pred'][a['index']][col],
                                    max(row[col] for row in a['pred'])-1e-7)
            self.assertTrue(np.isfinite(a['pred']).all())
            np.testing.assert_allclose(a['x'], b['x'], atol=1e-10, rtol=0)
            np.testing.assert_allclose(a['pred'], b['pred'], atol=5.1e-8, rtol=0)

    def _prefix(self, tape, actor, scale, limits, tick):
        # Do not give either replay the episode duration or the next image.
        n = 10 + tick
        log = SensorLog()
        log.imu = tape.imu[:10*n]
        log.commands = tape.commands[:n]
        log.feedback = tape.feedback[:5*n]
        log.torques = tape.torques[:5*n]
        starts = [i for i,(rays,_) in enumerate(tape.scans) if np.array_equal(rays, _ROI)]
        log.scans = tape.scans[:starts[(tick+2)//3]]
        net = deployment()
        a = Lever(net, net['goal'])
        log.native(a, scale, limits)
        self.assertEqual(a.plans, [p for p in actor.plans if p['tick'] <= tick])
        self.assertEqual(a.effects, [p for p in actor.effects if p['tick'] <= tick])
        self._forecasts(a, detached_js(log, net))

    def test_random_effects(self):
        # Compare complete effect and braking tables. Synthetic logits include
        # opposite effects, saturated observations and censored risk bounds.
        from .lever_value import choose, unpack
        rng = np.random.default_rng(855101)

        def member(brake):
            dims = (20,24,12,9) if brake else (72,72,36,119)
            layers = [[rng.normal(size=(j,i), scale=.16).tolist(),
                       rng.normal(size=j, scale=.055).tolist()]
                      for i,j in zip(dims,dims[1:])]
            return dict(mu=rng.normal(size=dims[0]).tolist(),
                        std=np.exp(rng.normal(size=dims[0])*.5).tolist(),
                        layers=layers)

        net = dict(models=[member(False) for _ in range(5)],
                   brakes=[member(True) for _ in range(5)],
                   weights=[1.,1.,.8,.9,.6,.7,.6,.12,.28,.7], bias=[0.]*7,
                   reserve=[.015,.027], stop=[.8,1.,.03])
        decoded = unpack(net)
        samples = [(stage, (row*(.01 if i%4==0 else 10. if i%4==1 else 1.)).tolist())
                   for stage,n in [('brake',20),('load',72)]
                   for i,row in enumerate(rng.normal(size=(192,n)))]
        expected = [choose(decoded, net, x, stage) for stage,x in samples]
        src = """
import fs from 'node:fs';
const {evaluate,validate}=await import(process.argv[1]+'/lever_value.js');
const [net,samples]=JSON.parse(fs.readFileSync(0,'utf8'));
validate(net,7);
console.log(JSON.stringify(samples.map(([stage,x])=>evaluate(net,x,stage))));
"""
        actual = execute_js(src, [net,samples])
        for (stage,_), ref, js in zip(samples,expected,actual,strict=True):
            self.assertEqual(ref['index'], js['index'])
            np.testing.assert_allclose(ref['pred'], js['pred'], atol=5.1e-8, rtol=0)
            if stage == 'load':
                z = np.array(ref['pred'])
                self.assertEqual(z[0,7],0.)
                self.assertTrue((z[:,11:13] <= z[:,1:3]).all())
