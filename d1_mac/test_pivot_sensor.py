"""Detached replay of Pivot using only a D1 sensor bus and deployment weights."""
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
from .pivot_policy import Pivot
from .pivot_trial import run, compact
from .pulse_env import example
from .span_stop import sustain, stopped
from .test_span_sensor import deployment as span_weights
from .test_vault_sensor import SensorLog

HERE = Path(__file__).parent
COMMON = ('pivot_policy', 'pivot_value', 'span_policy', 'span_value', 'prism_policy',
          'prism_value', 'vault_gap', 'vault_policy', 'keel_policy', 'axis_policy',
          'flux_policy')
PYTHON = COMMON + ('pulse_policy', 'pulse_balance', 'span_rules')
WEB = COMMON + ('pivot_io', 'keel_io', 'keel_sensor', 'axis_sensor', 'axis_vision', 'axis_io')
VISION_FIELDS = {'front', 'distance', 'height', 'depth', 'width', 'lateral',
                 'clipped', 'landing'}


def deployment():
    # No training histories, branch return templates, or calibration labels.
    raw = dict(span_weights(), pivot=json.loads((HERE / 'results/pivot/actor.json').read_bytes()))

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
    result['pivot'] = keep(raw['pivot'], 'w', 'threshold', 'brake')
    if 'stopping' in raw['pivot']:
        result['pivot']['stopping'] = raw['pivot']['stopping']
    if 'critic' in raw['pivot']:
        result['pivot'].update(critic=[keep(m,'mu','scale','layers') for m in raw['pivot']['critic']],
                               cut=raw['pivot']['cut'])
    return result


def stream(packet):
    return json.dumps(packet, default=lambda x: x.tolist(), allow_nan=False)


def _deployment_sources(target, net):
    """Keep hardware calibration and strip only the camera simulator from mixed modules."""
    import shutil
    from . import step_env, d435

    def constants(filename, module, names):
        lines = ['import numpy as np']
        for name in names:
            value = getattr(module, name)
            literal = f'np.array({value.tolist()!r})' if isinstance(value, np.ndarray) else repr(value)
            lines.append(f'{name} = {literal}')
        (target/filename).write_text('\n'.join(lines)+'\n')

    calibration = target / 'results/pulse/kinematics.json'
    calibration.parent.mkdir(parents=True)
    calibration.write_text(stream(net['fk']))
    (target / '__init__.py').touch()
    for name in PYTHON + ('axis_sensor','keel_sensor','axis_motor'):
        shutil.copyfile(HERE/(name+'.py'), target/(name+'.py'))
    constants('d435.py', d435, ('K','T_BODY_CAMERA','W','H'))
    constants('step_env.py', step_env, ('SCALE','Q0','P','D'))
    for name, remove in [('jump_vision', {'_expose','jump_vision'}), ('axis_vision', {'observe'})]:
        tree = ast.parse((HERE/(name+'.py')).read_text())
        tree.body = [n for n in tree.body if not (
            isinstance(n, ast.FunctionDef) and n.name in remove or
            isinstance(n, ast.Import) and any(m.name=='mujoco' for m in n.names))]
        for n in tree.body:
            if isinstance(n, ast.ImportFrom) and n.module=='jump_vision':
                n.names = [a for a in n.names if a.name!='_expose']
        (target/(name+'.py')).write_text(ast.unparse(tree)+'\n')
    native = target.parent/'d1_gpu_lab'
    native.mkdir()
    (native/'__init__.py').touch()
    for file in ('contract_spec.py','contract.schema.json','ame2_contract.schema.json',
                 'map_geometry.py','native_io.py'):
        shutil.copyfile(HERE.parent/'d1_gpu_lab'/file, native/file)


def detached_python(tape, net, scale, limits):
    """No physics process, estimated state, true state, control targets or labels are input."""
    src = """
import json, sys
import numpy as np
sys.path.insert(0, '.')
sys.modules['mujoco'] = None
from d1_mac.pivot_policy import Pivot
from d1_mac.keel_sensor import Estimator
from d1_mac.axis_motor import queue, servo
from d1_gpu_lab.native_io import NativeDeployIO
net, imu, encoders, scans, scale, limits = json.load(sys.stdin)
scale, limits = np.asarray(scale), np.asarray(limits)
p = Pivot(net, net['goal'])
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
json.dump([commands, torques, p.plans, p.effects, p.stop_trace, p.decision_log, e.fixes, e.rolls],
          sys.stdout,
          default=lambda x: x.tolist(), allow_nan=False)
"""
    with TemporaryDirectory() as folder:
        _deployment_sources(Path(folder)/'d1_mac', net)
        scans = [np.floor(np.nan_to_num(z).ravel()*1000+.5).astype(int) for _, z in tape.scans]
        payload = [net, tape.imu, tape.feedback, scans, scale, limits]
        raw = subprocess.check_output([sys.executable, '-I', '-B', '-c', src], cwd=folder,
                                      text=True, input=stream(payload))
    commands, torques, plans, effects, stopping, decisions, fixes, rolls = json.loads(raw)
    np.testing.assert_array_equal(commands, tape.commands)
    np.testing.assert_array_equal(torques, tape.torques)
    return plans, effects, stopping, decisions, fixes, rolls


def execute_js(code, payload):
    from . import keel_build, vault_build, prism_build, span_build, lever_build, pivot_build
    builders = (keel_build, vault_build, prism_build, span_build, lever_build, pivot_build)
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
const {PivotController}=await import(process.argv[1]+'/pivot_io.js');
const {targets,servo}=await import(process.argv[1]+'/axis_io.js');
const {net,imu,encoders,scans}=JSON.parse(fs.readFileSync(0,'utf8'));
const c=new PivotController(net),commands=[],torques=[],path=[];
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
const {events,plans,effects,stopTrace,decisionLog,reason,braking}=c.policy;
console.log(JSON.stringify({commands,torques,path,events,plans,effects,stopTrace,decisionLog,reason,braking,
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


class PivotSensorTest(unittest.TestCase):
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

    def test_crossing_replay(self):
        # Replay the entire trace, including a terminal collision if it occurs.
        self._check([.11, .11])

    def test_crossing_strict(self):
        # This fixture and its thresholds predate Pivot. A reproducible
        # failure is still a failure, even when both replays match exactly.
        row = fixture([.11, .11])
        r = run(row, deployment()['pivot'], detail=True)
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

    def _check(self, heights):
        net = deployment()
        if heights is None:
            from .flux_trial import demo
            row = demo()
            heights = [b['h'] for b in row['sequence']]
            self.assertEqual(heights,[.11,.09,.11])
        else:
            row = fixture(heights)
        world = []

        def capture(s, actor, first):
            if first:
                world.extend((s, actor))

        def collect():
            r = run(row, net['pivot'], trace=capture, detail=True)
            actor = world.pop()
            if heights[-1] > .14:
                # Keep recording the same plant for another four seconds.
                self.assertEqual(actor.braking, 100)
                hold = sustain(world[0], actor, r)
                case = dict(scene=row, runs={'pivot':r}, holds={'pivot':hold})
                self.assertTrue(stopped(case, 'pivot', len(heights)==2), hold)
                self.assertEqual(hold['seconds'], 6.)
            return r

        tape = SensorLog()
        r = tape.collect(collect)
        steps = round(r['end']['t']*50)+(200 if r['brake'] else 0)
        self.assertEqual(len(tape.imu), 10*(steps+10))
        self.assertEqual(len(tape.commands), steps+10)
        self.assertEqual(len(tape.torques), 5*(steps+10))
        self.assertGreater(len(tape.scans), 20)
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
        actor = Pivot(net, net['goal'])
        update = actor.update

        observed = {}

        def record(view, pos, v, rot, gyro, q, rate):
            if view is not None:
                self.assertEqual(set(view), VISION_FIELDS)
                observed[actor.tick+1] = view
            return update(view, pos, v, rot, gyro, q, rate)

        with patch.object(actor, 'update', record):
            native = tape.native(actor, scale, limits)
        self.assertEqual((native.fixes, native.rolls), estimate_counts)
        self.assertEqual(actor.events, r['actions'])
        self.assertEqual([{k:v for k,v in p.items() if k not in ('x','path')} for p in actor.plans],
                         r['plans'])
        self.assertEqual(compact(actor.effects), r['effects'])
        self._decisions(actor, observed)
        self.assertEqual(actor.reason, r['reason'])
        self.assertEqual(actor.braking, 300 if r['brake'] else 0)
        n_feedback = 300 if actor.reason=='forecast' and 'stopping' in net['pivot'] else 0
        self.assertEqual(len(actor.stop_trace), n_feedback)
        self.assertEqual(actor.stop_trace[:100], r['stopTrace'])
        plans, effects, stopping, decisions, fixes, rolls = detached_python(tape, net, scale, limits)
        self.assertEqual((fixes, rolls), (native.fixes, native.rolls))
        self.assertEqual(plans, json.loads(stream(actor.plans)))
        self.assertEqual(effects, json.loads(stream(actor.effects)))
        self.assertEqual(stopping, actor.stop_trace)
        self.assertEqual(decisions, actor.decision_log)
        js = detached_js(tape, net)
        self.assertEqual((js['fixes'],js['rolls']), (native.fixes,native.rolls))
        self.assertEqual((js['reason'],js['braking']), (actor.reason,actor.braking))
        for event, other in zip(actor.events, js['events'], strict=True):
            for key in ('early','decision'):
                self.assertEqual(event[key]['index'], other[key]['index'])
                np.testing.assert_allclose(event[key]['pred'], other[key]['pred'], atol=5.1e-9, rtol=0)
        self._forecasts(actor, js)
        if heights[-1] <= .14:
            self.assertEqual({p['stage'] for p in actor.plans}, {'approach','air','land'})
            self.assertTrue({'load', 'flight', 'recover','brake'}.issubset(
                {d['stage'] for d in actor.effects}))
            # Replay truncated windows through load, flight, touchdown and the
            # first sight of the next rail. Do not send a single future sample.
            starts = [1+round(e['t']*50) for e in actor.events]
            brakes = [d['tick'] for d in actor.effects if d['stage']=='brake']
            ticks = [brakes[0], next(t for t in brakes if t>starts[0])]
            ticks.extend(k+8 for k in starts)
            for stage in ('flight','recover'):
                ticks.append(next(d['tick'] for d in actor.effects if d['stage']==stage))
            for start, end in zip(starts, starts[1:]+[steps+1], strict=True):
                visible = [d['tick'] for d in actor.effects if d['visible'] and
                           d['stage']!='brake' and start<d['tick']<end]
                if start==starts[0]:
                    self.assertTrue(visible)
                if visible:
                    ticks.append(visible[0])
            for tick in sorted(set(ticks)):
                with self.subTest(tick=tick):
                    self._prefix(tape, actor, scale, limits, tick)

    def _decisions(self, actor, observed):
        from .pivot_value import NX, NH, step, approach, critic
        state = np.zeros(NH)
        decisions = []
        starts = [1+round(e['t']*50) for e in actor.events]
        self.assertTrue(all(any(d['tick']==k+8 and d['stage']=='load' for d in actor.effects)
                            for k in starts))
        self.assertEqual([d['tick'] for d in actor.effects if d['stage']=='brake'],
                         [d['tick'] for d in actor.plans if d['stage']=='approach'])
        for d in actor.effects:
            x, tick = d['x'], d['tick']
            self.assertEqual(len(d['u']), 8)
            self.assertTrue(np.isfinite(d['u']).all())
            self.assertTrue(np.isfinite(x).all())
            if d['stage']=='brake':
                self.assertIn(tick, observed)
                self.assertEqual(len(x), 4)
                q = approach(actor.extra['brake'], x)
                np.testing.assert_array_equal(d['q'], q)
                self.assertEqual(d['index'], int(np.argmax(q)))
                self.assertEqual(d['index']==2, d['option']==6)
                if d['index']==1:
                    self.assertEqual(d['option'],5)
                continue
            self.assertEqual(len(x), NX)
            self.assertEqual(d['visible'], bool(x[23]))
            self.assertEqual(x[1:5], [float(d['stage']==k)
                                      for k in ('load','flight','recover','approach')])
            if d['visible']:
                # Bank entries expire after 12 ticks. Check a matching past
                # optical sample exists, including the age and size fields.
                def clip(v):
                    return max(-1.0,min(1.0,v))
                candidates = [[min(1.,(tick-k)*.02*7), clip((v['height']-.1)*21),
                               clip((v['depth']-.11)*12), float(v['landing']=='clear')]
                              for k,v in observed.items() if 0<=tick-k<=12]
                self.assertIn([x[24],x[27],x[28],x[29]], candidates)
            state, output = step(actor.model_p, x, state, 'pivot')
            # Reconstruct each decision horizon directly from the current
            # optical flag and the time since launch. Enforce causal input.
            first = tick in [k+8 for k in starts]
            switched = d['visible'] and d['stage'] in ('recover','approach')
            if first or (switched and decisions[-1]['kind']=='first'):
                context = list(x) + state.tolist()
                model = actor.extra.get('critic')
                decisions.append(dict(tick=tick, kind='first' if first else 'next', x=context,
                                      adv=critic(model, context) if model else None))
            self.assertEqual((d['anchor'],d['adv']), (decisions[-1]['tick'],decisions[-1]['adv']))
            margin = float(output[0])-actor.extra['threshold']
            self.assertAlmostEqual(d['margin'],margin,places=12)
            gate = max(0.,min(1.,margin*2))
            if d['adv'] is not None:
                gate *= max(0.,min(1.,(d['adv']-actor.extra['cut'])*8))
            self.assertAlmostEqual(d['gate'],gate,places=12)
            if not d['gate']:
                np.testing.assert_array_equal(d['u'],np.zeros(8))
        np.testing.assert_array_equal(state,actor.latent)
        self.assertEqual(decisions, actor.decision_log)

    def _forecasts(self, actor, js):
        np.testing.assert_allclose(js['stopTrace'], actor.stop_trace, atol=1e-10, rtol=0)
        for a,b in zip(actor.decision_log, js['decisionLog'], strict=True):
            self.assertEqual((a['tick'],a['kind']), (b['tick'],b['kind']))
            np.testing.assert_allclose(a['x'],b['x'],atol=1e-10,rtol=0)
            if a['adv'] is None:
                self.assertIsNone(b['adv'])
            else:
                np.testing.assert_allclose(a['adv'],b['adv'],atol=1e-10,rtol=0)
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
            for key in ('tick','stage','visible'):
                self.assertEqual(a[key],b[key])
            fields = ('x','gate','u','q') if a['stage']=='brake' else ('x','gate','u','margin')
            if a['stage']=='brake':
                for key in ('index','option'):
                    self.assertEqual(a[key],b[key])
            else:
                self.assertEqual(a['anchor'],b['anchor'])
                if a['adv'] is None:
                    self.assertIsNone(b['adv'])
                else:
                    np.testing.assert_allclose(a['adv'],b['adv'],atol=1e-10,rtol=0)
            for key in fields:
                np.testing.assert_allclose(a[key],b[key],atol=1.e-10,rtol=0)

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
        a = Pivot(net, net['goal'])
        log.native(a, scale, limits)
        self.assertEqual(a.plans, [p for p in actor.plans if p['tick'] <= tick])
        self.assertEqual(a.effects, [p for p in actor.effects if p['tick'] <= tick])
        self.assertEqual(a.decision_log, [p for p in actor.decision_log if p['tick'] <= tick])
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
            tape.collect(lambda: run(row, net['pivot'], detail=True))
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

    def test_release_removes_previous_motor_correction(self):
        # With a prescribed positive readout, each eligible phase has live
        # motor authority. An immediately closed gate must restore exact zero.
        from .pivot_value import SHAPES, NX
        net = deployment()
        w = [np.zeros(shape) for shape in SHAPES]
        w[-1][:,0] = 1.
        net['pivot'].pop('critic',None)
        net['pivot'].update(w=np.concatenate([a.ravel() for a in w]).tolist(),threshold=.25)
        actor = Pivot(net,net['goal'])
        features = [1.]+[0.]*(NX-1)
        with patch.object(actor,'features',return_value=features):
            for stage,f in [('load',9.),('flight',25.),('recover',36.),('approach',-1.)]:
                actor.phase = f
                actor.extra['threshold'] = .25
                actor.correct(0.,2.1,stage)
                self.assertNotEqual(np.count_nonzero(actor.motor), 0)
                actor.extra['threshold'] = 1.
                actor.correct(0.,2.1,stage)
                np.testing.assert_array_equal(actor.motor, np.zeros(8))
                self.assertEqual(actor.effects[-1]['gate'], 0.)

    def test_feedback_and_emergency_brakes(self):
        # Exercise both feedback ranges even if a candidate is released with
        # only a fixed ramp. Manual and geometric vetoes must bypass the head.
        from .span_policy import Span
        net = deployment()
        net['pivot']['stopping'] = np.random.default_rng(8548).normal(size=(2,8)).tolist()
        packets = []
        for i in range(48):
            pitch = .12*np.sin(i*.21)
            c,s = np.cos(pitch),np.sin(pitch)
            packets.append([None,0.,max(0.,2.1-.068*i), [c,0.,s,0.,1.,0.,-s,0.,c],
                            [0.,1.26*np.cos(i*.21),0.], [0.]*16, [0.]*16])
        cases = [(why,after) for why in ('manual','envelope','forecast') for after in (False,True)]
        expected = []
        for why, after in cases:
            p,parent = Pivot(net,net['goal']),Span(net,net['goal'])
            for a in (p,parent):
                a.reason = why
                a.lateral = (0.,0.)
                if after:
                    a.events.append({})
            p.risk_distance,p.risk_rate = 2.12,-.17
            commands = []
            for i,packet in enumerate(packets):
                delta,legs,steer = p.update(*packet)
                commands.append(np.r_[delta,legs.ravel(),steer])
                self.assertTrue(p.veto)
                self.assertEqual(p.reason,why)
                self.assertEqual(p.braking,i+1)
                if why!='forecast':
                    d,l,s = parent.update(*packet)
                    np.testing.assert_array_equal(commands[-1], np.r_[d,l.ravel(),s])
            if why=='forecast':
                self.assertEqual(len(p.stop_trace),len(packets))
                rates = np.array(p.stop_trace)[:,1]
                low,high = (.054,.106) if after else (.106,.21)
                self.assertTrue(np.all((rates>=low)&(rates<=high)))
                self.assertGreater(np.ptp(rates),.001)
                self.assertEqual(p.stop_trace[-1][-1],0.)
            else:
                self.assertFalse(p.stop_trace)
            expected.append((commands,p.stop_trace))
        src = """
import fs from 'node:fs';
const {PivotController}=await import(process.argv[1]+'/pivot_io.js');
const [net,packets,cases]=JSON.parse(fs.readFileSync(0,'utf8'));
const results=cases.map(([reason,after])=>{
    const p=new PivotController(net).policy;
    p.reason=reason;
    p.riskDistance=2.12;
    p.riskRate=-.17;
    if(after)p.events.push({});
    const commands=packets.map((packet,i)=>{
        const u=p.update(...packet,0,0);
        if(!p.veto||p.reason!==reason||p.braking!==i+1)throw Error('Lost brake latch');
        return [...u.delta,...u.legs,u.steer];
    });
    return [commands,p.stopTrace];
});
console.log(JSON.stringify(results));
"""
        results = execute_js(src,[net,packets,cases])
        for (commands,trace),(actual,stopping) in zip(expected,results,strict=True):
            np.testing.assert_allclose(actual, commands, atol=1e-11, rtol=0)
            np.testing.assert_allclose(stopping, trace, atol=1e-11, rtol=0)

    def test_recurrent_values(self):
        # Random samples straddling the hold and saturation thresholds. Preserve
        # the recurrent state across a long sequence, including phase changes.
        from .pivot_value import step, approach, unpack, critic, NX, NH, SIZE
        rng = np.random.default_rng(4403803)
        net = dict(w=rng.normal(scale=.15,size=SIZE).tolist(),
                   threshold=.075, brake=rng.normal(size=(3,4)).tolist())
        # One shared and two phase-specific experts in the same ensemble.
        net['critic'] = [dict(mu=rng.normal(size=NX+NH),scale=rng.uniform(.01,1.,NX+NH),
                              layers=[(rng.normal(scale=.3,size=(7,NX+NH)),rng.normal(size=7)),
                                      (rng.normal(scale=.8,size=(n,7)),rng.normal(size=n))])
                         for n in (1,2,2)]
        net['cut'] = -.1
        model = unpack(net['w'])
        samples = []
        h = np.zeros(NH)
        expected = []
        gates = set()
        for i in range(192):
            x = rng.uniform(-1.5,1.5,NX)
            x[0] = 1.
            phase = i//12%4
            x[1:5] = np.eye(4)[phase]
            z = [1.,.25*(i%5),*np.maximum(0.,rng.normal(size=2))]
            samples.append((x,z))
            h,y = step(model,x,h,'pivot')
            q = approach(net['brake'],z)
            g = max(0.,min(1.,2*(float(y[0])-net['threshold'])))
            context = np.r_[x,h]
            adv = critic(net['critic'],context)
            votes = []
            for m in net['critic']:
                a = np.clip((context-m['mu'])/m['scale'],-3.,3.)
                for w,b in m['layers']:
                    a = np.tanh(w@a+b)
                votes.append(a[0] if phase==0 else a[-1])
            self.assertAlmostEqual(adv, float(np.mean(votes)), places=12)
            effective = g*max(0.,min(1.,8*(adv-net['cut'])))
            gates.add('hold' if g==0 else 'max' if g==1 else 'partial')
            expected.append(np.r_[h,y,q,g,adv,effective])
        self.assertEqual(gates,{'hold','partial','max'})
        src = """
import fs from 'node:fs';
const {unpack,step,approach,critic,NH}=await import(process.argv[1]+'/pivot_value.js');
const [net,samples]=JSON.parse(fs.readFileSync(0,'utf8'));
const model=unpack(net), values=[];
let h=Array(NH).fill(0), y;
for(const [x,z] of samples){
    [h,y]=step(model,x,h);
    const q=approach(net.brake,z),g=Math.max(0,Math.min(1,2*(y[0]-net.threshold)));
    const adv=critic(net.critic,x.concat(h));
    values.push([...h,...y,...q,g,adv,g*Math.max(0,Math.min(1,8*(adv-net.cut)))]);
}
console.log(JSON.stringify(values));
"""
        actual = execute_js(src,[net,samples])
        np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
