"""Span control and actuator replay after releasing the MuJoCo environment."""
import ast
import gc
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
import weakref

import numpy as np

from .test_vault_sensor import SensorLog
from .pulse_env import example
from .test_prism_sensor import deployment as prior
from .jump_vision import _ROI
from .span_policy import Span
from .span_trial import run

HERE=Path(__file__).parent


def deployment():
    return dict(prior(),span=json.loads((HERE/'results/span/actor.json').read_text()))


def run_js(code,data):
    from . import keel_build,vault_build,prism_build,span_build
    with TemporaryDirectory() as folder:
        files=('axis_driver.js','drive_adapter.js','axis_vision.js','axis_io.js','axis_sensor.js',
               'axis_policy.js','flux_policy.js',*keel_build.MODULES,*vault_build.MODULES,*prism_build.MODULES,*span_build.MODULES)
        sources={name:(HERE/name).read_text() for name in files}
        for builder in (keel_build,vault_build,prism_build,span_build):
            builder.extend(sources)
        for name,source in sources.items():
            (Path(folder)/name).write_text(source)
        (Path(folder)/'package.json').write_text('{"type":"module"}')
        out=subprocess.run(['node','--input-type=module','-e',code,Path(folder).as_uri()],
                           input=json.dumps(data,default=lambda x:x.tolist(),allow_nan=False),
                           text=True,capture_output=True)
        if out.returncode:raise RuntimeError(out.stderr[:1200])
    return json.loads(out.stdout)


def web_replay(tape,net):
    """Use the actual JS modules with no WASM instance, route or command log."""
    code="""
        import fs from 'node:fs';
        const {SpanController}=await import(process.argv[1]+'/span_io.js');
        const {targets,servo}=await import(process.argv[1]+'/axis_io.js');
        const {net,imu,encoders,scans}=JSON.parse(fs.readFileSync(0,'utf8'));
        const c=new SpanController(net),commands=[],torques=[],path=[];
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
        console.log(JSON.stringify({commands,torques,path,events:c.policy.events,plans:c.policy.plans,
                                    reason:c.policy.reason,braking:c.policy.braking,
                                    fixes:c.est.fixes,rolls:c.est.rolls}));
    """
    scans=[]
    for rays,depth in tape.scans:
        lines=rays.reshape(-1,3)
        mm=np.floor(np.nan_to_num(depth).ravel()*1000+.5).astype(int)
        scans.append((lines[0],lines[-1],mm))
    data=dict(net=net,imu=tape.imu,encoders=tape.feedback,scans=scans)
    js=run_js(code,data)
    np.testing.assert_array_equal(js['path'],tape.path)
    np.testing.assert_allclose(js['commands'],tape.commands[10:],atol=1e-10,rtol=0)
    np.testing.assert_allclose(js['torques'],tape.torques,atol=1e-9,rtol=0)
    return js


class SpanSensorTest(unittest.TestCase):
    def test_boundary(self):
        denied={'qpos','qvel','qacc','xmat','xpos','geom_xpos','geom_xmat','ncon','contact',
                'contacts','qfrc_constraint','subtree_com','xfrc_applied','actuator_force',
                'mocap_pos','mocap_quat','sensordata','motions','trajectory','bodyMin','wheelMin'}
        shared=('span_policy','span_value','prism_policy','prism_value','vault_gap','vault_policy',
                'keel_sensor','keel_policy','axis_sensor','axis_policy','flux_policy')
        for name in shared:
            tree=ast.parse((HERE/(name+'.py')).read_text())
            attrs={k.attr for k in ast.walk(tree) if isinstance(k,ast.Attribute)}
            keys={k.value for k in ast.walk(tree) if isinstance(k,ast.Constant)
                  and isinstance(k.value,str)}
            self.assertFalse((attrs|keys) & denied,name)
            modules={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom) and n.module}
            modules.update(alias.name for k in ast.walk(tree) if isinstance(k,(ast.Import,ast.ImportFrom))
                           for alias in k.names)
            self.assertFalse({m for m in modules if m.startswith('mujoco') or
                              m.endswith(('_returns','_eval','_trial','_course'))},name)
        for name in (*shared,'span_io','prism_io','keel_io'):
            source=(HERE/(name+'.js')).read_text()
            source='\n'.join(line for line in source.splitlines()
                             if not line.lstrip().startswith('//'))
            self.assertNotRegex(source,r'\b(?:'+'|'.join(sorted(denied))+r'|mj_[a-zA-Z]+)\b',name)

    def test_brake(self):
        self._check([.18])

    def test_crossing(self):
        self._check([.11,.11])

    def test_brake_after_first_jump(self):
        self._check([.11,.20])

    def _check(self,heights):
        # Standalone deterministic replay fixtures. No benchmark split is read.
        net=deployment()
        row=example(x=3.86,n=len(heights))
        for j,b in enumerate(row['sequence']):
            b['x']-=.35*j
            b['h']=heights[j]
        row.update(noise=2026,bias=[.009,-.004,.006,.0008,.001,-.0003],
                   drift=[.01,-.008,.009,.001,-.0007,-.0009],
                   motions=[[b['x'],.081,1.83,2.58+k] for k,b in enumerate(row['sequence'])])
        world=[]
        def capture(s,a,first):
            if first:world.append(s)
        tape=SensorLog()
        r=tape.collect(lambda:run(row,net['span'],trace=capture,detail=True))
        steps=round(r['end']['t']*50)
        self.assertEqual(len(tape.imu),10*(steps+10))
        self.assertEqual(len(tape.commands),steps+10)
        self.assertEqual(len(tape.torques),5*(steps+10))
        self.assertGreater(len(tape.scans),20)
        if heights[-1]>.14:
            self.assertIn(r['reason'],('envelope','forecast'))
            self.assertEqual(r['state'],'veto')
            self.assertTrue(r['brake']['safe'])
            self.assertEqual(len(r['actions']),len(heights)-1)
        else:
            self.assertEqual(len(r['actions']),2)
            self.assertTrue(all(e['updates']>0 for e in r['actions']))
        # Poison the original buffers and release the plant. The readout
        # replay has no environment, return labeler or scene description.
        s=world.pop()
        ref=weakref.ref(s)
        scale,limits=s.p.scale.copy(),s.p.limits.copy()
        for key in ('xmat','xpos','qpos','qvel','sensordata','geom_xpos','mocap_pos'):
            getattr(s.p.d,key).fill(np.nan)
        del s,row
        gc.collect()
        self.assertIsNone(ref())
        actor=Span(deployment(),2.1)
        native=tape.native(actor,scale,limits)
        self.assertEqual((native.fixes,native.rolls),(r['fixes'],r['rolls']))
        self.assertEqual(actor.events,r['actions'])
        self.assertEqual(actor.reason,r['reason'])
        self.assertEqual(actor.braking,100 if r['brake'] else 0)
        js=web_replay(tape,deployment())
        self.assertEqual((js['fixes'],js['rolls']),(native.fixes,native.rolls))
        self.assertEqual((js['reason'],js['braking']),(actor.reason,actor.braking))
        self.assertEqual(len(js['events']),len(actor.events))
        for event,other in zip(actor.events,js['events'],strict=True):
            for key in ('early','decision'):
                self.assertEqual(event[key]['index'],other[key]['index'])
                # The native value table is serialized to eight decimal places.
                np.testing.assert_allclose(event[key]['pred'],other[key]['pred'],atol=5.1e-9,rtol=0)


        self.assertEqual([{k:v for k,v in p.items() if k not in ('path','x')} for p in actor.plans],r['plans'])
        self._plans(actor.plans,js['plans'])
        if heights==[.11,.11]:
            self.assertEqual({p['stage'] for p in actor.plans},{'approach','air','land'})
            for stage in ('approach','air','land'):
                with self.subTest(stage=stage):
                    self._prefix(tape,actor.plans,scale,limits,stage)

    def _plans(self,native,web):
        self.assertEqual(len(native),len(web))
        for p,q in zip(native,web,strict=True):
            for key in ('tick','stage','index'):
                self.assertEqual(p[key],q[key])
            self.assertEqual(len(p['x']),87)
            np.testing.assert_allclose(p['x'],q['x'],atol=1e-10,rtol=0)
            self.assertEqual(np.shape(p['path']),(24,24))
            self.assertEqual(np.shape(p['pred']),(7,15))
            # The selected path and all seven scores are rounded to 7 places.
            for key in ('path','pred'):
                np.testing.assert_allclose(p[key],q[key],atol=5.1e-8,rtol=0)

    def _prefix(self,tape,plans,scale,limits,stage):
        # Truncate immediately after the first decision of this stage. A fresh policy
        # sees neither later observations nor even the full episode duration.
        tick=next(p['tick'] for p in plans if p['stage']==stage)
        n=10+tick  # ten warmup cycles, then the one-based control tick
        log=SensorLog()
        log.imu=tape.imu[:10*n]
        log.commands=tape.commands[:n]
        log.feedback=tape.feedback[:5*n]
        log.torques=tape.torques[:5*n]
        starts=[i for i,(rays,z) in enumerate(tape.scans) if np.array_equal(rays,_ROI)]
        log.scans=tape.scans[:starts[(tick+2)//3]]
        a=Span(deployment(),2.1)
        log.native(a,scale,limits)
        self.assertEqual(a.plans,[p for p in plans if p['tick']<=tick])
        self._plans(a.plans,web_replay(log,deployment())['plans'])

    def test_stop_gate(self):
        # A favorable stop score cannot override stale or single-frame sensing.
        # The brake actuator and independent geometric guards remain intact.
        from .span_policy import STOP
        from .span_value import rank
        x=np.zeros(87)
        votes=np.zeros((7,11))
        votes[:,6]=2110.
        votes[:,8]=.08
        votes[STOP,1]=1.
        paths=np.zeros((7,24,24))
        for age,count,mode,allowed in [
            (.14,2,'span',True),(.16,2,'span',False),
            (.02,1,'span',False),(.02,2,'no_stop',False),
        ]:
            with self.subTest(age=age,count=count,mode=mode):
                x[19],x[25],x[26]=age,count,count
                scores=rank(votes,paths,x,[1.]*10,mode,.02)
                self.assertEqual(scores[:,14].argmax()==STOP,allowed)

    def test_random_tables(self):
        # Synthetic nonuniform stage biases exercise all seven alternatives.
        # No benchmark, teacher labels or deployed weights are loaded.
        from .span_value import policy,unpack
        rng=np.random.default_rng(1054)
        dims=(87,13,11,7*5)
        def member():
            layers=[(rng.normal(size=(j,i),scale=.15).tolist(),
                     rng.normal(size=j,scale=.12).tolist())
                    for i,j in zip(dims,dims[1:])]
            layers.append((rng.normal(size=(587,5),scale=.17).tolist(),
                           rng.normal(size=587,scale=.08).tolist()))
            return dict(mu=rng.normal(size=87).tolist(),std=np.exp(rng.normal(size=87)*.65).tolist(),
                        layers=layers)
        bias=rng.normal(size=(3,6),scale=.06)
        # Even a very poor alternative must not re-enable a masked stop.
        bias[2]-=200.
        net=dict(models=[member(),member()],weights=[1.,.2,.4,.3,.5,.6,.7,.8,.9,1.],
                 reserve=.015,bias=bias.tolist())
        x=rng.normal(size=(144,87))
        x[:,:3]=np.eye(3)[np.arange(len(x))%3]
        x[:,19]=np.tile([.02,.14,.16,.06],len(x)//4)
        x[:,26]=np.tile([1,2,3,4],len(x)//4)
        models=unpack(net)
        expected=[policy(net,models,row,'span') for row in x]
        self.assertEqual({p['index'] for p in expected},set(range(7)))
        for row,p in zip(x,expected,strict=True):
            if row[26]<2 or row[19]>.14:
                self.assertNotEqual(p['index'],6)
        code="""
            import fs from 'node:fs';
            const {evaluate,validate}=await import(process.argv[1]);
            const [net,x]=JSON.parse(fs.readFileSync(0,'utf8'));
            validate(net);
            console.log(JSON.stringify(x.map(row=>evaluate(net,row))));
        """
        raw=subprocess.check_output(['node','--input-type=module','-e',code,
                                     (HERE/'span_value.js').resolve().as_uri()],
                                    input=json.dumps([net,x.tolist()]),text=True)
        actual=json.loads(raw)
        for key in ('index','pred','path'):
            np.testing.assert_array_equal([p[key] for p in actual],[p[key] for p in expected])

    def test_forecast_brake_response(self):
        # Unit test for the actuator branch only. Seed a latched forecast
        # after a jump. This is not evidence of triggering or stopping in time.
        actor=Span(deployment(),2.1)
        actor.events=[{}]
        actor.reason='forecast'
        actor.lateral=(0.,0.)
        readings=[]
        commands=[]
        q=np.zeros(16)
        for i in range(100):
            pitch=.08*np.cos(i*.5)
            c,s=np.cos(pitch),np.sin(pitch)
            rot=np.array([c,0,s,0,1,0,-s,0,c])
            gyro=np.array([0.,-2*np.sin(i*.5),0.])
            v=max(0.,2.1-.059*i)
            readings.append((v,rot,gyro))
            delta,legs,steer=actor.update(None,0.,v,rot,gyro,q,q)
            commands.append(np.r_[delta,legs.ravel(),steer])
        self.assertEqual(actor.braking,100)
        self.assertTrue(actor.veto)
        self.assertAlmostEqual(commands[0][2],13.79*(2.1-.065)-.065*5)
        self.assertEqual(commands[-1][2],0.)
        self.assertAlmostEqual(commands[-1][7],readings[-1][1][6])
        code="""
            import fs from 'node:fs';
            const {SpanController}=await import(process.argv[1]+'/span_io.js');
            const {net,readings}=JSON.parse(fs.readFileSync(0,'utf8'));
            const p=new SpanController(net).policy,q=Array(16).fill(0);
            p.events=[{}];
            p.reason='forecast';
            const commands=readings.map(([v,rot,gyro])=>{
                const u=p.update(null,0,v,rot,gyro,q,q,0,0);
                return [...u.delta,...u.legs,u.steer];
            });
            console.log(JSON.stringify(commands));
        """
        js=run_js(code,dict(net=deployment(),readings=readings))
        np.testing.assert_allclose(js,commands,atol=1e-10,rtol=0)
