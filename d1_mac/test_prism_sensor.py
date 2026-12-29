"""Prism control and actuator replay after releasing the MuJoCo environment."""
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
from .pulse_policy import EDGES,SCALE
from .vault_trial import frozen,read
from .prism_policy import Prism
from .prism_trial import run

HERE=Path(__file__).parent


def deployment():
    return dict(frozen(),vault=read('actor')['w'],goal=2.1,edges=EDGES,scale=SCALE.tolist(),
                fk=json.loads((HERE/'results/pulse/kinematics.json').read_text()),
                prism=json.loads((HERE/'results/prism/actor.json').read_text()))


def web_replay(tape,net):
    """Use the actual JS modules with no WASM instance, route or command log."""
    from . import keel_build,vault_build,prism_build
    code="""
        import fs from 'node:fs';
        const {PrismController}=await import(process.argv[1]+'/prism_io.js');
        const {targets,servo}=await import(process.argv[1]+'/axis_io.js');
        const {net,imu,encoders,scans}=JSON.parse(fs.readFileSync(0,'utf8'));
        const c=new PrismController(net),commands=[],torques=[],path=[];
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
        console.log(JSON.stringify({commands,torques,path,events:c.policy.events,
                                    fixes:c.est.fixes,rolls:c.est.rolls}));
    """
    scans=[]
    for rays,depth in tape.scans:
        lines=rays.reshape(-1,3)
        mm=np.floor(np.nan_to_num(depth).ravel()*1000+.5).astype(int)
        scans.append((lines[0],lines[-1],mm))
    data=dict(net=net,imu=tape.imu,encoders=tape.feedback,scans=scans)
    with TemporaryDirectory() as folder:
        files=('axis_driver.js','drive_adapter.js','axis_vision.js','axis_io.js','axis_sensor.js',
               'axis_policy.js','flux_policy.js',*keel_build.MODULES,*vault_build.MODULES,*prism_build.MODULES)
        sources={name:(HERE/name).read_text() for name in files}
        for builder in (keel_build,vault_build,prism_build):
            builder.extend(sources)
        for name,source in sources.items():
            (Path(folder)/name).write_text(source)
        (Path(folder)/'package.json').write_text('{"type":"module"}')
        out=subprocess.run(['node','--input-type=module','-e',code,Path(folder).as_uri()],
                           input=json.dumps(data,default=lambda x:x.tolist(),allow_nan=False),
                           text=True,capture_output=True)
        if out.returncode:raise RuntimeError(out.stderr[:1200])
    js=json.loads(out.stdout)
    np.testing.assert_array_equal(js['path'],tape.path)
    np.testing.assert_allclose(js['commands'],tape.commands[10:],atol=1e-10,rtol=0)
    np.testing.assert_allclose(js['torques'],tape.torques,atol=1e-9,rtol=0)
    return js


class PrismSensorTest(unittest.TestCase):
    def test_boundary(self):
        denied={'qpos','qvel','xmat','xpos','geom_xpos','ncon','subtree_com','xfrc_applied',
                'mocap_pos','sensordata','motions','trajectory','bodyMin','wheelMin'}
        for name in ('prism_policy','prism_value','vault_gap','vault_policy','keel_sensor'):
            tree=ast.parse((HERE/(name+'.py')).read_text())
            self.assertFalse({k.attr for k in ast.walk(tree) if isinstance(k,ast.Attribute)} & denied)
            modules={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
            modules.update(alias.name for k in ast.walk(tree) if isinstance(k,ast.Import)
                           for alias in k.names)
            self.assertFalse(modules & {'mujoco','prism_returns','prism_trial','prism_eval',
                                        'vault_returns','vault_trial','keel_trial','axis_trial'})
        for name in ('prism_value','prism_policy','prism_io','vault_gap','vault_policy','keel_sensor','keel_io'):
            source=(HERE/(name+'.js')).read_text()
            self.assertNotRegex(source,r'\b(?:'+'|'.join(sorted(denied))+r'|mj_[a-zA-Z]+)\b')

    def test_brake(self):
        self._check(True)

    def test_crossing(self):
        self._check(False)

    def _check(self,braking):
        # Standalone deterministic replay fixtures. No benchmark split is read.
        net=deployment()
        row=example(x=3.86,h=.18 if braking else .11,n=1 if braking else 2)
        if not braking:row['sequence'][1]['x']-=.35
        row.update(noise=2026,bias=[.009,-.004,.006,.0008,.001,-.0003],
                   drift=[.01,-.008,.009,.001,-.0007,-.0009],
                   motions=[[b['x'],.081,1.83,2.58+k] for k,b in enumerate(row['sequence'])])
        world=[]
        def capture(s,a,first):
            if first:world.append(s)
        tape=SensorLog()
        r=tape.collect(lambda:run(row,net['prism'],trace=capture,detail=True))
        steps=round(r['end']['t']*50)
        self.assertEqual(len(tape.imu),10*(steps+10))
        self.assertEqual(len(tape.commands),steps+10)
        self.assertEqual(len(tape.torques),5*(steps+10))
        self.assertGreater(len(tape.scans),20)
        if braking:
            self.assertEqual(r['reason'],'envelope')
            self.assertEqual(r['state'],'veto')
            self.assertTrue(r['brake']['safe'])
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
        actor=Prism(deployment(),2.1)
        native=tape.native(actor,scale,limits)
        self.assertEqual((native.fixes,native.rolls),(r['fixes'],r['rolls']))
        self.assertEqual(actor.events,r['actions'])
        js=web_replay(tape,deployment())
        self.assertEqual((js['fixes'],js['rolls']),(native.fixes,native.rolls))
        self.assertEqual(len(js['events']),len(actor.events))
        for event,other in zip(actor.events,js['events'],strict=True):
            for key in ('early','decision'):
                self.assertEqual(event[key]['index'],other[key]['index'])
                # The native value table is serialized to eight decimal places.
                np.testing.assert_allclose(event[key]['pred'],other[key]['pred'],atol=5.1e-9,rtol=0)

    def test_random_value_tables(self):
        # Numerical parity check independent of all course and training files.
        from .prism_value import decide,unpack
        from .prism_policy import OPTIONS
        rng=np.random.default_rng(6679)
        sizes=(40,64,48,15*len(OPTIONS))
        def member():
            return dict(mu=rng.normal(size=40).tolist(),
                        scale=np.exp(rng.normal(size=40)*.65).tolist(),
                        layers=[(rng.normal(size=(j,i),scale=.2).tolist(),
                                 rng.normal(size=j,scale=.4).tolist())
                                for i,j in zip(sizes,sizes[1:])])
        model=dict(ensemble=[member() for _ in range(4)],weights=[.15,2.,4.,.8,1.2,-.12,.75])
        inputs=rng.normal(0,1.5,size=(500,40)).tolist()
        code="""
            import fs from 'node:fs';
            const {evaluate}=await import(process.argv[1]);
            const [m,x,n]=JSON.parse(fs.readFileSync(0,'utf8'));
            console.log(JSON.stringify(x.map(row=>evaluate(m,row,n))));
        """
        raw=subprocess.check_output(['node','--input-type=module','-e',code,
                                     (HERE/'prism_value.js').resolve().as_uri()],
                                    input=json.dumps([model,inputs,len(OPTIONS)]),text=True)
        ensemble=unpack(model)
        actual=json.loads(raw)
        expected=[decide(model,ensemble,x,'prism') for x in inputs]
        for key in ('index','pred'):
            np.testing.assert_array_equal([a[key] for a in actual],[b[key] for b in expected])
