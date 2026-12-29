"""Readout boundary invariants and native / JS replay of recorded D1 sensors."""
import ast
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import axis_trial as motor, keel_trial as rig
from .axis_sensor import Readout
from .keel_sensor import Estimator
from .step_env import NativeDeployIO

HERE=Path(__file__).parent

class SensorLog:
    """Capture detached measurements; expected controls never enter replay."""
    def __init__(self):
        self.imu,self.scans,self.feedback=[],[],[]
        self.commands,self.torques=[],[]

    def collect(self,run):
        readout,expose,servo,queue=Readout.__call__,rig._expose,motor.servo,motor.queue

        def capture_imu(device,packet):
            measured=readout(device,packet)
            self.imu.append(tuple(np.asarray(v).copy() for v in measured))
            return measured

        def capture_depth(p,origin,rotation,rays):
            depth=expose(p,origin,rotation,rays)
            self.scans.append((rays.copy(),depth.copy()))
            return depth

        def capture_command(io,scale,delta,legs,steer):
            self.commands.append(np.r_[delta,legs.ravel(),steer])
            return queue(io,scale,delta,legs,steer)

        def capture_pd(target,speed,feedback,limits):
            self.feedback.append(tuple(v.copy() for v in feedback))
            response=servo(target,speed,feedback,limits)
            self.torques.append(response.copy())
            return response

        with patch.object(Readout,'__call__',capture_imu),patch.object(rig,'_expose',capture_depth), \
             patch.object(motor,'queue',capture_command),patch.object(motor,'servo',capture_pd):
            return run()

    def native(self,policy,scale,limits):
        # No model, scoring data, course or clock. Reconstruct the 20 ms
        # queue, 4 ms motor feedback and 2 ms inertial propagation from the log.
        e=Estimator(seed=255)
        io=NativeDeployIO()
        scans=iter(self.scans)

        def read_depth(rays):
            expected,z=next(scans)
            np.testing.assert_array_equal(rays,expected)
            return z

        commands,torques=[],[]
        self.path=[]
        for step in range(len(self.imu)//10):
            cmd=(np.zeros(6),np.zeros((4,3)),0.)
            if step>=10:
                view=e.observe(read_depth) if (step-10)%3==0 and not policy.veto else None
                cmd=rig.control(policy,e,view)
                self.path.append([len(policy.early),len(policy.preview),len(policy.track),int(policy.verified)])
            commands.append(np.r_[cmd[0],cmd[1].ravel(),cmd[2]])
            _,q,dq=motor.queue(io,scale,*cmd)
            for j in range(5):
                i=5*step+j
                torques.append(motor.servo(q,dq,self.feedback[i],limits))
                e.integrate(self.imu[2*i])
                e.integrate(self.imu[2*i+1])
        assert next(scans,None) is None
        np.testing.assert_array_equal(commands,self.commands)
        np.testing.assert_array_equal(torques,self.torques)
        return e

    def web(self,net):
        # Load the deployed controller modules in Node. Provide only the
        # measured IMU / encoders, unsorted Z16 scanlines and frozen weights.
        from . import keel_build,vault_build
        code="""
            import fs from 'node:fs';
            const {VaultController}=await import(process.argv[1]+'/vault_io.js');
            const {targets,servo}=await import(process.argv[1]+'/axis_io.js');
            const {net,packets,encoders,depths}=JSON.parse(fs.readFileSync(0,'utf8'));
            const c=new VaultController(net),commands=[],torques=[],path=[];
            let pending=targets(),index=0;
            function read(spec){
                const mm=depths[index++];
                if(mm.length!==spec.length.length)throw Error('Unexpected scanline');
                return mm.map(z=>z?z/1000:NaN);
            }
            for(let step=0;step<packets.length/10;step++){
                const u=pending;
                if(step>=10){
                    const cmd=c.command(read);
                    const p=c.policy;
                    path.push([p.early.length,p.preview.length,p.track.length,Number(p.verified)]);
                    commands.push([...cmd.delta,...cmd.legs,cmd.steer]);
                    pending=targets(cmd);
                }
                for(let j=0;j<5;j++){
                    const [q,rate]=encoders[step*5+j];
                    torques.push(Array.from(servo([0,0,0,0,0,0,...q,...rate],u)));
                    for(let k=0;k<2;k++)c.est.integrate(packets[step*10+2*j+k]);
                }
            }
            if(index!==depths.length)throw Error('Unconsumed depth data');
            console.log(JSON.stringify({commands,torques,path,fixes:c.est.fixes,rolls:c.est.rolls}));
        """
        data=dict(net=net,packets=self.imu,encoders=self.feedback,
                  depths=[np.floor(np.nan_to_num(z).ravel()*1000+.5).astype(int) for _,z in self.scans])
        with TemporaryDirectory() as directory:
            files=('axis_driver','drive_adapter','axis_vision','axis_io','axis_sensor','axis_policy',
                   'flux_policy','keel_sensor','keel_policy','keel_io','keel_driver',
                   'vault_policy','vault_gap','vault_io','vault_driver')
            sources={name+'.js':(HERE/(name+'.js')).read_text() for name in files}
            keel_build.extend(sources)
            vault_build.extend(sources)
            for name,source in sources.items():
                (Path(directory)/name).write_text(source)
            (Path(directory)/'package.json').write_text('{"type":"module"}')
            out=subprocess.run(['node','--input-type=module','-e',code,Path(directory).as_uri()],
                               input=json.dumps(data,default=lambda x:x.tolist(),allow_nan=False),
                               text=True,capture_output=True)
            if out.returncode:raise RuntimeError(out.stderr[:1000])
        js=json.loads(out.stdout)
        np.testing.assert_array_equal(js['path'],self.path)
        np.testing.assert_allclose(js['commands'],self.commands[10:],atol=1e-10,rtol=0)
        np.testing.assert_allclose(js['torques'],self.torques,atol=1e-9,rtol=0)
        return js['fixes'],js['rolls']


class VaultSensorTest(unittest.TestCase):
    def test_boundary(self):
        # Physical kinematics, true contact gaps and the return labeler remain
        # in the simulator. Neither controller accepts a scene or sample ID.
        denied={'qpos','qvel','xmat','xpos','geom_xpos','contact','ncon','subtree_com',
                'xfrc_applied','mocap_pos','sensordata','motions','trajectory','wheelMin'}
        for name in ('vault_gap','vault_policy','keel_sensor'):
            tree=ast.parse((HERE/(name+'.py')).read_text())
            self.assertFalse({k.attr for k in ast.walk(tree) if isinstance(k,ast.Attribute)} & denied)
            modules={n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
            modules.update(alias.name for k in ast.walk(tree) if isinstance(k,ast.Import)
                           for alias in k.names)
            self.assertFalse(modules & {'mujoco','vault_returns','vault_trial','keel_trial','axis_trial'})
        for name in ('vault_gap','vault_policy','vault_io','keel_sensor','keel_io'):
            source=(HERE/(name+'.js')).read_text()
            self.assertNotRegex(source,r'\b(?:'+'|'.join(sorted(denied))+r'|mj_[a-zA-Z]+)\b')

    def test_brake(self):
        self._check(braking=True)

    def test_crossing(self):
        self._check(braking=False)

    def _check(self,braking):
        from .vault_trial import run,frozen
        from .vault_policy import Vault,SIZE
        from .vault_value import read
        from .pulse_env import example
        from .pulse_policy import EDGES,SCALE
        w=read('actor')['w']
        self.assertEqual(len(w),SIZE)
        self.assertTrue(np.any(w))
        row=example(x=3.86,h=.18 if braking else .11,n=1 if braking else 2)
        if not braking:row['sequence'][1]['x']-=.35
        row.update(noise=2026,bias=[.009,-.004,.006,.0008,.001,-.0003],
                   drift=[.01,-.008,.009,.001,-.0007,-.0009],
                   motions=[[bar['x'],.081,1.83,2.58+k] for k,bar in enumerate(row['sequence'])])
        world=[]
        def trace(s,a,first):
            if first:world.append(s)
        tape=SensorLog()
        result=tape.collect(lambda:run(row,w,trace=trace,detail=True))
        steps=round(result['end']['t']*50)
        self.assertEqual(len(tape.imu),10*(steps+10))
        self.assertEqual(len(tape.commands),steps+10)
        self.assertEqual(len(tape.torques),5*(steps+10))
        self.assertGreater(len(tape.scans),20)
        if braking:
            self.assertEqual(result['reason'],'envelope')
            self.assertEqual(result['state'],'veto')
            self.assertTrue(result['brake']['safe'])
        else:
            self.assertEqual(len(result['actions']),2)
            for jump in result['actions']:
                self.assertTrue(np.isfinite(jump['gaps']).all())
                self.assertGreater(jump['updates'],0)
                self.assertGreater(jump['maxSplit'],0)
        # Destroy all simulator views before either replay. The browser runs
        # outside WASM, and the native replay has no simulation object.
        import gc
        import weakref
        s=world.pop()
        ref=weakref.ref(s)
        scale,limits=s.p.scale.copy(),s.p.limits.copy()
        for key in ('xmat','xpos','qpos','qvel','sensordata','geom_xpos','mocap_pos'):
            getattr(s.p.d,key).fill(np.nan)
        del s,row
        gc.collect()
        self.assertIsNone(ref())
        net=dict(frozen(),vault=w,goal=2.1,edges=EDGES,scale=SCALE.tolist(),
                 fk=json.loads((HERE/'results/pulse/kinematics.json').read_text()))
        native=tape.native(Vault(net,2.1),scale,limits)
        self.assertEqual((native.fixes,native.rolls),(result['fixes'],result['rolls']))
        self.assertEqual(tape.web(net),(native.fixes,native.rolls))
        if not braking:
            path=np.array(tape.path)
            self.assertEqual(path[:,0].max(),4)
            self.assertGreater(path[:,1].max(),0)
            self.assertLessEqual(path[:,1].max(),4)

    def test_preview_needs_fresh_approach(self):
        from .vault_trial import frozen
        from .vault_policy import Vault
        from .vault_value import read
        for elapsed in (1,7):
            policy=Vault(dict(frozen(),vault=read('actor')['w']),2.1)
            policy.start=1
            policy.events=[{}]
            policy.phase=42.
            for tick in range(50,68,3):
                policy.tick=tick
                pos=(tick-50)*.042
                view=dict(height=.1,depth=.055,front=2.67-pos,distance=2.70-pos,landing='clear')
                policy.observe(view,pos,2.1,0.,1.)
            self.assertEqual([r[0] for r in policy.preview],[56,59,62,65])
            policy.reset()
            policy.phase=-1.
            policy.tick+=elapsed
            policy.observe(None,pos,2.1,0.,1.)
            self.assertFalse(policy.verified)
            self.assertIsNone(policy.start)
            self.assertFalse(policy.preview)
            self.assertEqual(len(policy.track),4 if elapsed==1 else 0)
