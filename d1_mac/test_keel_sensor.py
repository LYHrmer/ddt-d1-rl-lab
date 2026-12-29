"""Keel corrections, calibration-free response and detached-log replay."""
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import keel_trial as trial, axis_trial as motor
from .axis_sensor import Readout,Estimator as Uncorrected
from .axis_vision import MOUNT,_ROI
from .keel_policy import Keel,ROOT,SIZE
from .keel_sensor import Estimator
from .pulse_env import example
from .step_env import NativeDeployIO


def level_depth():
    z=(_ROI@MOUNT.T)[...,2]
    depth=np.round(-.546/z,3)
    depth[(depth<.18)|(depth>5.)]=np.nan
    return depth


class KeelSensorTest(unittest.TestCase):
    def test_gyro_drift(self):
        e,raw=Estimator(),Uncorrected()
        frame=level_depth()
        frame[:,240:275]=np.nan
        frame[1,180:210]=.63
        q=np.zeros(16)
        for i in range(4000):
            t=i*.002
            gyro=(.0014*math.cos(.6*t),.001+.001*math.sin(t),.0007)
            packet=((.010,-.006,9.81),gyro,q,q)
            e.integrate(packet)
            raw.integrate(packet)
            if i%30==0 and i%150!=0:
                self.assertIs(e.correct_depth(frame),frame)
        self.assertGreater(e.fixes,95)
        self.assertGreater(e.rolls,300)
        self.assertLess(np.linalg.norm(e.rot.reshape(3,3)-np.eye(3)),.0005)
        self.assertGreater(np.linalg.norm(raw.rot.reshape(3,3)-np.eye(3)),.01)
        self.assertLess(np.linalg.norm(e.velocity),.01)

    def test_reject_obscured_frames_and_slip(self):
        e=Estimator()
        e.correct_depth(np.full((9,480),np.nan))
        e.correct_depth(np.full((9,480),.31))
        e.gyro[1]=.75
        e.correct_depth(level_depth())
        self.assertEqual(e.fixes,0)
        v=np.zeros(16)
        v[3]=2.
        for _ in range(10):
            e.integrate(((0.,0.,9.81),(0.,0.,0.),np.zeros(16),v))
        self.assertEqual(e.rolls,0)
        self.assertEqual(e.speed,0.)
        e.correct_depth(level_depth())
        self.assertEqual(e.fixes,1)

    def test_record_replay_no_truth(self):
        self._record_replay(braking=False,steps=161)

    def test_brake_replay_no_truth(self):
        self._record_replay(braking=True,steps=200)

    def _record_replay(self,braking,steps):
        # Record measured sensor channels, controller outputs and torques. No pose,
        # root velocity, contact information, IDs or future depth in the log.
        packets,scans,motors,commands=[],[],[],[]
        readout,expose,servo=Readout.__call__,trial._expose,motor.servo
        def capture(self,packet):
            data=readout(self,packet)
            packets.append(data)
            return data
        def capture_depth(p,origin,rotation,rays):
            depth=expose(p,origin,rotation,rays)
            scans.append((rays.copy(),depth.copy()))
            return depth
        def capture_servo(target,speed,feedback,limits):
            ctrl=servo(target,speed,feedback,limits)
            motors.append((feedback,ctrl.copy()))
            return ctrl
        weights=json.loads((ROOT/'actor.json').read_text())['w']
        self.assertEqual(len(weights),SIZE)
        self.assertTrue(np.any(weights))
        def controller():
            return Keel(dict(trial.PARENT,keel=weights),2.1,'keel')
        with patch.object(Readout,'__call__',capture),patch.object(trial,'_expose',capture_depth), \
             patch.object(motor,'servo',capture_servo):
            s=trial.Rig(dict(example(x=3.45,h=.18 if braking else .11),noise=2026,
                             bias=[.009,-.004,.006,.0008,.001,-.0003],
                             drift=[.01,-.008,.009,.001,-.0007,-.0009]))
            a=controller()
            for i in range(steps):
                view=s.image() if i%3==0 and not a.veto else None
                cmd=trial.control(a,s.est,view)
                commands.append(cmd)
                s.advance(*cmd)
        if braking:
            self.assertEqual(a.reason,'envelope')
            self.assertGreaterEqual(a.braking,100)
        else:
            self.assertTrue(a.events)
            self.assertGreater(a.events[0]['maxSplit'],0)
            self.assertFalse(a.veto)
        self.assertGreater(len(scans),20)
        self.assertEqual(len(packets),(steps+10)*10)
        self.assertEqual(len(motors),(steps+10)*5)
        # Poison all simulator arrays and replay without a simulator object.
        # Changing the seed cannot affect an already acquired packet.
        for name in ('xmat','xpos','qpos','qvel','sensordata','geom_xpos','mocap_pos'):
            getattr(s.p.d,name).fill(np.nan)
        scale,limits=s.p.scale.copy(),s.p.limits.copy()
        fix_counts=(s.est.fixes,s.est.rolls)
        del s
        e=Estimator(seed=999)
        a=controller()
        io=NativeDeployIO()
        self._check_web(packets,scans,motors,commands,weights)
        scans=iter(scans)
        def read_depth(rays):
            actual,depth=next(scans)
            np.testing.assert_array_equal(rays,actual)
            return depth
        for step in range(steps+10):
            i=step-10
            cmd=(np.zeros(6),np.zeros((4,3)),0.)
            if i>=0:
                view=e.observe(read_depth) if i%3==0 and not a.veto else None
                cmd=trial.control(a,e,view)
                for got,expected in zip(cmd,commands[i],strict=True):
                    np.testing.assert_array_equal(got,expected)
            _,q,dq=motor.queue(io,scale,*cmd)
            for j in range(5):
                feedback,expected=motors[5*step+j]
                np.testing.assert_array_equal(servo(q,dq,feedback,limits),expected)
                for k in range(2):
                    e.integrate(packets[10*step+2*j+k])
        self.assertIsNone(next(scans,None))
        self.assertEqual(fix_counts,(e.fixes,e.rolls))
        self.assertGreater(min(fix_counts),0)

    def _check_web(self,packets,scans,motors,commands,weights):
        # Browser modules run under Node without a WASM instance, world or
        # score keeper. The only external data is the recorded sensor bus.
        from .pulse_policy import EDGES,SCALE
        net=dict(trial.PARENT,keel=weights,edges=EDGES,scale=SCALE.tolist(),goal=2.1,
                 fk=json.loads((ROOT.parent/'pulse'/'kinematics.json').read_text()))
        data=dict(net=net,packets=packets,encoders=[pair for pair,_ in motors],
                  depths=[np.floor(np.nan_to_num(z).ravel()*1000+.5).astype(int) for _,z in scans])
        code="""
            import fs from 'node:fs';
            const {KeelController}=await import(process.argv[1]+'/keel_io.js');
            const {targets,servo}=await import(process.argv[1]+'/axis_io.js');
            const {net,packets,encoders,depths}=JSON.parse(fs.readFileSync(0,'utf8'));
            const c=new KeelController(net),commands=[],torques=[];
            let pending=targets(),index=0;
            function read(spec){
                const mm=depths[index++];
                if(mm.length!==spec.length.length)throw Error('Unexpected D435 scanline');
                return mm.map(z=>z?z/1000:NaN);
            }
            for(let step=0;step<packets.length/10;step++){
                const u=pending;
                if(step>=10){
                    const cmd=c.command(read);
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
            console.log(JSON.stringify({commands,torques}));
        """
        from .keel_build import extend
        # Match the release builder's export of the shared camera ROI.
        with TemporaryDirectory() as directory:
            files=('axis_driver','drive_adapter','axis_vision','axis_io','axis_sensor','axis_policy',
                   'flux_policy','keel_sensor','keel_policy','keel_io')
            sources={name+'.js':Path(__file__).with_name(name+'.js').read_text() for name in files}
            extend(sources)
            for name,source in sources.items():
                (Path(directory)/name).write_text(source)
            (Path(directory)/'package.json').write_text('{"type":"module"}')
            out=subprocess.run(['node','--input-type=module','-e',code,Path(directory).as_uri()],
                               input=json.dumps(data,default=lambda x:x.tolist(),allow_nan=False),
                               text=True,capture_output=True)
            self.assertEqual(out.returncode,0,out.stderr[:1000])
        js=json.loads(out.stdout)
        np.testing.assert_allclose(js['commands'],[np.r_[a,legs.ravel(),steer] for a,legs,steer in commands],
                                   atol=1e-10,rtol=0)
        np.testing.assert_allclose(js['torques'],[v for _,v in motors],atol=1e-9,rtol=0)

    def test_cross_language_estimator(self):
        # Stream independent synthetic measurements through the web estimator.
        # At each exposure, compare its attitude, bias and translation estimate.
        e=Estimator()
        guest=[]
        expected=[]
        z=level_depth()
        for i in range(1330):
            t=i*.002
            g=[.0007+.0009*math.cos(1.8*t),.0008+.001*math.sin(.8*t),-.0002]
            a=[.007,-.006,9.81]
            q=np.tile([0.,.8,-1.54,0.],4)
            v=np.zeros(16)
            if i>700:
                v[3::4]=.33
            if 250<i<330:
                v[3]=2.
            e.integrate((a,g,q,v))
            guest.append([a,g,q.tolist(),v.tolist()])
            if i%30==9:
                e.correct_depth(z)
                expected.append([*e.rot,*e.velocity,*e.travel,*e.bias,e.fixes,e.rolls])
        code="""
            import fs from 'node:fs';
            const {KeelEstimator}=await import(process.argv[1]);
            const [packets,depth]=JSON.parse(fs.readFileSync(0,'utf8'));
            const e=new KeelEstimator(),readings=[];
            for(let i=0;i<packets.length;i++){
              e.integrate(packets[i]);
              if(i%30===9){
                e.correctDepth(depth.map(v=>v||NaN));
                readings.push([...e.rot,...e.velocity,...e.travel,...e.bias,e.fixes,e.rolls]);
              }
            }
            console.log(JSON.stringify(readings));
        """
        out=subprocess.run(['node','--input-type=module','-e',code,
                            Path(__file__).with_name('keel_sensor.js').resolve().as_uri()],
                           input=json.dumps([guest,np.nan_to_num(z).ravel().tolist()],allow_nan=False),
                           text=True,capture_output=True)
        self.assertEqual(out.returncode,0,out.stderr[:1000])
        np.testing.assert_allclose(json.loads(out.stdout),expected,atol=1e-11,rtol=0)
