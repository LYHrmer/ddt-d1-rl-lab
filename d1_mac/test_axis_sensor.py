"""Recompute end-to-end control from detached sensor logs on the OEM model."""
import json
import math
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from . import axis_trial as trial, axis_vision as vision
from .axis_policy import Axis, ROOT, SIZE
from .axis_sensor import Estimator, Readout, JOINTS, DT, sample, install
from .pulse_env import example
from .step_env import NativeDeployIO
from .d435 import T_BODY_CAMERA


class AxisSensorTest(unittest.TestCase):
    def test_exact_bus_and_calibration(self):
        s=trial.Rig(example(x=2.))
        m,d=s.p.m,s.p.d
        self.assertEqual(m.opt.timestep,DT)
        self.assertEqual(m.nsensordata,38)
        self.assertEqual([m.sensor(i).name for i in range(m.nsensor)],
                         ['trunk_accel','trunk_gyro']+[prefix+j for prefix in ('enc_','tach_') for j in JOINTS])
        imu=m.site('trunk_imu')
        np.testing.assert_array_equal(imu.pos,[0.,0.,0.])
        np.testing.assert_array_equal(imu.quat,[1.,0.,0.,0.])
        self.assertEqual(m.site_bodyid[imu.id],s.p.b)
        camera=d.body('d435')
        R=d.xmat[s.p.b].reshape(3,3)
        np.testing.assert_allclose(R@vision.MOUNT,camera.xmat.reshape(3,3),atol=1e-13)
        np.testing.assert_allclose(d.xpos[s.p.b]+R@T_BODY_CAMERA,camera.xpos,atol=1e-13)
        self.assertEqual(s.est.count,100)
        self.assertAlmostEqual(vision.observe(s.p,s.est.rot)['height'],.11,places=3)
        with self.assertRaises(ValueError):
            install(ET.fromstring('<mujoco><sensor><framepos/></sensor></mujoco>'))
        with self.assertRaises(ValueError):
            sample(np.zeros(39))

    def test_analytic_motion(self):
        e=Estimator()
        q=np.zeros(16)
        e.integrate(((0,0,9.81),(0,0,0),q,q))
        for _ in range(500):
            e.integrate(((0,0,9.81),(0,0,math.pi*.5),q,q))
        np.testing.assert_allclose(e.rot,[0,-1,0,1,0,0,0,0,1],atol=1e-13)
        np.testing.assert_array_equal(e.travel,[0.,0.])
        for _ in range(500):
            e.integrate(((1,0,9.81),(0,0,0),q,q))
        np.testing.assert_allclose(e.velocity,[0.,1.],atol=1e-13)
        np.testing.assert_allclose(e.travel,[0.,.501],atol=1e-13)
        self.assertAlmostEqual(e.speed,1.,places=12)

    def test_record_replay_no_truth(self):
        self._record_replay(braking=False,steps=161)

    def test_brake_replay_no_truth(self):
        self._record_replay(braking=True,steps=200)

    def _record_replay(self,braking,steps):
        # Record measured sensor channels, controller outputs and torques. No pose,
        # root velocity, contact information, IDs or future depth in the log.
        packets,scans,motors,commands=[],[],[],[]
        readout,expose,servo=Readout.__call__,vision._expose,trial.servo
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
            return Axis(dict(trial.BASE,axis=weights),2.1,'axis')
        with patch.object(Readout,'__call__',capture),patch.object(vision,'_expose',capture_depth), \
             patch.object(trial,'servo',capture_servo):
            s=trial.Rig(dict(example(x=3.45,h=.18 if braking else .11),noise=2026))
            a=controller()
            for i in range(steps):
                view=vision.observe(s.p,s.est.rot) if i%3==0 and not a.veto else None
                cmd=trial.control(a,s.est,view)
                commands.append(cmd)
                s.advance(*cmd)
        if braking:
            self.assertEqual(a.reason,'landing')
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
                view=vision.detect(read_depth,e.rot) if i%3==0 and not a.veto else None
                cmd=trial.control(a,e,view)
                for got,expected in zip(cmd,commands[i],strict=True):
                    np.testing.assert_array_equal(got,expected)
            _,q,dq=trial.queue(io,scale,*cmd)
            for j in range(5):
                feedback,expected=motors[5*step+j]
                np.testing.assert_array_equal(servo(q,dq,feedback,limits),expected)
                for k in range(2):
                    e.integrate(packets[10*step+2*j+k])
        self.assertIsNone(next(scans,None))

    def _check_web(self,packets,scans,motors,commands,weights):
        # Browser modules run under Node without a WASM instance, world or
        # score keeper. The only external data is the recorded sensor bus.
        from .pulse_policy import EDGES,SCALE
        net=dict(trial.BASE,axis=weights,edges=EDGES,scale=SCALE.tolist(),goal=2.1,
                 fk=json.loads((ROOT.parent/'pulse'/'kinematics.json').read_text()))
        data=dict(net=net,packets=packets,encoders=[pair for pair,_ in motors],
                  depths=[np.floor(np.nan_to_num(z).ravel()*1000+.5).astype(int) for _,z in scans])
        code="""
            import fs from 'node:fs';
            const {AxisController,targets,servo}=await import(process.argv[1]);
            const {net,packets,encoders,depths}=JSON.parse(fs.readFileSync(0,'utf8'));
            const c=new AxisController(net),commands=[],torques=[];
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
        out=subprocess.run(['node','--input-type=module','-e',code,
                            Path(__file__).with_name('axis_io.js').resolve().as_uri()],
                           input=json.dumps(data,default=lambda x:x.tolist(),allow_nan=False),
                           text=True,check=True,capture_output=True)
        js=json.loads(out.stdout)
        np.testing.assert_allclose(js['commands'],[np.r_[a,legs.ravel(),steer] for a,legs,steer in commands],
                                   atol=1e-10,rtol=0)
        np.testing.assert_allclose(js['torques'],[v for _,v in motors],atol=1e-9,rtol=0)

    def test_native_js(self):
        rng=np.random.default_rng(123)
        data=rng.normal(size=(800,38))
        e=Estimator(2727145332)
        for row in data:
            p=sample(row)
            self.assertFalse(any(np.shares_memory(row,v) for v in p))
            e.push(p)
        code="""
            import fs from 'node:fs';
            const js=fs.readFileSync(process.argv[1]).toString('base64');
            const {AxisEstimator}=await import('data:text/javascript;base64,'+js);
            const e=new AxisEstimator(2727145332),replay=new AxisEstimator(1);
            for(const row of JSON.parse(fs.readFileSync(0,'utf8'))){
              const input=new Float64Array(row),p=AxisEstimator.sample(input);
              input.fill(NaN);
              replay.integrate(e.readout.measure(p));
            }
            console.log(JSON.stringify([replay.rot,replay.velocity,replay.travel,
              replay.gyro,replay.q,replay.rate,replay.speed]));
        """
        out=subprocess.run(['node','--input-type=module','-e',code,
                 Path(__file__).with_name('axis_sensor.js')],input=json.dumps(data.tolist()),
                 text=True,check=True,capture_output=True)
        for js,native in zip(json.loads(out.stdout),
                             [e.rot,e.velocity,e.travel,e.gyro,e.q,e.rate,e.speed],strict=True):
            np.testing.assert_allclose(js,native,atol=2e-12,rtol=0)

    def test_startup_calibration(self):
        from .axis_calibrate import fixture,estimate_bias,correct,bias_readout,N
        raw=fixture()
        self.assertEqual(len(raw),N)
        np.testing.assert_allclose(estimate_bias(raw),np.zeros(6),atol=1e-7)
        # Independent of the development runs and not an integer number
        # of quantizer bins. Inject only in the simulated sensor readout.
        sensor=bias_readout(391,-.0117,.00073)
        log=list(map(sensor,raw))
        offsets=estimate_bias(iter(log))
        target=np.array([-.0117,0.,0.,0.,.00073,0.])
        np.testing.assert_allclose(offsets[:3],target[:3],atol=.0012,rtol=0)
        np.testing.assert_allclose(offsets[3:],target[3:],atol=.00006,rtol=0)
        again=[correct(sensor(frame),offsets) for frame in raw]
        residual=estimate_bias(again)
        np.testing.assert_allclose(residual[:3],np.zeros(3),atol=.0015,rtol=0)
        np.testing.assert_allclose(residual[3:],np.zeros(3),atol=.00008,rtol=0)
        with self.assertRaises(ValueError):
            estimate_bias(log[:-1])
        disturbed=list(log)
        disturbed[:300]=[((2.,0.,9.81),(0.,.1,0.),None,None)]*300
        with self.assertRaises(ValueError):
            estimate_bias(disturbed)
        disturbed[0]=((0.,0.,np.nan),(0.,0.,0.),None,None)
        with self.assertRaises(ValueError):
            estimate_bias(disturbed)

    def test_bias_results(self):
        from .axis_drift import BIASES,stamp,summarize
        from .axis_calibrate import digest
        from .axis_course import courses
        baseline=json.loads((ROOT/'drift.json').read_text())
        calibrated=json.loads((ROOT/'calibration.json').read_text())
        dev=list(courses('dev'))
        for study,seal in [(baseline,stamp()),(calibrated,digest())]:
            self.assertEqual(study['sha'],seal)
            self.assertEqual(study['split'],'dev')
            self.assertEqual(study['biases'],{k:list(v) for k,v in BIASES.items()})
            self.assertEqual(dev,[r['scene'] for r in study['rows']])
            self.assertTrue(all(set(g['runs'])==set(BIASES) for g in study['rows']))
            expected=summarize(study['rows'])
            if study is calibrated:
                for name in BIASES:
                    expected[name]['uncalibratedFast']=baseline['stats'][name]['fast']
            self.assertEqual(study['stats'],expected)
