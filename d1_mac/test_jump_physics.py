"""Force the low-level maneuver independently of perception and route selection.

Run with python -m unittest d1_mac.test_jump_physics. Regenerate the geometry
sweep with python -m d1_mac.test_jump_physics --sizes FILE.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from . import nav_world
from .drive_server import Session
from .step_env import DT


def trial(speed=1.20, enabled=True, height=.05, depth=.04):
    # Use an ordinary hub session with a real static collision box. Only this
    # test decides when to issue the maneuver, so the baseline cannot auto-jump.
    scenes = nav_world.CHALLENGES['nav_hub']
    bar = dict(scenes['jump'][0],hx=depth/2,z=height/2,hz=height/2)
    with patch.dict(scenes,jump=[bar]):
        world = nav_world.course('nav_hub','jump')
    s = Session('nav_hub',world=world)
    p,d = s.p,s.p.d
    barrier = p.m.geom(f'barrier_{len(world.boxes)-1}').id
    radius,half_width = p.m.geom_size[p.w[0],:2]
    launch = None
    longest = streak = peak = pitch = 0.
    clearance = 1.
    air_dx = 0.
    start_x = 0.
    highest = 0.
    record = s.sensors.record

    def measure(plant,action):
        nonlocal longest,streak,peak,pitch,clearance,start_x,air_dx,highest
        record(plant,action)
        if launch is None:
            return
        # Contact and wheel positions come from every 2 ms physics substep.
        # Measure the longest uninterrupted flight, ignoring small rebounds.
        if not d.ncon:
            if not streak:
                start_x = d.qpos[0]
            streak += 1
            if streak>longest:
                longest,air_dx = streak,d.qpos[0]-start_x
        else:
            streak = 0
        axis = np.abs(d.geom_xmat[p.w,8])
        bottoms = d.geom_xpos[p.w,2]-radius*np.sqrt(np.maximum(0.,1-axis*axis))-half_width*axis
        peak = max(peak,min(bottoms))
        highest = max(highest,d.qpos[2])
        pitch = max(pitch,abs(math.degrees(p.pitch())))
        for wheel in p.w:
            clearance = min(clearance,mj.mj_geomDistance(p.m,d,wheel,barrier,1.,None))

    s.sensors.record = measure
    for i in range(240):
        if launch is None and bar['x']-d.qpos[0]<=.740:
            launch = i
            gap,z0,v0 = bar['x']-d.qpos[0],d.qpos[2],d.qvel[0]
        # Feed the three-axis controller below the UI's manual speed cap.
        # Wheel actuation, servo limits and the FIFO are unmodified.
        s.started,s.request,s.last_input = True,(speed,0.,0.),i*DT
        s.jumpFrame = i-launch if enabled and launch is not None else None
        s.step(i*DT)
        if s.terminal or (launch is not None and i-launch>=76):
            break
    if launch is None:
        raise AssertionError('Robot failed to reach the trigger')
    return dict(barHeightM=height,barDepthM=depth,commandMps=speed,jump=enabled,
                approachMps=round(float(v0),4),triggerM=round(float(gap),4),
                flightS=round(longest*p.m.opt.timestep,4),flightM=round(float(air_dx),4),
                wheelPeakM=round(float(peak),4),bodyRiseM=round(float(highest-z0),4),
                peakPitchDeg=round(pitch,3),wheelBarGapM=round(clearance,4),
                endX=round(float(d.qpos[0]),4),endZ=round(float(d.qpos[2]),4),
                endMps=round(float(d.qvel[0]),4),result=s.terminal or 'passed')


def pairs():
    return [trial(speed,on) for speed in (1.15,1.20,1.25) for on in (False,True)]


class JumpPhysicsTests(unittest.TestCase):
    def test_actuation_and_control(self):
        for row in pairs():
            with self.subTest(speed=row['commandMps'],enabled=row['jump']):
                if not row['jump']:
                    self.assertEqual(row['result'],'collision')
                    self.assertLess(row['endX'],2.5)
                    continue
                self.assertEqual(row['result'],'passed')
                self.assertGreater(row['flightS'],.25)
                self.assertGreater(row['flightM'],.40)
                self.assertGreater(row['wheelPeakM'],.15)
                self.assertGreater(row['wheelBarGapM'],.02)
                self.assertLess(row['peakPitchDeg'],5)
                self.assertGreater(row['endX'],3.6)
                self.assertAlmostEqual(row['endZ'],.447,delta=.005)
                self.assertAlmostEqual(row['endMps'],row['commandMps'],delta=.10)

    def test_tall_bar_exceeds_envelope(self):
        self.assertEqual(trial(height=.12)['result'],'collision')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes',type=Path)
    parser.add_argument('--pairs',action='store_true')
    args = parser.parse_args()
    if args.sizes:
        rows = [trial(height=h/100,depth=w/100)
                for h in (3,5,7,8,9,10,11,12) for w in (4,6,8,10,12)]
        args.sizes.parent.mkdir(parents=True,exist_ok=True)
        with args.sizes.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(sum(r['result']=='passed' for r in rows),'of',len(rows),'geometries cleared')
    elif args.pairs:
        print(json.dumps(pairs(),allow_nan=False))
    else:
        unittest.main()
