"""Ground truth audit of the 15 mm roll and 50 mm front/rear step.

python -m unittest d1_mac.test_jump_step
python -m d1_mac.test_jump_step --report

Only the scorer reads contact IDs, the cylinder poses and true strip centre.
The standard scan/step commands use the simulated D435 estimate.
"""
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from . import nav_world
from .drive_server import Session
from .jump_step import step_delta
from .step_env import DT


def trial(centre, mode, start=.32, depth=.04):
    height = .05 if mode=='step' else .015
    name = 'leapStep' if mode=='step' else 'leapLow'
    strip = nav_world.box('hurdle', centre, 0., depth/2, .82, height)
    with patch.dict(nav_world.CHALLENGES['nav_hub'],{name:[strip]}):
        world = nav_world.course('nav_hub', name)
        s = Session('nav_hub', world=world, challenge=name)
    p, rail = s.p, s.rail_geom
    d, wheels = p.d, set(p.w)
    record = s.sensors.record
    gap = [1.]*4
    over = [1.]*4
    lift = [None]*4
    touched = set()
    pitch = 0.
    streak = longest = 0

    def inspect(plant, action):
        nonlocal pitch, longest, streak
        record(plant,action)
        pitch = max(pitch,abs(math.degrees(p.pitch())))
        streak = 0 if d.ncon else streak+1
        longest = max(longest,streak)
        for a,b in d.contact.geom:
            if rail in (a,b):
                touched.add(b if a==rail else a)
        for i,w in enumerate(p.w):
            x,_,z = d.geom_xpos[w]
            dx = x-centre
            if abs(dx)>.26:
                continue
            # Vertical support function of a finite tilted cylinder.
            axis = abs(d.geom_xmat[w,8])
            radius, halfwidth = p.m.geom_size[w,:2]
            bottom = z-radius*math.sqrt(max(0.,1-axis*axis))-halfwidth*axis
            gap[i] = min(gap[i],mj.mj_geomDistance(p.m,d,w,rail,1.,None))
            if abs(dx)<=depth/2:
                over[i] = min(over[i],float(bottom-height))
            # Command applied after the servo FIFO plus physical lift.
            if bottom>.01 and lift[i] is None and action[4*i+2]<-.05:
                lift[i] = float(-dx-depth/2)

    s.sensors.record = inspect
    for i in range(360):
        s.command(dict(speed=start,skill='scan' if i<20 else mode),i*DT)
        s.step(i*DT)
        if s.terminal or s.crossing.phase in ('aborted','done'):
            break
    return dict(mode=mode, centre=centre, start=start, depth=depth,
                status=s.terminal or s.crossing.phase, end_x=float(d.qpos[0]),
                centre_error_m=getattr(s.crossing,'centre',0.)-centre,
                peak_pitch_deg=pitch, unsupported_s=longest*p.m.opt.timestep,
                wheel_hits=len(wheels&touched), body_hit=bool(touched-wheels),
                gap_m=gap, over_m=over, activation_m=lift)


def cases():
    for mode in ('roll','step'):
        for x in (2.32,2.5,2.68):
            for start in (.32,.80):
                yield trial(x,mode,start)


class StepTest(unittest.TestCase):
    def test_crossings(self):
        for r in cases():
            with self.subTest(x=r['centre'], speed=r['start'], mode=r['mode']):
                self.assertEqual(r['status'],'done')
                self.assertGreater(r['end_x'],r['centre']+.75)
                self.assertFalse(r['body_hit'])
                self.assertLess(r['peak_pitch_deg'],12.)
                self.assertLess(r['unsupported_s'],.04)
                if r['mode']=='roll':
                    self.assertEqual(r['wheel_hits'],4)
                    self.assertEqual(r['activation_m'],[None]*4)
                else:
                    self.assertEqual(r['wheel_hits'],0)
                    self.assertTrue(all(d is not None and d>0 for d in r['activation_m']))
                    self.assertTrue(all(0.<g<1. for g in r['gap_m']+r['over_m']))

    def test_policy(self):
        for dx,v in [(1.,.80), (-1.,.80), (.25,0.), (.20,-.1), (np.nan,.8), (.2,np.inf)]:
            np.testing.assert_array_equal(step_delta(dx,v),np.zeros(6))
        # Include interpolation between knots and zero-valued endpoints.
        module = Path(__file__).with_name('jump_step.js').resolve().as_uri()
        inputs = np.linspace(-.75,.75,1001).tolist()
        js = f"""import {{stepDelta}} from '{module}';
            import {{readFileSync}} from 'node:fs';
            console.log(JSON.stringify(JSON.parse(readFileSync(0)).map(d=>stepDelta(d,.80))));"""
        response = subprocess.check_output(['node','--input-type=module','-e',js],
                                           input=json.dumps(inputs),text=True)
        np.testing.assert_allclose(json.loads(response),[step_delta(x,.80) for x in inputs],
                                   rtol=0.,atol=1e-12)


if __name__=='__main__':
    if sys.argv[1:]==['--report']:
        for row in cases():
            print(json.dumps(row,allow_nan=False))
    else:
        unittest.main()
