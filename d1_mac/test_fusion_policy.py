"""Check the information boundary and the controls actually served to a driver."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .atec_bridge import T_BODY_CAMERA
from .drive_server import Session, TIMEOUT, validate
from .elevation import PREVIEW_COLS, RAYS
from .fusion_policy import Fusion, INITIAL, KEYS, load, save


class FusionPolicyTests(unittest.TestCase):
    def test_camera_only_reacts_to_observed_returns(self):
        # An optical plane 1.8 m from the trunk, on either side of the image.
        for side in (-1,1):
            policy=Fusion()
            z=np.full(RAYS.shape[:2],np.inf)
            idle=policy.step(z,np.eye(3),(0.,0.),2.2)
            self.assertEqual((idle['stage'],idle['vx']),('cruise',2.2))
            i=PREVIEW_COLS[0 if side==1 else -1]
            z[:,i]=(1.8-T_BODY_CAMERA[0])/RAYS[:,i,0]
            cmd=policy.step(z,np.eye(3),(0.,0.),2.2)
            self.assertEqual(cmd['stage'],'avoid')
            self.assertLess(cmd['vx'],2.2)
            self.assertLess(cmd['vy']*side,0.)
            self.assertLess(cmd['yaw_rate']*side,0.)
            cmd=policy.step(None,np.eye(3),(1.,0.),2.2)
            self.assertTrue(cmd['detected'])
            self.assertEqual(len(policy.tracks),1)

    def test_low_relief_uses_terrain_then_recovers(self):
        p=Fusion()
        dx,_,dz=RAYS.transpose(2,0,1)
        z=np.zeros_like(dx)
        np.divide(np.where(dx>np.median(dx),-.38,-.43)-T_BODY_CAMERA[2],dz,
                  out=z,where=dz<-.1)
        cmd=p.step(z,np.eye(3),(0.,0.),2.2)
        self.assertFalse(cmd['detected'])
        self.assertEqual(cmd['stage'],'terrain')
        self.assertLess(cmd['vx'],.8)
        for _ in range(105):
            cmd=p.step(None,np.eye(3),(1.,0.),2.2)
        self.assertEqual(cmd['stage'],'cruise')

    def test_four_risers_are_not_one_wall(self):
        # Actual D435 views on the ramp, where the top of a 32 cm flight
        # appears high enough to look like a barrier.
        from .fusion_world import course
        s=Session('fusion',world=course(27022,rise=.08))
        seen=set()
        for i in range(1250):
            now=.02*i
            s.command(dict(speed=2.2),now)
            s.step(now)
            stage=s.obstacle.last['stage']
            seen.add(stage)
            if s.p.d.qpos[0]>13.:
                self.assertFalse(s.obstacle.last['detected'])
            if s.terminal:
                break
        self.assertTrue({'cruise','avoid','align','terrain'}<=seen)
        self.assertEqual(s.terminal,'finish')
        self.assertGreaterEqual(s.p.d.qpos[0],16.35)

    def test_policy_file(self):
        with TemporaryDirectory() as folder:
            path=Path(folder)/'policy.json'
            save(path,INITIAL)
            self.assertEqual(load(path),INITIAL)
            record=json.loads(path.read_text())
            record['parameters'][KEYS[0]]=-1
            bad=path.with_name('invalid.json')
            bad.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                load(bad)

    def test_hold_override_and_stale_command(self):
        packet=dict(speed=2.2,course='fusion',session='a'*16)
        validate(packet)
        with self.assertRaises(ValueError):
            validate(dict(packet,speed=2.21))
        s=Session('fusion')
        for i in range(220):
            now=i*.02
            s.command(packet,now)
            s.step(now)
            if s.obstacle.last['stage']=='avoid':
                break
        s.command(packet,now+.005)
        state=s.snapshot()
        json.dumps(state,allow_nan=False)
        self.assertEqual(state['stage'],'avoid')
        self.assertEqual(state['target'],s.obstacle.last['vx'])
        self.assertLess(state['target'],2.2)
        self.assertNotEqual(state['vy'],0.)
        s.command(dict(packet,vy=.15),now+.02)
        s.step(now+.02)
        self.assertEqual(s.target,.8)
        self.assertEqual(s.vy,.15)
        self.assertFalse(s.snapshot()['avoiding'])
        for i in range(100):
            s.step(now+.03+TIMEOUT+i*.02)
        self.assertEqual(s.request,(0.,0.,0.))
        self.assertEqual(s.target,0.)
        self.assertLess(abs(s.snapshot()['speed']),.08)
