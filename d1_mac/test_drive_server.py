"""Simulation boundaries, private sessions and actual D1 drive controls."""
import io
import json
import subprocess
import sys
from types import SimpleNamespace
import unittest
import numpy as np

from . import drive_server as drive


class DriveTests(unittest.TestCase):
    TOKEN = '0123456789abcdef'

    def test_drive_without_training_libraries(self):
        subprocess.run([sys.executable,'-c',"""
import sys
sys.modules['torch'] = sys.modules['stable_baselines3'] = None
from d1_mac.drive_ui import page
from d1_mac.drive_server import Session
s = Session('stairs_50')
s.command(dict(speed=.6),0.)
s.step(.01)
assert s.snapshot()['t'] > 0.
"""],check=True)

    def test_api_and_validation(self):
        sample = dict(session=self.TOKEN,speed=.6,turn=-1.,course='mixed_60')
        self.assertEqual(drive.validate(sample),(self.TOKEN,'mixed_60'))
        for change in (dict(speed=.9),dict(speed=float('nan')),dict(turn=True),
                       dict(turn=-1.1),dict(paused=0),dict(stop='false'),dict(reset=[]),
                       dict(course='invalid'),dict(session=''),dict(session=1)):
            with self.assertRaises(ValueError):
                drive.validate(sample|change)
        self.assertEqual(len(drive.config()['courses']),43)

    def test_support_speed_schedule(self):
        from .support_policy import Support
        from .tempo_audit import TEST_CLOCK, changes
        from .tempo_policy import Tempo, load
        import math
        for route,name,seed,speed in [('quad_52101','quad_cross',52101,.60),
                                      ('quad_52124','quad_split',52124,.66)]:
            s = drive.Session(route,use_range=False)
            self.assertIs(s.world, drive.world_for(name,seed))
            self.assertIs(type(s.quad),Support)
            offset = s.p.tick
            last = speed
            for when,other in changes(.66,.53,TEST_CLOCK):
                s.p.tick = offset+math.ceil(when/drive.DT)-1
                self.assertEqual(s._pace(speed,0.,0.),last)
                s.p.tick += 1
                last = other if route=='quad_52124' else speed
                self.assertEqual(s._pace(speed,0.,0.),last)
                self.assertEqual(s._pace(speed,0.,-.4),speed)
                self.assertEqual(s._pace(speed,.15,0.),speed)
                self.assertEqual(s._pace(.58,0.,0.),.58)
        self.assertIs(type(drive.Session('quad_cross',support=False).quad),Tempo)
        self.assertIs(type(drive.Session('quad_cross',tempo_weights=load()).quad),Tempo)

    def test_range_speed_schedule(self):
        import math
        from .range_policy import Range
        from .support_policy import Support,load
        from .support_audit import SHIFT_CLOCK
        from .range_audit import TEST_TIMES
        for route,name,seed,speed,other in [
                ('quad_52101_058','quad_cross',52101,.58,.58),
                ('quad_52101_062','quad_cross',52101,.62,.62),
                ('quad_52101_6075','quad_cross',52101,.6075,.6075),
                ('quad_52101_6175','quad_cross',52101,.6175,.6175),
                ('quad_52101_6325','quad_cross',52101,.6325,.6325),
                ('quad_56123_split','quad_split',56123,.64,.55),
                ('quad_54122_split','quad_split',54122,.65,.54),
                ('quad_54123_split','quad_split',54123,.65,.54),
                ('quad_54123_cross','quad_cross',54123,.54,.65)]:
            s = drive.Session(route)
            self.assertIs(s.world,drive.world_for(name,seed))
            self.assertIs(type(s.quad),Range)
            offset = s.p.tick
            clock = TEST_TIMES if route=='quad_56123_split' else SHIFT_CLOCK
            for i,t in enumerate(clock):
                s.p.tick = offset + math.ceil(t/drive.DT)-1
                self.assertEqual(s._pace(speed,0.,0.),other if i%2 else speed)
                s.p.tick += 1
                self.assertEqual(s._pace(speed,0.,0.),speed if i%2 else other)
                self.assertEqual(s._pace(speed,0.,-.4),speed)
                self.assertEqual(s._pace(speed,.15,0.),speed)
                self.assertEqual(s._pace(.59,0.,0.),.59)
        self.assertIs(type(drive.Session('quad_cross',support_weights=load()).quad),Support)

    def test_support_pitch_peak(self):
        s = drive.Session('quad_52124')
        self.assertTrue(all(90<v<150 for v in s.snapshot()['quad']['force']))
        s.command(dict(speed=.66),0.)
        peak = abs(s.snapshot()['pitch'])
        for i in range(200):
            s.step(0.)
            r = s.p.d.xmat[s.p.b]
            angle = np.degrees(np.arctan2(-r[6],np.hypot(r[0],r[3])))
            peak = max(peak,abs(angle))
            if (i+1)%25==0:
                self.assertAlmostEqual(s.snapshot()['quad']['peakPitch'],peak)

    def test_all_courses_load_and_emit_real_map(self):
        for name in drive.COURSES:
            with self.subTest(name=name):
                s = drive.Session(name)
                state = s.snapshot()
                self.assertEqual(state['status'],'ready')
                self.assertEqual(state['t'],0.)
                self.assertEqual(len(state['grid']),128*20)
                self.assertTrue(any(v is not None for v in state['grid']))
                self.assertIn(None,state['grid'])
                self.assertEqual(np.shape(state['poses']),(36,7))
                q = np.array(state['poses'])[:,3:]
                np.testing.assert_allclose(np.linalg.norm(q,axis=1),1.,atol=1e-6)
                json.dumps(state,allow_nan=False)

    def test_nav_map_and_collision(self):
        base = {'wall','pillar','desk','gate'}
        for name,xmin,xmax,width,kinds,contact in [
            ('nav',-3.,19.,14.,base,3.29),
            ('nav_hub',-6.,104.,70.,base|{'divider','shop'},5.43),
        ]:
            with self.subTest(name=name):
                s = drive.Session(name)
                state = s.snapshot()
                self.assertIsNone(state['goal'])
                self.assertEqual(state['profile'],[(xmin,0.),(xmax,0.)])
                self.assertEqual(state['width'],width)
                self.assertEqual(set(b['kind'] for b in state['boxes']),kinds)
                # The map and physics must agree on both floor and furniture.
                tiles = s.world.floor_tiles
                if name=='nav_hub':
                    self.assertEqual(tiles[0],(27.,0.,33.,21.))  # Original core slab.
                self.assertEqual(sum(4*hx*hy for _,_,hx,hy in tiles),(xmax-xmin)*width)
                for i,(x,y,hx,hy) in enumerate(tiles):
                    floor = s.world.model.geom(f'ground_{i}')
                    np.testing.assert_allclose(floor.pos,[x,y,-.07])
                    np.testing.assert_allclose(floor.size,[hx,hy,.07])
                    self.assertTrue(xmin<=x-hx<x+hx<=xmax and abs(y)+hy<=width/2)
                    for u,v,hu,hv in tiles[:i]:
                        self.assertTrue(abs(x-u)>=hx+hu or abs(y-v)>=hy+hv)
                for i,box in enumerate(state['boxes']):
                    geom = s.world.model.geom(f'barrier_{i}')
                    self.assertIn(geom.id,s.sensors.barriers)
                    np.testing.assert_allclose(geom.pos,[box[k] for k in ('x','y','z')])
                    np.testing.assert_allclose(geom.size,[box[k] for k in ('hx','hy','hz')])
                # Straight driving hits the desk or divider without guidance.
                s.command(dict(speed=.8),0.)
                for _ in range(420):
                    s.step(0.)
                    if s.terminal:
                        break
                self.assertEqual(s.terminal,'collision')
                self.assertAlmostEqual(s.p.d.qpos[0],contact,delta=.15)
                self.assertEqual(s.request,(0.,0.,0.))

    def test_hub_clearance_and_connectivity(self):
        boxes = drive.world_for('nav_hub').boxes
        # Independent flood fill, with vehicle clearance and no diagonal cuts.
        x,y = np.meshgrid(np.arange(-6.,104.125,.125),np.arange(-35.,35.125,.125),sparse=True)
        clearance = np.full((y.size,x.size),np.inf)
        for b in boxes:
            dx = np.maximum(0.,np.abs(x-b['x'])-b['hx'])
            dy = np.maximum(0.,np.abs(y-b['y'])-b['hy'])
            np.minimum(clearance,dx*dx+dy*dy,out=clearance)
        for u,v in [(0,0),(55,0),(51,16),(43,-16),(24,8),(12,-9),
                    (14,29),(34,-28),(72,2),(94,26),(91,-25)]:
            self.assertGreaterEqual(clearance[(v+35)*8,(u+6)*8],2.**2)
        free = clearance>.62**2
        self.assertFalse(free[[0,-1],:].any() or free[:,[0,-1]].any())
        start = (35*8,6*8)
        stack = [start]
        free[start] = False
        while stack:
            i,j = stack.pop()
            for n in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):
                if free[n]:
                    free[n] = False
                    stack.append(n)
        self.assertFalse(free.any(),'Isolated free space in the hub')

    def test_hub_surface_crossings(self):
        surfaces = drive.Session('nav_hub').snapshot()['surfaces']
        self.assertEqual(len(surfaces),14)
        self.assertEqual({s['kind'] for s in surfaces},
                         {'ramp','hump','threshold','curb','cable','pavers','tactile'})
        first = 0
        for surface in surfaces:
            for side in (1,-1):
                with self.subTest(kind=surface['kind'],x=surface['x'],side=side):
                    self._cross_surface(surface,first,side)
            first += len(surface['parts'])

    def _cross_surface(self,surface,first,side):
        s = drive.Session('nav_hub')
        p = s.p
        ids = set()
        for i,part in enumerate(surface['parts'],first):
            geom = p.m.geom(f'terrain_{i}')
            self.assertNotIn(geom.id,s.sensors.barriers)
            for field in ('pos','size','quat'):
                np.testing.assert_allclose(getattr(geom,field),part[field])
            ids.add(geom.id)
        # Initialise a fresh trial either side of each door. After this only
        # the ordinary vector policy and MuJoCo advance the pose.
        x,y,hx = surface['x'],surface['y'],surface['hx']
        p.d.qpos[:2] = x-side*(hx+.96),y
        if side<0:
            w,a,b,c = p.d.qpos[3:7]
            p.d.qpos[3:7] = -c,-b,a,w
            p.d.qvel[:2] *= -1
            s.sensors.velocity *= -1
        drive.mj.mj_forward(p.m,p.d)
        observed = contact = False
        for k in range(650):
            s.command({'speed':.48},k*drive.DT)
            s.step(k*drive.DT)
            observed = observed or not ids.isdisjoint(s.sensors.camera.hits)
            contact = contact or not ids.isdisjoint(p.d.contact.geom.reshape(-1))
            self.assertIsNone(s.terminal)
            if side*(p.d.qpos[0]-x)>hx+.75:
                break
        else:
            self.fail('Timed out at door')
        self.assertTrue(observed,'No D435 ray hit the floor treatment')
        self.assertTrue(contact,'No physical contact with the floor treatment')

    def test_hub_extends_beyond_small_hall(self):
        s = drive.Session('nav_hub')
        s.command(dict(speed=-.4),0.)
        for _ in range(450):
            s.step(0.)
        self.assertTrue(s.vector_mode)
        self.assertLess(s.snapshot()['x'],-3.)
        self.assertIsNone(s.terminal)

    def test_nav_heading_stop_and_resume(self):
        s = drive.Session('nav')
        def run(n,**cmd):
            s.command(cmd,0.)
            for _ in range(n):
                s.step(0.)
            self.assertIsNone(s.terminal)
            self.assertTrue(s.vector_mode)
            return s.snapshot()
        turn = run(135,yaw_rate=.65)
        self.assertGreater(turn['yaw'],85.)
        self.assertLess(np.hypot(turn['x'],turn['y']),.15)
        rolling = run(200,speed=.68)
        self.assertGreater(rolling['y'],2.)
        self.assertLess(rolling['x'],0.)
        stopped = run(55,stop=True)
        self.assertEqual(stopped['status'],'stopped')
        self.assertLess(abs(stopped['speed']),.03)
        resumed = run(110,speed=.55)
        self.assertGreater(resumed['y'],stopped['y']+.85)
        self.assertAlmostEqual(resumed['yaw'],stopped['yaw'],delta=3.)

    def test_climb_from_manual_command(self):
        s = drive.Session('stairs_50')
        s.command(dict(speed=.60),0.)
        lifts = np.zeros(2,dtype=bool)
        for _ in range(395):
            s.step(.01)
            lifts |= s.p.last[1::3]<-.05
        r = s.snapshot()
        self.assertEqual(r['status'],'driving')
        self.assertGreater(r['x'],4.)
        self.assertGreater(r['z'],.62)
        self.assertAlmostEqual(r['speed'],.6,delta=.05)
        self.assertTrue(lifts.all())

    def test_signed_steering_and_reverse(self):
        for direction in (1.,-1.):
            s = drive.Session('flat')
            s.command(dict(speed=.6,turn=direction),0.)
            for _ in range(90):
                s.step(0.)
            r = s.snapshot()
            self.assertGreater(direction*r['yaw'],20.)
            self.assertGreater(direction*r['y'],.04)
            self.assertIsNone(s.terminal)
            self.assertLessEqual(np.abs(s.p.io.last_clipped).max(),1.)
        s = drive.Session('flat')
        s.command(dict(speed=-.35),0.)
        for _ in range(75):
            s.step(0.)
        self.assertLess(s.snapshot()['x'],-.3)
        self.assertLess(s.snapshot()['speed'],-.3)

    def test_brake_pause_and_heartbeat(self):
        s = drive.Session('flat')
        s.command(dict(speed=.7),0.)
        for _ in range(75):
            s.step(.01)
        x = s.p.d.qpos.copy()
        s.command(dict(paused=True,speed=.7),1.)
        s.step(2.)
        np.testing.assert_array_equal(s.p.d.qpos,x)
        self.assertEqual(s.snapshot()['status'],'paused')
        s.command(dict(speed=.7,stop=True),2.)
        self.assertEqual(s.target,0.)
        for _ in range(60):
            s.step(2.01)
        self.assertLess(abs(s.snapshot()['speed']),.03)
        s.command(dict(speed=.6),3.)
        for _ in range(60):
            s.step(3.)
        self.assertGreater(s.snapshot()['speed'],.45)
        for _ in range(65):
            s.step(3.+drive.TIMEOUT+.01)
        self.assertLess(abs(s.snapshot()['speed']),.03)
        self.assertEqual(s.snapshot()['status'],'stopped')

    def test_session_isolation_reset_and_limits(self):
        hub = drive.Hub(drive.WEIGHTS,max_sessions=2)
        first = dict(session=self.TOKEN,speed=.6,course='flat')
        second = dict(first,session='b'*16,speed=0.)
        hub.dispatch(first)
        hub.dispatch(second)
        with self.assertRaises(drive.Full):
            hub.dispatch(dict(first,session='c'*16))
        a,b = (hub.sessions[x['session']] for x in (first,second))
        self.assertIsNot(a.p.d,b.p.d)
        self.assertIsNot(a.driver.map,b.driver.map)
        for _ in range(6):
            a.step(a.last_input)
        self.assertEqual(hub.dispatch(second)['t'],0.)
        self.assertGreater(hub.dispatch(first)['t'],0.)
        self.assertEqual(hub.dispatch(dict(first,reset=True))['t'],0.)
        self.assertEqual(hub.dispatch(dict(first,course='slope'))['course'],'slope')

    def test_http_without_network_access(self):
        class Socket:
            def __init__(self,request):
                self.raw,self.out = io.BytesIO(request),io.BytesIO()

            def makefile(self,*args):
                return self.raw

            def settimeout(self,value):
                pass

            def sendall(self,data):
                self.out.write(data)

        server = SimpleNamespace(page=b'D1',hub=drive.Hub(drive.WEIGHTS))

        def request(method,path,body=b'',mime='application/json'):
            headers = f'{method} {path} HTTP/1.0\r\nContent-Length: {len(body)}\r\nContent-Type: {mime}\r\n\r\n'
            sock = Socket(headers.encode()+body)
            drive.Handler(sock,('127.0.0.1',0),server)
            return sock.out.getvalue().split(b'\r\n\r\n',1)

        self.assertEqual(request('GET','/')[1],b'D1')
        self.assertTrue(json.loads(request('GET','/healthz')[1])['ok'])
        self.assertIn(b'404',request('GET','/other')[0])
        self.assertIn(b'415',request('POST','/api/drive',b'{}','text/plain')[0])
        self.assertIn(b'400',request('POST','/api/drive',b'bad request')[0])
        self.assertIn(b'400',request('POST','/api/drive',b'X'*1025)[0])
        cmd = dict(session=self.TOKEN,course='stairs_50',speed=.5)
        headers,response = request('POST','/api/drive',json.dumps(cmd).encode())
        self.assertIn(b'200',headers)
        self.assertEqual(json.loads(response)['target'],.5)


if __name__=='__main__':
    unittest.main()
