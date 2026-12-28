"""Supplemental, separately seeded test of moving collision bodies. No retraining."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import hashlib,math,copy
import numpy as np
from .pulse_course import ET,boxes,Course,make_visual_model
from .pulse_eval import read,digest,ROOT,simulate,save
from . import pulse_trial
from .pulse_env import Session,apply_domain

MODES=('pulse','prior','tack')
SEED=510983


def samples():
    rng=np.random.default_rng(SEED)
    for i in range(18):
        x=round(rng.uniform(3.56,4.15),6)
        rail=dict(x=x,y=0.,h=.11,w=1.52,d=.04,block=0.)
        yield dict(name='moving'+str(i),sequence=[rail],speed=round(rng.uniform(1.98,2.21),6),
                   domain=dict(mass=rng.uniform(.96,1.04)),motion=[x,rng.uniform(.075,.17),
                   rng.uniform(1.4,2.3),rng.uniform(0.,math.tau)])


def position(spec,t):
    x,a,w,phase=spec
    return x+a*math.sin(w*t+phase)


def moving(row):
    obs=boxes(row)
    b=obs[0]
    spec=row['motion']
    def terrain(doc):
        world=doc.find('worldbody')
        world.find("geom[@name='floor']").set('pos','0 0 -1')
        ET.SubElement(ET.SubElement(doc,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
        ET.SubElement(world,'geom',name='ground_0',type='box',group='0',pos='12 0 -.07',size='16 4 .07')
        body=ET.SubElement(world,'body',name='sliding',mocap='true',pos=f"{position(spec,0)} 0 {b['z']}")
        ET.SubElement(body,'geom',name='barrier_0',type='box',group='0',size='{hx} {hy} {hz}'.format(**b))
    world=Course(make_visual_model(d435=True,terrain=terrain),[(-4.,0.),(28.,0.)],[],True)
    world.boxes=obs
    world.surfaces=[]
    world.goal=spec[0]+spec[1]+2.95
    world.width=8.
    s=Session('nav_hub',world=world,stair_policy='orbit')
    apply_domain(s.p,row['domain'])
    return s


class Sweep(pulse_trial.Audit):
    def __init__(self,s,row,detail):
        super().__init__(s,row,detail)
        self.spec=row['motion']
        self.rails=copy.deepcopy(self.rails)
        # Exclude the moving fixture itself from the list of robot links.
        self.parts=[k for k in self.parts if s.p.m.body_rootid[s.p.m.geom_bodyid[k]]==s.p.b]
        assert self.parts and all(g in self.parts for g in s.p.w)
        self.clock=0

    def record(self,p,action):
        self.rails[0]['x']=float(p.d.geom_xpos[self.ids[0],0])
        assert abs(self.rails[0]['x']-position(self.spec,self.clock*.002))<1.e-8
        super().record(p,action)
        self.clock+=1
        p.d.mocap_pos[0,0]=position(self.spec,self.clock*.002)


def evaluate(row,mode,trace=None):
    with patch.object(pulse_trial,'create',moving),patch.object(pulse_trial,'Audit',Sweep):
        return simulate(row,mode,trace)


def compare(row):
    return dict(scene=row,runs={k:evaluate(row,k) for k in MODES})


if __name__=='__main__':
    assert read('lock')==digest()
    stamp=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(compare,samples()))
    assert stamp==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save('moving.json',dict(lock=digest(),protocol=stamp,rows=rows))
    for k in MODES:
        print(k,sum(g['runs'][k]['passed'] for g in rows),sum(g['runs'][k]['fast'] for g in rows))
