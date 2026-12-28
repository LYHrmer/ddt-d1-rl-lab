"""Three disjoint streams. Terrain is only for the plant, scorer and renderer."""
import numpy as np
from .sail_world import Course,boxes,make_visual_model,ET
from .nav_world import _panel
from functools import lru_cache
import json

SEED={'train':247381,'dev':448677,'test':983511,'stress':697722}


def courses(split,n):
    rng=np.random.default_rng(SEED[split])
    def u(a,b):
        return round(float(rng.uniform(a,b)),6)
    for i in range(n):
        kind=i%3
        stress=split=='stress'
        spread=.09 if stress else .06
        x=u(3.48,4.22)
        speed=u(1.94,2.235) if not stress else (u(1.86,1.94) if i%2 else u(2.235,2.31))
        seq=[]
        surfaces=[]
        impulses=[]
        for j in range((1,3,4)[kind]):
            h=u(.060,.127) if not stress else u(.085,.129)
            if j==0 and kind==0:
                h=.11
            seq.append(dict(x=round(x,5),y=u(-.045,.045),w=u(1.35,1.88),block=0.,h=h,
                            d=u(.03,.125) if not stress else u(.106,.165)))
            if kind and (i+j)%3!=0:
                # Fixed spatial patches of external wrench. No policy sees these.
                sign=rng.choice([-1.,1.])
                strength=u(.75,1.2) if not stress else u(1.20,1.50)
                impulses.append([round(x+u(-.14,.17),5),u(-60,60),u(-6,6)*strength,float(sign)*u(8,18)*strength])
            if kind==2 and j<3:
                mid=x+u(1.88,2.02)
                h=u(.009,.026) if not stress else u(.026,.036)
                y=.21*(-1 if (i+j)%2 else 1)
                steps=[(-.24,0.),(-.052,h),(.052,h),(.24,0.)]
                parts=[_panel(mid+a,b,mid+c,d,y,.155) for (a,b),(c,d) in zip(steps,steps[1:])]
                surfaces.append(dict(kind='hump',x=mid,y=y,hx=.24,hy=.155,parts=parts))
            x+=u(3.37,4.42) if kind!=2 else u(4.19,4.9)
        dom={k:u(1-spread,1+spread) for k in ('mass','inertia','damping')}
        dom['mu']=u(.63,1.14) if not stress else u(.49,.73)
        yield dict(name=split+str(i),sequence=seq,speed=speed,domain=dom,surfaces=surfaces,impulses=impulses)


@lru_cache(maxsize=1)
def model(key):
    obs,surfaces=json.loads(key)
    def terrain(doc):
        world=doc.find('worldbody')
        world.find("geom[@name='floor']").set('pos','0 0 -1')
        ET.SubElement(ET.SubElement(doc,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
        ET.SubElement(world,'geom',name='ground_0',type='box',group='0',pos='12 0 -.07',size='16 4 .07')
        for i,b in enumerate(obs):
            ET.SubElement(world,'geom',name='barrier_'+str(i),type='box',group='0',
                          pos='{x} {y} {z}'.format(**b),size='{hx} {hy} {hz}'.format(**b))
        for i,p in enumerate(p for surface in surfaces for p in surface['parts']):
            ET.SubElement(world,'geom',name='terrain_'+str(i),type='box',group='0',
                          **{k:' '.join(map(str,v)) for k,v in p.items()})
    m=make_visual_model(d435=True,terrain=terrain)
    assert (m.geom_group==2).sum()>=36
    return m


def build(row):
    obs=boxes(row)
    surface=row.get('surfaces',[])
    world=Course(model(json.dumps([obs,surface])),[(-4.,0.),(28.,0.)],[],True)
    world.width=8.
    world.boxes=obs
    world.surfaces=surface
    world.goal=row['sequence'][-1]['x']+2.95
    return world
