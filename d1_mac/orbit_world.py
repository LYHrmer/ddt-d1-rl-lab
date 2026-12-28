"""A seeded, continuous corridor. Only scoring and rendering see these layouts."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from .step_env import assets
from .mixed_scene import Course
from .d435 import install
from .nav_world import box

SEEDS={'train':147081,'pair':219830,'hard':721072,'dev':830040,'test':906127,'novel':761853}
BANDS=((.012,.029),(.030,.060),(.060,.093),(.094,.116),(.122,.196),
       (.042,.115),(.033,.115),(.025,.108))


def generate(stage,n):
    rng=np.random.default_rng(SEEDS[stage])
    for i in range(n):
        k={'train':1,'hard':1,'pair':2,'dev':2,'test':3,'novel':3}[stage]
        x=rng.uniform(2.32,2.78)
        types=[i%8] if k==1 else rng.choice(8,k,replace=False).tolist()
        if stage=='novel':
            types[1]=rng.integers(8)
        sequence=[]
        for tag in types:
            h=rng.uniform(*BANDS[tag])
            d=rng.uniform(.023,.065)
            if tag==5:
                d=rng.uniform(.17,.36)
            elif tag==7:
                d=rng.uniform(.065,.16)
            if stage=='hard':
                h=rng.uniform(.069,.135) if i%3 else rng.uniform(.103,.116)
                d=rng.uniform(.076,.186) if i%3 else rng.uniform(.028,.058)
            span=rng.uniform(1.02,1.72)
            if stage=='novel':
                span=rng.uniform(.87,1.0) if rng.random()<.5 else rng.uniform(1.73,1.88)
            sequence.append(dict(x=round(x,5),h=round(h,5),d=round(d,5),w=round(span,5),
                                 y=round(rng.uniform(-.06,.06),5),
                                 block=round(rng.uniform(.60,.91),4) if tag==6 and stage!='hard' else 0.))
            x+=rng.uniform(6.2,7.35) if stage!='novel' else rng.uniform(5.85,6.2)
        spread=.08 if stage=='hard' else .022 if stage!='novel' else .04
        yield dict(name=stage+str(i),sequence=sequence,speed=round(rng.uniform(.30 if stage=='hard' else .41,.8),4),
                   domain=dict(mass=1.+rng.uniform(-spread,spread),inertia=1.+rng.uniform(-spread,spread),
                               damping=1.+rng.uniform(-spread,spread)))


def boxes(row):
    out=[]
    for a in row['sequence']:
        out.append(box('hurdle',a['x'],a['y'],a['d']/2,a['w']/2,a['h']))
        if a['block']:
            out.append(box('hurdle',a['x']+a['block'],a['y'],.080,a['w']/2,.31))
    return out+row.get("wings",[])


def build(row):
    doc=ET.fromstring(assets.scene_xml('flat'))
    world=doc.find('worldbody')
    world.find("geom[@name='floor']").set('pos','0 0 -1')
    ET.SubElement(ET.SubElement(doc,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
    ET.SubElement(world,'geom',name='ground_0',type='box',group='0',pos='12 0 -.07',size='16 4 .07')
    obstacles=boxes(row)
    for i,b in enumerate(obstacles):
        ET.SubElement(world,'geom',name='barrier_'+str(i),type='box',group='0',
                      pos='{x} {y} {z}'.format(**b),size='{hx} {hy} {hz}'.format(**b))
    install(doc)
    scene=Course(mj.MjModel.from_xml_string(ET.tostring(doc,encoding='unicode')),
                 [(-4.,0.),(28.,0.)],[],True)
    scene.width=8.
    scene.boxes=obstacles
    scene.surfaces=[]
    scene.goal=row['sequence'][-1]['x']+2.95
    return scene
