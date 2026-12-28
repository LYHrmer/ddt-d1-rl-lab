"""Identical corridor physics with OEM visual geometry installed at compile time."""
from functools import lru_cache
import json
import xml.etree.ElementTree as ET
from .orbit_world import boxes,Course,box
from .visual_model import make_visual_model


@lru_cache(maxsize=1)
def _build(key):
    obstacles=json.loads(key)
    def terrain(doc):
        world=doc.find('worldbody')
        world.find("geom[@name='floor']").set('pos','0 0 -1')
        ET.SubElement(ET.SubElement(doc,'sensor'),'accelerometer',name='trunk_accel',site='trunk_imu')
        ET.SubElement(world,'geom',name='ground_0',type='box',group='0',pos='12 0 -.07',size='16 4 .07')
        for i,b in enumerate(obstacles):
            ET.SubElement(world,'geom',name='barrier_'+str(i),type='box',group='0',
                          pos='{x} {y} {z}'.format(**b),size='{hx} {hy} {hz}'.format(**b))
    model=make_visual_model(d435=True,terrain=terrain)
    assert int((model.geom_group==2).sum())>=36
    return model


def build(row):
    obstacles=boxes(row)
    scene=Course(_build(json.dumps(obstacles)),[(-4.,0.),(28.,0.)],[],True)
    scene.width=8.
    scene.boxes=obstacles
    scene.surfaces=[]
    scene.goal=row['sequence'][-1]['x']+2.95
    return scene
