"""Static MuJoCo camera test at the limits of Task A's stair parameter ranges."""
import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from d1_gpu_lab import assets
from .atec_bridge import Camera, K_TASK_A, T_BODY_CAMERA, Plant, Actor, US, VS, PUBLISHED
from task_a.tools.d1g2_taska_lift import TaskALift


def stairs(rise):
    # Four risers and 0.30 m treads. The top/bottom landing is extended.
    doc = ET.fromstring(assets.scene_xml(assets.TerrainConfig("step", step_height_m=.04)))
    world = doc.find('worldbody')
    world.remove(world.find("geom[@name='platform_0']"))
    world.find("geom[@name='floor']").set("pos","0 0 -1")
    for i in range(5):
        start = 2.5+(i-1)*.30 if i else -3.
        end = 2.5+i*.30 if i<4 else 8.
        z = i*rise
        ET.SubElement(world, 'geom', name=f'platform_{i}', type='box', group='0',
                      size=f'{(end-start)/2} 1.65 {(z+1)/2}',
                      pos=f'{(start+end)/2} 0 {(z-1)/2}')
    return Plant(mj.MjModel.from_xml_string(ET.tostring(doc,encoding='unicode')))


def scan(out):
    camera = Camera()
    out.mkdir(exist_ok=True,parents=True)
    actor = Actor(PUBLISHED/'p1-42.npz')
    proprio = np.zeros(81, np.float32)
    proprio[11] = -1.
    nominal = np.linspace(-.5,.5,23,dtype=np.float32)
    frame = np.zeros((480,640),np.float32)
    rows = []
    for rise_mm in (50,100,150,200,-50,-100,-150,-200):
        plant = stairs(rise_mm/1000.)
        for offset in (.85,1.,1.15,1.30,1.45,1.60):
            plant.reset(2.5-offset)
            rotation = plant.d.xmat[plant.b].reshape(3,3)
            origin = plant.d.xpos[plant.b]+rotation@T_BODY_CAMERA
            depth,_ = camera.capture(plant,origin,rotation)
            frame[np.ix_(VS,US)] = depth
            branch = TaskALift(K_TASK_A,30.,actor,'assist')
            confirmed = False
            for i in range(8):
                action,state = branch.step(i,proprio,[.6,0.,0.],nominal,frame if i%5==0 else None)
                if i==0:
                    survey = state['stairs']
                if state['confirmed'] and .034 <= state['height'] <= .046:
                    confirmed = True
                np.testing.assert_array_equal(action,nominal)
            detected = survey is not None
            height = round(survey['rise_m']*1000,2) if detected else None
            rows.append(dict(rise_mm=rise_mm,body_distance_m=offset,tread_m=.30,
                             visible_levels=survey['visible_levels'] if detected else '',
                             estimated_rise_mm=height,matched=int(detected and abs(height-rise_mm)<3),
                             false_4cm_track=int(confirmed)))
    with (out/'stairs.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for height in dict.fromkeys(r['rise_mm'] for r in rows):
        part = [r for r in rows if r['rise_mm']==height]
        print(height, [r['estimated_rise_mm'] for r in part], 'false 4cm tracks',sum(r['false_4cm_track'] for r in part))
    assert not any(r['false_4cm_track'] for r in rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    scan(parser.parse_args().out)
