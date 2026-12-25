"""Static concourses for point navigation. All dimensions are in metres."""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
from d1_gpu_lab import assets

from .d435 import install
from . import nav_carts, nav_people
from .mixed_scene import Course
from .jump_lanes import lanes


COURSES = {'nav':'站厅 · 点选导航', 'nav_hub':'枢纽 · 多区换乘'}


# Each opening is the free Y interval in one north-south wall. Keep the
# collision wall and its walkable floor treatment tied to the same spans.
HUB_DOORS = {
    6.: [(-17.5,-13.5,'ramp'),(-10.1,-6.1,'threshold'),(3.9,8.4,'tactile'),(13.4,17.5,'cable')],
    18.: [(-14.5,-10.5,'cable'),(-2.5,2.,'ramp'),(9.5,14.5,'pavers')],
    31.: [(-18.,-13.,'tactile'),(-8.,-4.,'curb'),(4.,8.5,'hump'),(14.,18.,'pavers')],
    47.: [(-12.,-7.5,'threshold'),(-2.4,2.4,'curb'),(8.,12.4,'hump')],
}


def box(kind, x, y, hx, hy, height):
    return dict(kind=kind, x=x, y=y, z=height/2, hx=hx, hy=hy, hz=height/2)


def _challenges(x, pair):
    scenes = {k:[box('temporary', x, y, .24, .27, .85)]
              for k,y in (('left',.19), ('right',-.19), ('center',0.))}
    scenes['pair'] = [box('temporary', a, b, .24, .27, .85) for a,b in pair]
    return scenes


def link_hall(name):
    """Two surveyed crossings in the hub's southern transfer corridor."""
    objects = []
    for x, height, spans in (
        (2.5, .015 if name=='linkRoll' else .05, [(-11.6,-9.02),(-6.98,-4.85)]),
        (11.8, .11, [(-11.25,-9.02),(-6.98,-5.7)]),
    ):
        objects.append(box('hurdle',x,-8.,.02,.82,height))
        objects.extend(box('divider',x,(lo+hi)/2,.12,(hi-lo)/2,1.1) for lo,hi in spans)
    if name in ('linkChain','linkRoll'):
        # Close the diagonal shortcut next to the information desk.
        objects.append(box('divider',4.35,-4.5,1.53,.12,1.1))
        objects.append(box('divider',8.,.3,.12,6.,1.1))
    if name=='linkRisk':
        # There is still a ground path around the ends of the partitions.
        objects.append(box('gate',12.92,-7.08,.52,.16,1.05))
    if name=='linkBlock':
        # Not on the static map. The camera must veto this landing.
        objects.append(box('temporary',12.55,-8.,.12,.55,.36))
    return objects


# A separate layer of physical obstacles. The planner's static map is unchanged.
# Holdouts were frozen before evaluation, with stratified X and random extents.
CHALLENGES = {
    'nav': _challenges(1.6, [(-.12,2.1),(-.78,4.2)]),
    'nav_hub': _challenges(2.6, [(-.48,2.75),(-1.72,5.90)]),
}
CHALLENGES['nav_hub'].update({
    **{name:link_hall(name) for name in ('linkHub','linkRisk','linkBlock','linkChain','linkRoll')},
    **dict(lanes()),
    # A surveyed low rail in a closed test lane. It remains a fatal collider.
    'jump': [box('hurdle', 2.50, 0., .020, .82, .050)],
    'hold1': [box('temporary', 2.215,  .081, .346, .321, .925)],
    'hold2': [box('temporary', 2.351, -.378, .194, .219, .764)],
    'hold3': [box('temporary', 2.415,  .364, .366, .357, .793)],
    'hold4': [box('temporary', 2.643, -.180, .237, .309, .781)],
    'hold5': [box('temporary', 2.764,  .198, .199, .291, .906)],
    'hold6': [box('temporary', 2.990, -.057, .281, .224, .931)],
})


def check_challenge(name, challenge):
    if name=='nav_hub' and challenge in nav_carts.DYNAMIC+nav_people.MODES:
        return
    if challenge!='off' and (not isinstance(challenge,str) or challenge not in CHALLENGES.get(name,{})):
        raise ValueError('未知的临时障碍场景')


def layout():
    """Single source for the planning map, visual scene and collision boxes."""
    boxes = [box('wall', 8., y, 11., .08, .65) for y in (-6.92, 6.92)]
    boxes += [box('wall', x, 0., .08, 6.84, .65) for x in (-2.92, 18.92)]
    boxes += [box('pillar', x, y, .42, .42, 2.4)
              for x in (1.1, 6.8, 14.3) for y in (-4., 4.)]
    boxes.append(box('desk', 5., 0., 1.3, 1., 1.05))
    boxes += [box('gate', 10., y, .65, .26, .95) for y in (-5.4, -1.75, 1.75, 5.4)]
    return boxes


def _annex():
    """Connect the core to the galleries and bus terminal through wide doors."""
    boxes = []

    def horizontal(y,spans):
        boxes.extend(box('divider',(a+b)/2,y,(b-a)/2,.08,1.55) for a,b in spans)

    def vertical(x,spans):
        boxes.extend(box('divider',x,(a+b)/2,.08,(b-a)/2,1.55) for a,b in spans)

    # The previous north, south and east boundaries now have through routes.
    # Retain the junctions of the four original partition walls.
    terminal = [(56.,64.),(72.,79.4),(86.8,90.3),(98.5,103.84)]
    horizontal(20.92,[(-5.84,-3.6),(3.6,10.6),(16.4,21.8),(28.8,35.),(44.,50.3),*terminal])
    horizontal(-20.92,[(-5.84,-3.6),(3.6,8.8),(16.4,22.5),(29.5,33.),(40.,49.8),*terminal])
    vertical(59.92,[(-20.84,-17.),(-11.,-6.),(-1.,3.),(8.5,12.8),(18.1,20.84)])

    # A pair of continuous galleries link every hall, allowing a detour
    # around any of the original fourteen floor transitions.
    horizontal(26.8,[(18.,26.6)])
    horizontal(-26.2,[(6.,14.)])
    boxes += [box('pillar',x,y,.55,.55,2.8) for x,ys in (
        (-2.4,(-26.,26.)),(2.,(-26.,26.)),(32.25,(25.4,30.4)),
        (30.,(-25.,-31.5)),(38.,(-25.,-31.5)),(56.,(-28.5,29.))) for y in ys]
    boxes += [box('shop',x,y,hx,hy,2.15) for x,y,hx,hy in (
        (6.5,29.75,2.25,1.2),(39.5,27.9,3.5,1.6),
        (10.1,-31.1,2.,1.15),(21.6,-28.5,3.,2.),(44.,-26.1,2.,1.75))]
    boxes += [box('desk',x,y,1.3,.8,1.05) for x,y in ((22.,31.25),(43.,-31.5))]
    boxes += [box('gate',x,y,.74,.26,.95) for x,ys in (
        (47.5,(24.6,28.1,31.6)),(51.5,(-25.,-28.5,-32.))) for y in ys]

    # Eastern interchange, staggered ticket bays and connecting passages.
    vertical(77.,[(-20.84,-16.8),(-11.8,-7.5),(-1.,6.),(12.4,20.84)])
    vertical(89.,[(-20.84,-14.5),(-9.5,-3.),(3.,9.),(14.5,20.84)])
    horizontal(-16.95,[(77.08,82.5)])
    horizontal(-5.,[(83.2,88.92)])
    horizontal(4.,[(77.08,82.)])
    horizontal(7.5,[(85.4,88.92)])
    boxes += [box('gate',65.,y,.74,.26,.95) for y in (-5.5,-1.5,2.5,6.5)]
    boxes += [box('shop',x,side*y,hx,hy,2.15) for side in (-1,1) for x,y,hx,hy in (
        (65.,14.,1.4,2.4),(71.5,14.,1.4,2.4),(94.,16.,1.25,1.7),(99.,8.8,1.6,1.65))]
    boxes += [box('desk',x,y,1.3,.8,1.05) for x,y in ((71.,-4.),(95.,-4.),(95.,4.))]
    boxes += [box('pillar',x,y,.55,.55,2.8) for x,ys in (
        (82.,(12.,17.)),(83.,(-9.5,-.5)),(100.,(-16.,0.,16.))) for y in ys]

    # Opposite boarding bays. The open aisle at the end of each row forms
    # a second path between the terminal and the core.
    for side in (-1,1):
        vertical(76.,[(24.,30.)] if side>0 else [(-30.,-24.)])
        boxes += [box('shop',x,side*28.,hx,hy,2.15)
                  for x,hx,hy in ((65.5,2.,2.1),(83.,2.4,1.5))]
        boxes += [box('pillar',x,side*y,.55,.55,2.8)
                  for x,y in ((71.,25.),(71.,31.),(89.5,31.),(99.,25.),(99.,31.))]
        boxes.append(box('desk',94.5,side*30.7,1.3,.8,1.05))
    return boxes


def hub_layout():
    """Original five halls, outer galleries and the eastern terminal."""
    boxes = [box('wall', 49., y, 55., .08, .85) for y in (-34.92, 34.92)]
    boxes += [box('wall', x, 0., .08, 34.84, .85) for x in (-5.92, 103.92)]
    for x,doors in HUB_DOORS.items():
        a = -20.84
        for b,end,_ in doors:
            boxes.append(box('divider', x, (a+b)/2, .16, (b-a)/2, 1.55))
            a = end
        boxes.append(box('divider', x, (a+20.84)/2, .16, (20.84-a)/2, 1.55))
    # Return walls form offset passages and alcoves in the transfer hall.
    boxes += [box('divider', (a+b)/2, y, (b-a)/2, .16, 1.55) for a,b,y in (
        (6.16,10.5,17.8), (18.16,24.,-10.3), (24.8,30.84,-3.8),
        (18.16,24.,3.5), (25.8,30.84,13.4), (31.16,35.7,-3.8),
        (41.2,46.84,13.5), (47.16,51.5,-12.3))]
    boxes += [box('pillar', x, y, .55, .55, 2.8) for x,ys in (
        (-2.4,(-17.,-9.5,9.5,17.)), (2.,(-17.,-9.5,9.5,17.)),
        (10.,(-4.5,)), (14.,(-4.5,5.8)), (21.5,(-16.7,-7.,-2.,12.,17.)),
        (26.6,(17.,)), (35.3,(-16.6,16.6)), (42.,(16.9,)),
        (56.,(-17.4,-5.8,5.8,17.4))) for y in ys]
    boxes += [box('shop', x, y, hx, hy, 2.15) for x,y,hx,hy in (
        (10.,11.2,1.15,2.1), (14.25,15.8,1.,1.), (11.9,-14.4,2.4,1.3),
        (36.,-10.8,1.65,2.25), (36.,9.4,1.65,2.25),
        (42.,-6.1,1.6,1.9), (42.,8.3,1.6,1.9),
        (55.6,-11.2,1.4,1.6), (55.6,11.2,1.3,1.6))]
    boxes += [box('desk', x, y, 1.3, .8, 1.05)
              for x,y in ((1.4,-4.),(1.4,4.),(12.,1.4),(38.,1.),(51.,-16.5))]
    boxes += [box('gate', x, y, .74, .26, .95) for x,ys in (
        (27.5,(-16.7,-13.2,-9.7,.1,4.,8.)), (51.,(-6.5,-2.6,1.3,5.2,9.1)))
        for y in ys]
    boxes.extend(_annex())
    return boxes


def _panel(x0, z0, x1, z1, y, hy):
    """Make a static box whose upper face joins the two profile samples."""
    angle = -math.atan2(z1-z0, x1-x0)
    hz = .02
    # Offset along the surface normal so adjacent top edges meet exactly.
    return dict(pos=[(x0+x1)/2-hz*math.sin(angle), y, (z0+z1)/2-hz*math.cos(angle)],
                size=[math.hypot(x1-x0,z1-z0)/2, hy, hz],
                quat=[math.cos(angle/2), 0., math.sin(angle/2), 0.])


def hub_surfaces():
    """One passable floor treatment at each of the fourteen openings."""
    profiles = {
        'threshold': [(-.12,.012),(.12,.012)],
        'ramp': [(-1.45,0.),(-.35,.025),(.35,.025),(1.45,0.)],
        'hump': [(-.38,0.),(-.13,.018),(0.,.022),(.13,.018),(.38,0.)],
        'curb': [(-.56,0.),(-.12,.018),(.38,.018),(.56,.009)],
        'cable': [(-.18,0.),(-.075,.017),(.075,.017),(.18,0.)],
    }
    openings = ((x,a,b,kind) for x,doors in HUB_DOORS.items() for a,b,kind in doors)
    surfaces = []
    for x,low,high,kind in openings:
        # Leave a 2 cm joint between the floor treatment and the jambs.
        y,hy = round((high+low)/2,3),round((high-low)/2-.02,3)
        if kind=='tactile':
            hx = .32
            parts = [_panel(x-hx,.004,x+hx,.004,y,hy)]
            for i in range(-2,3):
                mid = x+i*.12
                parts.append(_panel(mid-.032,.009,mid+.032,.009,y,hy))
        elif kind=='pavers':
            # Four rows of three slabs with 24 mm open joints and a small lip.
            hx = .78
            parts = []
            for i in range(4):
                mid = x+(i-1.5)*.396
                for j in (-1,0,1):
                    height = .008+.003*((i+j)%2)
                    parts.append(_panel(mid-.186,height,mid+.186,height,y+j*2*hy/3,hy/3-.012))
        else:
            profile = profiles[kind]
            hx = profile[-1][0]
            parts = [_panel(x+a,h,x+b,k,y,hy) for (a,h),(b,k) in zip(profile,profile[1:])]
        surfaces.append(dict(kind=kind,x=x,y=y,hx=hx,hy=hy,parts=parts))
    return surfaces


def course(name='nav', challenge='off', pillar_side=1):
    check_challenge(name,challenge)
    xmin,xmax,width,build = {'nav':(-3.,19.,14.,layout), 'nav_hub':(-6.,104.,70.,hub_layout)}[name]
    root = ET.fromstring(assets.scene_xml('flat'))
    world = root.find('worldbody')
    world.find("geom[@name='floor']").set('pos', '0 0 -1')
    ET.SubElement(ET.SubElement(root, 'sensor'), 'accelerometer',
                  name='trunk_accel', site='trunk_imu')
    # Changing the core slab alters wheel contact even at the start. Retain
    # its dimensions and add three nonoverlapping slabs in the new wings.
    tiles = [(8.,0.,11.,7.)] if name=='nav' else [
        (27.,0.,33.,21.), (27.,-28.,33.,7.), (27.,28.,33.,7.), (82.,0.,22.,35.)]
    for i,(x,y,hx,hy) in enumerate(tiles):
        ET.SubElement(world, 'geom', name=f'ground_{i}', type='box', group='0',
                      pos=f'{x} {y} -.07', size=f'{hx} {hy} .07')
    boxes = build()
    boxes.extend(b.copy() for b in CHALLENGES[name].get(challenge,()))
    if challenge in nav_people.PILLAR:
        boxes.append(box('pillar',1.85,pillar_side*1.17,.42,.42,2.8))
    for i, b in enumerate(boxes):
        ET.SubElement(world, 'geom', name=f'barrier_{i}', type='box', group='0',
                      pos='{x} {y} {z}'.format(**b), size='{hx} {hy} {hz}'.format(**b))
    surfaces = hub_surfaces() if name=='nav_hub' else []
    # Group 0 contributes to depth and wheel contacts. Only barrier_* is fatal.
    for i,part in enumerate(p for surface in surfaces for p in surface['parts']):
        ET.SubElement(world, 'geom', name=f'terrain_{i}', type='box', group='0',
                      **{key:' '.join(map(str,values)) for key,values in part.items()})
    # A cached model contains only the mocap slots. Each session owns
    # independent trajectory parameters, time and data.mocap_pos.
    if challenge in nav_carts.DYNAMIC:
        for i in range(2 if challenge=='traffic' else 1):
            body=ET.SubElement(world,'body',name=f'cart_{i}',mocap='true',pos=f'{2+2*i} 2 .4')
            ET.SubElement(body,'geom',name=f'barrier_cart_{i}',type='box',group='0',
                          size=f'{nav_carts.HX} {nav_carts.HY} {nav_carts.HZ}')
    if challenge in nav_people.MODES:
        for i in range(nav_people.COUNTS[challenge]):
            body=ET.SubElement(world,'body',name=f'person_{i}',mocap='true',pos=f'{i} 2 {nav_people.HZ}')
            ET.SubElement(body,'geom',name=f'barrier_person_{i}',type='cylinder',group='0',
                          size=f'{nav_people.RADIUS} {nav_people.HZ}')
    install(root)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    result = Course(model, [(xmin, 0.), (xmax, 0.)], [], d435=True)
    result.width = width
    result.floor_tiles = tiles
    result.challenge = challenge
    result.boxes = boxes
    result.surfaces = surfaces
    return result
