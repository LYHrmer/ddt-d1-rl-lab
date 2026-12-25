"""D435 housing, USB plug and visual-only mounting hardware for offline replay."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import xml.etree.ElementTree as ET
import numpy as np

from .env import ROOT

REV = '960306819f45006ca3f903aa046bed32c509679a'
SRC = f'https://raw.githubusercontent.com/realsenseai/realsense-ros/{REV}/realsense2_description/meshes/'
CACHE = ROOT/'.mac-cache'/'d435'
DIGESTS = {
    'd435.dae': '42f3b66f47a1f8f425a2e4dc07c1d9c283183167d8441f520a15623d98f9bf78',
    'plug.stl': '91a0bc6ec83fa24b5dcd4de0d1c0ed78032af2e7ed233b4b232bdbf906fea744',
}


def _publish(path, data):
    # Concurrent simulator processes can build this model simultaneously.
    # Publish only complete files to readers of the shared mesh cache.
    with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def fetch(name):
    path = CACHE/name
    if path.is_file():
        raw = path.read_bytes()
    else:
        with urlopen(SRC+name,timeout=75) as response:
            raw = response.read(20_000_000)
    if sha256(raw).hexdigest()!=DIGESTS[name]:
        raise ValueError(f'D435 asset checksum mismatch: {name}')
    if not path.exists():
        _publish(path,raw)
    return raw


def plate(x, y, radius, span=0., thickness=.00005):
    """Cosmetic cover glass and lens coatings in sensor axes, dimensions in metres."""
    a = np.linspace(-np.pi/2,np.pi/2,32)
    yz = np.stack([span/2+radius*np.cos(a),radius*np.sin(a)],axis=1)
    yz = np.vstack((yz,-yz))
    yz[:,0] += y
    start = np.column_stack((np.full(len(yz),x),yz))
    end = start + [thickness,0,0]
    return prism(start, end)


def prism(start, end):
    """Triangulate a convex extrusion with matching end rings."""
    faces = []
    for i in range(len(start)):
        j = (i+1)%len(start)
        faces.extend([[start[i],start[j],end[j]],[start[i],end[j],end[i]]])
        if 0<i<len(start)-1:
            faces.extend([[start[0],start[j],start[i]],[end[0],end[i],end[j]]])
    return np.array(faces)


def fasteners():
    """Build the assembly's fasteners in adapter axes. Dimensions in mm, output in m."""
    from .d435 import R, T_BODY_CAMERA

    def discs(seats, axis, offset, radius, height, sides=40):
        theta = np.arange(sides)[:, None] * (2*np.pi/sides)
        left = np.array([0., 1., 0.])
        ring = radius*(np.cos(theta)*left + np.sin(theta)*np.cross(axis, left))
        start = ring + offset*axis
        # Batch repeated parts into one mesh per layer for the offline viewer.
        shape = prism(start, start + height*axis)
        return (seats[:, None, None, :] + shape).reshape(-1, 3, 3) / 1000

    steel, cap, socket = (' '.join(str(c/255) for c in bytes.fromhex(rgb))
                          for rgb in ('a9b8c0', '526673', '0c1823'))
    up = np.array([0., 0., 1.])
    top = np.array([[x, y, 94.] for x in (242.5, 297.5) for y in (-55., 0.)])
    yield 'washers', discs(top, up, 0, 4.55, .72), steel
    yield 'caps', discs(top, up, .72, 3.55, 2.1), cap
    yield 'sockets', discs(top, up, 2.82, 1.65, .05, 6), socket

    # The assembly places the depth origin 4.30 mm behind the front bezel.
    # The rear M3 heads sit on the outer face of the 3 mm inclined seat.
    back = -R[:, 2]
    rear = T_BODY_CAMERA*1000 + (25.06 - 4.30 + 3)*back + [[0, -40., 0], [0, 5., 0]]
    yield 'm3_heads', discs(rear, back, 0, 2.9, 2.45), steel
    yield 'm3_sockets', discs(rear, back, 2.45, 1.38, .02, 6), socket


def visuals(root):
    CACHE.mkdir(parents=True,exist_ok=True)
    body = root.find(".//body[@name='d435']")
    def add(name,triangles,color,parent=body):
        name = 'd435_'+name
        path = CACHE/(name+'.stl')
        stl = np.zeros(len(triangles),dtype='3<f4,(3,3)<f4,<u2')
        stl['f1'] = triangles
        _publish(path,bytes(80)+len(stl).to_bytes(4,'little')+stl.tobytes())
        ET.SubElement(root.find('asset'),'mesh',name=name,file=str(path.resolve()),inertia='shell')
        ET.SubElement(parent,'geom',type='mesh',name=name,mesh=name,group='2',density='0',
                      contype='0',conaffinity='0',rgba=color+' 1')

    adapter = root.find(".//body[@name='d435_adapter']")
    for name, triangles, color in fasteners():
        add(name, triangles, color, adapter)

    dae = ET.fromstring(fetch('d435.dae'))
    for e in dae.iter():
        e.tag = e.tag.split('}')[-1]
    shell = dae.find(".//geometry[@id='ID77']/mesh")
    verts = np.fromstring(shell.find('source/float_array').text,sep=' ').reshape(-1,3)
    faces = np.fromstring(shell.find('triangles/p').text,sep=' ',dtype=int).reshape(-1,3)
    # MuJoCo caps each binary STL at 200k triangles. Keep the full exterior.
    for i,part in enumerate(np.array_split(faces,(len(faces)+179999)//180000)):
        add(f'housing_{i}',(verts[:,[2,0,1]]+[.0043,-.0175,0])[part],'.82 .85 .86')
    usb = np.frombuffer(fetch('plug.stl'),dtype='3<f4,(3,3)<f4,<u2',offset=84)['f1']
    add('usb',usb[:,:,[1,0,2]]*[-1,1,1]+[-.01665,-.075225,0],'.14 .19 .22')
    add('glass',plate(.00384,-.0175,.00846,.065),'.035 .075 .11')
    centers = [-.050,-.029,0.,.015]
    radii = [.00545,.00515,.00545,.00365]
    for i,(scale,color) in enumerate([(1.,'.27 .37 .42'),(.82,'.04 .08 .12'),(.55,'.10 .29 .41'),(.39,'.02 .05 .09')]):
        add('lens_'+str(i),np.concatenate([plate(.00391+i*.00007,y,r*scale)
                                           for y,r in zip(centers,radii)]),color)
