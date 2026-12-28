"""Local, standalone WebGL assets for the D1 drive service."""
import base64
from functools import lru_cache
import gzip
import json
from pathlib import Path

from .view3d import geometry, renderer_files
from .visual_model import make_visual_model


def oem_manifest():
    """Defer vendor geometry to the pinned public upstream. No STL redistribution."""
    import xml.etree.ElementTree as ET
    from d1_gpu_lab import assets
    from .fetch_meshes import BASE,MESHES,REV
    model=assets._source('robot.xml',assets.ROBOT_SHA)
    files={m.get('name'):m.get('file') for m in model.findall('./asset/mesh')}
    mounts=[]
    for b in model.find('worldbody').iter('body'):
        for g in b.findall("./geom[@class='visual']"):
            mounts.append([b.get('name'),files[g.get('mesh')],
                           list(map(float,g.get('pos','0 0 0').split())),
                           list(map(float,g.get('quat','1 0 0 0').split()))])
    if len(mounts)!=22 or set(files.values())!=set(MESHES):
        raise ValueError('Unexpected vendor mount layout')
    cdn=f'https://cdn.jsdelivr.net/gh/DDTRobot/ddt_ros2_control@{REV}/urdfs/d1h_description/meshes/'
    plate=(Path(__file__).parent/'hardware/adapter.stl').read_bytes()
    transport=json.loads(Path(__file__).with_name('reef_mesh_index.json').read_text())
    return dict(roots=[BASE,cdn],files=MESHES,mounts=mounts,transport=transport,plate=base64.b64encode(plate).decode())


@lru_cache(maxsize=2)
def page(wasm=False) -> bytes:
    """Embed verified Three.js and manufacturer geometry; no remote browser scripts."""
    js, license_text = renderer_files()
    meshes, parts, data = [], [], b''
    if not wasm:
        meshes, parts, _, data = geometry(make_visual_model(d435=True))
    text = Path(__file__).with_name('drive_ui.html').read_text(encoding='utf-8')
    # Serve exactly the same point navigator from the single-file Mac UI and Pages.
    nav = '\n'.join(line.removeprefix('export ')
                    for src in ('nav_space.js','nav_sampling.js','nav_rl.js','results/nav/rl_policy.js',
                                'nav_planner.js','results/nav_ppo/policy.js','nav_ppo.js',
                                'results/nav_motion/policy.js','results/nav_people/policy.js','nav_motion.js',
                                'results/nav_density/policy.js','nav_rear.js','nav_density.js',
                                'results/nav_jump_rl/choice.js','nav_cross.js',
                                'results/nav_cost/policy.js','nav_cost.js',
                                'results/nav_energy/policy.js','nav_energy_features.js','nav_energy.js',
                                'results/nav_p0/policy.js','nav_p0.js',
                                'nav_links.js','nav_control.js','nav_map.js','nav_scene.js')
                    for line in (Path(__file__).parent / src).read_text(encoding='utf-8').splitlines()
                    if not line.startswith('import '))
    meta = json.dumps(dict(meshes=meshes,parts=parts,wasm=wasm,oem=oem_manifest() if wasm else None),allow_nan=False,separators=(',',':'))
    fields = {
        '__D1_NAV__':nav+('\n'+Path(__file__).with_name('drive_oem.js').read_text() if wasm else ''),
        '__THREE_LICENSE__':license_text.decode(),
        '__D1_META__':meta.replace('<',r'\u003c'),
        '__THREE_MODULE__':base64.b64encode(js).decode(),
        '__D1_GZIP__':base64.b64encode(gzip.compress(data,5,mtime=0)).decode(),
    }
    for token,value in fields.items():
        if text.count(token)!=1:
            raise ValueError('Missing or duplicate driving asset in template')
        text = text.replace(token,value)
    return text.encode('utf-8')
