"""Build the standalone Pages client without republishing the D1 mesh or XML."""
import argparse
import base64
import gzip
import hashlib
import importlib.metadata
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen
import numpy as np

from .drive_ui import page
from .vector_policy import FILE as VECTOR
from .fusion_policy import FILE as FUSION
from .drive_server import COURSES, world_for
from .nav_world import CHALLENGES


HERE = Path(__file__).parent
# The lightweight JS pilot consumes the grid and balance heads only.
WEB_WEIGHTS = HERE/'results/curriculum/refine/final.npz'
VERSION = '3.12.0'
URL = f'https://registry.npmjs.org/@mujoco/mujoco/-/mujoco-{VERSION}.tgz'
CHECK = 'MPBSdhD7XsVkKD2owRlzf2mZzd8Qiz7v3zK9MaPc6X7ZS7LdBpQ5bgmdSrvXy6AsKHGlSocWRP9UmdV/I5+cZA=='


def stair_trials():
    """Public driver inputs only. Do not bundle reference scores or actions."""
    root = HERE / 'results/grip_wide_web'
    groups = {'B': json.loads((root/'paired.json').read_text())['braking'],
              'C': json.loads((root/'confirmation.json').read_text())}
    extra = json.loads((HERE/'results/grip_joint_web/paired.json').read_text())
    groups.update(J=extra['confirm'], F=extra['fresh'])
    release = json.loads((HERE/'results/grip_reserve_web/paired.json').read_text())
    groups.update(RB=release['braking'], RC=release['confirm'], RJ=release['jointFresh'], RF=release['fresh'])
    # Keep the prior public IDs for the new failures. Load only their driver inputs.
    axle = json.loads((HERE/'results/grip_axle_web/paired.json').read_text())
    def previous(tag):
        return 'reserve' if tag.startswith('R') else ('joint' if tag in ('J','F') else 'wide')
    fields = ('speed','end','start','duration','mu','low','high','offset')
    trials = {f'{tag}{i}': {k:trial[k] for k in fields} for tag,group in groups.items()
            for i,trial in enumerate(group['rows']) if not trial[previous(tag)]['passed']}
    for tag, source in [('RC','confirm'),('RF','reserveFresh')]:
        for i, row in enumerate(axle[source]['rows']):
            if not row['axle']['passed']:
                trials[f'{tag}{i}'] = {k:row[k] for k in fields}
    margin = json.loads((HERE/'results/grip_margin_web/paired.json').read_text())
    for i in (6,59,57,30,61):
        row = margin['fresh']['rows'][i]
        trials[f'RH{i}'] = {k:row[k] for k in fields}
    phase = json.loads((HERE/'results/grip_phase_web/paired.json').read_text())
    for i in (25,31,85,120,14):
        row = phase['fresh']['rows'][i]
        trials[f'RS{i}'] = {k:row[k] for k in fields}
    settle = json.loads((HERE/'results/grip_settle_web/paired.json').read_text())
    for i in (65,85,96,1,101):
        row = settle['fresh']['rows'][i]
        trials[f'RE{i}'] = {k:row[k] for k in fields}
    effect = json.loads((HERE/'results/grip_effect_web/paired.json').read_text())
    for i, row in enumerate(effect['fresh']['rows']):
        if not row['effect']['passed']:
            trials[f'CQ{i}'] = {k:row[k] for k in fields}
    conditional = json.loads((HERE/'results/grip_conditional_web/paired.json').read_text())
    for row in conditional['rows'][:128]:
        if not row['conditional']['passed']:
            trials[f"HZ{row['i']}"] = {k:row[k] for k in fields}
    horizon = json.loads((HERE/'results/grip_horizon_web/paired.json').read_text())
    for row in horizon['rows'][:128]:
        if not row['horizon']['passed']:
            trials[f"AB{row['i']}"] = {k:row[k] for k in fields}
    blend = json.loads((HERE/'results/grip_blend_web/paired.json').read_text())
    for row in blend['rows'][:128]:
        if not row['blend']['passed']:
            trials[f"AC{row['i']}"] = {k:row[k] for k in fields}
    chain = json.loads((HERE/'results/grip_chain_web/paired.json').read_text())
    for row in chain['rows'][:128]:
        if not row['chain']['passed']:
            trials[f"AD{row['i']}"] = {k:row[k] for k in fields}
    delta = json.loads((HERE/'results/grip_delta_web/paired.json').read_text())
    for row in delta['rows']:
        if not row['delta']['passed']:
            trials[f"AE{row['i']}"] = {k:row[k] for k in fields}
    return trials


def build(out,archive=None):
    out.mkdir(exist_ok=True,parents=True)
    # Keep model, obstacle layout and imports on the same cache revision.
    modules = ('drive_adapter.js','nav_carts.js','nav_people.js','drive_policy.js','drive_wasm.js','vector_policy.js','vector_obstacle.js','fusion_policy.js','recovery_policy.js','summit_policy.js','quad_policy.js','traction_policy.js','relay_policy.js','stride_policy.js','tempo_policy.js','support_policy.js','range_policy.js','flow_approach.js','flow_policy.js')
    modules += ('jump_control.js','jump_vision.js','jump_step.js','jump_balance.js')
    from .jump_motor import motor_weights, power_weights
    from .jump_recovery import recovery_weights
    from .jump_impact import impact_weights
    data = {'jumpMotor':impact_weights(),'jumpRecovery':recovery_weights(),
            'jumpPower':power_weights(),'jumpPrevious':motor_weights()}
    modules += ('grip_policy.js',)
    data['grip'] = json.loads((HERE/'results/grip_stairs/policy.json').read_text())
    modules += ('grip_online.js','grip_sense.js','stair_observer.js','orbit_policy.js','arc_policy.js')
    modules+=('sail_policy.js','reef_policy.js','tack_policy.js','tack_trim.js')
    data['tackTrim']=json.loads((HERE/'results/tack_trim/policy.json').read_text())
    data['tack']=json.loads((HERE/'results/tack/policy.json').read_text())
    data['reefFlex']=json.loads((HERE/'results/reef_flex/policy.json').read_text())
    data['reef']=json.loads((HERE/'results/reef/policy.json').read_text())
    data['sail']=json.loads((HERE/'results/sail/policy.json').read_text())
    data['arc'] = json.loads((HERE/'results/arc/arc.json').read_text())
    data['orbit'] = json.loads((HERE/'results/orbit/policy.json').read_text())
    data['gripOnline'] = json.loads((HERE/'results/grip_online/policy.json').read_text())
    data['gripLoad'] = json.loads((HERE/'results/grip_web/policy.json').read_text())
    data['gripAdaptive'] = json.loads((HERE/'results/grip_adaptive_web/policy.json').read_text())
    data['gripWide'] = json.loads((HERE/'results/grip_wide_web/policy.json').read_text())
    data['gripDelta'] = json.loads((HERE/'results/grip_delta_web/policy.json').read_text())
    data['gripSense'] = json.loads((HERE/'results/grip_sense_web/policy.json').read_text())
    data['gripChain'] = json.loads((HERE/'results/grip_chain_web/policy.json').read_text())
    data['gripBlend'] = json.loads((HERE/'results/grip_blend_web/policy.json').read_text())
    data['gripHorizon'] = json.loads((HERE/'results/grip_horizon_web/policy.json').read_text())
    data['gripConditional'] = json.loads((HERE/'results/grip_conditional_web/policy.json').read_text())
    data['gripEffect'] = json.loads((HERE/'results/grip_effect_web/policy.json').read_text())
    data['gripSettle'] = json.loads((HERE/'results/grip_settle_web/policy.json').read_text())
    data['gripPhase'] = json.loads((HERE/'results/grip_phase_web/policy.json').read_text())
    data['gripMargin'] = json.loads((HERE/'results/grip_margin_web/policy.json').read_text())
    data['gripAxle'] = json.loads((HERE/'results/grip_axle_web/policy.json').read_text())
    data['gripReserve'] = json.loads((HERE/'results/grip_reserve_web/policy.json').read_text())
    data['gripJoint'] = json.loads((HERE/'results/grip_joint_web/policy.json').read_text())
    for archive_file in (WEB_WEIGHTS,HERE/'results/p1-42.npz'):
        with np.load(archive_file,allow_pickle=False) as src:
            data.update({k:v.tolist() for k,v in src.items() if v.dtype.kind=='f'})
    data['vector'] = json.loads(VECTOR.read_text())
    data['fusion'] = json.loads(FUSION.read_text())
    # The browser's sparse terrain controller has its own transfer weights.
    data['recovery'] = json.loads((HERE/'results/recovery/web-policy.json').read_text())
    data['summit'] = json.loads((HERE/'results/summit/web-policy.json').read_text())
    data['quad'] = json.loads((HERE/'results/quad/web-policy.json').read_text())
    data['traction'] = json.loads((HERE/'results/traction/web-policy.json').read_text())
    data['relay'] = json.loads((HERE/'results/relay/web-policy.json').read_text())
    data['stride'] = json.loads((HERE/'results/stride/web-policy.json').read_text())
    data['tempo'] = json.loads((HERE/'results/tempo/web-policy.json').read_text())
    data['support'] = json.loads((HERE/'results/support/web-policy.json').read_text())
    data['range'] = json.loads((HERE/'results/range/web-policy.json').read_text())
    data['flow'] = json.loads(Path(os.environ.get('D1_FLOW_POLICY',HERE/'results/flow/web-policy.json')).read_text())
    from .nav_world import box
    data['navChallenges'] = {name:dict(options) for name,options in CHALLENGES.items()}
    data['navChallenges']['nav_hub']['orbit'] = [
        box('hurdle',x,y,d/2,w/2,h) for x,y,d,w,h in
        [(2.55,0.,.04,1.35,.015),(9.15,-.02,.05,1.4,.058),
         (15.6,.01,.04,1.45,.11),(22.2,.03,.04,1.28,.18)]]
    data['navChallenges']['nav_hub']['arc'] = [
        box('hurdle',x,y,d/2,w/2,h) for x,y,d,w,h in
        [(2.55,-.03,.04,1.23,.17),(9.15,-.02,.05,1.4,.058),
         (15.6,.01,.04,1.45,.11),(22.2,.03,.04,1.28,.18)]]
    data['navChallenges']['nav_hub']['arc'].extend([
        box('wall',4.47,1.57,.19,.86,.52),box('wall',24.1,-1.57,.19,.86,.52)])
    data['navChallenges']['nav_hub']['sail'] = [
        box('hurdle',2.55,-.03,.02,.615,.17),box('hurdle',9.15,-.02,.025,.7,.058),
        box('hurdle',15.6,.01,.02,.725,.11),box('hurdle',22.2,.03,.02,.64,.18),
        box('wall',4.02,1.75,.16,.65,.52),box('wall',5.04,-1.64,.15,.78,.52),
        box('wall',24.1,-1.57,.19,.86,.52)]
    data['navChallenges']['nav_hub']['reef']=data['navChallenges']['nav_hub']['sail']
    data['navChallenges']['nav_hub']['tack']=data['navChallenges']['nav_hub']['reef']
    data['stairTrials'] = stair_trials()
    data['courses'] = []
    for k,v in COURSES.items():
        world = world_for(k)
        width = getattr(world,'width',2.6 if k.startswith('slope') else 3.3)
        goal = getattr(world,'goal',16.35 if k.startswith('fusion') else None)
        spec = dict(id=k,name=v,profile=world.profile,width=width,goal=goal,
                    segments=getattr(world,'segments',[]))
        if getattr(world,'pieces',None):
            spec['pieces'] = world.pieces
        if getattr(world,'boxes',None):
            spec['boxes'] = world.boxes
        if len(getattr(world,'floor_tiles',()))>1:
            spec['floorTiles'] = world.floor_tiles
        if getattr(world,'surfaces',None):
            spec['surfaces'] = world.surfaces
        data['courses'].append(spec)
    from . import pulse_build,flux_build,axis_build,keel_build,vault_build,prism_build,span_build,lever_build,pivot_build,cedar_build,vista_build,kite_build,apex_build,nova_build,echo_build,forge_build
    modules+=('pulse_policy.js','flux_policy.js')
    pulse_build.add(data)
    flux_build.add(data)
    modules+=axis_build.MODULES
    axis_build.add(data)
    modules+=keel_build.MODULES
    keel_build.add(data)
    modules+=vault_build.MODULES
    vault_build.add(data)
    modules+=prism_build.MODULES
    prism_build.add(data)
    modules+=span_build.MODULES
    span_build.add(data)
    modules+=lever_build.MODULES
    lever_build.add(data)
    modules+=pivot_build.MODULES
    pivot_build.add(data)
    modules+=cedar_build.MODULES
    cedar_build.add(data)
    modules+=vista_build.MODULES
    vista_build.add(data)
    modules+=kite_build.MODULES
    kite_build.add(data)
    modules+=apex_build.MODULES
    apex_build.add(data)
    modules+=nova_build.MODULES
    nova_build.add(data)
    modules+=echo_build.MODULES
    echo_build.add(data)
    modules+=forge_build.MODULES
    forge_build.add(data)
    payload = json.dumps(data,allow_nan=False,separators=(',',':'))
    (out/'controller.json').write_text(payload)
    runtime = out/'mujoco'
    runtime.mkdir(exist_ok=True)
    cache = HERE.parent/'.mac-cache'/f'mujoco-{VERSION}.tgz'
    expected = base64.b64decode(CHECK)
    if archive is not None:
        raw = archive.read_bytes()
    else:
        raw = cache.read_bytes() if cache.is_file() else b''
        if hashlib.sha512(raw).digest()!=expected:
            with urlopen(URL,timeout=90) as r:
                raw = r.read(16_000_000)
            if hashlib.sha512(raw).digest()==expected:
                cache.parent.mkdir(exist_ok=True)
                cache.write_bytes(raw)
    if hashlib.sha512(raw).digest()!=expected:
        raise ValueError('Unexpected MuJoCo distribution')
    with tarfile.open(fileobj=BytesIO(raw)) as src:
        for f in ('mujoco.js','mujoco.wasm'):
            (runtime/f).write_bytes(src.extractfile('package/'+f).read())
    # Split one gzip stream (not 16 independent streams) for bounded HTTP
    # retries. Keep the unmodified distribution for Node and older browsers.
    wasm = (runtime/'mujoco.wasm').read_bytes()
    stream = gzip.compress(wasm, compresslevel=9, mtime=0)
    size = (len(stream)+15)//16
    hashes = []
    for index,offset in enumerate(range(0,len(stream),size)):
        chunk = stream[offset:offset+size]
        (runtime/f'part-{index:02d}.bin').write_bytes(chunk)
        hashes.append(hashlib.sha256(chunk).hexdigest())
    manifest = json.dumps(dict(sha=hashlib.sha256(wasm).hexdigest(),parts=hashes),separators=(',',':'))
    sources = {name:(HERE/name).read_text() for name in modules}
    sources['drive_wasm.js'] = sources['drive_wasm.js'].replace('/* engine manifest */ null',manifest)
    from .tack_build import extend
    extend(sources)
    pulse_build.extend(sources)
    flux_build.extend(sources)
    axis_build.extend(sources)
    keel_build.extend(sources)
    vault_build.extend(sources)
    prism_build.extend(sources)
    span_build.extend(sources)
    lever_build.extend(sources)
    pivot_build.extend(sources)
    cedar_build.extend(sources)
    vista_build.extend(sources)
    kite_build.extend(sources)
    apex_build.extend(sources)
    nova_build.extend(sources)
    echo_build.extend(sources)
    forge_build.extend(sources)
    token = hashlib.sha256((payload+''.join(sources.values())).encode()).hexdigest()[:12]
    for name,source in sources.items():
        source = source.replace('./controller.json',f'./controller.json?v={token}')
        sources[name] = source
        for f in modules:
            source = source.replace(f'./{f}',f'./{f}?v={token}')
        (out/name).write_text(source)
    # The small application modules keep their own ES scopes. Embed the source
    # so the browser doesn't need an extra network round trip per import level.
    client = json.dumps(sources,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    html = page(wasm=True).replace(b'./drive_adapter.js',f'./drive_adapter.js?v={token}'.encode())
    html = html.replace(b'/* local modules */ null',client.encode())
    hint = b'<link rel="modulepreload" href="./mujoco/mujoco.js">'
    html = html.replace(b'<head>',b'<head>\n'+hint,1)
    (out/'index.html').write_bytes(html)
    (out/'.nojekyll').touch()
    dist = importlib.metadata.distribution('mujoco')
    if dist.version!=VERSION:
        raise ValueError('Use the pinned MuJoCo version')
    for name in ('LICENSE','LICENSES_THIRD_PARTY.md'):
        f = next(k for k in dist.files if str(k).endswith('.dist-info/licenses/'+name))
        shutil.copyfile(f.locate(),runtime/name)
    shutil.copyfile(HERE.parent/'LICENSE',out/'LICENSE')
    (out/'NOTICE.txt').write_text('MuJoCo 3.12.0, Google DeepMind, Apache 2.0. See mujoco/LICENSE and mujoco/LICENSES_THIRD_PARTY.md.\nThree.js license is embedded in index.html.\nD1 robot.xml is obtained from DDTRobot at runtime.\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--archive',type=Path)
    args = p.parse_args()
    build(args.out,args.archive)
