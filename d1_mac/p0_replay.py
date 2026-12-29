"""Build an offline, synchronized replay of real P0 native simulation traces.

    python -m d1_mac.p0_replay old.json new.json --out pair.html

Each input is the JSONL from test_route_cost.mjs --native --trace --jobs ...
with identical domain, destination, command period and scheduled stops.
Only the first motor profile is recorded at each pose. To replay a different
profile, move it to the front on both sides and collect both traces again.
Generated HTML embeds local manufacturer assets. Keep it out of Git and Pages.
"""
import argparse
import base64
import gzip
import json
import math
from pathlib import Path

from .view3d import geometry, renderer_files
from .visual_model import make_visual_model


HERE = Path(__file__).resolve().parent
MAPS = {'linkHub': '双横条通道', 'linkChain': '连续越障通道', 'linkRoll': '低压条与高横条',
        'linkBlock': '临时封路', 'linkRisk': '狭窄落区'}
ACTIONS = {'step': '抬腿', 'jump': '跳越', 'roll': '滚过', 'ground': '地面绕行'}


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def archive(data):
    return base64.b64encode(gzip.compress(data, compresslevel=5, mtime=0)).decode()


def assets():
    """Use the same mesh order and coordinate frames as drive_server.poses."""
    meshes, parts, _, binary = geometry(make_visual_model(d435=True))
    js, license_text = renderer_files()
    meta = compact(dict(meshes=meshes, parts=parts, wasm=False)).replace('<', r'\u003c')
    loader = f"const meta={meta};\nconst payload='{archive(binary)}';\n"
    loader += "const moduleUrl='data:text/javascript;base64," + base64.b64encode(js).decode() + "';\n"
    scene = (HERE / 'nav_scene.js').read_text().replace('export function stationView', 'function stationView')
    # Reuse the drive UI renderer, isolating the mutable camera and pose state
    # in one closure per side. Only the shared playback clock requests draws.
    ui = (HERE / 'drive_ui.html').read_text()
    start = ui.index('async function run(){')
    view = ui[start:ui.index(' new ResizeObserver(', start)]
    # The paired viewer selects both poses from its common clock. Exclude
    # the drive-only scrubber and its DOM reads, including for older viewers.
    begin = view.index('   if(!packet)return;', view.index(' function render(now){'))
    end = view.index('   dirty=u<1;build(r);', begin)
    if 'packet.cedarPoses' not in view[begin:end]:
        raise ValueError('Check the live viewer time selection before exporting')
    view = view[:begin] + '''   const r=packet;if(!r)return;
   const a=prev||r,u=prev?clamp((now-lastPacket)/clamp((r.t-a.t)*1000,16,80),0,1):1;
   if(!dirty&&u===1)return;
''' + view[end:]
    for before, after in [
        ('async function run(){', 'async function run(world){\n let packet,prev,lastPacket,dirty,nav,mode,zoom,angle,tilt;'),
        ('requestAnimationFrame(render);', ''),
        ('Math.min(devicePixelRatio,1.6)', '1'),
        ('antialias:true', 'antialias:true,preserveDrawingBuffer:true'),
        ('const look=nav?(side?.2:.86)', 'const look=nav?(side?.08:.38)'),
        ("if($('top').textContent!==topLabel)$('top').textContent=topLabel;", ''),
        ('world.clientHeight', 'world.height'),
    ]:
        if view.count(before) != 1:
            raise ValueError('Review the replay camera after drive_ui changed: '+before)
        view = view.replace(before, after)
    return loader + scene + '\n' + view, license_text.decode(), len(parts)


def pack(row, parts):
    frames = row['frames']
    if row['engine'] != 'native' or not frames or row['base']['course'] != 'nav_hub':
        raise ValueError('Expected native nav_hub trace')
    step = row['dt'] / 1000
    if step <= 0 or not math.isclose(frames[-1]['t'], row['seconds'], abs_tol=1e-5):
        raise ValueError('Missing terminal pose or invalid sample time')
    data = {k: row[k] for k in ('base', 'decision', 'state', 'success', 'distance', 'seconds',
                                'batteryJ', 'peakW', 'profile', 'actual')}
    data['routeName'] = ' → '.join(ACTIONS[k] for k in row['decision'].split('+'))
    data['perM'] = row['batteryJ']/row['distance']
    data['peak100W'] = row['meters'][0]['peak100W']
    if row.get('change'):
        data['change'] = row['change']
    last = None
    distance = 0.
    peak = 0.
    data['peakTime'] = 0.
    data['frames'] = []
    for i, f in enumerate(frames):
        if (not math.isclose(f['t'], i*step, abs_tol=1e-5) or len(f['poses']) != parts
                or any(len(p) != 7 for p in f['poses'])):
            raise ValueError(f'Invalid time or native mesh poses at frame {i}')
        e = f['energy']
        if e['overloadJ'] > 0:
            raise ValueError('Cannot present a battery estimate outside the pack power envelope')
        if e['peakW'] > peak:
            peak = e['peakW']
            data['peakTime'] = f['t']
        # A peak is the largest 2 ms reading, not the slope between camera frames.
        sample = {k: f[k] for k in ('poses','x','y','z','yaw','pitch','roll','t','speed',
                                     'movers','phase','jumpPhase','airborne','bottom')}
        mean = 0.
        if last:
            distance += math.hypot(f['x']-last['x'], f['y']-last['y'])
            mean = (e['batteryJ']-last['energy']['batteryJ']) / step
        sample.update(j=e['batteryJ'], p=mean, distance=distance, yawRate=f['gyro_z'])
        data['frames'].append(sample)
        last = f
    for key, value in [('distance', distance), ('batteryJ', last['energy']['batteryJ']), ('peakW', peak)]:
        if not math.isclose(value, row[key], abs_tol=1e-4):
            raise ValueError(f'Trace does not match {key} summary')
    return data


def comparison(a, b, parts):
    for field in ('engine', 'x', 'y', 'dt', 'map', 'preference', 'domain', 'stops'):
        if a[field] != b[field]:
            raise ValueError('Unmatched '+field)
    labels = {
        ('energy', 'peak'): ('上轮电耗', '低峰值'),
        ('energy', 'robust'): ('上轮电耗', '鲁棒节能'),
        ('collect', 'collect'): ('指定动作 A', '指定动作 B'),
    }.get((a['mode'], b['mode']))
    if not labels:
        raise ValueError('Expected energy vs peak or robust, or two explicitly forced actions')
    for field in ('profile','boxes','surfaces','width'):
        if a['base'][field] != b['base'][field]:
            raise ValueError('Unmatched map geometry')
    if a['frames'][0]['poses'] != b['frames'][0]['poses']:
        raise ValueError('Unmatched start pose')
    pair = [pack(a, parts), pack(b, parts)]
    for side, title in zip(pair, labels):
        side['title'] = title
    # Keep wall-clock alignment even when the two actions happen at different times.
    jumping = [f for r in pair for f in r['frames'] if f['airborne'] and f['jumpPhase']=='tuck']
    if jumping:
        focus = max(jumping, key=lambda f: f['bottom'])['t']
    else:
        # On ground runs the highest power spike may be the shared start.
        # Show the largest speed difference before the first arrival.
        left, right = pair
        samples = zip(left['frames'], right['frames'])
        focus = max(samples, key=lambda fs: abs(fs[0]['speed']-fs[1]['speed']))[0]['t']
    print(a['map'], a['dt'], 'ms', [(r['routeName'], r['seconds'], round(r['perM'], 2),
                                     round(r['peakW'], 2)) for r in pair])
    return dict(pair=pair, focus=focus, title=MAPS.get(a['map'],'站厅通道'), dt=a['dt'],
                x=a['x'], y=a['y'], stops=a['stops'], domain=a['domain'])


def build(old, new, destination):
    source, license_text, parts = assets()
    with Path(old).open() as left, Path(new).open() as right:
        cases = [comparison(a, b, parts) for a,b in zip(map(json.loads,left),map(json.loads,right),strict=True)]
    if not cases:
        raise ValueError('No comparisons')
    text = (HERE / 'p0_replay.html').read_text()
    for token, value in [('__RENDER__',source), ('__THREE_LICENSE__',license_text),
                         ('__TRACES__',archive(compact(cases).encode()))]:
        if text.count(token) != 1:
            raise ValueError('Expected exactly one '+token)
        text = text.replace(token, value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text)
    print(destination, len(text.encode()), 'bytes,', parts, 'mesh instances per side')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    build(args.old, args.new, args.out)
