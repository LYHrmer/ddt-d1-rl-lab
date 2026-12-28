"""Full 2d42ce0 vs. crossing regression. Run from the repository root.

python -m d1_mac.test_jump_terrain OLD_SITE NEW_SITE
The script replays the original Python sources against unchanged robot assets
and weights, and both complete static site bundles. No graphical browser.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = '2d42ce0'


def scenarios():
    from d1_mac.drive_server import OFFROAD, PACED, world_for
    from d1_mac.support_terrain import scenarios as regular
    yield from regular()
    speeds = dict(quad_43202=.68, quad_43202_slow=.52, quad_52101_058=.58,
                  quad_52101_062=.62, quad_52101_6075=.6075,
                  quad_52101_6175=.6175, quad_52101_6325=.6325)
    for name in sorted(OFFROAD):
        start, alt, _ = PACED.get(name, (speeds.get(name, .60), None, None))
        yield dict(name=name, speed=start, alternate=alt, goal=world_for(name).goal, ticks=4500)


def offroad(spec, *, session=None):
    from d1_mac.drive_server import DT, Session
    s = (session or Session)(spec['name'])
    digest = sha256()
    xs = []
    peak = 0.
    terminal = 'timeout'
    for tick in range(spec['ticks'] + 1):
        if tick:
            now = (tick-1)*DT
            s.command(dict(speed=spec['speed']), now)
            s.step(now)
        d = s.p.d
        for arr in (d.qpos, d.qvel, d.ctrl):
            digest.update(arr.astype('<f8',copy=False).tobytes())
        x, y = map(float, d.qpos[:2])
        xs.append(x)
        peak = max(peak, abs(math.degrees(s.p.pitch())))
        if s.terminal and s.terminal != 'finish':
            terminal = s.terminal
        elif x < -2.4 or abs(y) > s.width/2-.32:
            terminal = 'boundary'
        elif x >= spec['goal']:
            terminal = 'finish'
        elif s.terminal:
            terminal = 'early_finish'
        elif tick >= 125 and x-xs[tick-125] < .04:
            terminal = 'stall'
        else:
            continue
        break
    return dict(terminal=terminal, time_s=tick*DT, x=x, pitch_deg=peak,
                trajectory_sha256=digest.hexdigest())


def native(specs, *, session=None):
    from d1_mac.support_terrain import native as regular
    from d1_mac.sprint_audit import evaluate
    if specs != list(scenarios()):
        raise ValueError('Mismatched courses or speed commands')
    # Older snapshots replayed by baseline() predate the session keyword.
    opts = {} if session is None else dict(session=session)
    records = [offroad(s, **opts) if s['name'].startswith('quad_') else
               regular(s, True, use_range=True, **opts) for s in specs]
    return dict(routes=records, sprint=evaluate(**opts))


def baseline(folder):
    # Only d1_mac Python modules differ between these two native controllers.
    # Share unchanged weights, collision meshes and the local D1 installation.
    subprocess.run(['git','diff','--quiet',BASE,'--','d1_gpu_lab','d1_mac/hardware',
                    'd1_mac/results',':!d1_mac/results/nav_jump_rl'],check=True)
    pkg = folder/'d1_mac'
    pkg.mkdir()
    names = subprocess.check_output(['git','ls-tree','--name-only',BASE+':d1_mac'],text=True)
    py = [name for name in names.splitlines() if name.endswith('.py')]
    objects = ''.join(f'{BASE}:d1_mac/{name}\n' for name in py)
    data = subprocess.check_output(['git','cat-file','--batch'],input=objects.encode())
    pos = 0
    for name in py:
        end = data.index(b'\n',pos)
        _,typ,size = data[pos:end].split()
        if typ != b'blob':
            raise ValueError(name)
        start = end+1
        (pkg/name).write_bytes(data[start:start+int(size)])
        pos = start+int(size)+1
    for name in ('results','hardware'):
        (pkg/name).symlink_to(HERE/name,target_is_directory=True)
    (folder/'.d1-mjcf').symlink_to(HERE.parent/'.d1-mjcf',target_is_directory=True)


def web(site,specs):
    def test(name):
        return json.loads(subprocess.check_output(
            ['node',HERE/f'test_{name}.mjs',site],input=json.dumps(specs),text=True))
    return dict(routes=test('jump_routes'), sprint=test('drive_sprint'),
                terrain=test('drive_terrain')['measures'],
                slopes=test('drive_slopes')['observations'])


def collect(old,new,specs):
    def run(folder):
        return json.loads(subprocess.check_output(
            [sys.executable,__file__,'--native',str(folder)],input=json.dumps(specs),text=True))
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        baseline(Path(tmp))
        jobs = [pool.submit(run,folder) for folder in (tmp,HERE.parent)]
        jobs += [pool.submit(web,site,specs) for site in (old,new)]
        return [job.result() for job in jobs]


def records(results,specs):
    # Route hashes cover little-endian float64 qpos/qvel/ctrl at every 50 Hz
    # observation, including tick zero. Speed sweeps compare full audit rows.
    for s,r in zip(specs,results['routes'],strict=True):
        yield ('route',s['name'],s['speed'],s.get('alternate')), r, dict(
            passed=r['terminal']=='finish', time_s=r['time_s'], peak_pitch_deg=r['pitch_deg'],
            trajectory_sha256=r['trajectory_sha256'])
    for r in results['sprint']['records']:
        yield ('sprint','flat',r['target_mps'],None), r, dict(
            passed=r['stopped'] and r['rmse_mps']<.03 and r['max_y_m']<.10 and r['peak_pitch_deg']<5,
            actual_mps=r['cruise_mps'], peak_pitch_deg=r['peak_pitch_deg'],
            rmse_mps=r['rmse_mps'], brake_m=r['brake_m'])
    for key in ('terrain','slopes'):
        for r in results.get(key,[]):
            yield (key,r['route'],r['v'],None), r, dict(
                passed=r['passed'], actual_mps=r['actual'], peak_pitch_deg=r['pitchDeg'],
                within_10pct=r['speedOK'], active_edges=r.get('active'))


def save(runs,specs,dest):
    rows = []
    for engine,(old,new) in zip(('native','wasm'),(runs[:2],runs[2:])):
        for a,b in zip(records(old,specs),records(new,specs),strict=True):
            if a[0]!=b[0]:
                raise ValueError('Regression order mismatch')
            test,route,speed,alt = a[0]
            row = dict(engine=engine,test=test,route=route,command_mps=speed,
                       alternate_mps=alt,identical=a[1]==b[1])
            for tag,vals in [('old',a[2]),('new',b[2])]:
                for k,v in vals.items():
                    row[f'{tag}_{k}'] = round(v,8) if isinstance(v,float) else v
            rows.append(row)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=columns,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    failed = [r for r in rows if not (r['old_passed'] and r['new_passed'] and r['identical'])]
    print(len(rows),'paired trials,',len(failed),'failed or changed')
    if failed:
        raise SystemExit(failed[0])


if __name__=='__main__':
    if sys.argv[1:2]==['--native']:
        sys.path[:0] = [sys.argv[2],str(HERE.parent)]
        print(json.dumps(native(json.load(sys.stdin)),allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('old',type=Path)
        parser.add_argument('new',type=Path)
        parser.add_argument('--out',type=Path,default=HERE/'results/nav_jump_rl/terrain.csv')
        args = parser.parse_args()
        specs = list(scenarios())
        save(collect(args.old,args.new,specs),specs,args.out)
