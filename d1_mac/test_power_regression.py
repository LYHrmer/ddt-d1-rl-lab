"""Nominal regression against archived releases. Run from the repository root.

python -m d1_mac.test_power_regression .mac-cache/powercheck
python -m d1_mac.test_power_regression .mac-cache/recoverycheck --reference f791951 --workers 3
All raw trials stay in the work directory. Hash and score differences are
reported separately from the physical pass conditions of test_p0_regression.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import statistics
import subprocess

from . import test_jump_terrain as terrain
from . import test_p0_regression as base

REFERENCES = {'6ba68d1': 'nav_p0', 'f791951': 'jump_power', '3b2dbe0': 'jump_recovery',
              'e3f47f0': 'jump_impact', '09c27a4': 'stair_adaptive', 'd90ff48': 'stair_wide',
              '4d2b129': 'stair_joint', '80d58be': 'stair_reserve', '7ccd2de': 'stair_traction',
              'eb06ba8': 'stair_margin', 'b0ebefa': 'stair_phase', '6aef55b': 'stair_settle'}
SETTLE_SHA256 = '695b34076258691b2a7044e82ed3462f343a9915f3e2103d4bd04e2f91e109d4'
PHASE_SHA256 = 'aeafaa620158885b062a23cf56787b975ca893a6056d7ee66530729a9a7ec168'
MARGIN_SHA256 = 'df95ac9d052692705d93939d5a7330bc7a7aba61c60b7257911a5f25a7beecf6'
TRACTION_SHA256 = '694694c58ef477e47b88ca790964272765ca55fe8a682b4e97ea5d3a3204e656'
RESERVE_SHA256 = 'd4bad116116ebdd09aa3542e1a664f0a8037ae8eda9d7616dc3331745042f074'
JOINT_SHA256 = '4615a33265803b42ad573b6897583f73ad6c8f0ef187f35aa0a2c38f2819e4e8'
WIDE_SHA256 = '11bb79684f39cf2b359e212edbc3a76e433f58bd2e0f4e663414c0c9b2653284'
ADAPTIVE_SHA256 = '88140676bb67b5664546a117ea13bb24940f8916670a60fde7953091bf1d8168'
IMPACT_SHA256 = '1650860112c7a4443c43ad3d3db860f1937b2266004c6c8d3c75c8d4811603bf'
RECOVERY_SHA256 = '28f3b233f2fe8a04128a5c85d7e868356a755f743ecc665e6279cf5207243104'
POWER_SHA256 = '0227e0ba100fdfa71867edf697d9ee21a06d7c77b49972613081d368af7a8232'
# These releases archive both overall Navigator scores and the paired jumps.
STAIR_SNAPSHOTS = {
    'e3f47f0': IMPACT_SHA256, '09c27a4': ADAPTIVE_SHA256, 'd90ff48': WIDE_SHA256,
    '4d2b129': JOINT_SHA256, '80d58be': RESERVE_SHA256, '7ccd2de': TRACTION_SHA256,
    'eb06ba8': MARGIN_SHA256, 'b0ebefa': PHASE_SHA256, '6aef55b': SETTLE_SHA256,
}
STAIR_REFERENCES = tuple(STAIR_SNAPSHOTS)


def collect_navigator(root, *, conditional=False, policy=None, baseline=False):
    """Repeat the independent Pilot sweep through the actual browser controller.

    Keep the same six courses, commands, contact observer and timing gates as
    test_drive_terrain.mjs. Read flexion from the delayed actuator request.
    """
    script = """
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
import {audit} from './d1_mac/test_drive_contacts.mjs';
import {configure,auditDriver} from './d1_mac/test_sense_driver.mjs';

const site=name=>resolve(process.argv[2],name);
const {loadMuJoCo,makeXML,Physics}=await import(pathToFileURL(site('drive_wasm.js')));
const {Navigator}=await import(pathToFileURL(site('drive_adapter.js')));
const params=JSON.parse(readFileSync(site('controller.json'),'utf8'));
const policy=process.argv[3];
if(policy){
  assert.ok(policy==='Arc'?params.arc:policy==='Orbit'?params.orbit:params['grip'+policy]);
  if(['Sense','Orbit','Arc'].includes(policy))Object.assign(params,configure(params,policy));
  else if(policy!=='Effect')params[policy.toLowerCase()+'Enabled']=true;
}
const xml=readFileSync('.d1-mjcf/robot.xml','utf8');
const M=await loadMuJoCo('./mujoco'),results=[];
const round=v=>Math.round(v*10000)/10000;
for(const route of params.courses){
  if(route.id.startsWith('fusion'))continue;
  const edges=route.profile.flatMap(([x,top],i,a)=>{
    const prev=a[i-1];
    return prev&&prev[0]===x&&top>prev[1]?[{x,base:prev[1],top,name:'ground_'+(i+1)}]:[];
  });
  if(edges.length!==4)continue;
  const wrapped=Object.create(M),force=new M.DoubleBuffer(6);
  const sim=new Physics(wrapped,makeXML(xml,route));
  const enter=edges[0].x-.5,exit=edges.at(-1).x+.60;
  try {
    for(const v of [.45,.50,.55,.60,.65,.70,.75,.80]){
      sim.reset();
      // Retain all stair heads here, independently of the UI's auto preset.
      const nav=new Navigator(params);
      if(policy)assert.equal(nav.grip?.constructor.name,['Sense','Orbit','Arc'].includes(policy)?'Delta':policy);
      else if(params.gripEffect)assert.equal(nav.grip?.constructor.name,'Effect');
      else if(params.gripSettle)assert.equal(nav.grip?.constructor.name,'Settle');
      else if(params.gripPhase)assert.equal(nav.grip?.constructor.name,'Phase');
      const {events,track,setDelta}=audit(M,sim,edges,force);
      wrapped.mj_step=(m,d)=>{
        M.mj_step(m,d);
        const u=sim.applied;
        // The observer expects paired knee control on each axle.
        assert.equal(u[2],u[6]);
        assert.equal(u[10],u[14]);
        setDelta([0,.4*u[2],0,0,.4*u[10],0]);
        track(m,d);
      };
      let entry=null,finish=null,peak=0;
      const limit=10+Math.ceil((exit/v+3)*50);
      for(let i=0;i<limit;i++){
        const x=sim.d.qpos[0],s=nav.step(sim,{speed:i<10?0:v});
        const at=p=>s.time-.02*(s.x-p)/(s.x-x);
        if(entry===null&&s.x>=enter)entry=at(enter);
        peak=Math.max(peak,Math.abs(s.pitch));
        if(Math.cos(s.pitch)*Math.cos(s.roll)<Math.cos(.9))break;
        if(s.x>=exit){finish=at(exit);break}
      }
      const crossed=events.flat().filter(e=>e.crossed).length;
      const passed=finish!==null&&crossed===16;
      const actual=passed?(exit-enter)/(finish-entry):null;
      const active=events.filter(row=>row.every(e=>e.active&&e.crossed)).length;
      results.push({route:route.id,v,crossed,passed,active,
        ...(['Sense','Orbit','Arc'].includes(policy)?auditDriver(nav,policy):{}),
        actual:passed?round(actual):null,speedOK:passed&&Math.abs(actual/v-1)<=.10,
        pitchDeg:round(peak*180/Math.PI)});
    }
  } finally {sim.dispose();force.delete()}
}
assert.equal(results.length,48);
console.log(JSON.stringify(results));
"""
    cmd = ['node', '--input-type=module', '-', root / 'site']
    if conditional:
        if policy and policy != 'Conditional':
            raise ValueError('Conflicting Navigator experiments')
        policy = 'Conditional'
    if policy:
        if policy not in ('Effect', 'Conditional', 'Horizon', 'Blend', 'Chain', 'Delta', 'Sense', 'Orbit', 'Arc'):
            raise ValueError('Unknown Navigator experiment')
        cmd.append(policy)
    output = f'navigator-{policy.lower()}.json' if policy and not baseline else 'navigator.json'
    with (root / output).open('w') as f:
        subprocess.run(cmd, input=script, text=True, stdout=f, check=True)


def text(value):
    if value is None:
        return ''
    if isinstance(value, float):
        value = round(value, 8)
    return str(value)


def compare(engine, run, specs, reference, *, sweep=False):
    groups, changes = {}, []
    cases = [r for r in reference if r['engine'] == engine and (not sweep or r['test'] == 'terrain')]
    goals = {s['name']: s['goal'] for s in specs}
    for row, (spec, raw, scores) in zip(cases, terrain.records(run, specs), strict=True):
        test, route, speed, alternate = spec
        if tuple(row[k] for k in ('test', 'route', 'command_mps', 'alternate_mps')) != tuple(map(text, spec)):
            raise ValueError((engine, spec, 'Case mismatch'))
        if row['new_passed'] != 'True':
            raise ValueError((engine, spec, 'Invalid baseline'))
        if test == 'route':
            scores['passed'] &= raw['x'] >= goals[route]
        if test == 'terrain':
            if sweep:
                scores['passed'] &= raw['crossed'] == 16
            else:
                scores['passed'] &= len(raw['perAxle']) == 4 and all(
                    len(pair) == 2 and all(a['edgeMM'] is not None for a in pair)
                    for pair in raw['perAxle'])
        group = groups.setdefault(test, dict(trials=0, passed=0))
        group['trials'] += 1
        group['passed'] += int(scores['passed'])
        if test == 'sprint' and speed == 5:
            group['at_5_mps'] = {k: round(v, 8) for k, v in scores.items() if k != 'passed'}
        if 'within_10pct' in scores:
            misses = group.setdefault('outside_10pct', [])
            if not scores['within_10pct']:
                misses.append(dict(route=route, command_mps=speed, actual_mps=scores['actual_mps']))
        differences = {k: [row['new_' + k], text(v)] for k, v in scores.items()
                       if row['new_' + k] != text(v)}
        if differences:
            changes.append(dict(test=test, route=route, command_mps=speed, fields=differences))
    if 'terrain' in groups:
        group = groups['terrain']
        group['four_active_edges'] = sum(r['active'] == 4 for r in run['terrain'])
        group['active_edges'] = sum(r['active'] for r in run['terrain'])
    return dict(scores=groups, changes=changes)


def sweep_stats(rows):
    def metrics(selected):
        finish = [r for r in selected if r['passed']]
        return dict(trials=len(selected), passed=len(finish),
                    four_active_edges=sum(r['active'] == 4 for r in selected),
                    active_edges=sum(r['active'] for r in selected),
                    within_10pct=sum(r['speedOK'] for r in selected),
                    both=sum(r['active'] == 4 and r['speedOK'] for r in selected),
                    max_pitch_deg=max(r['pitchDeg'] for r in selected),
                    finish_mae_mps=round(statistics.mean(abs(r['actual']-r['v']) for r in finish), 6)
                    if finish else None)
    return dict(all=metrics(rows), stairs_80=metrics([r for r in rows if r['route'] == 'stairs_80']))


def restore(rows,engine,changes):
    """Reconstruct the published scores without editing the underlying CSV."""
    rows = [r.copy() for r in rows]
    for change in changes:
        match = [r for r in rows if r['engine']==engine and r['test']==change['test']
                 and r['route']==change['route'] and r['command_mps']==text(change['command_mps'])]
        if len(match)!=1:
            raise ValueError(('Ambiguous baseline',change))
        for field,(before,after) in change['fields'].items():
            if match[0]['new_'+field]!=before:
                raise ValueError(('Unexpected baseline score',change))
            match[0]['new_'+field] = after
    return rows


def summarize(root, specs, reference='6ba68d1'):
    path = Path('results') / REFERENCES[reference] / 'regression.json'
    raw = (base.HERE / path).read_bytes()
    prior = json.loads(raw)
    # The f791951 report verified exact agreement with both archived tables
    # and all Navigator scores. Only then can we reuse their individual rows.
    if reference == 'f791951' and (
            sha256(raw).hexdigest() != POWER_SHA256 or prior['navigator']['changes']
            or any(prior['terrain'][e]['changes'] for e in base.ENGINES)):
        raise ValueError('Expected the unchanged f791951 fixed-suite report')
    trials, terrain_hash = base.table('terrain.csv')
    navigator_trials = trials
    # Each archive stores deltas from its own predecessor. The optional
    # Navigator experiment has a different baseline from ordinary driving.
    for ref, digest in [('3b2dbe0', RECOVERY_SHA256), *STAIR_SNAPSHOTS.items()]:
        if reference in ('6ba68d1', 'f791951'):
            break
        snapshot = (base.HERE / 'results' / REFERENCES[ref] / 'regression.json').read_bytes()
        if sha256(snapshot).hexdigest() != digest:
            raise ValueError(f'Changed {ref} regression data')
        report = json.loads(snapshot)
        navigator_trials = restore(navigator_trials, 'wasm', report['navigator']['changes'])
        for engine in base.ENGINES:
            trials = restore(trials, engine, report['terrain'][engine]['changes'])
        if ref == reference:
            break
    people, crowd_hash = base.table('crowd.csv')
    if (len(trials), len(people)) != (154, 200) or prior['reference_sha256'] != {
            'terrain.csv': terrain_hash, 'crowd.csv': crowd_hash}:
        raise ValueError(f'Expected the complete fixed suite matched by {reference}')
    result = {
        'scope': prior['scope'],
        'reference': f'{reference}:d1_mac/{path.as_posix()}',
        'reference_sha256': prior['reference_sha256'],
        'comparison': 'Changed fields as [previous, current] at archived precision. '
                      'Route digests cover qpos, qvel and ctrl at 50 Hz. Unchanged physical pass criteria.',
        'gap': prior['gap'],
        'terrain': {},
        'crowd': {e: base.crowd_report(root, e, people) for e in base.ENGINES},
    }
    for engine in base.ENGINES:
        run = json.loads((root / f'{engine}.json').read_text())
        result['terrain'][engine] = compare(engine, run, specs, trials)
    deployed = json.loads((root / 'navigator.json').read_text())
    sweep = compare('wasm', dict(routes=[], sprint=dict(records=[]), terrain=deployed),
                    [], navigator_trials, sweep=True)
    before = [dict(v=float(r['command_mps']), route=r['route'], actual=float(r['new_actual_mps']),
                   active=int(r['new_active_edges']), pitchDeg=float(r['new_peak_pitch_deg']),
                   speedOK=r['new_within_10pct'] == 'True', passed=r['new_passed'] == 'True')
              for r in navigator_trials if r['engine'] == 'wasm' and r['test'] == 'terrain']
    result['navigator'] = dict(
        scope='Extra WASM sweep through Navigator.step with the optional load-transfer gait '
              'when available versus the selected release. '
              'Six routes at 0.45 to 0.80 m/s. Four edges require 16 forward wheel crossings. '
              'An active edge requires all four wheels to flex and rise >10 mm for 20 ms '
              'before touching the new tread. Both requires four active edges and speed within 10%.',
        previous=sweep_stats(before), current=sweep_stats(deployed),
        changes=sweep['changes'], outside_10pct=sweep['scores']['terrain']['outside_10pct'])
    if reference in STAIR_REFERENCES and result['navigator']['previous'] != prior['navigator']['current']:
        raise ValueError(f'Reconstructed Navigator baseline differs from {reference}')
    passed = sum(g['passed'] for report in result['terrain'].values() for g in report['scores'].values())
    extra = sweep['scores']['terrain']['passed']
    path = root / 'regression.json'
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'{passed}/154 nominal, 200/200 exact pedestrian matches, {extra}/48 Navigator.', path)
    if passed != 154 or extra != 48:
        raise ValueError('Nominal passage regression')


def main():
    from .drive_build import build
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workdir', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--reference', choices=REFERENCES, default='6ba68d1')
    args = parser.parse_args()
    root = args.workdir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    build(root / 'site')
    specs = list(terrain.scenarios())
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(base.collect, root, e, specs) for e in base.ENGINES]
        jobs.append(pool.submit(collect_navigator, root))
        jobs.extend(pool.submit(base.collect_people, root, e, *suite)
                    for suite in base.SUITES for e in base.ENGINES)
        for job in jobs:
            job.result()
    summarize(root, specs, args.reference)


if __name__ == '__main__':
    main()
