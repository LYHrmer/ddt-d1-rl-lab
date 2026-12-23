"""Frozen, paired timing benchmark. Run in the Mac checkout.

    .venv_mac/bin/python -m d1_mac.timing_eval ../D1-Timing --weights PATH --jobs 4

Only Driver and TimingDriver see sensor observations. The simulator, timing
recorder and audit are identical in both arms. Holdout rows must not be
used for tuning. The 105 archived auto rows are development cases.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path

from .mixed import Driver, episode, course, START, DT
from .mixed_eval import write_csv

ARCHIVE = Path(__file__).parent / 'results/mixed'
KEY = ('kind','layout','offset','grade_deg','seed','start','speed')
AXLES = ('front','rear')
DELAY_MS = round(1000*DT)


def key(row):
    return (row['kind'], *(float(row[k]) for k in KEY[1:]))


def archived(name):
    """Index by physical conditions rather than row order."""
    records = {}
    with (ARCHIVE / name).open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['mode']!='auto':
                continue
            ident = key(row)
            if 'step' in row:
                ident += (int(row['step']),)
            if ident in records:
                raise ValueError(f'Duplicate archived case {ident}')
            records[ident] = row
    return records


def cases(reference):
    for old in reference.values():
        yield dict(split='published', kind=old['kind'], layout=int(old['layout']),
                   offset=float(old['offset']), grade_deg=float(old['grade_deg']),
                   seed=int(old['seed']), start=float(old['start']), speed=float(old['speed']))
    # Fixed before running the timing model. Different layouts, speeds, edge
    # distances and body starts, with unchanged stair height, tread and count.
    for kind in ('stairs','mixed'):
        for speed in (.475,.575,.675,.775):
            for i,(x,shift,grade) in enumerate(((-.106,-.128,3.7),(.031,.074,4.2),(.119,.237,4.7))):
                yield dict(split='holdout',kind=kind,layout=801+i,offset=shift,
                           grade_deg=grade if kind=='mixed' else 0.,
                           seed=41+i,start=x,speed=speed)


class Recorder:
    """Timestamp actual retraction commands, distinct from preparation pulses."""
    def __init__(self,driver,mode):
        self.driver,self.mode = driver,mode
        self.flex = {axle:[] for axle in AXLES}
        self.down = {axle:False for axle in AXLES}

    def step(self,tick,*args):
        wheel,delta,edges = self.driver.step(tick,*args)
        for j,axle in enumerate(AXLES):
            active = bool(delta[1+3*j]<-.05)
            if active and not self.down[axle]:
                self.flex[axle].append(tick*DELAY_MS)
            self.down[axle] = active
        return wheel,delta,edges

    def annotate(self,row,risers):
        for axle,events in self.flex.items():
            prefix = axle+'_'
            row[prefix+'first_flex_ms'] = events[0] if events else None
            row[prefix+'flex_count'] = len(events)
            row[prefix+'flex_times_ms'] = json.dumps(events,separators=(',',':'))
            # Match fresh onsets after prior axle support, before this axle's
            # first contact. No inferred onset if a wheel never touched down.
            loaded = 0
            for r in risers:
                touch = r[prefix+'first_ms']
                issue = None
                if loaded is not None and touch is not None and r[prefix+'commanded']:
                    issue = next((t for t in events if loaded<=t+DELAY_MS<touch),None)
                r[prefix+'flex_ms'] = issue
                r[prefix+'lead_ms'] = None if issue is None else touch-issue-DELAY_MS
                loaded = r[prefix+'loaded_ms']


def run(job):
    case,weights = job
    kind,speed,seed = case['kind'],case['speed'],case['seed']
    world = course(kind,seed=case['layout'],grade=case['grade_deg'],offset=case['offset'])
    brake = START+round((5. if kind=='stairs' else 8.5)/speed/DT)
    models = [('auto',Driver(seed,'auto'))]
    if weights is not None:
        from .timing import TimingDriver
        models.append(('timing',TimingDriver(seed,weights)))
    rows,details = [],[]
    for mode,model in models:
        recorder = Recorder(model,mode)
        row,risers,_ = episode(world,recorder,speed,brake,case['start'])
        recorder.annotate(row,risers)
        rows.append({**case,**row})
        details.extend({**case,'mode':mode,**r} for r in risers)
    return rows,details


def verify(row,old):
    for name,expected in old.items():
        actual = row[name]
        if ('' if actual is None else str(actual))==expected:
            continue
        if isinstance(actual,float) and expected and math.isclose(actual,float(expected),rel_tol=1e-7,abs_tol=1e-8):
            continue
        raise ValueError(f'Archived auto mismatch for {key(row)} {name}: {expected} vs {actual}')


def paired(rows):
    by_case = {}
    for row in rows:
        ident = key(row)
        if ident not in by_case:
            by_case[ident] = {k:row[k] for k in ('split',*KEY)}
        record = by_case[ident]
        for name in ('park_pass','active_pass','steps_active','steps_passed','first_action_ms',
                     'front_first_flex_ms','rear_first_flex_ms','max_pitch_deg','rollback_mm'):
            record[row['mode']+'_'+name] = row[name]
    for record in by_case.values():
        for metric in ('park_pass','active_pass','steps_active'):
            record['change_'+metric] = record['timing_'+metric]-record['auto_'+metric]
    return list(by_case.values())


def summarize(rows):
    result = {}
    for split,kind,mode in dict.fromkeys((r['split'],r['kind'],r['mode']) for r in rows):
        part = [r for r in rows if (r['split'],r['kind'],r['mode'])==(split,kind,mode)]
        n = len(part)
        opportunities = n*dict(stairs=4,mixed=1,plain=0)[kind]
        sums = {k:sum(r[k] for r in part) for k in
                ('clean','complete','park_pass','steps_passed','steps_active','active_pass')}
        sums.update(n=n,steps=opportunities,triggered=sum(r['bursts']>0 for r in part),
                    park_rate=sums['park_pass']/n,
                    active_pass_rate=sums['active_pass']/n if opportunities else None,
                    active_step_rate=sums['steps_active']/opportunities if opportunities else None,
                    max_pitch_deg=max(r['max_pitch_deg'] for r in part))
        result.setdefault(split,{}).setdefault(kind,{})[mode] = sums
    return result


def evaluate(out,weights,jobs):
    reference = archived('episodes.csv')
    steps = archived('risers.csv')
    tests = list(cases(reference))
    if len(reference)!=105 or len(steps)!=225 or len(tests)!=129 or len({key(c) for c in tests})!=129:
        raise ValueError('Expected 105 distinct auto cases with 225 risers and 24 additional cases')
    digest = hashlib.sha256(weights.read_bytes()).hexdigest() if weights else None
    rows,details = [],[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,(part,events) in enumerate(pool.map(run,((c,weights) for c in tests)),1):
            if part[0]['split']=='published':
                verify(part[0],reference[key(part[0])])
                for r in events:
                    if r['mode']=='auto':
                        verify(r,steps[key(r)+(r['step'],)])
            rows.extend(part)
            details.extend(events)
            if i%15==0 or i==len(tests):
                print(f'Completed {i}/{len(tests)} paired scenarios',flush=True)
    if weights and digest!=hashlib.sha256(weights.read_bytes()).hexdigest():
        raise RuntimeError('Model changed during evaluation')
    summary = summarize(rows)
    summary.update(weights_sha256=digest,archive_episodes_verified=len(reference),
                   archive_risers_verified=len(steps))
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/'episodes.csv',rows)
    write_csv(out/'risers.csv',details)
    if weights:
        write_csv(out/'pairs.csv',paired(rows))
    report = json.dumps(summary,indent=2,allow_nan=False)
    (out/'summary.json').write_text(report+'\n')
    print(report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--weights',type=Path)
    source.add_argument('--baseline-only',action='store_true',help='Only reproduce auto, including holdout')
    parser.add_argument('--jobs',type=int,default=1)
    args = parser.parse_args()
    evaluate(args.out,args.weights,args.jobs)
