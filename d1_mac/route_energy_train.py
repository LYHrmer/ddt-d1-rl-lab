"""Fit D1 mechanical and motor-side energy heads from route-level returns.

Targets are simulation telemetry. Friction and post-travel measurements are
labels or experiment metadata only, never available at route selection.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent/'results/nav_energy'


def key(r):
    return (r['dt'],r['choice'],r['x'],r['y'],r['map'],r['stops'],r['mu'] or 0)


def unpack(r):
    f = r['features']
    assert f['time'] == r['dt'] and f['arm'] == r['decision']
    p = f['path']
    z = p + f['actions'] + [f['stops']] + [int(r['dt']==d) for d in (20,40,80)]
    e = r['energy']
    return p, z, [r['turn'],r['starts'],e['slipM'],e['wheelJ'],e['legJ'],r['joules']]


def fit_linear(x, y, ridge):
    mean = x.mean(0)
    scale = x.std(0)
    scale[scale<1e-7] = 1.
    z = (x-mean)/scale
    gram = np.einsum('ni,nj->ij',z,z)
    rhs = np.einsum('ni,nj->ij',z,y-y.mean(0))
    slope = np.linalg.solve(gram+ridge*np.eye(z.shape[1]),rhs)
    if not np.isfinite(slope).all():
        raise ValueError('Non-finite ridge coefficients')
    return dict(mean=mean,scale=scale,rows=np.c_[slope.T,y.mean(0)])


def forward(m, z):
    return np.einsum('j,ij->i',(z-m['mean'])/m['scale'],m['rows'][:,:-1])+m['rows'][:,-1]


def fit(rows, ridge):
    p,z,y = map(np.array,zip(*map(unpack,rows)))
    # Auxiliary motion heads supervise the costs of turning, repeated
    # launches and wheel slip. Inference only uses their forecasts.
    motion = fit_linear(z,y[:,:3],ridge)
    power = fit_linear(np.c_[z,y[:,:3]],y[:,3:],ridge)
    by_group = defaultdict(list)
    for i,r in enumerate(rows):
        if not r['stops'] and not r['mu']:
            by_group[str(r['dt'])+'/'+r['choice']].append(i)
    slopes = []
    for ids in by_group.values():
        for i in ids:
            for j in ids:
                d = p[j,0]-p[i,0]
                if d>0.1 and np.max(np.abs(p[j,1:11]-p[i,1:11]))<1e-6 and p[j,-1]==p[i,-1]:
                    slopes.append((y[j]-y[i])/d)
    # Pair scheduled holds with the no-hold trial on that same surface.
    base = {key(r)[:5]:i for i,r in enumerate(rows) if not r['stops'] and not r['mu']}
    increments = [(y[i]-y[base[key(r)[:5]]])/r['stops'] for i,r in enumerate(rows)
                  if r['stops'] and not r['mu'] and key(r)[:5] in base]
    scale = np.ptp(p,axis=0)
    scale[scale<1e-6] = 1.
    groups = {g:[[p[i],y[i]] for i in ids] for g,ids in by_group.items()}
    return dict(groups=groups,motion=motion,power=power,scale=scale,
                stop=np.median(increments,axis=0), rate=np.median(slopes,axis=0),
                maxStops=max(r['stops'] for r in rows))


def predict(m, r, k):
    p,z,_ = unpack(r)
    motion = forward(m['motion'],z)
    linear = np.r_[motion,forward(m['power'],np.r_[z,motion])]
    bank = m['groups'][str(r['dt'])+'/'+r['choice']]
    d2 = np.array([np.sum(((point-p)/m['scale'])**2) for point,v in bank])
    ids = np.argsort(d2,kind='stable')[:k]
    corrected = [bank[i][1]+m['rate']*(p[0]-bank[i][0][0]) for i in ids]
    estimate = np.average(corrected,axis=0,weights=1/np.maximum(d2[ids],1e-12))
    return linear,estimate+r['stops']*m['stop'],d2.min()


def grip_response(rows, probes, cruise):
    """Fit friction response from paired trials with identical scheduled stops.

    Probes stop at two metres, before the first service stop. Surface labels
    match paired training experiments but are never exported to the planner.
    """
    def heading(r):
        a,b = r['legs'][0][:2]
        return round(float(np.arctan2(b['y']-a['y'],b['x']-a['x']))-r['yaw0'],5)

    def slip(s):
        return s['slipM']/s['distance']

    readings = {(r['dt'],round(r['heading'],5),r['mu']):slip(r['prefix']) for r in probes}
    dry = {key(r)[:-1]:r for r in rows if r['mu'] is None}
    response = defaultdict(list)
    for r in rows:
        if not r['mu']:
            continue
        ref = dry[key(r)[:-1]]
        angle = heading(r)
        offset = readings[r['dt'],angle,r['mu']]-readings[r['dt'],angle,None]
        delta = [r['energy'][k]-ref['energy'][k] for k in ('electricJ','slipM')]
        response[abs(angle)].append((offset,delta))
    slopes = {}
    for angle,pairs in response.items():
        x,y = map(np.array,zip(*pairs))
        slopes[angle] = np.sum(x[:,None]*y,axis=0)/np.sum(x*x)
    bounds = {(dt,h):(rate,max(v for (t,a,_),v in readings.items() if (t,a)==(dt,h)))
              for (dt,h,mu),rate in readings.items() if mu is None}
    grip = [[dt,h,*limits,*slopes[abs(h)]] for (dt,h),limits in sorted(bounds.items())]
    # No scheduled stops: traction can change the path and remove enough
    # turning to offset the slip loss. Require a positive lower quartile
    # across matched trials before adding the median excess motor energy.
    strata = defaultdict(list)
    for r in rows+cruise:
        if r['stops'] or not r['mu']:
            continue
        dt,h = r['dt'],heading(r)
        lo,hi = bounds[dt,h]
        rate = slip(r['prefix']) if r.get('prefix') else readings[dt,h,r['mu']]
        ref = dry[key(r)[:-1]]
        delta = r['energy']['electricJ']-ref['energy']['electricJ']
        strata[r['mu']].append(((rate-lo)/(hi-lo),delta))
    knots = [[0.,0.]]
    for pairs in strata.values():
        offsets,delta = np.array(pairs).T
        reliable = np.quantile(delta,.25)>0
        knots.append([float(np.quantile(offsets,.5 if reliable else .75)),
                      float(np.median(delta)) if reliable else 0.])
    return grip,sorted(knots)


def train(rows, probes, cruise):
    assert all(r['completed'] and r['holds']==r['stops'] and r['engine']=='native' for r in rows)
    assert len(set(map(key,rows+cruise))) == len(rows)+len(cruise)
    assert all(r['completed'] and not r['holds'] and not r['stops'] and r['mu']
               and r['engine']=='native' for r in cruise)
    # All four command periods, maps, perturbations and duplicate routes for
    # one destination stay in the same fold.
    goals = sorted(set((r['x'],r['y']) for r in rows))
    folds = [[r for r in rows if (r['x'],r['y'])==g] for g in goals]
    truth = np.array([unpack(r)[2] for fold in folds for r in fold])
    best = np.inf
    paired_error = None
    for ridge in [.05,1.,10.,100.]:
        models = [fit([r for j,f in enumerate(folds) if j!=i for r in f],ridge) for i in range(len(folds))]
        for k in [1,2,4,8]:
            a,b,d = map(np.array,zip(*(predict(m,r,k) for m,fold in zip(models,folds) for r in fold)))
            # Use one mixture for the wheel and leg heads: the objective
            # is MAE of their sum. Auxiliary metrics are tuned separately.
            grid = np.linspace(0,1,21)
            error = np.maximum(0,b+grid[:,None,None]*(a-b))-truth
            mae = np.abs(error).mean(1)
            mae[:,3] = mae[:,4] = np.abs(error[:,:,3:5].sum(2)).mean(1)
            if mae[:,3].min()<best:
                best = float(mae[:,3].min())
                # A tiny predicted difference is not a robust reason to
                # overturn an existing plan. Learn resolution from differences
                # in held-out route costs, excluding single-arm stress runs.
                held = defaultdict(list)
                residuals = error[mae[:,3].argmin(),:,3:5].sum(1)
                for r,res in zip((r for f in folds for r in f),residuals):
                    if not r['stops'] and not r['mu']:
                        held[r['dt'],r['map'],r['x'],r['y']].append(res)
                paired_error = np.median([abs(a-b) for values in held.values()
                                          for i,a in enumerate(values) for b in values[:i]])
                chosen = dict(k=k,mix=grid[mae.argmin(0)],ridge=ridge,
                              support=float(d.max()),cvElectricMAE=best)
    chosen['tieJ'] = float(paired_error)
    model = fit(rows,chosen['ridge'])
    model.update(chosen)
    model['grip'],model['cruise'] = grip_response(rows,probes,cruise)
    # Reference baselines. Fit units on training runs only.
    x = np.array([[r['previous']['joules'],r['previous']['seconds']] for r in rows])
    y = np.array([r['energy']['electricJ'] for r in rows])
    ratio = float(x[:,0]@y/(x[:,0]@x[:,0]))
    affine = np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
    return model,dict(episodes=len(rows),cruisePairs=len(cruise),goals=len(goals),ratio=ratio,affine=affine,**chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files',nargs='+',type=Path)
    parser.add_argument('--probes',required=True,type=Path)
    parser.add_argument('--cruise',required=True,type=Path)
    parser.add_argument('--out',type=Path,default=ROOT)
    args = parser.parse_args()
    rows = [json.loads(s) for f in args.files for s in f.read_text().splitlines()]
    rows.sort(key=key)
    probes = sorted(map(json.loads,args.probes.read_text().splitlines()),key=key)
    cruise = sorted(map(json.loads,args.cruise.read_text().splitlines()),key=key)
    if any(r.get('motorParameters')!=rows[0].get('motorParameters') for r in rows+cruise):
        raise ValueError('Cannot mix motor calibrations')
    if rows[0].get('motorParameters') and args.out.resolve()==ROOT.resolve():
        raise ValueError('Use --out for a separate calibration, simulator and policy must match')
    model,summary = train(rows,probes,cruise)
    args.out.mkdir(parents=True,exist_ok=True)
    def js(v):
        return json.dumps(v,allow_nan=False,separators=(',',':'),default=lambda a:a.tolist())
    (args.out/'policy.js').write_text('export const energyPolicy='+js(model)+';\n')
    (args.out/'training.json').write_text(js(summary)+'\n')
    (args.out/'train.jsonl').write_text(''.join(js(r)+'\n' for r in rows))
    (args.out/'probes.jsonl').write_text(''.join(js(r)+'\n' for r in probes))
    (args.out/'cruise.jsonl').write_text(''.join(js(r)+'\n' for r in cruise))
    print(js(summary))


if __name__=='__main__':
    main()
