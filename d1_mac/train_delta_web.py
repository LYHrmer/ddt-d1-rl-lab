"""Fit paired continuous action advantages and calibrated contact-impulse heads."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from .train_chain_web import returns

SEED = 625037
WIDTH = 38
LIMIT = [1., 1., .35, .35]
# Hold out entire ramp families, including their four surfaces, for scale calibration.
CALIBRATE = (2, 5, 9, 13, 17, 22, 26, 30)


def blocks(y, a):
    # State-dependent diagonal concave value. Its unconstrained optimum is
    # available analytically. The linear traction model uses the same actions.
    slope = y[:, None, :4]
    curvature = .4*y[:, None, 4:8].sigmoid()
    value = (slope*a-.5*curvature*a.square()).sum(-1)
    mu = 4*y[:, 8:9] + (a*y[:, None, 9:13]).sum(-1)
    var = .15 + (y[:, 13:14]+1).clamp(-4, 5).exp()
    return value, mu, var


def write(out, name, obj):
    (out/(name+'.json')).write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False)+'\n')


def fit(out):
    torch.set_num_threads(1)
    trials = sorted((t for i in range(3) for t in json.loads((out/f'labels{i}.json').read_text())),
                    key=lambda t:t['index'])
    assert [t['index'] for t in trials] == list(range(159))
    data, groups, log = [], [], []
    for t in trials:
        rows = []
        for s in t['samples']:
            a = np.array([r['action'] for r in s['arms']])
            x = np.array(s['x'])
            y = np.array([returns(r)[0] for r in s['arms']])
            front = np.array([r['short']['traction'][7] for r in s['arms']])
            full = [r['short']['period']==10 for r in s['arms']]
            ok = [r['full']['passed'] for r in s['arms']]
            assert a.shape == (8, 4) and x.shape == (WIDTH,) and (a[0]==x[31:35]).all()
            assert (abs(a)<=LIMIT).all()
            rows.append(dict(ticks=s['ticks'], x=s['x'], actions=a.tolist(), returns=y.tolist(),
                             actual=front.tolist(), full=full, passed=ok))
            groups.append(t['index'])
            data.append((x, a/LIMIT, y, front, full))
        log.append(dict(index=t['index'], c=t['c'], rows=rows))
    # Every action for one state stays together in the same training batch.
    x, a, y, front, full = [torch.tensor(np.array(v),dtype=torch.float32) for v in zip(*data)]
    assert all(z.isfinite().all() for z in (x,a,y,front,full))
    ids = torch.tensor(groups)
    cal = torch.isin(ids//4, torch.tensor(CALIBRATE)) & (ids<128)
    train = ~cal
    center = x[train].mean(0)
    scale = x[train].std(0).clamp_min(.02)
    xn = ((x-center)/scale).clamp(-4.,4.)
    # Scale returns by one common positive function per state to preserve
    # pairwise order. Targets span all seven changes from the Chain command.
    d = y-y[:, :1]
    score = d/(.35+d.abs().amax(1,keepdim=True))
    ensemble, means, variances, values = [], [], [], []
    for j in range(5):
        torch.manual_seed(SEED+j)
        net = nn.Sequential(nn.Linear(WIDTH,40),nn.Tanh(),nn.Linear(40,24),nn.Tanh(),nn.Linear(24,14))
        opt = torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.02)
        # Sample entire trajectories with replacement, not individual arms.
        eligible = torch.unique(ids[train])
        draw = eligible[torch.randint(len(eligible),(len(eligible),))]
        bag = torch.cat([(ids==n).nonzero().flatten() for n in draw])
        for epoch in range(62):
            for b in bag[torch.randperm(len(bag))].split(64):
                q, mu, var = blocks(net(xn[b]),a[b])
                relative = (q-q[:, :1])-score[b]
                residual = (mu-front[b])*full[b]
                nll = .5*((residual.square()/var+var.log())*full[b]).mean()
                loss = (relative.square().mean()+.55*relative.var(1).mean()
                        +.04*nll+.012*residual.var(1).mean())
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            q, mu, var = blocks(net(xn),a)
            means.append(mu)
            variances.append(var)
            values.append(q)
        ensemble.append([[m.weight.tolist(),m.bias.tolist()] for m in net if isinstance(m,nn.Linear)])
    preds = torch.stack(means)
    mean = preds.mean(0).clamp_min(0.)
    raw = (preds.var(0,unbiased=False)+torch.stack(variances).mean(0)).sqrt()
    mask = (cal[:,None] & full.bool())
    z = (front[mask]-mean[mask])/raw[mask]
    factor = float(z.square().mean().sqrt())
    pred = torch.stack(values).mean(0)
    pairs = torch.triu_indices(8,8,offset=1)
    left, right = pairs
    ref = d[cal][:,left]-d[cal][:,right]
    gap = pred[cal][:,left]-pred[cal][:,right]
    important = abs(ref)>.1
    advantage = dict(pairs=int(important.sum()),correct=int(((gap*ref>0)&important).sum()))
    outcomes = sum(len(set(r['passed']))>1 for t in log for r in t['rows'])
    stats = dict(trajectories=len(log),decisions=len(data),branches=8*len(data),
                 outcomeChanged=outcomes,fitStates=int(train.sum()),calibrationStates=int(cal.sum()),
                 calibrationPairs=advantage,completeCalibration=int(mask.sum()),scale=factor)
    print(stats)
    write(out,'heads',dict(version=1,center=center.tolist(),scale=scale.tolist(),nets=ensemble,
                           sigma=factor,mean=float(front[train][full[train].bool()].mean())))
    write(out,'training',dict(stats,calibrationFamilies=CALIBRATE,trials=log))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    fit(p.parse_args().out)
