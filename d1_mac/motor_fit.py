"""Two independent, CPU-only calibration workflows.

python -m d1_mac.motor_fit reference PATH_TO_CHECKOUT --out reference_fit.json
python -m d1_mac.motor_fit d1 axes.csv --bus group --out coefficients.json

D1 CSV header: time_s,group,motor,omega_rad_s,torque_nm,bus_w
Use signed output-shaft measurements. Repeat the synchronized DC power (W,
positive into the drives, excluding auxiliaries) on each energized axis row.
Use one fixed roster of axes per meter, one row per motor and time, in time
order. A group meter covers either wheel or leg axes. A shared meter covers
both. Distinct idle watts per axis are unidentifiable on one shared bus, so
supply at least one independent idle measurement with --wheel-idle or
--leg-idle. The reference repository uses unrelated units and hardware.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


GROUPS = ('wheel', 'leg')
KEYS = tuple(group+suffix for group in GROUPS for suffix in ('Copper','Speed','Idle'))
FIELDS = ('time_s','group','motor','omega_rad_s','torque_nm','bus_w')


def solve(x, y, nonnegative=True):
    """Scaled least squares with at most 6 parameters. Check every NNLS face."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n, k = x.shape
    if not 0 < k <= 6 or y.shape != (n,) or n <= k:
        raise ValueError('Need more independent power observations than free coefficients')
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError('Non-finite regression input')
    scale = np.sqrt((x*x).sum(axis=0))
    if (scale == 0).any() or not np.isfinite(scale).all():
        raise ValueError('Unexcited or invalid motor feature')
    # Orthogonal projection preserves the minimizer without squaring the
    # condition number. The residual orthogonal to Q is constant on all faces.
    q, r = np.linalg.qr(x/scale, mode='reduced')
    cond = float(np.linalg.cond(r))
    if not math.isfinite(cond) or cond > 1.e7:
        raise ValueError('Unidentifiable loss coefficients: vary speed and torque independently')
    target = np.einsum('ij,i->j',q,y)
    best = np.zeros(k)
    cost = np.sum(target**2)
    for mask in range((1<<k)-1,0,-1):
        use = [j for j in range(k) if mask & (1<<j)]
        fit = np.linalg.lstsq(r[:,use],target,rcond=None)[0]
        if nonnegative and np.any(fit < 0):
            continue
        err = np.sum((np.einsum('ij,j->i',r[:,use],fit)-target)**2)
        if err <= cost:
            best[:] = 0.
            best[use] = fit
            cost = err
        if len(use) == k:
            break
    return best/scale, cond


def errors(actual, predicted):
    delta = predicted-actual
    return dict(samples=len(delta), maeW=float(np.mean(np.abs(delta))),
                rmseW=float(np.sqrt(np.mean(delta**2))), biasW=float(np.mean(delta)))


def _read_axes(path, bus):
    if bus not in ('group','shared'):
        raise ValueError('Expected group or shared metering')
    index, rosters, last = {}, {}, {}
    powers, axes = [], []
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f,strict=True)
        if not rows.fieldnames or sorted(rows.fieldnames) != sorted(FIELDS):
            raise ValueError('Expected columns '+','.join(FIELDS))
        for row in rows:
            if None in row or not all(v and v.strip() for v in row.values()):
                raise ValueError(f'Missing or extra field on line {rows.line_num}')
            group, motor = row['group'], row['motor'].strip()
            if group not in GROUPS:
                raise ValueError('Axis group must be wheel or leg')
            t, w, tau, p = (float(row[k]) for k in ('time_s','omega_rad_s','torque_nm','bus_w'))
            meter = group if bus == 'group' else 'shared'
            if not all(map(math.isfinite,(t,w,tau,p))) or t < last.get(meter,0.):
                raise ValueError(f'Non-finite value or invalid time on line {rows.line_num}')
            last[meter] = t
            key = meter,t
            if key not in index:
                index[key] = len(powers)
                powers.append(p)
                rosters[key] = set()
            j = index[key]
            if p != powers[j] or (group,motor) in rosters[key]:
                raise ValueError(f'Conflicting bus power or duplicate motor on line {rows.line_num}')
            rosters[key].add((group,motor))
            axes.append((j,GROUPS.index(group),w,tau))
    if not axes or {a[1] for a in axes} != {0,1}:
        raise ValueError('Need observations from both wheel and leg axes')
    expected = {}
    for (meter,t), ids in rosters.items():
        if ids != expected.setdefault(meter,ids):
            raise ValueError(f'Incomplete or changing motor roster on {meter} bus at {t} s')
    return np.asarray(axes).T, np.asarray(powers)


def fit_d1(path, *, bus='group', regen=0., wheel_idle=None, leg_idle=None):
    """Return EnergyMeter parameters and an in-sample audit in watts.

    For incomplete recovery, only all-motoring snapshots are guaranteed
    linear for every nonnegative loss vector. Evaluate the resulting model
    on all snapshots, clipping electrical power per axis before summation.
    """
    if not 0 <= regen <= 1:
        raise ValueError('regen must be between zero and one')
    fixed = {k:v for k,v in [(2,wheel_idle),(5,leg_idle)] if v is not None}
    if any(not math.isfinite(v) or v<0 for v in fixed.values()):
        raise ValueError('Idle watts must be finite and nonnegative')
    if bus == 'shared' and not fixed:
        raise ValueError('Shared bus cannot separate two idle terms. Measure at least one idle term.')
    (sample, group, w, tau), power = _read_axes(path,bus)
    if regen == 0 and np.any(power < 0):
        raise ValueError('Negative measured bus power conflicts with zero recovery')
    idx = sample.astype(int)
    n = len(power)

    def total(values):
        return np.bincount(idx,weights=values,minlength=n)

    with np.errstate(over='raise', invalid='raise'):
        shaft = w*tau
        x = np.stack([total((group == g)*feature) for g in range(2)
                      for feature in (tau*tau,w*w,np.ones_like(w))],axis=1)
        used = np.ones(n,bool) if regen == 1 else total(shaft<0)==0
        residual = power-total(shaft)
        k = np.zeros(6)
        for j,value in fixed.items():
            k[j] = value
            residual -= value*x[:,j]
        free = [j for j in range(6) if j not in fixed]
        k[free], cond = solve(x[used][:,free],residual[used])
        start = 3*group.astype(int)
        signed = shaft+k[start]*tau**2+k[start+1]*w**2+k[start+2]
        estimate = total(np.maximum(signed,0.)+regen*np.minimum(signed,0.))
        metrics = dict(bus=bus, axisRows=len(w), scaledCondition=cond,
                       fixedIdle={KEYS[i]:float(v) for i,v in fixed.items()},
                       fit=errors(power[used],estimate[used]),
                       all=errors(power,estimate),
                       brakingExcluded=int(np.count_nonzero(~used)))
        if not used.all():
            metrics['braking'] = errors(power[~used],estimate[~used])
    return dict(zip(KEYS,map(float,k)),regen=float(regen)), metrics


# Whole-file split, independent of test labels. Several excitation logs have
# a conspicuous pile-up near +0.818817 or -0.818848 on the current channel.
TRAIN = ('constantspeed','ramp','sin3','sin_0.25')
STRESS = ('ramp2','sin','sin2','sin_4')
TEST = ('test1','test2','test3','test4')
REVISION = '53ff95406c1d082ca1cff834db0c7d4119d311fc'


def _reference_file(path):
    """Reconstruct the independent variables of power_model.m, not the C PID."""
    rpm = 'motor_chassis[0].speed_rpm'
    fields = ('current','give_current',rpm,'timestamp_current','timestamp_give_current',
              'timestamp_'+rpm)
    repeats = 0
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.reader(f,delimiter=';',strict=True)
        header = next(rows,[])
        if len(set(header))!=len(header) or not set(fields).issubset(header):
            raise ValueError(f'Unexpected reference columns in {path.name}')
        columns = [header.index(name) for name in fields]

        def numbers():
            nonlocal repeats
            for row in rows:
                if row == header:
                    repeats += 1
                    continue
                if len(row)!=len(header):
                    raise ValueError(f'Incomplete row in {path.name} at {rows.line_num}')
                for i in columns:
                    yield float(row[i])

        data = np.fromiter(numbers(),float).reshape(-1,len(fields))
    if not len(data) or not np.isfinite(data).all():
        raise ValueError('Empty or non-finite measurements in '+path.name)
    current, command, rpm, t, tc, tr = data.T
    # Preserve both signs. Only the shaft term converts command counts to A.
    # The quadratic current term in MATLAB still takes raw command counts.
    torque = (.3*187/3591)*(20/16384)*command
    x = np.column_stack((rpm**2,command**2,np.ones(len(t))))
    y, shaft = 24.56*current, torque*rpm/9.55
    stats = dict(repeatedHeaders=repeats, nearLimit=int((np.abs(current)>=.818).sum()),
                 negativeBus=int((current<0).sum()), negativeShaft=int((shaft<0).sum()),
                 maxSkewMs=int(max(np.max(abs(t-tc)),np.max(abs(t-tr)))),
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return x,y,shaft,stats


def reference(checkout):
    """Report the reference fit in its native units. Never emit D1 keys here."""
    base = Path(checkout)/'model_fit'/'datasets'
    data = {name:_reference_file(base/(name+'.csv')) for name in TRAIN+STRESS+TEST}

    def combine(files):
        return [np.concatenate([data[name][i] for name in files]) for i in range(3)]

    def regression(files, nonnegative):
        x,y,shaft = combine(files)
        k,cond = solve(x,y-shaft,nonnegative)

        def score(names):
            x,y,shaft = combine(names)
            return errors(y,shaft+np.einsum('ij,j->i',x,k))

        summary = dict(speedWPerRpm2=float(k[0]), commandWPerCount2=float(k[1]),
                       idleW=float(k[2]), scaledCondition=cond, fit=score(files),
                       holdout=score(TEST))
        return summary,score

    raw,_ = regression(TRAIN+STRESS,False)
    fit,score = regression(TRAIN,True)
    fit['stress'] = score(STRESS)
    audits = {}
    for group,files in [('train',TRAIN),('stress',STRESS),('holdout',TEST)]:
        for name in files:
            audits[name+'.csv'] = dict(split=group,**data[name][3],**score([name]))
    return dict(source='https://github.com/LYHrmer/Motor-modeling-and-power-control/tree/'
                +REVISION+'/model_fit', sourceUnits='RoboMaster C620 command counts, rpm, W',
                d1Calibration=False,
                model='24.56 * current = (0.3 * 187/3591) * (20/16384) * give_current * rpm/9.55'
                      ' + k1 * rpm^2 + k2 * give_current^2 + c',
                scoring='Signed bus watts, prediction minus observation, unweighted per CSV row.',
                rawOLS=raw, screenedNNLS=fit, files=audits,
                limitations=[
                    'The eight non-test files form the raw fit. Four have repeated readings near '
                    'the current endpoints (|current| >= 0.818 A counted). They are reported '
                    'separately as stress data in the constrained fit. Clipping is suspected, not proven.',
                    'All test files are held out intact. Long files dominate the pooled error.',
                    'Original row pairing is preserved despite timestamp skew. Only exact repeated '
                    'header lines are skipped. Voltage is assumed fixed, not measured per sample.',
                    'Torque uses give_current rather than the device feedback field given_current. '
                    'The fit is specific to these logs and cannot calibrate D1.'])


def _write(path, value):
    blob = json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if path is None:
        sys.stdout.write(blob)
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(blob,encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode',required=True)
    ref = sub.add_parser('reference',help='score the pinned reference CSV suite')
    ref.add_argument('checkout',type=Path)
    ref.add_argument('--out',type=Path)
    si = sub.add_parser('d1',help='fit SI drive measurements for EnergyMeter')
    si.add_argument('csv',type=Path)
    si.add_argument('--bus',choices=('group','shared'),default='group')
    si.add_argument('--regen',type=float,default=0.,help='known electrical recovery fraction')
    si.add_argument('--wheel-idle',type=float,help='measured idle watts per wheel')
    si.add_argument('--leg-idle',type=float,help='measured idle watts per leg joint')
    si.add_argument('--out',type=Path,help='EnergyMeter parameter JSON')
    si.add_argument('--report',type=Path,help='separate fit diagnostics JSON (default stderr)')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'reference':
            _write(args.out,reference(args.checkout))
            return
        paths = [p.resolve() for p in (args.csv,args.out,args.report) if p]
        if len(paths)!=len(set(paths)):
            parser.error('Input, output and report must have distinct paths')
        k,metrics = fit_d1(args.csv,bus=args.bus,regen=args.regen,
                           wheel_idle=args.wheel_idle,leg_idle=args.leg_idle)
        _write(args.out,k)
        if args.report:
            _write(args.report,metrics)
        else:
            print(json.dumps(metrics,allow_nan=False),file=sys.stderr)
    except (OSError,csv.Error,ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
