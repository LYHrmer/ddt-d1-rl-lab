"""Post-run attribution on the previous Lever cohort.

Run as python -m d1_mac.pivot_forensics. The only scored population is the
224 matched scenes in archive.json. No split search, retraining or new policy
variants. Six archived Pivot traces are replayed serially to recover missing
sensor, FIFO and contact timing details. Their full scores must exactly match.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent / 'results/pivot'
PROBES = {
    'lever_stress85': 'new speed rejection, fourth obstacle',
    'lever_stress113': 'new speed rejection, second obstacle',
    'lever_stress115': 'new speed rejection, third obstacle',
    'lever_stress22': 'first new rear-foot loss, both feet',
    'lever_stress28': 'next-track handoff near rear extension',
    'lever_stress1': 'same first-jump fall despite active correction',
}


def tick(action):
    return round(action['t'] * 50) + 1


def category(z):
    if z['fast']:
        return 'pass'
    if not z['contacts']:
        return z['state']
    parts = {('rear' if part[0] == 'R' else 'front') + part[2:]
             for _, part in z['contacts']}
    assert len(parts) == 1 and len({i for i, _ in z['contacts']}) == 1
    return next(iter(parts))


def missed(z):
    return bool(z['contacts'] and z['contacts'][0][0] >= len(z['actions']))


def brief(z):
    return dict(outcome=category(z), contacts=z['contacts'], launches=len(z['actions']),
                missed=missed(z), reason=z['reason'], endTick=round(z['end']['t'] * 50),
                peakTiltDeg=round(math.degrees(z['peak']), 3))


def values(xs):
    xs = list(xs)
    if not xs:
        return None
    return dict(min=min(xs), median=median(xs), max=max(xs))


def names(group):
    return [r['name'] for r in group]


def tally(group, field):
    return dict(Counter(r[field]['outcome'] for r in group))


def residuals(z):
    return [e for e in z['effects'] if e['stage'] != 'brake']


def stage_stats(es):
    active = [e for e in es if any(e['u'])]
    return dict(ticks=len(es), held=sum(e['gate'] == 0 for e in es), changed=len(active),
                heldWithPositiveMotorMargin=sum(e['gate'] == 0 and e['margin'] > 0 for e in es),
                visible=sum(e['visible'] for e in es),
                lastChange=active[-1]['tick'] if active else None)


def terminal_window(z):
    """First actuator use is one tick after issue. Never count the last
    command as applied in a terminal frame. Preload also affects phase."""
    end = round(z['end']['t'] * 50)
    es = residuals(z)
    latest = z['actions'][-1] if z['actions'] else None
    start = tick(latest) if latest else None
    window = [e for e in es if start and start <= e['tick'] < end]
    by_tick = {e['tick']: e for e in es}
    assert len(by_tick) == len(es)
    anchors = [dict(tick=e['tick'], stage=e['stage'], adv=e['adv'],
                    gate=e['gate'], visible=e['visible']) for e in window if e['tick'] == e['anchor']]
    info = dict(start=start, end=end, anchors=anchors, eligible=stage_stats(window),
                stages={k: stage_stats([e for e in window if e['stage'] == k])
                        for k in ('load', 'flight', 'recover', 'approach')},
                lastIssuedBeforeEnd=by_tick.get(end - 1),
                terminalIssue=by_tick.get(end))
    if not latest:
        return info
    info['relativeStages'] = latest['stages']
    info['release'] = start + latest['duration'] if 'duration' in latest else None
    # After the first f>=35 sample, Flux increments by at least 0.62 per
    # update. At k+3 the *input* phase of a still-active recovery is >=36.
    # This conservative subset excludes transition frames.
    start_recovery = latest['stages'].get('recover')
    if start_recovery is not None:
        late = [e for e in window if e['stage'] == 'recover'
                and e['tick'] >= start + start_recovery + 3]
        # Pivot's late correction is a single pitch direction in joint space.
        # The inherited motor controller continues to provide other feedback.
        for e in late:
            _, hf, hr, kf, kr, wf, wr, _ = e['u']
            assert hf == hr and kf == -kr and wf == wr and abs(.18*hf + .105*kf) < 2e-6
        info['lateRecovery'] = dict(stage_stats(late),
            jointChange=sum(any(e['u'][1:5]) for e in late),
            sameHipOppositeKneeAndSameWheel=len(late))
    return info


def flag_rear(row):
    # Prism forecast of the executed discrete option at age 8, *before*
    # Pivot's continuous residual. Existing prism_review thresholds only.
    i = row['index']
    p = row['pred'][i]
    return dict(option=i, meanMm=round(1000 * p[1], 3),
                lowerMm=round(1000 * p[13], 3), risk=p[7],
                meanWarn=p[1] < .020, lowerWarn=p[13] < .020, riskWarn=p[7] >= .15)


def case(row, before):
    name = row['scene']['name']
    l, p = (row['runs'][k] for k in ('lever', 'pivot'))
    out = dict(name=name, group=row['scene']['group'], lever=brief(l), pivot=brief(p))
    if l['fast'] and p['fast']:
        return out
    if not l['fast']:
        old = before[name]
        assert old['parts'] == [k for _, k in l['contacts']]
        assert old['launches'] == len(l['actions']) and old['missed'] == missed(l)
        assert old['reason'] == l['reason'] and old['terminal'] == l['end']
        out['leverPeak'] = dict(stage=old['peak']['stage'],
           pitchDeg=round(math.degrees(old['peak']['pitch']), 3),
           rollDeg=round(math.degrees(old['peak']['roll']), 3))
    win = terminal_window(p)
    out['terminalAction'] = win
    if p['brake']:
        b = p['brake']
        t = tick(b)
        earlier = [e for e in residuals(p) if e['tick'] < t]
        choices = [e for e in p['effects'] if e['stage'] == 'brake' and e['tick'] <= t]
        last = [e for e in earlier if any(e['u'])]
        out['stop'] = dict(start=t, duration=b['duration'], margin=b['margin'],
            speedAtStopTruth=b['speed'], goal=row['scene']['speed'],
            cause=b['cause'], firstRest=b['firstRest'], feedbackTicks=len(p['stopTrace']),
            lastChoice=choices[-1] if choices else None,
            lastEvaluated=earlier[-1]['tick'] if earlier else None,
            lastNonzero=last[-1]['tick'] if last else None,
            ticksFromLastNonzero=t-last[-1]['tick'] if last else None)
        if l['fast'] and missed(p):
            reference = l['actions'][p['contacts'][0][0]]
            out['stop']['leverStart'] = tick(reference)
            out['stop']['leverErrorEst'] = round(reference['speed']-row['scene']['speed'],6)
    if category(p) == 'rear_foot':
        j = p['contacts'][0][0]
        assert j == len(p['actions']) - 1
        action = p['actions'][j]
        ext = action.get('extendRear')
        last = win['lastIssuedBeforeEnd']
        out['rear'] = dict(bar=j, priorBar=l['contacts'][0][0] if l['contacts'] else None,
            priorGapMm=round(1000*l['bodyMin'][j][1], 3) if j < len(l['actions']) else None,
            centreAirborne=p['rails'][j].get('airAtCentre', False),
            extensionIssue=win['start']+ext if ext is not None else None,
            ticksFromExtension=win['end']-win['start']-ext if ext is not None else None,
            lastQueuedRearKnee=last['u'][4] if last else None,
            reference=flag_rear(action['decision']))
    return out


def authority(rows, actor):
    """Separate per-tick modulation, interval-level enablement and hard guards.
    Each anchor is local to one run. Match the saved precision before counting."""
    cohorts = defaultdict(list)
    choices, stops = [], []
    cut = actor['cut']
    for row in rows:
        p = row['runs']['pivot']
        choices.extend(e for e in p['effects'] if e['stage'] == 'brake')
        if p['brake']:
            stops.append(p)
        groups = defaultdict(list)
        for e in residuals(p):
            groups[e['anchor']].append(e)
        for k, group in groups.items():
            first = group[0]
            assert first['tick'] == k
            kind = 'load' if first['stage']=='load' else 'next'
            assert kind=='load' or first['visible'] and first['stage'] in ('approach','recover')
            for e in group:
                assert e['adv'] == first['adv']
                # Archive rounds margin, gate and commands to 5 decimals
                # and advantage to 6. The bound includes both products.
                motor = min(1., max(0., e['margin']*2))
                benefit = min(1., max(0., (e['adv']-cut)*8))
                assert abs(e['gate'] - motor*benefit) < 2e-5
            cohorts[kind].append(group)

    def stats(groups):
        es = [e for group in groups for e in group]
        held = [group for group in groups if all(not e['gate'] for e in group)]
        return dict(intervals=len(groups), ticks=len(es),
            motorMarginMin=min(e['margin'] for e in es),
            nonpositiveMotorMargin=sum(e['margin']<=0 for e in es),
            fullyHeld=len(held), heldTicks=sum(not e['gate'] for e in es),
            intervalSwitches=sum(len({bool(e['gate']) for e in group})>1 for group in groups),
            amplitudeVaries=sum(len({e['gate'] for e in group})>1 for group in groups),
            heldIntervalSpanTicks=values(group[-1]['tick']-group[0]['tick']+1 for group in held),
            nonzeroRequest=sum(any(e['u']) for e in es),
            openButZero=sum(bool(e['gate']) and not any(e['u']) for e in es))
    qs = {tuple(e['q']) for e in choices}
    bias = [row[0] for row in actor['brake']]
    return dict(cut=cut, load=stats(cohorts['load']), next=stats(cohorts['next']),
                allIntervals=stats(cohorts['load']+cohorts['next']),
                approach=dict(n=len(choices), choices=Counter(
                    ('continue','decelerate','stop')[e['index']] for e in choices),
                    distinctScores=len(qs), bias=bias,
                    scoresEqualBias=sum(e['q']==bias for e in choices),
                    inheritedOption5=sum(e['index']==0 and e['option']==5 for e in choices)),
                stopsIncludingFailed=Counter(p['reason'] for p in stops),
                feedbackBrakeTicks=sum(len(p['stopTrace']) for p in stops))


def summary(rows):
    lost = [r for r in rows if r['lever']['outcome'] == 'pass' and r['pivot']['outcome'] != 'pass']
    fixed = [r for r in rows if r['lever']['outcome'] != 'pass' and r['pivot']['outcome'] == 'pass']
    old_miss, new_miss = ([r for r in rows if r[k]['missed']] for k in ('lever', 'pivot'))
    missed_new = [r for r in new_miss if not r['lever']['missed']]
    rear = [r for r in rows if 'rear' in r]
    new_rear = [r for r in lost if 'rear' in r]
    old_fall, falls = ([r for r in rows if r[k]['outcome'] == 'fallen'] for k in ('lever', 'pivot'))
    matrix = {k: tally([r for r in rows if r['lever']['outcome'] == k], 'pivot')
              for k in tally(rows, 'lever')}
    transitions = defaultdict(list)
    for r in rows:
        if r['lever']['outcome'] != 'pass' or r['pivot']['outcome'] != 'pass':
            transitions[r['lever']['outcome'] + '->' + r['pivot']['outcome']].append(r['name'])
    counts = dict(n=len(rows), lever=tally(rows, 'lever'), pivot=tally(rows, 'pivot'),
                  matrix=matrix, transitions=transitions, lost=names(lost), fixed=names(fixed),
                  lostOutcomes=tally(lost, 'pivot'), fixedFrom=tally(fixed, 'lever'),
                  lostStops=Counter(r['pivot']['reason'] for r in lost if r['pivot']['outcome'] == 'veto'))
    miss = dict(lever=names(old_miss), pivot=names(new_miss),
                new=names(missed_new), repaired=names(r for r in old_miss if r['pivot']['outcome'] == 'pass'),
                changedBar=names(r for r in old_miss if r['pivot']['missed']
                             and r['lever']['contacts'][0][0] != r['pivot']['contacts'][0][0]),
                pivotsByCause=Counter(r['pivot']['reason'] for r in new_miss),
                newByCause=Counter(r['pivot']['reason'] for r in missed_new),
                finalBrakeChoices=Counter(r['stop']['lastChoice']['index'] for r in new_miss),
                feedbackStopTicks=sum(r['stop']['feedbackTicks'] for r in new_miss),
                lastChangeToStopTicks=values(r['stop']['ticksFromLastNonzero'] for r in missed_new),
                holdBeforeCollision=names(r for r in new_miss if r['stop']['firstRest'] is not None))
    def rear_table(group):
        timing = [r['rear']['ticksFromExtension'] for r in group]
        same = [r for r in group if r['rear']['priorBar'] == r['rear']['bar']]
        refs = [r['rear']['reference'] for r in group]
        k = [r['rear']['lastQueuedRearKnee'] for r in group]
        return dict(n=len(group), fromLever=tally(group, 'lever'), sameContactBar=tally(same, 'lever'),
            earlierContactBar=names(r for r in group if r['rear']['priorBar'] is not None
                                   and r['rear']['bar'] < r['rear']['priorBar']),
            centreAirborne=sum(r['rear']['centreAirborne'] for r in group),
            extensionToEndTicks=Counter('notIssued' if t is None else str(t) for t in timing),
            extensionNotYetApplied=sum(t is None or t == 0 for t in timing),
            lastKneeCorrectionSign=Counter('none' if v is None else 'zero' if not v
                                          else 'negative' if v < 0 else 'positive' for v in k),
            noNonzeroCorrection=names(r for r in group if not r['terminalAction']['eligible']['changed']),
            allHeld=names(r for r in group if r['terminalAction']['eligible']['ticks'] ==
                           r['terminalAction']['eligible']['held']),
            meanWarn=sum(v['meanWarn'] for v in refs),lowerWarn=sum(v['lowerWarn'] for v in refs),
            riskWarn=sum(v['riskWarn'] for v in refs),
            noWarning=names(r for r in group if not any(r['rear']['reference'][key]
                              for key in ('meanWarn','lowerWarn','riskWarn'))))
    late = [r['terminalAction'].get('lateRecovery', {}) for r in falls]
    fall = dict(lever=names(old_fall), pivot=names(falls), priorOutcomes=tally(old_fall, 'pivot'),
        oldPeakPitchDeg=values(r['leverPeak']['pitchDeg'] for r in old_fall),
        oldPeakStage=Counter(r['leverPeak']['stage'] for r in old_fall),
        previousFallCutShort=names(r for r in old_fall if r['pivot']['launches'] < r['lever']['launches']),
        repeatedSameLaunch=names(r for r in old_fall if r['pivot']['outcome'] == 'fallen'
                                and r['pivot']['launches'] == r['lever']['launches']),
        brakeLatched=names(r for r in falls if 'stop' in r),
        openRecoveryAtEnd=names(r for r in falls if r['terminalAction']['release'] is None),
        noLateCorrection=names(r for r,v in zip(falls,late) if not v.get('changed')),
        lateRecoveryTicks=sum(v.get('ticks',0) for v in late),
        lateRecoveryJointChanges=sum(v.get('jointChange',0) for v in late),
        newPeakTiltDeg=values(r['pivot']['peakTiltDeg'] for r in falls))
    return dict(paired=counts, missed=miss, rear=rear_table(rear), newRear=rear_table(new_rear), falls=fall)


def probe(row, net):
    """Read-only taps around the archived controller. No alternative commands
    are sent. A local clipping calculation only describes the same fixed base
    target, never the downstream dynamics of removing a policy component."""
    import numpy as np
    from .pivot_trial import run

    scene, expected = row['scene'], row['runs']['pivot']
    history, hits, bounds = [], [], []
    elapsed = 0

    def trace(s, a, first):
        if not first:
            return
        p = s.p
        bars = [p.m.geom('barrier_' + str(j)).id for j in range(len(scene['sequence']))]
        original_record, advance = s.sensors.record, s.advance
        limits = p.scale.reshape(4, 4)[:, 1:3]
        assert np.all(limits == limits[0])
        bounds.extend(np.round(limits[0],6).tolist())

        def contact():
            if hits:
                return
            for idx, (one, two) in enumerate(p.d.contact.geom):
                if one not in bars and two not in bars:
                    continue
                bar, part = (one, two) if one in bars else (two, one)
                xyz = p.d.geom_xpos[bar]
                ext = p.m.geom_size[bar]
                where = p.d.contact[idx].pos
                hits.append(dict(timeMs=elapsed * 2, bar=bars.index(bar),
                    part=p.m.body(p.m.geom_bodyid[part]).name,
                    fromFrontFaceMm=round(float(where[0]-xyz[0]+ext[0])*1000, 3),
                    belowTopMm=round(float(xyz[2]+ext[2]-where[2])*1000, 3)))
                break

        def record(plant, cmd):
            nonlocal elapsed
            original_record(plant, cmd)
            contact()
            elapsed += 1

        def capture(delta, legs, steer):
            # The history entry is the sensor state at decision time. Truth
            # is logged separately, only after the actuator command exists.
            t = a.tick
            now = a.history[-1]
            e = a.effects[-1] if a.effects and a.effects[-1]['tick'] == t else None
            motor = e if e and e['stage'] != 'brake' else None
            u = motor['u'] if motor else [0.] * 8
            direct = np.array([[u[1],u[3]], [u[1],u[3]], [u[2],u[4]], [u[2],u[4]]])
            raw = legs[:,1:3].copy()
            issued = np.clip(raw, -limits, limits)
            retained = issued - np.clip(raw-direct, -limits, limits)
            previous = p.io.last_clipped.reshape(4,4)[:,1:3] * limits
            sample = dict(tick=t, stage=a.stage, phase=round(float(a.phase),3),
                speedEst=round(now[6],6), errorEst=round(now[6]-a.goal,6),
                pitchEstDeg=round(math.degrees(now[1]),3), pitchRateEst=round(now[4],4),
                bank=len(a.bank), closeSamples=len(a.seen), verified=bool(a.verified),
                reason=a.reason, brakeTicks=a.braking, gate=motor and round(motor['gate'],6),
                anchor=motor and motor['anchor'], adv=motor and round(motor['adv'],6),
                margin=motor and round(motor['margin'],6),
                commandU=np.round(u,6).tolist(),
                jointDeltaAfterClip=np.round(retained,6).tolist(),
                rearKneeBeforeClip=np.round(raw[2:,1],6).tolist(),
                rearKneeAfterClip=np.round(issued[2:,1],6).tolist())
            result = advance(delta, legs, steer)
            # Last queued targets became active. The current request can
            # have no direct PD effect in the current 20 ms window.
            np.testing.assert_allclose(p.last_legs[:,1:3], previous, atol=1e-12, rtol=0)
            np.testing.assert_allclose(p.io.last_clipped.reshape(4,4)[:,1:3]*limits,
                                       issued, atol=1e-12, rtol=0)
            contact()  # mj_forward at the right boundary of this step.
            history.append(sample)
            return result

        s.sensors.record = record
        s.advance = capture

    result = run(scene, net, trace=trace, detail=True)
    if json.loads(json.dumps(result, allow_nan=False)) != expected:
        raise ValueError('Replay differs from locked archive: ' + scene['name'])
    assert len(history) == round(expected['end']['t']*50)
    assert all(e['tick'] == k+1 for k,e in enumerate(history))
    assert bool(hits) == bool(expected['contacts'])
    if hits:
        assert [hits[0]['bar'], hits[0]['part']] in expected['contacts']
    out = dict(purpose=PROBES[scene['name']], fullRecordMatch=True,
               fifoVerifiedTicks=len(history), contact=hits[0] if hits else None,
               legActionLimitsRad=bounds)
    keys = {len(history)-1, len(history)}
    if expected['brake']:
        stop = tick(expected['brake'])
        entry = history[stop-1]
        prior = history[:stop-1]
        last = max(z['tick'] for z in prior if any(z['commandU']))
        span = history[last:stop-1]
        out['rejection'] = dict(tick=stop, cause=entry['reason'], speedEst=entry['speedEst'],
            target=scene['speed'], speedErrorEst=entry['errorEst'],
            excessAbsoluteSpeedError=round(abs(entry['errorEst'])-.105,6),
            lastChange=last, holdMsToRejection=(stop-last)*20,
            interveningCommands=len(span),
            residualEvaluated=sum(z['gate'] is not None for z in span),
            zeroGateWithPositiveMargin=sum(z['gate']==0 and z['margin']>0 for z in span),
            noOpticalBank=sum(z['bank']==0 for z in span),
            untilFirstContactMs=hits[0]['timeMs']-(stop-1)*20)
        keys.update([last,last+1,stop-3,stop-2,stop-1,stop,stop+1])
        keys.update(z['tick'] for z in span if z['anchor']==z['tick'])
    else:
        start = tick(expected['actions'][-1])
        keys.update(z['tick'] for z in history if z['tick']>=start and z['anchor']==z['tick'])
        keys.update(range(len(history)-6,len(history)+1))
        if expected['state']=='fallen':
            # Observation milestones, not changed acceptance thresholds.
            marks = {}
            for angle in (10,20,30,40,50):
                k = next((z['tick'] for z in history if z['tick']>=start and
                          abs(z['pitchEstDeg'])>=angle),None)
                marks[str(angle)] = k
                if k is not None:
                    keys.add(k)
            out['estimatedPitchMilestonesDeg'] = marks
        else:
            k = start + expected['actions'][-1]['extendRear']
            out['rearExtension'] = dict(issued=k, earliestAppliedMs=k*20,
                msBeforeFirstContact=hits[0]['timeMs']-k*20)
    out['snapshots'] = [e for e in history if e['tick'] in keys]
    return out


def main():
    paths = {k:ROOT/(k+'.json') for k in ('archive','before','actor')}
    source = {k:p.read_bytes() for k,p in paths.items()}
    fingerprints = {k:sha256(v).hexdigest() for k,v in source.items()}
    archive, before, actor = (json.loads(source[k]) for k in ('archive','before','actor'))
    for key in ('actor','before'):
        assert fingerprints[key] == archive['lock']['sha']['results/pivot/'+key+'.json']
    prior = {item['name']:item for item in before}
    source_rows = {r['scene']['name']:r for r in archive['rows']}
    assert len(source_rows)==len(archive['rows'])==224
    assert len(prior)==len(before)==53
    assert set(prior)=={n for n,r in source_rows.items() if not r['runs']['lever']['fast']}
    cases = [case(r,prior) for r in archive['rows']]
    probes = {name:probe(source_rows[name], actor) for name in PROBES}
    report = dict(scope='Post-hoc audit of the archived Lever cohort only. No fresh test or probe population.',
        sha256=fingerprints, summary=summary(cases), authority=authority(archive['rows'],actor),
        interpretation=[
          'A pass means the original fast flag. Count one outcome per run, even for simultaneous left/right contacts.',
          'Bars are zero-based. Decision ticks start at one. Command k is issued at (k-1)*20 ms. Its first physical use is k*20 ms.',
          'Terminal endTick is the last 20 ms score window, not a 2 ms contact timestamp. Extension uses the rear phase crossing, not actual joint velocity.',
          'The motor margin is recomputed per residual sample. The advantage is held until the next anchor and multiplies the gate. Interval spans can include ticks without residual evaluation.',
          'Approach choices describe the Pivot brake head only. Continue can inherit a Span speed adjustment, including option 5. A hard guard uses a separate braking path.',
          'Eligible residual counts exclude the terminal issue. Held means exact zero gate in the saved precision. Nonzero u describes a requested correction before clipping.',
          'Late recovery starts three ticks after entering recovery, while still active. Equal hip, opposite knee and equal wheel corrections describe only the additive Pivot term.',
          'Reference uses the age-8 Prism prediction of the chosen discrete option. The existing 20 mm and 0.15 flags are diagnostic, not veto rules or forecasts of subsequent residuals.',
          'Six serial replays log read-only sensor, contact and FIFO evidence. Joint deltas compare clipped targets with and without direct additive offsets at the same instant, in FL FR RL RR order, thigh/knee radians.',
          'Endpoint shifts, gain signs and requested residuals cannot establish counterfactual causation. A collision earlier on the course can hide a later failure.'],
        cases=[r for r in cases if 'terminalAction' in r], serialReplays=probes)
    for k,p in paths.items():
        assert sha256(p.read_bytes()).hexdigest()==fingerprints[k]
    output=ROOT/'forensics.json'
    output.write_text(json.dumps(report, sort_keys=True, allow_nan=False, separators=(',',':'))+'\n')
    print('Archived matched pairs:',len(cases),'discordant or failed:',len(report['cases']),
          'exact replays:',len(probes),'bytes:',output.stat().st_size)


if __name__=='__main__':
    main()
