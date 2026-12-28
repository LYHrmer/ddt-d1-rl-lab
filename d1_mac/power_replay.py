"""Build synchronized native jump and stair replays. Keep outputs local (OEM meshes).

python -m d1_mac.power_replay --jump jump_old.json jump_new.json \
    --stairs stairs_old.json stairs_new.json --out D1-Power.html

Input pairs are JSONL, one {domain,success,frames} per scenario. Each frame is
Session.snapshot() with energy from LiveMeter.snapshot() and optionally force
from traction_policy.observe(p)[0]. Record t=0 and every 20 ms up to termination.
Add --baseline f791951 for the recovery comparison. Jump rows may include
500 Hz audit metrics (bodyGapM, wheelGapM, flightS, peakPitchDeg), with
per-pose gap and bottom in metres. Stair cases may contain index and command
plus the candidate's online risk and confidence signals in [0, 1].
For 3b2dbe0 comparisons use landing.impactG for the running peak and
--web OLD NEW for optional WASM qpos traces from grip_replay.mjs.
For e3f47f0 stair comparisons use grip_replay.mjs --adaptive. Both tracks
require the running edge impulse in N s. Never compare a partial impulse
against the full route as if equal distances had been covered.

Recreate the 13 paired cases with the current local build in "$out/site".
Cases 3 and 13 include the regressions in fresh speed and deceleration tests.

python -m d1_mac.test_grip_adaptive --trace "$out/stairs" --trace-only
node d1_mac/grip_replay.mjs "$out/site" "$out/web" --adaptive
python -m d1_mac.power_replay --baseline e3f47f0 \
    --stairs "$out/stairs/old.json" "$out/stairs/new.json" \
    --web "$out/web/old.json" "$out/web/new.json" --out "$out/D1-Adaptive.html"
node d1_mac/power_replay_frames.cjs "$out/D1-Adaptive.html" "$out/frames" --frames --cases=0,1,3,11

For the 09c27a4 comparison and live axle/step telemetry see wide_replay.py.
For the d90ff48 comparison with shared active risers see joint_replay.py.
For the 4d2b129 #46 comparison see reserve_replay.py.
For the 80d58be traction comparison see axle_replay.py.
For the 7ccd2de bidirectional wheel margins see margin_replay.py.
For the eb06ba8 contact and recovery comparison see phase_replay.py.
"""
import argparse
import json
import math
from pathlib import Path

from .p0_replay import assets, archive, compact


def terrain(base):
    if base['course'] == 'nav_hub':
        bar, = [g for g in base['boxes'] if g['kind'] == 'hurdle']
        if not math.isclose(2*bar['hz'], .11):
            raise ValueError('Expected an 11 cm hurdle')
        return 'jump', '11 cm 跳越', f"障碍厚度 {200*bar['hx']:.1f} cm"
    if base['course'] != 'stairs_80':
        raise ValueError('Expected the 8 cm stairs course')
    profile = base['profile']
    steps = [(x,h-z) for (a,z),(x,h) in zip(profile,profile[1:]) if a == x and h > z]
    if len(steps) != 4 or not all(math.isclose(h,.08) for _,h in steps):
        raise ValueError('Expected four 8 cm steps')
    return 'stairs', '四级 8 cm 台阶', ''


def track(row, parts):
    frames = row['frames']
    first = frames[0]
    base = {key:first[key] for key in ('course','profile','width','goal','boxes','surfaces') if key in first}
    result = []
    prev = None
    peak_time = 0.
    touch = None
    active = 0
    switched = 0
    wasm = row.get('engine') == 'wasm'
    if wasm:
        from .drive_server import poses
    for i, f in enumerate(frames):
        e = f['energy']
        if wasm:
            if len(f['qpos']) != 23 or f['qpos'][:3] != [f[k] for k in ('x','y','z')]:
                raise ValueError('Invalid web pose')
            f['poses'] = poses(f['qpos'])
        if len(f['poses']) != parts or any(len(p) != 7 for p in f['poses']):
            raise ValueError(f'Incomplete native mesh poses at frame {i}')
        if not math.isclose(f['t'], i*.02, abs_tol=1e-6) or not math.isclose(
                e['elapsedS'], f['t'], abs_tol=1e-6):
            raise ValueError(f'Missing or unsynchronized meter at frame {i}')
        if e['overloadJ'] > 0:
            raise ValueError('Battery outside pack power envelope')
        if prev and e['peakW'] < prev['peakW']:
            raise ValueError('Meter restarted')
        if prev and e['peakW'] > prev['peakW']:
            peak_time = f['t']
        watts = (e['batteryJ'] - prev['batteryJ']) / .02 if prev else 0.
        sample = {k:f[k] for k in ('t','x','y','z','yaw','pitch','roll','speed','poses')}
        sample.update(p=watts,j=e['batteryJ'],phase=f.get('jumpPhase',''),airborne=f.get('airborne',False),
                      movers=[],force=f.get('force'))
        for key in ('gap','bottom','risk','confidence','lifts','frontShare','boost',
                    'upwardNs','uncertainty','adaptiveGain','crossings'):
            if key in f:
                sample[key] = f[key]
        if 'upwardNs' in sample:
            old = result[-1]['upwardNs'] if result else 0.
            if sample['upwardNs'] < old or (not i and sample['upwardNs']!=0):
                raise ValueError('Expected a cumulative upward impulse from zero')
            sample['edgeN'] = (sample['upwardNs']-old)/.02
        if 'stepStates' in f:
            stages = f['stepStates']
            currents = f['stepNs']
            if len(stages)!=4 or len(currents)!=4 or not all(v in (0,1,2) for v in stages):
                raise ValueError('Expected four active-lift indicators and impulses')
            if not math.isclose(sum(currents), sample['upwardNs'], abs_tol=1e-6):
                raise ValueError('Stage support and total impulse disagree')
            sample.update(stepStates=stages, stepNs=currents, frontNs=f['frontNs'],
                          rearNs=max(0.,sample['upwardNs']-f['frontNs']))
            delay = row['domain'].get('delay',0)
            sample['setpoint'] = f.get('setpoint',row['command'] if i>delay else 0.)
            if 'switchGain' in f:
                sample['switchGain'] = f['switchGain']
            if 'request' in f:
                req = f['request']
                if len(req)!=6 or not all(math.isfinite(x) for x in req):
                    raise ValueError('Expected two sets of hip, knee and wheel requests')
                sample.update(frontKnee=-req[1],rearKnee=-req[4],
                              frontWheel=req[2],rearWheel=req[5])
                for k in ('frontMM','rearMM','leadMM'):
                    if k in f:
                        sample[k]=f[k]
            if 'switchCount' in f:
                if f['switchCount']-switched not in (0,1):
                    raise ValueError('Expected at most one transfer intervention per control tick')
                sample['switchOn'] = f['switchCount'] > switched
                switched = f['switchCount']
            a,b,c,d = f['force']
            sample.update(frontLoad=a+b,rearLoad=c+d)
        if 'uncertainty' in sample:
            u = sample['uncertainty']
            if u < 0 or (wasm and u > 1):
                raise ValueError('Expected N for native, normalized risk for web')
            sample['shareRisk' if wasm else 'errorN'] = sample.pop('uncertainty')
        if 'support' in f:
            front, rear = f['support']
            if not all(math.isfinite(v) and v >= 0 for v in (front,rear)):
                raise ValueError('Invalid axle load prediction')
            if front+rear > 0:
                sample['forecast'] = front-rear
        if 'bodyGapM' in row and 'impactG' in row.get('landing',{}):
            sample['impact'] = f['landing']['impactG']
            if not 0 <= (result[-1]['impact'] if result else 0) <= sample['impact']:
                raise ValueError('Expected a running landing impact peak')
        if sample['force'] is not None:
            a,b,c,d = sample['force']
            sample['transfer'] = a+b-c-d
        if 'active' in f:
            if f['active'] - active not in (0,1):
                raise ValueError('Invalid accumulated intervention count')
            sample['correcting'] = f['active'] > active
            active = f['active']
        if touch is None and f.get('landing',{}).get('count'):
            touch = f['t']
        result.append(sample)
        prev = e
    if len(result) < 2:
        raise ValueError('Empty trace')
    if 'seconds' in row and not math.isclose(row['seconds'],result[-1]['t'],abs_tol=1e-5):
        raise ValueError('Missing final sample')
    if 'energy' in row:
        for key in ('batteryJ','peakW','peak100W'):
            if not math.isclose(row['energy'][key],prev[key],abs_tol=1e-4):
                raise ValueError('Trace does not match '+key+' summary')
    for key in ('gap','bottom','risk','confidence','correcting','impact','transfer','lifts','frontShare','boost',
                'upwardNs','edgeN','shareRisk','errorN','adaptiveGain','crossings',
                'frontNs','rearNs','frontLoad','rearLoad','setpoint','switchGain',
                'frontKnee','rearKnee','frontWheel','rearWheel','frontMM','rearMM','leadMM'):
        if any(key in f for f in result):
            if any(not isinstance(f.get(key), (int,float)) or not math.isfinite(f[key]) for f in result):
                raise ValueError('Incomplete '+key+' signal')
            if key in ('risk','confidence','frontShare','boost','adaptiveGain','switchGain') and not all(0 <= f[key] <= 1 for f in result):
                raise ValueError('Expected a normalized '+key+' signal')
    data = dict(base=base,frames=result,seconds=result[-1]['t'],status=frames[-1]['status'],
                success=row['success'],peakW=prev['peakW'],peak100W=prev['peak100W'],
                batteryJ=prev['batteryJ'],peakTime=peak_time,touch=touch,
                maxPitch=max(abs(f['pitch']) for f in frames))
    if touch is not None:
        data['landing'] = frames[-1]['landing']
        if 'impact' in result[-1]:
            peak = result[-1]['impact']
            if peak <= 0 or not math.isclose(peak,row['landing']['impactG']):
                raise ValueError('Landing impact summary mismatch')
            data['impactTime'] = next(f['t'] for f in result if f['impact']==peak)
    if wasm or 'stages' in row:
        if len(row['stages'])!=4 or (wasm and sum(row['stages'])!=result[-1]['lifts']):
            raise ValueError('Active lift count mismatch')
        data['stages'] = row['stages']
        if 'stepStates' in result[0]:
            if [v==2 for v in result[-1]['stepStates']] != data['stages']:
                raise ValueError('Timeline does not match final active lift count')
            data['stepTimes'] = [next((f['t'] for f in result if f['stepStates'][k]),None)
                                 for k in range(4)]
        if wasm:
            data['actual'] = row['actual']
    if 'upwardNs' in result[-1]:
        peak = max(result,key=lambda f:f['edgeN'])
        data.update(upwardNs=result[-1]['upwardNs'],edgeTime=peak['t'],edgeN=peak['edgeN'])
    if 'correcting' in result[0]:
        data['active'] = active
    for key in ('bodyGapM','wheelGapM','flightS','peakPitchDeg'):
        if key in row:
            data[key] = row[key]
    return data


def comparison(old, new, parts, expected, baseline=None):
    if old['domain'] != new['domain']:
        raise ValueError('Unmatched dynamics or motor parameters')
    if expected=='jump' and 'index' not in old and 'index' in new:
        # Early jump traces name the layout but omit its sampled dynamics ID.
        # Match the actual layout, domain, periods and commands independently.
        old = dict(old,index=new['index'])
    for key in ('command','index','approachCommand','challenge','periodMs','engine'):
        if old.get(key) != new.get(key):
            raise ValueError('Unmatched '+key)
    a, b = pair = [track(r, parts) for r in (old,new)]
    if a['base'] != b['base'] or a['frames'][0]['poses'] != b['frames'][0]['poses']:
        raise ValueError('Unmatched map or starting pose')
    kind,title,subtitle = terrain(a['base'])
    web = old.get('engine')=='wasm'
    if ('web' if web and kind=='stairs' else kind) != expected:
        raise ValueError('Wrong scenario')
    domain = old['domain']
    case_id = old.get('index') or old.get('challenge','')
    enhanced = 'bodyGapM' in a or 'bodyGapM' in b or 'risk' in b['frames'][0]
    impact = all('impactTime' in r for r in pair)
    forecast = 'boost' in b['frames'][0]
    adaptive = any('upwardNs' in r for r in pair)
    wide = all('stepTimes' in r for r in pair)
    reserve = baseline=='4d2b129' and case_id=='brake46'
    effect = baseline=='6aef55b'
    settled = effect or baseline=='9422ef8'
    phased = settled or baseline=='eb06ba8'
    margin = phased or baseline=='7ccd2de'
    traction = baseline=='80d58be' or margin
    joint = baseline=='d90ff48' or reserve or traction
    shared = []
    if joint:
        if not wide or not all('frontKnee' in r['frames'][0] for r in pair):
            raise ValueError('Record joint-policy commands with joint_replay.py or grip_replay.mjs --joint')
        # Only compare fully completed, identical episodes. Use final labels
        # for a retrospective plot and never feed them into either controller.
        if a['success'] and b['success']:
            shared = [j for j in range(4) if a['stages'][j] and b['stages'][j]]
            if shared:
                for r in pair:
                    for f in r['frames']:
                        f['matchedNs'] = sum(f['stepNs'][j] for j in shared)/len(shared)
                    r['matchedNs'] = r['frames'][-1]['matchedNs']
    if wide and any(f['setpoint'] != g['setpoint'] for f,g in zip(a['frames'],b['frames'])):
        raise ValueError('Unequal commands in the shared part of the trial')
    if adaptive:
        if not all('upwardNs' in r for r in pair):
            raise ValueError('Both versions must include support measurements')
        if ('shareRisk' if web else 'errorN') not in b['frames'][0]:
            raise ValueError('Missing uncertainty signal')
        # Attach friction only to the renderer after both simulations finish.
        for r in pair:
            r['base']['roadDomain'] = domain
    if kind == 'jump':
        flight = [f for f in b['frames'] if f['airborne'] and f['phase'] in ('tuck','land','push')]
        if not flight:
            raise ValueError('No airborne jump in candidate trace')
        bar = next(g for g in a['base']['boxes'] if g['kind']=='hurdle')
        focus = min(flight, key=lambda f: abs(f['x']-bar['x']))['t']
        landings = [r['frames'][-1].get('landing') for r in (old,new)]
        if enhanced:
            keys = ('bodyGapM','wheelGapM','flightS','peakPitchDeg')
            if not all(all(k in r for k in keys) and r['touch'] is not None for r in pair):
                raise ValueError('Recovery comparison requires native 500 Hz clearance and landing metrics')
            scenario = ('标称工况' if not domain else '扰动工况') + ('  '+case_id if case_id else '')
            subtitle = scenario + '    /    ' + subtitle
        elif all(v and v['count']==1 for v in landings):
            times = ' → '.join(f"{1000*v['settleS']:.0f}" for v in landings)
            subtitle += '    /    落地恢复 ' + times + ' ms'
    else:
        focus = max(a['frames'], key=lambda f: abs(f['pitch']))['t']
        if adaptive and a['success'] and b['success']:
            focus = a['edgeTime']
        if adaptive and not b['success']:
            focus = max(b['frames'], key=lambda f: abs(f['pitch']))['t']
        if wide and a['status']=='stall':
            focus = min(a['seconds'],b['seconds'])
        if enhanced:
            if not all(k in b['frames'][0] for k in ('confidence','risk')):
                raise ValueError('Expected risk and confidence in the online grip trace')
            subtitle = f"{case_id.removeprefix('heldout_')}    /    指令 {old['command']:.3f} m/s"
            if 'rampEnd' in domain:
                subtitle = f"{case_id}    /    {domain['rampStart']:.3g}–{domain['rampEnd']:.3g} s    /    指令 {old['command']:.3f} → {domain['end']:.3f} m/s"
            if web and not adaptive:
                subtitle += '    /    四轮主动抬升'
    if 'mu' in domain:
        if domain.get('mode') in ('smooth','patch'):
            if not web or joint:
                subtitle += '    /    局部湿滑' if domain['mode']=='patch' else '    /    逐渐变滑'
            subtitle += f"    /    μ {domain['mu']:.3f} → {domain['low']:.3f}"
            if domain['mode']=='patch':
                subtitle += f" → {domain['mu']:.3f}"
        else:
            subtitle += ('    /    ' if subtitle else '') + f"μ = {domain['mu']:.3f}"
    if 'mass' in domain:
        subtitle += f"    /    质量 {domain['mass']:.2f}×"
    if 'delay' in domain:
        subtitle += f"    /    指令延迟 {domain['delay']*20} ms"
    if reserve or traction:
        # Positive command room is the distance from the current additive
        # wheel request to +5 rad/s. Negative requests leave more than five.
        for r, trace in zip(pair,(old,new)):
            r['speedRMSE'] = trace['speedRMSE']
            r['reserveStats'] = trace['reserveStats']
            for f, raw in zip(r['frames'],trace['frames'],strict=True):
                f['frontRoom'] = 5.-f['frontWheel']
                f['rearRoom'] = 5.-f['rearWheel']
                f['thirdNs'] = f['stepNs'][2]
                f['reserveWindow'] = raw['reserveWindow']
                if margin:
                    # The policy still sees only its own velocity estimate.
                    # Use the physics velocity for the offline error plot.
                    f['estimatedSpeed'] = f['speed']
                    f['speed'] = raw['forwardSpeed']
                    f['speedWindow'] = raw['reserveWindow'] if web else raw['speedWindow']
                    f['frontNegRoom'] = 5.+f['frontWheel']
                    f['rearNegRoom'] = 5.+f['rearWheel']
                    f['frontGap'] = 5.-abs(f['frontWheel'])
                    f['rearGap'] = 5.-abs(f['rearWheel'])
                if phased and (settled or trace is new):
                    for k in ('instability','frontContact','rearContact'):
                        if not 0.<=raw[k]<=1.:
                            raise ValueError(f'Invalid {k} for {case_id}')
                        f[k] = raw[k]
                    for k in ('phaseWindow','recovering','phaseChanged'):
                        if type(raw[k]) is not bool:
                            raise ValueError(f'Invalid {k} for {case_id}')
                        f[k] = raw[k]
                    if f['recovering'] and not f['phaseWindow']:
                        raise ValueError('Correction outside window for '+case_id)
                    if settled:
                        for k in ('capacity','settleRelease','switchEvent','entryNo','exitNo','postExit'):
                            f[k]=raw[k]
                        f['decisionShare']=raw['decisionShare']
                        f['settleMs']=20*raw['settleAge']
                        if trace is new or effect:
                            f['settleReady']=raw['settleReady']
                        if effect and trace is new:
                            for k in ('effectValue','effectGain','effectLag'):
                                f[k]=raw.get(k)
                                if f['phaseWindow'] and (f[k] is None or not math.isfinite(f[k])):
                                    raise ValueError('Missing policy telemetry for '+case_id)
                            if f['phaseWindow'] and not (-1<=f['effectValue']<=1 and 0<=f['effectGain']<=1.5):
                                raise ValueError('Unexpected policy output for '+case_id)
                        if not (0<=f['capacity']<=1 and 0<=f.get('settleReady',0)<=1):
                            raise ValueError('Invalid authority or readiness for '+case_id)
                        if f['settleRelease'] and (f['recovering'] or not f['phaseWindow'] or not f['postExit']):
                            raise ValueError('Correction outside release window for '+case_id)
                    if f['phaseChanged'] and not (f['recovering'] or f.get('settleRelease')):
                        raise ValueError('Unexpected phase command change for '+case_id)
                    if not web and not settled:
                        f['phaseGate'] = raw['phaseGate']
                        if not 0.<f['phaseGate']<=1.:
                            raise ValueError('Invalid alert threshold for '+case_id)
            if phased and (settled or trace is new):
                r['peakRisk'] = max((s['instability'] for s in r['frames'] if s['phaseWindow']),default=None)
                r['recoveryMs'] = 20*sum(s['recovering'] for s in r['frames'])
                r['changedMs'] = 20*sum(s['phaseChanged'] for s in r['frames'])
                if settled:
                    r['settleStats']=trace['settleStats']
                    r['releaseMs']=20*sum(f['settleRelease'] and f['phaseChanged'] for f in r['frames'])
                elif not web:
                    r['alertGate'] = sorted(set(s['phaseGate'] for s in r['frames']))
                    r['firstWarning'] = next((s['t'] for s in r['frames'] if s['phaseWindow']
                                              and s['instability']>=s['phaseGate']),None)
                    if any(s['recovering'] and (r['firstWarning'] is None or s['t']<r['firstWarning'])
                           for s in r['frames']):
                        raise ValueError('No alert before intervention for '+case_id)
            for i,f in enumerate(r['frames']):
                if effect:
                    # Common retrospective comparison, independent of each
                    # controller's sensor estimate and its active window.
                    start=max(0,i-12)
                    commanded=.02*sum(s['setpoint'] for s in r['frames'][start+1:i+1])
                    f['progressMM']=1000*(commanded-(f['x']-r['frames'][start]['x']))
                recent = r['frames'][max(0,i-4):i+1]
                for k in ('front','rear'):
                    f[k+'Mean'] = sum(s[k+'Load'] for s in recent)/len(recent)
            if traction:
                for i,f in enumerate(r['frames']):
                    prev=r['frames'][max(0,i-1)]
                    after=r['frames'][min(len(r['frames'])-1,i+1)]
                    f['pitchRate']=(after['pitch']-prev['pitch'])/(after['t']-prev['t'])
                    f['speedError']=f['speed']-f['setpoint']
                r['maxRate']=max(abs(f['pitchRate']) for f in r['frames'])
                if margin:
                    zone = [f for f in r['frames'] if f['speedWindow']]
                    rmse = math.sqrt(sum(f['speedError']**2 for f in zone)/len(zone))
                    if not math.isclose(rmse,r['speedRMSE'],abs_tol=1e-8):
                        raise ValueError('Inconsistent velocity trace for '+case_id)
                    errors = sorted(abs(f['speedError']) for f in zone)
                    q = (len(errors)-1)*.95
                    r['speedP95'] = errors[math.floor(q)]*(1.-q%1) + errors[math.ceil(q)]*(q%1)
                    r['speedPeak'] = errors[-1]
                for axle in ('front','rear'):
                    if margin:
                        room = [f[axle+'Gap'] for f in r['frames'] if f['reserveWindow']]
                        r[axle+'Gap'] = sum(room)/len(room) if room else None
                        neg=sum(f['reserveWindow'] and f[axle+'Wheel']<=-4.99 for f in r['frames'])
                        if neg*20 != r['reserveStats'][axle+'_neg_ms']:
                            raise ValueError('Inconsistent negative duration for '+case_id)
                    count=sum(f['reserveWindow'] and f[axle+'Wheel']>=4.99 for f in r['frames'])
                    if count*20 != r['reserveStats'][axle+'_cap_ms']:
                        raise ValueError('Inconsistent saturation time for '+case_id)
    if traction:
        subtitle = ('网页 · ' if web else '原生 · ') + subtitle
        # Stop at the first speed loss after the last completed stair in
        # a stall. For a fall show the final posture before termination.
        target = a if not a['success'] else b
        if target['status']=='stall':
            last=max((t for t in target['stepTimes'] if t is not None),
                     default=domain.get('rampStart',1.))
            focus=next((f['t'] for f in target['frames'] if f['t']>=last and f['speed']<.05),
                       target['seconds'])
        elif target['status']=='fallen':
            focus=target['seconds']
        elif phased and a['success'] and b['success']:
            # Stop after both versions cross the first stair where the
            # four-wheel active lift outcome differs.
            for j,(left,right) in enumerate(zip(a['stages'],b['stages'],strict=True)):
                if left!=right:
                    focus=max(a['stepTimes'][j],b['stepTimes'][j])
                    break
    if reserve:
        contact = next(f['t'] for f in a['frames'] if f['thirdNs']>0.)
        # End the close-up after the previous policy's rear command saturates.
        focus = min(a['seconds'],round(contact+1.,2))
        subtitle = subtitle.replace('brake46', '#46  ·  第三级换载')
    print(title, subtitle, 'focus', focus)
    for r in pair:
        print(r['status'],r['success'],r['seconds'],'s',
              round(r['peakW'],2),'W',round(r['batteryJ'],2),'J',
              round(r.get('peakPitchDeg',r['maxPitch']),2),'deg')
    return dict(kind=kind,title=title,subtitle=subtitle,pair=pair,focus=focus,domain=domain,dt=20,
                joint=joint,shared=shared,reserve=reserve,traction=traction,margin=margin,phased=phased,
                caseId=case_id,settled=settled,effect=effect,command=old.get('command'),baseline=baseline,enhanced=enhanced,
                web=web,impact=impact,forecast=forecast,adaptive=adaptive,wide=wide)


def build(jump, stairs, destination, baseline=None, web=None):
    source, license_text, parts = assets()
    # Anchor the side view to the floor during the jump so the climb and
    # descent remain visible instead of moving the horizon with the chassis.
    key = 'cam.position.copy(target).add(V(span'
    if source.count(key) != 1:
        raise ValueError('Review camera after drive_ui changed')
    source = source.replace(key, "if(side&&isNav(r.course))target.z=.335;\n     "+key)
    cases = []
    for kind, paths in [('jump',jump),('stairs',stairs),('web',web)]:
        if paths:
            with paths[0].open() as left, paths[1].open() as right:
                for a,b in zip(map(json.loads,left),map(json.loads,right),strict=True):
                    cases.append(comparison(a,b,parts,kind,baseline))
    if not cases:
        raise ValueError('No comparisons supplied')
    text = Path(__file__).with_suffix('.html').read_text()
    if any(c['effect'] for c in cases):
        text = text.replace('跳越与低附着上楼','恢复动作评估、推进进度与台沿支撑')
    elif any(c['settled'] for c in cases):
        text = text.replace('跳越与低附着上楼','恢复时长、退出承重与台沿支撑')
    elif any(c['phased'] for c in cases):
        text = text.replace('跳越与低附着上楼','接触相位、失稳预判与跟速')
    elif any(c['margin'] for c in cases):
        text = text.replace('跳越与低附着上楼','双向轮速余量、姿态恢复与跟速')
    elif any(c['traction'] for c in cases):
        text = text.replace('跳越与低附着上楼','前后轴牵引、跟速与姿态恢复')
    elif any(c['reserve'] for c in cases):
        text = text.replace('跳越与低附着上楼','#46 第三级换载与推进')
    elif any(c['joint'] for c in cases):
        text = text.replace('跳越与低附着上楼','减速、抬轮与前后轴承重')
    elif any(c['wide'] for c in cases):
        text = text.replace('跳越与低附着上楼','四级 8 cm 台阶与前后轴换载')
    elif any(c['adaptive'] for c in cases):
        text = text.replace('跳越与低附着上楼','低附着上楼与台沿支撑')
    for token,value in [('__RENDER__',source),('__THREE_LICENSE__',license_text),
                        ('__TRACES__',archive(compact(cases).encode()))]:
        if text.count(token) != 1:
            raise ValueError('Expected exactly one '+token)
        text = text.replace(token,value)
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(text)
    print(destination,len(text.encode()),'bytes,',parts,'mesh instances per side')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jump',type=Path,nargs=2,metavar=('OLD','NEW'))
    parser.add_argument('--stairs',type=Path,nargs=2,metavar=('OLD','NEW'))
    parser.add_argument('--web',type=Path,nargs=2,metavar=('OLD','NEW'))
    parser.add_argument('--baseline',help='Previous commit label for the clearance and recovery comparison')
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    build(args.jump,args.stairs,args.out,args.baseline,args.web)
