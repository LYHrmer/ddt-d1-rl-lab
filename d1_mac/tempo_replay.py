"""Paired #50123 Mac and #48131 WASM replays on their original control clocks.

python -m d1_mac.tempo_replay OUT --site .mac-cache/site [--html-only]
"""
import argparse
import json
import math
from pathlib import Path

from . import stride_replay as replay, web_tempo
from .d435_run import digest
from .quad_audit import digest as layout_hash
from .quad_world import course
from .robust_replay import Encoder, HERE, STEP_MS
from .tempo_audit import changes, run, speed_changes
from .tempo_policy import FILE

HTML, GIF = 'D1-Tempo.html', 'D1-Tempo.gif'
MAC = ('quad_cross', 50123, .67)
WEB = ('quad_split', 48131, .52)
SCHEDULES = dict(mac=changes(), web=speed_changes(.52))


def native():
    return replay.native(request=MAC, switches=SCHEDULES['mac'], runner=run, flag='tempo')


def browser(site):
    return replay.browser(site, driver=web_tempo, request=WEB, switches=SCHEDULES['web'])


def ticks(switches):
    # A frame at time t displays the pose at the start of the control tick
    # that receives the new command. Its first integrated pose is tick + 1.
    return [(math.ceil(t/(STEP_MS/1000)), v) for t, v in switches]


def handoff(rows, begin, end):
    """Compare the same elapsed interval, excluding the final frozen sample."""
    samples = rows[begin:end]
    if len(samples)!=end-begin or not samples or len(rows)<=end:
        raise ValueError('Comparison window extends beyond a trajectory')
    loads = [(sum(r['load'][:2]), sum(r['load'][2:])) for r in samples]
    total_n = sum(f+b for f,b in loads)
    return dict(start_s=begin*STEP_MS/1000, stop_s=end*STEP_MS/1000,
                front_share=sum(f for f,_ in loads)/total_n if total_n>0 else None,
                progress_m=rows[end]['x']-rows[begin]['x'],
                both_loaded_ms=sum(min(f,b)>20 for f,b in loads)*STEP_MS,
                rear_unloaded_ms=sum(b<=20 for _,b in loads)*STEP_MS,
                front_unloaded_ms=sum(f<=20 for f,_ in loads)*STEP_MS)


def markers(clips, segments, clock, front):
    rows, prior = (c['rows'] for c in clips)
    stop = len(prior)-1
    side = '左' if front==0 else '右'
    events, shots = {0:'起点'}, {}

    def mark(t, label, name=None):
        if t is not None:
            events[t] = ' · '.join(filter(None,(events.get(t),label)))
            if name:
                shots[name] = t

    for segment in segments:
        if segment['x']>0:
            mark(next((i for i,r in enumerate(rows) if r['x']>=segment['x']), None), segment['name'])
    for i, (t,v) in enumerate(clock):
        if t < max(len(rows),len(prior)):
            mark(t,f'目标 {v:.2f} m/s', 'switch' if i==2 else None)
    prior_front = clips[1]['report']['approach']['front']
    if prior_front['first_tick'] is not None:
        mark(prior_front['first_tick'], '上轮'+side+'前抬升', 'previous')
    for key, name in [('front','前'),('rear','后')]:
        point = clips[0]['report']['approach'][key]
        mark(point['first_tick'],side+name+'轮'+('提前抬升' if point['early'] else '抬升'),key)
    mark(clips[0]['report']['approach']['front']['cross_tick'], '本轮'+side+'前轮心过沿', 'edge')
    rear = front+2
    transfer = [i for i,r in enumerate(rows) if -220<r['ahead'][rear]<210
                and r['hub'][rear]>10. and r['lift'][rear]>.05 and r['load'][rear]<=20.
                and r['load'][front]>20.]
    if transfer:
        mark(max(transfer,key=lambda i:rows[i]['hub'][rear]),side+'前承重 · '+side+'后抬轮','transfer')
    if clips[1]['report']['interference']:
        mark(stop,'上轮左前小腿触发接触判定','failure')
    else:
        mark(stop-125,'上轮停滞窗口起点','window')
        mark(stop,'上轮卡住','failure')
    mark(next((i for i,r in enumerate(rows) if r['x']>=prior[-1]['x']+.5),None),'越过卡点 0.5 m','progress')
    evidence = {name:dict(time_s=t*STEP_MS/1000,new=rows[t] if t<len(rows) else None,
                          old=prior[t] if t<len(prior) else None) for name,t in shots.items()}
    return dict(shots=shots,evidence=evidence,events=[dict(tick=t,name=events[t]) for t in sorted(events)])


def paired(enc, key, reports, traces):
    if key not in SCHEDULES:
        raise ValueError('Unknown replay platform')
    mac = key=='mac'
    name, seed, speed = MAC if mac else WEB
    switches = SCHEDULES[key]
    clock = ticks(switches)
    world = course(name,seed)
    archive = HERE/'results/stride'/('audit.json' if mac else 'web.json')
    past = json.loads(archive.read_bytes())['groups']['mixed_speed' if mac else 'switches']
    if not any(c['new']==reports['old'] for c in past['cases']):
        raise ValueError('Stride trajectory did not reproduce its archived audit')
    focus = next(g for g in world.pieces if g['name']==('rock_5' if mac else 'low_3'))
    front = int(focus['pos'][1]<0.)
    clips = []
    # Use identical 0.8 s windows on both sides. The native incident occurs
    # immediately after deceleration. The browser gets stuck later, so align
    # that window to the beginning of Stride's 2.5 s stall criterion.
    begin = clock[2][0] if mac else len(traces['old'])-1-125
    end = begin+800//STEP_MS
    for arm in replay.ARMS:
        a = reports[arm]
        if ((a['name'],a['seed'],a['speed'])!=(name,seed,speed)
                or a.get('switches')!=[list(s) for s in switches]
                or a['layout']!=layout_hash(world.pieces)):
            raise ValueError('Test case or geometry changed')
        clip = replay.clip(enc, traces[arm], a, focus, world.pieces, front=front)
        clip['report']['interference'] = traces[arm][-1].get('interference')
        clip['report']['handoff'] = handoff(clip['rows'], begin, end)
        for j, axle in ((front,'front'),(front+2,'rear')):
            approach = clip['report']['approach'][axle]
            # Compare both vehicles at the same spatial reference as well
            # as on the shared clock. Keep a missed crossing missing.
            i = next((t for t,r in enumerate(clip['rows']) if r['ahead'][j]<=0.), None)
            approach.update(cross_tick=i, cross_hub_mm=clip['rows'][i]['hub'][j] if i is not None else None,
                            cross_load_n=clip['rows'][i]['load'][j] if i is not None else None)
        clips.append(clip)
    width = len(enc.ids)+sum(g['dynamic'] for g in world.pieces)
    a,b = (c['offset'] for c in clips)
    if enc.binary[a:a+28*width]!=enc.binary[b:b+28*width]:
        raise ValueError('Different initial poses')
    previous = clips[1]['report']
    if mac:
        hit = previous['interference']
        if not hit or hit['piece']!=focus['name'] or hit['body']!='FL_calf':
            raise ValueError('Wrong interference marker')
    elif previous['audit']['terminal']!='stall' or previous['advance_2_5_m']>=.04:
        raise ValueError('Incorrect historical stall window')
    return dict(key=key,seed=seed,title='复合越野' if mac else '变速错台',platform='Mac' if mac else 'WASM',
                dt=STEP_MS,goal=world.goal,width=world.width,pieces=world.pieces,segments=world.segments,
                focus=focus['name'],front=front,request=speed,switches=switches,clock=clock,clips=clips,objects=width,
                ticks=max(c['report']['ticks'] for c in clips),**markers(clips,world.segments,clock,front))


def hashes(site):
    return dict(**replay.hashes(site),tempo_sha256=digest(FILE),
                web_tempo_sha256=digest(web_tempo.FILE))


def demo(out, site):
    frozen = hashes(site)
    enc = Encoder()
    scenes = [paired(enc,'mac',*native()), paired(enc,'web',*browser(site))]
    if hashes(site)!=frozen:
        raise ValueError('Policy changed while recording')
    cases = {}
    for scene in scenes:
        a,b = (c['report'] for c in scene['clips'])
        cases[scene['key']] = dict(seed=scene['seed'],platform=scene['platform'],focus=scene['focus'],
                                   front=scene['front'],clock=scene['clock'],current=a,previous=b,
                                   shots=scene['shots'],events=scene['events'],evidence=scene['evidence'])
        print(scene['key'],a['audit']['terminal'],a['duration_s'],b['audit']['terminal'],b['duration_s'],flush=True)
    result = dict(**frozen,sample_ms=STEP_MS,leg_order=['FL','FR','RL','RR'],cases=cases)
    out.mkdir(exist_ok=True,parents=True)
    (out/HTML).write_text(replay.player(enc,scenes,template='tempo_player.html',matchup='Tempo 与 Stride'))
    (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    return scenes


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--site',type=Path,required=True)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    scenes = demo(args.out,args.site)
    if not args.html_only:
        replay.capture(args.out,scenes,html=HTML,gif=GIF)
