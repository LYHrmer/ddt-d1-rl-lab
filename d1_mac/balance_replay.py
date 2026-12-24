"""Compare Summit and frozen Recovery from identical poses on native D1 meshes.

python -m d1_mac.balance_replay OUT --extras
"""
import argparse
from pathlib import Path

from . import balance_world, fusion_replay as replay, recovery_replay as recovery
from .recovery_audit import APPROACH
from .summit_audit import policy


SEED = 30211
HTML, GIF = 'D1-Balance.html', 'D1-Balance.gif'


class Observer(recovery.Observer):
    def record(self,session,cmd,audit):
        if not self.rows:
            self.balance = bool(session.balance)
        super().record(session,cmd,audit)

    def finalize(self,terminal,**stats):
        clip = super().finalize(terminal,balance=self.balance,**stats)
        report = clip['report']
        last = report['audit']['risers'][-1]
        front,rear = last['front_loaded_ms'],last['rear_loaded_ms']
        transfer = loaded_tick = None
        if front is not None and rear is not None:
            transfer = rear-front
            # Audit times include the initial settling interval. Wait for the
            # later contact to be sampled before showing a transfer time.
            loaded_tick = max(front,rear)//replay.STEP_MS+1-self.first_tick
        # Scoring is performed at 500 Hz, not estimated by counting video frames.
        report['last'] = dict(crossed=bool(last['crossed']),
                              active=bool(last['crossed'] and last['active']),
                              front_ms=last['front_command_air_ms'],
                              rear_ms=last['rear_command_air_ms'],
                              transfer_ms=transfer,loaded_tick=loaded_tick)
        return clip


def route_events(rows,segments):
    """Name sections using observed progress on the longer circuit."""
    events = {}
    for seg in segments:
        tick = next((i for i,r in enumerate(rows) if r['x']>=seg['x']),None) if seg['x'] else 0
        if tick is not None:
            events[tick] = seg['name']
    return [dict(tick=t,name=name) for t,name in sorted(events.items())]


def last_step(scene):
    """Align both traces to one clock. Reveal the verdict only after the crossing."""
    clips,edges = scene['clips'],scene['edges']
    rows = clips[0]['rows']
    last = edges[-1][0]
    entering,crossing = [],[]
    for c in clips:
        first = next((i for i,r in enumerate(c['rows']) if r['x']>=edges[0][0]-.55),None)
        end = next((i for i,r in enumerate(c['rows']) if r['step']==len(edges)),None)
        if first is not None:
            entering.append(first)
        if end is not None:
            crossing.append(end)
    # Include the final transfer on both sides even if one robot arrives early.
    begin = min(entering,default=scene['ticks'])
    scene['axles'] = dict(begin=begin,threshold_ms=20)
    if entering:
        scene['realtime'] = [begin,min(scene['ticks'],max(crossing,default=begin+250)+20)]
    if len(crossing)==2:
        tick = max(crossing)
        scene['stills']['verdict'] = tick
        scene['events'].append(dict(tick=tick,name='末级判定'))
    ids = [i for i,r in enumerate(rows) if last<=r['x']<=last+.30 and r['step']==len(edges)-1]
    if ids:
        tick = max(ids,key=lambda i:rows[i]['gap'][1])
        scene['stills']['last'] = tick
        scene['events'].append(dict(tick=tick,name='末级后轮'))
    events = {e['tick']:e for e in scene['events']}
    scene['events'] = [events[t] for t in sorted(events)]


def paired(enc,seed=None,*,route=None):
    if seed is None:
        seed = 0 if route else SEED
    world = balance_world.course(route,seed) if route else None
    arms = ({'balance':True},{'balance':False})
    scene = replay.record_pair(enc,seed,80,arms,Observer,world=world)
    reports = [c['report'] for c in scene['clips']]
    if any(r['baseline'] for r in reports) or [r['balance'] for r in reports]!=[True,False]:
        raise ValueError('Expected Summit and Recovery in order')
    rise = scene['edges'][0][1]
    if route:
        scene.update(course=route,segments=world.segments)
        scene['events'] = route_events(scene['clips'][0]['rows'],world.segments)
        # The short course's pose windows do not match the longer terrain.
        for r in reports:
            r.pop('pose')
    else:
        scene['approach'] = list(APPROACH)
    label = balance_world.COURSES[route] if route else f'#{seed}'
    scene.update(title=f'{label} · 4 × {rise*100:g} cm',labels=['本轮策略','上轮策略'],
                 comparison='两车都持续收到 2.20 m/s 前进请求，左侧运行本轮 Summit，右侧运行上一轮 Recovery。'
                 '俯仰以抬头为正，轮底离地取每轴两轮中较小的垂直间隙，台沿仍可能承重。'
                 '阶前自动切换到俯仰与轮载曲线。末级承重间隔取后轴和前轴两轮均首次承重的时间差。'
                 '末级有效离地按 500 Hz 统计，每轮先在第三级承重、释放上一次收腿指令，'
                 '再统计距末级台沿 28 cm 内、首次触及末级前的主动抬轮。'
                 '每轴取左右轮中较短的记录，前后轴都达到 20 ms 才判为主动。')
    recovery.lifts(scene)
    last_step(scene)
    return scene


def demo(out,seed=None,*,route=None):
    checkpoints = policy(new=True)
    enc = replay.Encoder()
    scene = paired(enc,seed,route=route)
    if policy(new=True)!=checkpoints:
        raise ValueError('Policy changed during replay')
    seed = scene['seed']
    suffix = '-'+route.removeprefix('fusion_') if route else ('' if seed==SEED else f'-{seed}')
    return replay.export(out,enc,scene,checkpoints,html=f'D1-Balance{suffix}.html',
                         metrics=f'metrics{suffix}.json')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--extras',action='store_true',help='Also render #28837 and the long trail')
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    scene = demo(args.out)
    if not args.html_only:
        replay.capture(args.out,scene,html=HTML,gif=GIF)
    if args.extras:
        demo(args.out,28837)
        demo(args.out,0,route='fusion_trail')
