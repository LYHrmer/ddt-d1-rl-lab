"""Replay the 8 cm failure with both generations of the D1 Fusion controller.

python -m d1_mac.recovery_replay OUT [--seed 28704] [--rise-mm 80] [--html-only]
"""
import argparse
import math
from pathlib import Path

import numpy as np

from . import fusion_replay as replay
from .recovery_audit import APPROACH, Pose, fingerprints


HTML, GIF = 'D1-Recovery.html', 'D1-Recovery.gif'
SEED, RISE_MM = 28704, 80


def axle_gaps(wheels,profile):
    """Vertical tyre-to-road gaps at the wheel centres, lower wheel per axle."""
    road = np.interp(wheels[:,0],*profile)
    heights = wheels[:,2]-replay.view.WHEEL_RADIUS-road
    return (1000.*np.maximum(0.,heights.reshape(2,2).min(axis=1))).tolist()


class Observer(replay.Observer):
    def __init__(self,encoder):
        super().__init__(encoder)
        self.pose = Pose()

    def record(self,session,cmd,audit):
        if not session.fused:
            raise ValueError('Expected two Fusion controllers')
        if not self.rows:
            self.baseline = session.recovery is None
            self.profile = np.asarray(session.world.profile).T
        elif not session.terminal and session.request!=(2.2,0.,0.):
            raise ValueError('Expected the same 2.20 m/s forward request')
        super().record(session,cmd,audit)
        self.pose(session,cmd,audit)
        p = session.p
        rot = p.d.xmat[p.b]
        # Positive in the display means nose up. Remove yaw from the denominator.
        self.rows[-1].update(pitch=math.degrees(math.atan2(rot[6],math.hypot(rot[0],rot[3]))),
                             gap=axle_gaps(p.d.geom_xpos[p.w],self.profile))

    def finalize(self,terminal,**stats):
        return super().finalize(terminal,baseline=self.baseline,pose=self.pose.metrics(),
                                peak_command_mps=max(r['request'][0] for r in self.rows),**stats)


def lifts(scene):
    """Mark the approach and measured lift events during one-axle support."""
    rows = scene['clips'][0]['rows']
    first,last = scene['edges'][0][0],scene['edges'][-1][0]
    stills = {}
    approach = next((i for i,r in enumerate(rows) if r['x']-first>=APPROACH[1]),None)
    if approach and rows[approach-1]['x']-first>=APPROACH[0]:
        stills['approach'] = approach-1
        scene['events'].append(dict(name='阶前航向',tick=approach-1))
    for j,(name,label) in enumerate((('front','前轮抬起'),('rear','后轮抬起'))):
        ids = [i for i,r in enumerate(rows) if i and first-.55<r['x']<last+.45
               and r['gap'][j]>10. and r['load'][j]<10. and r['load'][1-j]>80.]
        if not ids:
            continue
        tick = max(ids,key=lambda i:rows[i]['gap'][j])
        stills[name] = tick
        if all(e['tick']!=tick for e in scene['events']):
            scene['events'].append(dict(name=label,tick=tick))
    scene['events'].sort(key=lambda e:e['tick'])
    scene['stills'] = stills
    if approach:
        finish = next((i for i,r in enumerate(rows) if r['x']>=last+.45),len(rows)-1)
        scene['realtime'] = [approach-1,min(finish,approach+300)]


def paired(enc,seed=SEED,rise_mm=RISE_MM):
    arms = ({'baseline':False},{'baseline':True})
    scene = replay.record_pair(enc,seed,rise_mm,arms,Observer)
    if [c['report']['baseline'] for c in scene['clips']]!=[False,True]:
        raise ValueError('Expected current policy and previous Fusion baseline in order')
    scene.update(title=f'#{seed} · 4 × {rise_mm/10:g} cm',labels=['本轮策略','上轮融合'],
                 comparison='左右两车都持续收到 W 键的 2.20 m/s 请求。右侧沿用上一轮正式 Fusion，'
                 '没有旧绕障模式的 0.48 m/s 限速。俯仰为正表示抬头。前后轮离地高度取每轴较低的轮底'
                 '到轮心正下方路面的垂直距离。轮胎接触台沿时该距离仍可能为正，需要结合轮载判断。')
    scene['approach'] = list(APPROACH)
    lifts(scene)
    return scene


def demo(out,seed=SEED,rise_mm=RISE_MM):
    checkpoints = fingerprints(old=False)
    enc = replay.Encoder()
    scene = paired(enc,seed,rise_mm)
    if checkpoints!=fingerprints(old=False):
        raise ValueError('Policy changed during comparison')
    return replay.export(out,enc,scene,checkpoints,html=HTML)


def capture(out,scene,stills=False):
    replay.capture(out,scene,stills,html=HTML,gif=GIF)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--rise-mm',type=int,choices=(50,60,70,80),default=RISE_MM)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    scene = demo(args.out,args.seed,args.rise_mm)
    if not args.html_only:
        capture(args.out,scene)
