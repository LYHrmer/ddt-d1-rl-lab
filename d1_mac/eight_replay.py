"""Eight-centimetre paired replay with synchronized, observer-only contact loads.

    python -m d1_mac.eight_replay OUT --audit AUDIT_DIR --weights PATH [--html-only]
"""
import argparse
import csv
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import curriculum_replay as view
from .d435_run import digest
from .split_audit import vertical_force

BASELINE = view.HERE/'results/terrain/final.npz'
ROUTE = 'stairs_80'
HTML = 'D1-Eight.html'
GIF = 'D1-Eight.gif'
AXLES = ('front','rear')
LOAD_FIELDS = ('front_n','rear_n','front_edge_n','rear_edge_n')
STEP_MS = view.STEP_MS
PHYSICS_MS = 2


class AxleLoads(view.Audit):
    """Observe wheel forces only after physics, without exposing contacts to the policy."""
    def __init__(self,p,*args,recordings):
        super().__init__(p,*args)
        self.load_samples = []
        recordings.append(self.load_samples)
        self.contact_force = np.empty(6)

    def pre_contact(self,p,i,step,j):
        super().pre_contact(p,i,step,j)
        # SupportAudit's callback has just resolved this wheel's solver wrench.
        force = vertical_force(p.d.contact[i],self.force,p.w[j])
        self.edges[j//2] += max(0.,force)

    def record(self,p,action):
        self.edges = [0.,0.]
        super().record(p,action)
        loads = [0.,0.]
        for i,c in enumerate(p.d.contact):
            if c.efc_address<0:
                continue
            wheel,ground = int(c.geom1),int(c.geom2)
            if wheel in self.terrain:
                ground,wheel = wheel,ground
            if wheel not in self.wheels or ground not in self.terrain:
                continue
            mj.mj_contactForce(p.m,p.d,i,self.contact_force)
            loads[self.wheels[wheel]//2] += max(0.,vertical_force(c,self.contact_force,wheel))
        self.load_samples.append([*loads,*self.edges])


def reduce_loads(samples,record):
    """Each pose after tick zero shows the preceding completed control interval."""
    raw = np.asarray(samples,dtype=float)
    ticks = record['ticks']-1
    block = STEP_MS//PHYSICS_MS
    if raw.shape!=(ticks*block,4) or not ticks or not np.isfinite(raw).all():
        raise ValueError('Unaligned 500 Hz wheel loads')
    if (raw<0).any() or (raw[:,2:]>raw[:,:2]+1.e-8).any():
        raise ValueError('Invalid contact force partition')
    integrated = raw[:,2:].sum(axis=0)*(PHYSICS_MS/1000.)
    expected = [sum(s[a+'_upward_impulse_ns'] for s in record['risers']) for a in AXLES]
    np.testing.assert_allclose(integrated,expected,rtol=0.,atol=1.e-7)
    return raw.reshape(ticks,block,4).mean(axis=1)


def inputs(audit,hashes):
    """Require the complete fixed eight-centimetre set, including terminal failures."""
    folder = audit/'terrain'
    summary = json.loads((folder/'summary.json').read_text())
    if any(summary[k]!=v for k,v in hashes.items()):
        raise ValueError('Mismatched checkpoint hashes in eight-centimetre audit')
    specs = {m['case']:m for m in view.terrain.cases() if m['route']==ROUTE}
    with (folder/'episodes.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['route']==ROUTE]
    _,totals = view.select(rows,ROUTE)
    pairs = {n:{} for n in specs}
    for row in rows:
        pairs[int(row['case'])][row['mode']] = row
    if any(set(pair)!=set(view.ARMS) for pair in pairs.values()):
        raise ValueError('Incomplete eight-centimetre pairs')
    for arm,counts in totals.items():
        saved = summary['routes'][ROUTE][arm]
        if any(n!=saved['trials' if k=='n' else k] for k,n in counts.items()):
            raise ValueError('Eight-centimetre audit totals disagree')
    risers = {}
    with (folder/'risers.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['route']!=ROUTE:
                continue
            key = int(row['case']),row['mode'],int(row['step'])
            if key in risers:
                raise ValueError('Duplicate riser')
            risers[key] = row
    if set(risers)!={(n,a,i) for n in specs for a in view.ARMS for i in range(1,5)}:
        raise ValueError('Missing riser or unmatched approach')
    return specs,pairs,totals,risers


def order(pairs):
    """Show recoveries among the two fast cases first, then #58 and slower runs."""
    def key(n):
        a = pairs[n]['after']
        return (0 if n in (59,60) else 1 if n==58 else 2,
                -int(a['hit']),-int(a['park_pass']),-int(a['steps_active']),-n)
    return sorted(pairs,key=key)


def verify_riser(detail,saved):
    for key,value in detail.items():
        if key=='cross_ms':  # Added by the replay observer to time the crossing badge.
            continue
        expected = None if saved[key]=='' else float(saved[key])
        if expected is None or value is None:
            if expected!=value:
                raise ValueError('Missing measurement changed for '+key)
        elif not np.isclose(value,expected,rtol=0.,atol=1.e-7):
            raise ValueError('Riser measurement changed for '+key)


def demo(out,weights,audit,*,baseline=BASELINE):
    hashes = dict(before_sha256=digest(baseline),after_sha256=digest(weights))
    specs,pairs,totals,risers = inputs(audit,hashes)
    encoder = view.Encoder()
    report = dict(**hashes,grid=view.GRID,load_fields=LOAD_FIELDS,
                  load_interval_ms=STEP_MS,physics_interval_ms=PHYSICS_MS,cases={},scenes={})
    scenes = {}
    kind,grade,heights,gaps = view.terrain.ROUTES[ROUTE]
    geometry = tuple(tuple(v/1000. for v in group) for group in (heights,gaps))
    for n in order(pairs):
        m,tag = specs[n],f'case{n}'
        world = view.terrain.course(kind,seed=m['layout'],grade=grade,d435=True,stair_geometry=geometry)
        recordings = []
        scene,summary = view.encode(encoder,weights,baseline,world,m,pairs[n],
                                     audit=partial(AxleLoads,recordings=recordings))
        for arm,samples in zip(view.ARMS,recordings,strict=True):
            rec = summary[arm]
            for step in rec['risers']:
                verify_riser(step,risers[n,arm,step['step']])
            values = reduce_loads(samples,rec)
            scene['clips'][arm]['load'] = values.round(3).tolist()
            rec['peak_axle_n_20ms'] = dict(zip(AXLES,values[:,:2].max(axis=0).tolist()))
        report['cases'][tag] = dict(m,name=f'#{n}　{m["speed"]:.3f} m/s',counts=totals)
        scenes[tag],report['scenes'][tag] = scene,summary
        print(tag,*(summary[a]['result']['failure'] or 'hit' for a in ('before','after')),flush=True)
    if digest(weights)!=hashes['after_sha256'] or digest(baseline)!=hashes['before_sha256']:
        raise ValueError('Checkpoint changed during replay')
    encoder.write(out,report,scenes,HTML)
    path = out/HTML
    path.write_text(player(path.read_text()))
    return report


def player(source):
    """Extend the shared local Three.js player, including its D435 map and camera controls."""
    page = view.player(source)
    script = (view.HERE/'eight_panel.js').read_text()
    notes = """
<p>按「失稳前」跳到上一轮提前终止前 0.4 秒。承重条显示上一段 20 ms 中轮子受到的向上力均值，前后两轴各合计两轮。橙色部分为轮心越沿前来自目标台阶的支撑，包含摩擦力。条形最长表示 1,000 N，数字保留更高的实际值。接触力以 500 Hz 记录，仅用于回放和评分。</p>
<p>每级卡片按前轴、后轴显示整段的过沿前向上冲量（N·s），绿色表示该轴两轮均满足主动抬腿判据。每个轮子需在距台沿 28 cm 内先收到超过 0.05 rad 的收腿指令，并在触沿前离地超过 10 mm，持续至少 20 ms。第二级起还须先在上一踏面承重、释放上一次收腿指令。未越沿的轴显示「—」，不能当作零冲量。四轮均越过后卡片顶部会点亮。</p>
<p>综合达标要求四级均主动、通过并停稳，且楼梯段均速误差在 ±10% 内。上方汇总为全部 6 组固定起点与速度组合。峰值俯仰按绝对值计算。默认先展示 #59 与 #60 中综合表现较好的一组，#58 也在前列，均可切换查看。</p>"""
    a = page.index('<p>楼梯达标要求')
    b = page.index('</p>',a)+4
    page = page[:a]+notes+page[b:]
    replacements = (
        ('多地形课程训练','四级 8 cm 连续台阶'),
        ('<button id="jump">看楼梯</button>', '''<button id="jump">看楼梯</button>
<button id="failure">失稳前</button>
<select id="panel" aria-label="下方指标"><option value="force">承重与台沿</option><option value="map">D435 高程图</option></select>'''),
        ("'停稳通过  '+(r.park_pass?'是':'否')","'峰值俯仰  '+textValue(r.max_pitch_deg,1)+'°'"),
        (' function status(r){',script+'\n function status(r){'),
        ('   mapView(c);',"   if($('panel').value==='map')mapView(c);else loadView(c,ms);"),
        ("'本路线达标  '","'六组达标  '"),
        ("s.name+(s.short?' · 短版':'　#'+s.case)","'四级 8 cm 连续台阶　#'+s.case"),
        ("   camera('follow',false);time=current().focus*dt;resize();",
         """   $('failure').disabled=!clips().before.result.term;
   camera('follow',false);time=current().focus*dt;resize();"""),
    )
    for marker,value in replacements:
        if marker not in page:
            raise ValueError('Missing shared replay hook '+marker)
        page = page.replace(marker,value)
    return page


def capture(out,report):
    scene = next(iter(report['scenes'].values()))
    timeline,preview = view.timeline(scene)
    before = scene['before']
    if before['result']['term']:
        preview = max(0,before['ticks']-1-6)*STEP_MS
    view.export(out,HTML,GIF,timeline,preview)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--audit',type=Path,required=True)
    p.add_argument('--html-only',action='store_true')
    args = p.parse_args()
    data = demo(args.out,args.weights,args.audit)
    if not args.html_only:
        capture(args.out,data)
