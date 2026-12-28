"""Matched full-physics replay. Re-integrate both policies and verify against the frozen log."""
from argparse import ArgumentParser
from pathlib import Path
import json
import math
from .orbit_eval import fingerprint,actor
from .orbit_policy import ROOT
from .orbit_trial import trial
from .sense_replay import frame,record,track,environment
from .p0_replay import assets,compact,archive


def compare(group,parts,arc=False,sail=False):
    scene=group['scene']
    tracks=[]
    base={}
    chooser=actor
    if arc:
        from .arc_eval import actor as chooser
    integrate=trial
    if sail:
        from .sail_eval import actor as chooser
        from .sail_trial import trial as integrate
    reference='rule' if sail and scene['name'].startswith(('blind','shift')) else 'arc'
    for arm in ((reference,'sail') if sail else ('orbit','arc') if arc else ('sense','learned')):
        frames=[]
        def capture(s,initial):
            if initial:
                frames.append(frame(s))
                packet=environment(s)
                if base and base!=packet:
                    raise ValueError('Mismatched replay environment')
                base.update(packet)
            else:
                record(s,frames,scene['speed'],'sense')
                if getattr(s.sense,'recovering',False):
                    frames[-2]['phase']='recenter'
        run=integrate(scene,chooser(arm),capture)
        saved=group['runs'][arm]
        if arc:
            # Reading the live meter every frame changes summation order.
            # Check joules at the original tolerance, all decisions exactly.
            def verify(a,b,key=''):
                if isinstance(a,dict):
                    return a.keys()==b.keys() and all(verify(v,b[k],k) for k,v in a.items())
                if isinstance(a,list):
                    return len(a)==len(b) and all(verify(x,y) for x,y in zip(a,b))
                if key in ('joules','energy'):
                    return math.isclose(a,b,rel_tol=0.,abs_tol=1.e-7)
                return a==b
            if not verify(run,saved):
                raise ValueError('Changed trajectory, decisions or telemetry '+scene['name'])
        if (saved['state']!=run['state'] or saved['options']!=run['options'] or
                any(not math.isclose(saved['end'][k],v,abs_tol=1.e-7) for k,v in run['end'].items())):
            raise ValueError('Policy no longer reproduces '+scene['name'])
        result=track('sense',parts,frames,run['state'],choices=run['events'],
                     batteryJ=run['end']['joules'],tilt=run['peak'],y=run['y'])
        result['policy']=arm if arc else 'orbit' if arm=='learned' else 'sense'
        tracks.append(result)
    return dict(name=scene['name'],dataset=('开发验证' if scene['name'].startswith('dev') else '历史回归' if scene['name'].startswith(('test','novel')) else '独立三段组合') if arc else '陌生三段组合',orbit=scene,base=base,tracks=tracks)


def render(out,keys,arc=False,sail=False):
    arc=arc or sail
    out.mkdir(parents=True,exist_ok=True)
    records={}
    directory=ROOT
    frozen=fingerprint()
    if arc:
        from .arc_eval import digest,ROOT as directory
        frozen=digest()
    if sail:
        from .sail_eval import digest,ROOT as directory
        frozen=digest()
    for split in (('history','blind','shift','dev') if sail else ('history','hold','shift','dev') if arc else ('dev','test','novel')):
        if not any(v.startswith(("test","novel") if split=="history" else split) for v in keys):
            continue
        data=json.loads((directory/(split+'.json')).read_text())
        if data['weights']!=frozen:
            raise ValueError('Wrong release '+split)
        records.update((g['scene']['name'],g) for g in data['rows'])
    source,license_text,parts=assets()
    rows=[]
    for k in keys:
        rows.append(compare(records[k],parts,arc,sail))
        print(k,[t['state'] for t in rows[-1]['tracks']],flush=True)
    report=dict(weights=frozen,meshes=parts,dt=.02,rows=[dict(scene=r['orbit'],tracks=[
        {k:v for k,v in t.items() if k!='frames'} for t in r['tracks']]) for r in rows])
    template=Path(__file__).with_name('sense_replay.html').read_text()
    template=template.replace('Delta 与 Sense','Sense 与 Orbit').replace('青线表示 Sense','青线表示两侧策略')
    begin=template.index('<p>台阶试验采用')
    template=template[:begin]+'<p>每条路线均从静止出发。模拟电机能耗仅用于相同路线都完成时的比较。</p>\n'+template[template.index('</details>',begin):]
    template=template.replace("finish:'通过',","finish:'通过',offset:'横向偏离',veto:'中止',")
    if arc:
        template=template.replace('Sense 与 Orbit','Orbit 与 Arc').replace('Orbit   /   本轮','Arc   /   本轮')
        template=template.replace('Sense   /   上轮','Orbit   /   上轮')
        template=template.replace('两侧共用感知、执行器与绕行控制。仅替换动作选择器。','Arc 增加侧向深度、主动回正与回程速度选择。')
        template=template.replace("'跳跃','绕行'","'跳跃',side?'左绕':'绕行','右绕'")
        template=template.replace('const phases={',"const phases={recenter:'减速回正',")
        template=template.replace('<option value="2">2×</option>', '<option value="2">2×</option><option value="4">4×</option>').replace("178,255,36", "178,292,36")
    if sail:
        template=template.replace('Orbit 与 Arc','Sail 与 Arc、调优规则').replace('Arc   /   本轮','Sail   /   本轮')
        template=template.replace("'Orbit   /   上轮'","r.policy==='rule'?'调优固定规则':'Arc   /   上轮'").replace("side?'左绕':'绕行'","'左绕'")
        template=template.replace('Arc 增加侧向深度、主动回正与回程速度选择。','Sail 通过深度轮廓估计左右回报，利用挡块尾缘调整回切。')
    for token,value in [('__THREE_LICENSE__',license_text),('__RENDER__',source),
                        ('__TRACES__',archive(compact(rows).encode()))]:
        if template.count(token)!=1:
            raise ValueError(token)
        template=template.replace(token,value)
    (out/('D1-Sail.html' if sail else 'D1-Arc.html' if arc else 'D1-Orbit.html')).write_text(template)
    (out/('sail_metrics.json' if sail else 'replay_metrics.json')).write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('cases',nargs='+')
    p.add_argument('--arc',action='store_true')
    p.add_argument('--sail',action='store_true')
    a=p.parse_args()
    render(a.out,a.cases,a.arc,a.sail)
