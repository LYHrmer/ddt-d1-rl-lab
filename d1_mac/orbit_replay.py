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


def compare(group,parts,arc=False,sail=False,reef=False,tack=False,trim=False):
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
    if reef:
        from .reef_flex_eval import actor as chooser
        reference='rule' if scene['name'].startswith('reef_') else 'sail'
    if tack:
        from .tack_eval import actor as chooser
        reference='rule' if scene['name'].startswith('tack_') else 'reef'
    if trim:
        from .tack_trim_eval import actor as chooser
        if group.get('ablation'):
            reference='safe'
    for arm in ((reference,'tack') if tack else (reference,'reef') if reef else (reference,'sail') if sail else ('orbit','arc') if arc else ('sense','learned')):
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


def render(out,keys,arc=False,sail=False,reef=False,workers=1,tack=False,trim=False):
    tack=tack or trim
    reef=reef or tack
    sail=sail or reef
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
    if reef:
        from .reef_flex_eval import digest,ROOT as directory
        frozen=digest()
    if tack:
        from .tack_eval import digest,ROOT as directory
        frozen=digest()
    if trim:
        from .tack_trim_eval import digest,ROOT as directory
        frozen=digest()
    for split in (('regress','last','history','blind','shift','dev') if tack else ('regress','history','blind','shift','dev') if reef else ('history','blind','shift','dev') if sail else ('history','hold','shift','dev') if arc else ('dev','test','novel')):
        prefix=('test','novel') if split=='history' else ('blind','shift') if split=='regress' else 'reef_' if split=='last' else 'tack_'+split if tack else 'reef_'+split if reef else split
        if not any((v.removeprefix('safe@') if trim else v).startswith(prefix) for v in keys):
            continue
        data=json.loads((directory/(split+'.json')).read_text())
        if data['weights']!=frozen:
            raise ValueError('Wrong release '+split)
        records.update((g['scene']['name'],g) for g in data['rows'])
    if trim:
        for key in keys:
            if key.startswith('safe@tack_'):
                records[key]=dict(records[key[5:]],ablation=True)
    source,license_text,parts=assets()
    rows=[]
    from concurrent.futures import ProcessPoolExecutor
    from contextlib import nullcontext
    from functools import partial
    replay=partial(compare,parts=parts,arc=arc,sail=sail,reef=reef,tack=tack,trim=trim)
    with ProcessPoolExecutor(workers) if workers>1 else nullcontext() as pool:
        for k,row in zip(keys,(pool.map if pool else map)(replay,[records[k] for k in keys]),strict=True):
            rows.append(row)
            if trim and k.startswith('safe@'):
                rows[-1].update(dataset='独立集消融',name=k)
            elif tack:
                rows[-1]['dataset']='开发集' if k.startswith('tack_dev') else '独立三段组合' if k.startswith('tack_') else '历史回归'
            elif reef:
                rows[-1]['dataset']='开发集' if k.startswith('reef_dev') else '独立三段组合' if k.startswith('reef_') else '历史回归'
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
    if reef:
        template=template.replace('Sail 与 Arc、调优规则','Reef 与 Sail、调优规则').replace('Sail   /   本轮','Reef   /   本轮')
        template=template.replace('Arc   /   上轮','Sail   /   上轮')
        template=template.replace('Sail 通过深度轮廓估计左右回报，利用挡块尾缘调整回切。','Reef 联合选择左右方向、外移幅度、回切点和纵速。')
        template=template.replace("row.orbit?'自主选择':label","row.orbit?(r.policy==='rule'?'几何判定':'自主选择'):label")
        anchor='c.drawImage(canvas,x,166);'
        assert template.count(anchor)==1
        template=template.replace(anchor,anchor+'''
  const joint=r.choices.filter(e=>e.t<=t&&e.profile!=null).at(-1);
  if(joint){
    const j=joint.profile;
    rect(x+14,220,360,32,'#081522df',8);
    text(x+25,242,'外移 '+(100*joint.amplitude).toFixed(1)+' cm   回切 +'+joint.gate.toFixed(2)+' m   '+(j%2?'0.195':'0.064')+' m/s',16,ink,560);
  }
  ''')
    if tack:
        template=template.replace("stall:'卡阶'","stall:'卡停'")
        template=template.replace("e.t<=t&&e.profile!=null","e.t<=t&&t<e.t+e.duration&&e.profile!=null")
        template=template.replace('Reef 与 Sail、调优规则','Tack 与 Reef Flex、调优规则').replace('Reef   /   本轮','Tack   /   本轮')
        template=template.replace('Sail   /   上轮','Reef Flex  / 上轮')
        template=template.replace('Reef 联合选择左右方向、外移幅度、回切点和纵速。','Tack 在入弯时二次观测，根据墙距、腿部余量和当前速度选择制动与回切。')
        template=template.replace('  const joint=r.choices', '''  const move=r.choices.filter(e=>e.t<=t&&t<e.t+e.duration&&e.joint).at(-1);
  if(move){
    const seen=move.k!=null&&t>=move.t+.02*move.at;
    const back=seen&&move.switch!=null&&t>=move.t+.02*(move.switch-1);
    const tag=back?'回切':seen?'复测':'选侧';
    rect(x+14,220,470,32,'#081522df',8);
    const info=seen?'外移 '+(100*move.amplitude).toFixed(1)+' cm　制动 '+move.brake.toFixed(3)+' m/s　回切 +'+move.gate.toFixed(2)+' m':'等待第二帧深度观测';
    text(x+25,242,tag+'　'+info,16,ink,560);
  }
  const joint=r.choices''')
    if trim:
        template=template.replace('Tack   /   本轮','Tack Trim / 本轮').replace('Tack 与 Reef Flex','Tack Trim 与 Reef Flex')
        template=template.replace("'Reef Flex  / 上轮'", "r.policy==='safe'?'去主成本项':'Reef Flex  / 上轮'")
        template=template.replace("const tag=back?'回切'", "const tag=back&&move.trim?'再制动':back?'回切'").replace('move.brake.toFixed(3)',"(back&&move.trim?[0,.028,.037,.044][move.trim]:move.brake).toFixed(3)")
    for token,value in [('__THREE_LICENSE__',license_text),('__RENDER__',source),
                        ('__TRACES__',archive(compact(rows).encode()))]:
        if template.count(token)!=1:
            raise ValueError(token)
        template=template.replace(token,value)
    (out/('D1-Tack.html' if tack else 'D1-Reef.html' if reef else 'D1-Sail.html' if sail else 'D1-Arc.html' if arc else 'D1-Orbit.html')).write_text(template)
    (out/('tack_metrics.json' if tack else 'reef_metrics.json' if reef else 'sail_metrics.json' if sail else 'replay_metrics.json')).write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('cases',nargs='+')
    p.add_argument('--arc',action='store_true')
    p.add_argument('--sail',action='store_true')
    p.add_argument('--reef',action='store_true')
    p.add_argument('--tack',action='store_true')
    p.add_argument('--trim',action='store_true')
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    render(a.out,a.cases,a.arc,a.sail,a.reef,a.workers,a.tack,a.trim)
