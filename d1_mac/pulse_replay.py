"""Regenerate physically matched full episodes, verifying metrics before publishing."""
import json,sys,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .pulse_eval import read,simulate,digest,ROOT,save
from .sense_replay import frame,track,environment,assets,archive,compact
from .sense_estimator import predict


def make(item):
    g,ref=item
    scene=g['scene']
    tracks=[]
    base=None
    for name in (ref,'pulse'):
        frames=[]
        def capture(s,a,first):
            nonlocal base
            if first:
                same=environment(s)
                assert base is None or same==base
                base=same
            else:
                f=frames[-1]
                if name=='tack':
                    f.update(mode=s.sense.mode,phase=s.crossing.phase if s.crossing else '')
                else:
                    f.update(mode='roll' if a.phase<0 else 'jump',cycle=a.phase)
                f.update(command=scene['speed'])
                # Post-step queue, issued at the start of the interval.
                cmd=s.p.io.last_clipped*s.p.scale
                f['rates']=[float(cmd[3:8:4].mean()),float(cmd[11:16:4].mean())]
            p=s.p
            state=frame(s)
            if 'motion' in scene:
                state['railX']=float(p.d.geom_xpos[p.m.geom('barrier_0').id,0])
            state['est']=predict(s.sensors.bus.read(p))
            state['shift']=float(p.d.subtree_com[p.b,0]-np.mean(p.d.geom_xpos[p.w,0]))
            frames.append(state)
        if 'motion' in scene:
            from .pulse_moving import evaluate
            result=evaluate(scene,name,capture)
        else:
            result=simulate(scene,name,capture)
        saved=g['runs'][name]
        assert abs(result['end']['joules']-saved['end']['joules'])<1e-7
        result['end']['joules']=saved['end']['joules']
        assert result==saved, (scene['name'],name)
        frames[-1].pop('est')
        t=track('sense',parts,frames,result['state'],batteryJ=result['end']['joules'],
                tilt=math.degrees(result['peak']),y=result['end']['y'],choices=result['actions'],
                fast=result['fast'],rails=result['rails'])
        t['policy']=name
        tracks.append(t)
    return dict(orbit=scene,name=scene['name'],base=base,tracks=tracks,
                dataset='移动横障' if 'motion' in scene else '加压独立集' if scene['name'].startswith('stress') else '常规独立集')


def job(args):
    global parts
    parts,item=args
    return make(item)


def choose(groups):
    selected=[]
    def pick(ref,pred):
        for g in groups:
            if not any(x[0] is g for x in selected) and pred(g['runs']['pulse'],g['runs'][ref],g['scene']):
                selected.append((g,ref))
                break
    pick('tack',lambda a,b,s: a['fast'] and b['passed'] and len(s['sequence'])==1)
    pick('prior',lambda a,b,s:a['fast'] and not b['passed'] and len(s['sequence'])==4)
    pick('tack',lambda a,b,s:a['fast'] and len(s['sequence'])==3)
    pick('blind',lambda a,b,s:a['fast'] and not b['fast'])
    pick('no_com',lambda a,b,s:a['fast'] and not b['fast'])
    pick('prior',lambda a,b,s:not a['fast'] and b['fast'])
    pick('tack',lambda a,b,s:not a['fast'] and b['passed'])
    pick('prior',lambda a,b,s:not a['fast'] and s['name'].startswith('stress'))
    pick('tack',lambda a,b,s:a['fast'] and s['name'].startswith('stress'))
    return selected


def template():
    s=Path(__file__).with_name('sense_replay.html').read_text()
    s=s.replace('Delta 与 Sense','Pulse 高速轮腿').replace("stall:'卡阶'","veto:'保护中止',offset:'终点偏移',lateral:'横向越界',stall:'卡停'")
    s=s.replace('Sense 用模拟电机电流','用模拟电机电流').replace('台阶试验采用 500 Hz 物理步审计台沿支撑冲量。四轮均越沿且各轮主动腾空指令达到 20 ms 才计为一级主动抬轮。速度误差在首级前 0.5 m 至末级后 0.5 m 区间统计。','重心条显示仿真总质心相对四轮中心的纵向距离，仅用于回放。箭头右侧为前方。每拍轮速为刚发出的指令，下一拍执行。')
    s=s.replace("+' m/s     ·     连续 3 段'", "+' m/s     ·     '+r.orbit.sequence.length+' 道横障'")
    s=s.replace("两侧共用感知、执行器与绕行控制。仅替换动作选择器。","同一场景、同一时钟。Tack Trim 保留导航限速，其他对照与 Pulse 共用高速轮速范围。")
    s=s.replace("side?'Orbit   /   本轮':'Sense   /   上轮'", "({tack:'Tack Trim',pulse:'Pulse',prior:'未训练迁移',blind:'去反馈',no_com:'去重心输入'})[r.policy]")
    s=s.replace("row.orbit?'自主选择':label","row.orbit?(r.policy==='tack'?'稳定版':'高速执行器'):label")
    i=s.index('    const seq=r.choices')
    j=s.index("  if(row.name==='CIRCUIT'){",i)
    s=s[:i]+"""    const u=f.rates||[0,0],dx=clamp(f.shift*520,-69,69);
    rect(x+14,179,294,58,'#081522e6',8);
    text(x+25,201,'前 / 后轮目标   '+u.map(v=>fixed(v,1)).join(' / ')+' rad/s',16,ink,550);
    text(x+25,225,'重心 '+fixed(100*f.shift,1)+' cm',15,ink,550);
    rect(x+149,218,142,3,'#698395',1);rect(x+219,212,2,14,soft);
    rect(x+216+dx,215,9,9,accent,4);
  }
"""+s[j:]
    s=s.replace("finalState[r.state]||r.state", "r.fast?'高速通过':finalState[r.state]||r.state")
    s=s.replace("nav?.63:.77","nav?.79:.77")
    s=s.replace('橙线为仿真轮载，青线为传感器估计值。耗电量由电机模型估算，未到终点的路线不比较总电耗。','高速通过要求每道均腾空超过 200 ms、中心纵速 ≥ 1.8 m/s。重心条仅供回放。失败路线不比较总能耗。')
    s=s.replace("   render(clamp((t-f.t)*1000,0,20));",'''
   if(f.railX!=null)packet.railX=f.railX+(g.railX-f.railX)*clamp((t-f.t)/.02,0,1);
   render(clamp((t-f.t)*1000,0,20));''')
    return s


def main(out):
    global parts
    assert read('lock')==digest()
    rows=[]
    for part in ('test','stress'):
        d=read(part)
        assert d['lock']==read('lock')
        rows.extend(d['rows'])
    source,lic,parts=assets()
    selected=choose(rows)
    moving=read('moving')
    assert moving['lock']==read('lock')
    for success in (True,False):
        g=next((g for g in moving['rows'] if g['runs']['pulse']['fast']==success),None)
        if g:selected.append((g,'tack'))
    source=source.replace('const bar=trim(w,d,2*hz,z,0xffffff);',
                          'const bar=trim(w,d,2*hz,z,0xffffff);bar.userData.sliding=true;')
    source=source.replace('renderer.render(scene,cam);',
                          "if(packet.railX!=null)road.traverse(o=>{if(o.userData.sliding)o.position.x=packet.railX});renderer.render(scene,cam);")
    assert 'userData.sliding=true' in source and 'position.x=packet.railX' in source
    print([(g['scene']['name'],ref) for g,ref in selected],flush=True)
    with ProcessPoolExecutor(4) as pool:
        records=list(pool.map(job,[(parts,x) for x in selected]))
    s=template()
    for key,value in [('__THREE_LICENSE__',lic),('__RENDER__',source),('__TRACES__',archive(compact(records).encode()))]:
        assert s.count(key)==1
        s=s.replace(key,value)
    (out/'D1-Pulse.html').write_text(s)
    save('replay.json',dict(lock=read('lock'),dt=.02,meshes=parts,rows=[dict(scene=r['orbit'],tracks=[
        {k:v for k,v in t.items() if k!='frames'} for t in r['tracks']]) for r in records]))
    print('verified',len(records),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
