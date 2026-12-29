"""Re-simulate frozen comparisons before exporting an offline OEM D1 replay.

Run from the repository root with the same vendor resources as training.
The self-contained player includes OEM meshes and stays local. Only a
small, mesh-free record of the checked comparisons belongs in the repo.
"""
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys

import numpy as np

from .sense_replay import assets, archive, compact, environment, frame, track
from .sense_estimator import predict
from .flux_eval import digest, read, save, simulate


def choose(rows):
    """Illustrative wins, failures, and losses. Do not use for evaluation."""
    picked = []
    used = set()

    def pick(ref, predicate):
        for split, record in rows:
            scene, runs = record['scene'], record['runs']
            if scene['name'] in used or ref not in runs:
                continue
            many = len(scene['sequence']) > 1
            moving = any(m[1] for m in scene.get('motions', []))
            if predicate(runs['flux'], runs[ref], many, moving, split):
                picked.append((split, record, ref))
                used.add(scene['name'])
                return True
        return False

    for multi in (False, True):
        if not pick('pulse', lambda a,b,n,m,s: m and n == multi and a['fast'] and not b['fast']):
            pick('pulse', lambda a,b,n,m,s: m and n == multi and a['fast'])
    pick('pulse', lambda a,b,n,m,s: not m and n and a['fast'])
    pick('pulse', lambda a,b,n,m,s: s == 'stress' and len(a['rails']) == 4 and a['fast'])
    for split_name in ('test','stress'):
        pick('pulse', lambda a,b,n,m,s: s == split_name and not a['fast'] and b['fast'])
    pick('pulse', lambda a,b,n,m,s: m and a['state'] == 'collision')
    pick('pulse', lambda a,b,n,m,s: a['state'] == 'veto')
    for ref in ('fixed', 'no_update', 'no_memory'):
        if not pick(ref, lambda a,b,n,m,s: m and a['fast'] != b['fast']):
            if not pick(ref, lambda a,b,n,m,s: a['fast'] != b['fast']):
                pick(ref, lambda a,b,n,m,s: m and n)
    if not picked:
        raise ValueError('No matched replay scenes')
    return picked


def pulse_stage(f):
    # Descriptive labels for the frozen command basis, not contact labels.
    if f < 0:
        return 'cruise'
    for end, name in [(14,'load'), (19,'push'), (31,'tuck'), (35,'extend')]:
        if f < end:
            return name
    return 'recover'


def make(job):
    parts, (split, record, ref) = job
    scene = record['scene']
    tracks = []
    base = None
    for policy in (ref, 'flux'):
        frames = []
        rail_ids = []

        def capture(s, actor, first):
            nonlocal base
            p = s.p
            if first:
                current = environment(s)
                assert base is None or base == current
                base = current
                rail_ids.extend(p.m.geom(f'barrier_{i}').id for i in range(len(scene['sequence'])))
                assert len(rail_ids) == len([b for b in base['boxes'] if b['kind']=='hurdle'])
            else:
                # These decisions were sampled at the *beginning* of this
                # interval. The existing action queue delays them by one tick.
                f = frames[-1]
                phase = float(actor.phase)
                stage = pulse_stage(phase) if policy=='pulse' else actor.stage
                cmd = p.io.last_clipped * p.scale
                f.update(mode=stage, phase=phase, rates=[float(cmd[3:8:4].mean()), float(cmd[11:16:4].mean())])
                if policy != 'pulse':
                    f.update(velocity=float(actor.velocity), updates=int(actor.updates),
                             pitchMemory=float(actor.memory[2]), samples=len(actor.track))
                    if phase >= 0 and actor.events:
                        e = actor.events[-1]
                        f['correction'] = 100.*float(e['corrected'] - e['plan'])
            pose = frame(s)
            pose['railX'] = p.d.geom_xpos[rail_ids,0].tolist()
            pose['est'] = predict(s.sensors.bus.read(p))
            kneecaps = p.d.qpos[9:23:4]
            pose['knees'] = [float(kneecaps[:2].mean()),float(kneecaps[2:].mean())]
            frames.append(pose)

        outcome = simulate(scene, policy, capture)
        saved = record['runs'][policy]
        assert abs(outcome['end']['joules'] - saved['end']['joules']) < 1.e-7
        outcome['end']['joules'] = saved['end']['joules']
        if outcome != saved:
            raise ValueError(f"Replay drift for {scene['name']} / {policy}")
        frames[-1].pop('est')
        assert math.isclose(frames[-1]['t'], saved['end']['t'], abs_tol=1.e-8)
        item = track('sense', parts, frames, saved['state'], batteryJ=saved['end']['joules'],
                     tilt=math.degrees(saved['peak']), y=saved['end']['y'], choices=saved['actions'],
                     fast=saved['fast'], rails=saved['rails'])
        item['policy'] = policy
        tracks.append(item)

    common = min(len(t['frames']) for t in tracks)
    assert all(tracks[0]['frames'][i]['railX'] == tracks[1]['frames'][i]['railX'] for i in range(common))
    moving = any(m[1] for m in scene.get('motions', []))
    if moving:
        assert np.ptp([f['railX'] for f in tracks[1]['frames']],axis=0).max() > 0.
    label = '加压独立集' if split == 'stress' else '常规独立集'
    return dict(orbit=scene, name=scene['name'], base=base, tracks=tracks, moving=bool(moving),dataset=label)


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError('Check replay template change at '+old[:80])
    return s.replace(old, new)


def main(out):
    lock = read('lock')
    assert lock == digest()
    rows = []
    for split in ('test','stress'):
        result = read(split)
        assert result['lock'] == lock
        rows.extend((split,g) for g in result['rows'])
    selected = choose(rows)
    print([(g['scene']['name'],ref) for _,g,ref in selected], flush=True)
    source, license_text, parts = assets()
    with ProcessPoolExecutor(4) as pool:
        records = list(pool.map(make, [(parts, item) for item in selected]))
    assert lock == digest()
    s = template()
    for token, value in [('__THREE_LICENSE__',license_text), ('__RENDER__',source),
                         ('__TRACES__',archive(compact(records).encode()))]:
        s = replace(s,token,value)
    out.mkdir(exist_ok=True,parents=True)
    (out/'D1-Flux.html').write_text(s)
    save('replay.json',dict(lock=lock,dt=.02,meshes=parts,rows=[dict(scene=r['orbit'],tracks=[
        {k:v for k,v in t.items() if k!='frames'} for t in r['tracks']]) for r in records]))
    print('verified',len(records),flush=True)


def span(s,start,end,replacement):
    i = s.index(start)
    return s[:i] + replacement + s[s.index(end,i):]


def template():
    s = Path(__file__).with_name('sense_replay.html').read_text()
    # The web driver retains one obstacle mesh per real collision body.
    # Invalidate its route cache on replay switches, and feed both endpoints
    # of the same control interval that is interpolated for the OEM geometry.
    s = replace(s, ' return (row,r,index,t,view)=>{', """
 let displayed;
 return (row,r,index,t,view)=>{
   if(displayed!==row){seen='';displayed=row}
   const sample=h=>({...h,flux:true,boxes:row.base.boxes.map((b,i)=>({...b,x:h.railX[i]}))});
""")
    s = replace(s,'prev=f;packet={...row.base,...g};','prev=sample(f);packet={...row.base,...sample(g)};')
    s = replace(s, '   return world;', """
   if(rails.length!==f.railX.length)throw Error('Barrier count mismatch');
   rails.forEach((bar,i)=>{
     const expected=f.railX[i]+clamp((t-f.t)/.02,0,1)*(g.railX[i]-f.railX[i]);
     if(Math.abs(bar.position.x-expected)>1.e-8)throw Error('Barrier pose mismatch');
   });
   return world;""")
    s = replace(s, 'Delta 与 Sense', 'Flux 轮腿控制')
    s = replace(s, 'stall:\'卡阶\'', "veto:'保护中止',offset:'终点偏移',lateral:'横向越界',stall:'卡停'")
    s = replace(s, 'Sense 用模拟电机电流', '用模拟电机电流')
    s = replace(s, '<button id="peak">', '<button id="jump">下一次收腿</button><button id="peak">')
    s = span(s, '<p>台阶试验', '</details>', """<p>色带标记每个控制时刻的动作阶段。Pulse 按固定的指令节点标注，Flux 读取策略当时报告的阶段。阶段描述的是指令，电机在下一拍执行。下方膝角是每轴左右关节的平均实测角度。</p>
<p>横障估速以行进方向为正。更新次数只统计开始预压后新接收的有效深度观测。修正量是相对初次预测的障碍位置变化。相机关闭或目标离开视野时保留最后一次估计。俯仰记忆是姿态信号经归一化与指数滤波的内部值。横障在画面中按每条实体轨迹移动。仿真轮载、实体位置与电机模型耗能只供回放核对。未到终点时不比较总耗能。</p>
""")
    s = replace(s,'nav?.63:.77','nav?.78:.77')
    s = replace(s,"if(row.orbit&&view==='auto')mode=f.mode==='avoid'||Math.abs(f.y)>.09?'follow':'side';",
                "if(row.orbit&&view==='auto')mode='side';")
    s = span(s,"const modes=","const groups=", """
const policies={pulse:'Pulse',flux:'Flux',fixed:'固定周期消融',no_memory:'去记忆消融',no_update:'去更新消融'};
const stages={cruise:['巡航','#536d83'],load:['预压','#ffb969'],push:['蹬伸','#ff8269'],
              tuck:['收腿','#4ce8c2'],extend:['伸展','#86b8ff'],recover:['恢复','#c7a6ff']};
""")
    s = span(s,'function title(r)','function prepare()',"""
function title(r){
  return r.orbit.sequence.map(b=>fixed(100*b.h,1)).join('  /  ')+' cm';
}
function input(r){
  return '前进指令  '+fixed(r.orbit.speed,3)+' m/s     ·     '+r.orbit.sequence.length+' 道'+(r.moving?'移动':'固定')+'横障';
}
function describe(r){
  return '左侧 '+policies[r.tracks[0].policy]+'，右侧 Flux。两侧从相同初态独立运行。横障高度 × 进深（厘米）依次为 '+
    r.orbit.sequence.map(b=>fixed(b.h*100,1)+' × '+fixed(b.d*100,1)).join('、')+'。';
}
""")
    s = span(s,'function outcome(r)','function panel(side)',"""
function band(x,r,t){
  text(x+20,779,'动作',15,soft,600);
  const px=t=>x+plotX+plotW*t/total;
  for(let i=0,j;i<r.frames.length-1;i=j){
    const f=r.frames[i];
    j=i+1;
    while(j<r.frames.length-1&&r.frames[j].mode===f.mode)j++;
    rect(px(f.t),768,px(r.frames[j].t)-px(f.t)+.2,11,stages[f.mode][1]);
  }
  rect(px(t)-1,765,2,17,ink);
}
function outcome(r){
  const completed=r.state==='finish';
  return [completed?'耗电 '+fixed(r.batteryJ,0)+' J':'未完成', '峰值倾角 '+fixed(r.tilt,1)+'°', '末端横移 '+fixed(r.y*100,1)+' cm'];
}
""")
    s = span(s,'  const key=row.orbit?', '  text(x+20,593,',"""
  const a=r.frames[Math.min(i,r.frames.length-2)],stage=stages[a.mode];
  text(x+35,148,policies[r.policy],23,ink,650);
  const jump=r.choices.filter(e=>e.t<=t).at(-1);
  const elapsed=jump&&a.mode!=='cruise'?Math.round(1000*(t-jump.t))+' ms':'';
  if(!done&&elapsed)text(x+249,146,'本次动作  '+elapsed,17,soft,550);
  const status=done?(finalState[r.state]||r.state):stage[0];
  text(x+664,147,status+'     '+fixed(t)+' s',19,done?(r.state==='finish'?mint:rose):accent,650,'right');
  c.drawImage(canvas,x,166);
  const badge=(left,top,w,label,col=ink)=>{
    rect(x+left,top,w,33,'#081522e8',7);
    text(x+left+12,top+23,label,16,col,570);
  };
  if(done){
    badge(14,178,114,'末帧停留');
  }else{
    badge(14,178,292,'前后轮目标   '+a.rates.map(v=>fixed(v,1)).join(' / ')+' rad/s');
    if(r.policy!=='pulse'&&a.mode!=='cruise'){
      const delta=(a.correction>0?'+':'')+fixed(a.correction,1);
      badge(356,216,314,'预测修正  '+delta+' cm    俯仰记忆  '+fixed(a.pitchMemory));
      const speed=(a.velocity>0?'+':'')+fixed(a.velocity);
      badge(356,178,314,'横障估速  '+speed+' m/s    更新 '+a.updates+' 次',accent);
    }else if(r.policy!=='pulse'&&a.samples>0){
      badge(356,178,314,'深度窗口  '+a.samples+' 帧     俯仰记忆  '+fixed(a.pitchMemory));
    }else if(r.policy==='pulse'&&a.mode!=='cruise'){
      badge(459,178,211,'固定动作窗口   1.00 s',accent);
    }
  }
  badge(14,514,315,'纵速   '+fixed(f.vx)+' m/s     俯仰   '+fixed(f.pitch,1)+'°');
  badge(359,514,311,'前后膝角   '+f.knees.map(v=>fixed(v)).join(' / ')+' rad');
""")
    s = span(s,'  text(x+plotX,778,','  rect(x+20,791,','  band(x,r,t);\n')
    s = replace(s,"(finalState[r.state]||r.state)+'   /   '","(r.fast?'高速通过':finalState[r.state]||r.state)+'   /   '")
    s = replace(s,"'本末科技   /   D1'", "'本末科技   /   D1     ·     轮腿控制'")
    s = span(s,"  text(24,939,row.orbit?", "  text(1416,939,", """
  Object.values(stages).forEach(([label,col],i)=>{
    rect(24+i*100,926,15,12,col,3);
    text(47+i*100,939,label,17,ink,550);
  });
  text(638,939,'两侧时钟同步，点击曲线可定位动作。',17,soft);
""")
    s = replace(s,"  $('peak').onclick=()=>{","""
  $('jump').onclick=()=>{
    const f=row.tracks[1].frames;
    const points=f.filter((x,i)=>x.mode==='tuck'&&f[i-1]?.mode!=='tuck').map(x=>x.t);
    seek(points.find(t=>t>clock+.001)??points[0]??0);
  };
  $('peak').onclick=()=>{""")
    return s


if __name__ == '__main__':
    main(Path(sys.argv[1]))
