"""Offline single-vehicle playback for audited complex routes and limit cases.

    python -m d1_mac.terrain_replay OUT --weights PATH --audit TERRAIN
"""
import argparse
import csv
import json
from pathlib import Path

from . import continuous_terrain as terrain
from .d435_run import digest
from .robust_replay import Encoder

ROUTES = {'mixed_60':'碎路与坡道 · 6 cm 四级', 'stairs_70':'7 cm 四级',
          'uneven':'不等高 · 5 / 6 / 7 / 6 cm', 'stairs_80':'8 cm 四级',
          'stairs_100':'10 cm 四级'}
HTML = 'D1-Terrain.html'


class Audit(terrain.StairFinish):
    def metrics(self, p, term):
        result = super().metrics(p, term)
        for step, detail in zip(self.stairs, self.detail, strict=True):
            detail['cross_ms'] = max(step.cross_ms) if None not in step.cross_ms else None
        return result


def select(rows, route):
    """Choose a successful example when possible. Report the full denominator."""
    group = [r for r in rows if r['mode']=='after' and r['route']==route]
    if not group or len({r['case'] for r in group}) != len(group):
        raise ValueError(f'Missing or duplicate audit results for {route}')

    def rank(r):
        progress = 4 if not r['uncrossed_step'] else int(r['uncrossed_step'])-1
        error = abs(float(r['traverse_ratio'])-1.) if r['traverse_ratio'] else float('inf')
        return (*(int(r[k]) for k in ('hit','active_pass','park_pass','reached')),
                progress, int(r['steps_active']), -error, -int(r['case']))

    totals = {k:sum(int(r[k]) for r in group) for k in ('park_pass','active_pass','hit')}
    return max(group, key=rank), dict(n=len(group), **totals)


def replay(weights, meta, saved):
    """Repeat a measured trajectory with the original speed, layout and actor."""
    kind, grade, heights, gaps = terrain.ROUTES[meta['route']]
    geometry = tuple(tuple(n/1000. for n in values) for values in (heights, gaps))
    world = terrain.course(kind, seed=meta['layout'], grade=grade, d435=True, stair_geometry=geometry)
    driver = terrain.Recorder(terrain.TimingDriver(meta['seed'], weights, d435=True), 'after')
    row, steps, frames = terrain.episode(world, driver, meta['speed'], meta['brake_tick'], meta['start'],
                                          audit_type=Audit, trace=True, trace_depth=False)
    driver.annotate(row, steps)
    result = terrain.score(meta, row, steps)
    for key, value in result.items():
        expected = saved[key] or None
        if expected is not None and not isinstance(value, str):
            expected = float(expected)
        if value != expected:
            raise ValueError(f"#{meta['case']} changed {key}: {value} vs {expected}")
    return world.profile, frames, dict(result=result, risers=steps, ticks=len(frames))


def demo(out, weights, audit):
    sha = digest(weights)
    summary = audit/'summary.json'
    if summary.exists() and json.loads(summary.read_text())['after_sha256'] != sha:
        raise ValueError('Policy does not match terrain audit')
    with (audit/'episodes.csv').open() as source:
        rows = list(csv.DictReader(source))
    specs = {m['case']:m for m in terrain.cases()}
    encoder = Encoder()
    report = dict(after_sha256=sha, cases={}, scenes={})
    scenes = {}
    for route, name in ROUTES.items():
        saved, counts = select(rows, route)
        m = specs[int(saved['case'])]
        profile, frames, clip = replay(weights, m, saved)
        report['cases'][route] = dict(m, name=name, counts=counts)
        report['scenes'][route] = clip
        scenes[route] = dict(profile=profile, clips={'after':encoder.clip(frames,profile) | clip})
        print(route, m['case'], counts, saved['failure'] or 'hit', flush=True)
    if digest(weights) != sha:
        raise ValueError('Policy changed during replay')
    encoder.write(out, report, scenes, HTML)
    page = out/HTML
    page.write_text(player(page.read_text()))
    return report


def player(source):
    """Reuse the existing engine, inlined Three.js, license and measured poses."""
    head = source[:source.index('<style>')].replace('抗扰策略对照','复杂地形回放')
    config = source[source.index('<script>'):source.index('function outcome(')]
    engine = source[source.index('async function main()'):source.index(' function text(s,x,y,')]
    config = config.replace("arms=['after','before']", "arms=['after']").replace('w=720,h=360','w=1080,h=540')
    return head + CONTROLS + config + engine + SCRIPT


CONTROLS = """
<style>
*{box-sizing:border-box}body{margin:0;background:#eaf0f2;color:#152f43;font:15px/1.5 system-ui,sans-serif}
main{max-width:1112px;margin:auto;padding:16px}h1{font-size:24px;margin:0 0 10px}
nav,footer,#summary,#info{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
button,select{font:inherit;color:inherit;border:1px solid #c7d5dc;background:white;border-radius:8px;padding:6px 12px;cursor:pointer}
button[aria-pressed=true],#play{background:#036e68;color:white}article{background:white;border-radius:14px;margin:13px 0;overflow:hidden}
#summary,#info,footer{padding:12px 16px;justify-content:space-between}#summary{background:#132e42;color:white}
#board{width:100%;display:block;touch-action:none;cursor:grab}#seek{flex:1;min-width:125px;accent-color:#00796e}
#info{background:#f7fbfc;font-variant-numeric:tabular-nums}p{color:#436071;margin:6px 0}b{font-size:18px}
</style><main>
<h1>本末科技 D1　复杂地形回放</h1><nav id="courses"></nav>
<article><div id="summary">加载原厂模型与仿真轨迹…</div>
<canvas id="board" width="1080" height="540"></canvas>
<div id="info"></div><footer>
<button id="play">播放</button><button id="start">起点</button><button id="stairs">看楼梯</button>
<input id="seek" aria-label="时间" type="range" min="0" step=".02"><output id="clock"></output>
<select id="rate" aria-label="倍速"><option value=".25">0.25×</option><option value=".5">0.5×</option>
<option selected value="1">1×</option><option value="2">2×</option></select></footer></article>
<nav id="views"></nav><p id="totals"></p>
<p>普通通过要求四轮越过最后一级、达到终点并稳定停车。主动通过还要求每级四轮均主动抬腿。达标还需楼梯测速段的均速偏差在 ±10% 内。</p>
<p>每条路线优先展示达标且车速最接近指令的样本。MuJoCo 仿真使用原厂网格、D435、支架和固定螺钉，未注入传感器故障。拖动旋转，滚轮缩放，方向键逐帧。</p>
</main>
"""


SCRIPT = """
 const vehicle=()=>clips().after;
 const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
 const color=['#e89958','#88dfc2'];
 function button(parent,name,label,action){
   const b=document.createElement('button'); b.id=name; b.textContent=label;
   b.onclick=()=>action(name); $(parent).append(b);
 }
 function draw(){
   const c=vehicle(),s=spec(),r=drive(c);
   const crossed=c.risers.filter(q=>q.cross_ms!=null&&q.cross_ms<=time*1000+1e-6);
   const x=r[0],lane=s.kind==='mixed'?(x<.95?'起步':x<1.95?'碎路':x<2.35?'过渡':
     x<3.35?'4° 上坡':x<3.75?'坡顶':x<4.75?'4° 下坡':'接近楼梯'):'接近楼梯';
   const section=x>=s.window_end_m?'楼梯出口':x>=s.window_start_m-.3?'楼梯段':lane;
   const command=r[13]?(r[14]?'前后腿收腿':'前腿收腿'):r[14]?'后腿收腿':'行驶';
   ctx.fillStyle='#e5eef2';ctx.fillRect(0,0,w,h);ctx.drawImage(view,0,0,w,h);
   ctx.fillStyle='#faffffed';ctx.fillRect(20,20,240,51);ctx.fillRect(w-219,20,199,51);
   ctx.fillStyle=ink;ctx.textBaseline='middle';ctx.font='650 24px system-ui';
   ctx.fillText(section+'  ·  '+(r[13]||r[14]?command:Math.abs(r[3])<.02?'静止':'行驶'),32,46);
   ctx.fillText('四轮越沿  '+crossed.length+' / 4',w-201,46);
   $('info').innerHTML='<b>车速 '+fixed(r[3],3)+' m/s</b><span>当前指令 '+fixed(r[4],3)+' m/s</span>'+
     '<span>俯仰 '+fixed(r[5],1)+'°</span><span>位移 '+fixed(x-s.start,2)+' m</span>';
   $('seek').value=time;$('clock').value=fixed(time)+' / '+fixed(duration())+' s';
   $('play').textContent=playing?'暂停':time>=duration()?'重播':'播放';
 }
 function camera(id,render=true){
   mode=id;[az,alt,scale]=poses[id];zoom=id==='follow'?1.24:1;
   for(const key in poses)$(key).setAttribute('aria-pressed',id===key);
   if(render)draw();
 }
 function pause(){playing=false;cancelAnimationFrame(raf)}
 function seek(t){pause();time=clamp(t,0,duration());draw()}
 function step(now){
   if(!playing)return;
   time=Math.min(duration(),time+Math.min(.18,(now-stamp)/1000)*Number($('rate').value));
   stamp=now;if(time>=duration())pause();draw();if(playing)raf=requestAnimationFrame(step);
 }
 function play(){
   if(playing){pause();draw();return}
   if(time>=duration())time=0;
   playing=true;stamp=performance.now();raf=requestAnimationFrame(step);
 }
 function choose(id){
   pause();stage=id;
   for(const key of courses){roads[key].visible=id===key;$(key).setAttribute('aria-pressed',key===id)}
   const s=spec(),n=s.counts,e=vehicle().result;
   const status=e.active_pass?'主动通过':e.park_pass?'普通通过':e.uncrossed_step?
     '第'+stepName(e.uncrossed_step)+'未越沿':!e.reached?'未到达终点':'未满足停车要求';
   $('summary').innerHTML='<b>#'+s.case+'　'+status+'</b><span>速度指令 '+fixed(s.speed,3)+' m/s</span>'+
     '<span>楼梯均速 '+(e.traverse_mps==null?'未测完':fixed(e.traverse_mps,3)+' m/s')+'</span>'+
     '<b style="color:'+color[e.hit]+'">'+(e.hit?'综合达标':'未达综合标准')+'</b>';
   $('totals').textContent='本路线共 '+n.n+' 趟，通过并停稳 '+n.park_pass+' 趟，其中主动通过 '+
      n.active_pass+' 趟，综合达标 '+n.hit+' 趟。';
   const at=vehicle().rows.findIndex(r=>r[0]>=s.window_start_m-.48);
   $('stairs').disabled=at<0;
   $('stairs').onclick=()=>{seek(at*dt);if(!reduced)play()};
   $('seek').max=duration();camera('follow',false);seek(0);if(!reduced)play();
 }
 for(const id of courses)button('courses',id,meta.cases[id].name,choose);
 for(const [id,label] of Object.entries({follow:'跟随',side:'侧视',rear:'后轮近景',mount:'相机支架'}))
   button('views',id,label,camera);
 $('play').onclick=play;$('start').onclick=()=>seek(0);$('seek').oninput=e=>seek(+e.target.value);
 addEventListener('keydown',e=>{
   if(e.target.tagName==='INPUT'||e.target.tagName==='SELECT')return;
   if(['ArrowRight','ArrowLeft'].includes(e.key)){
     e.preventDefault();seek(dt*(Math.round(time/dt)+(e.key==='ArrowLeft'?-1:1)));
   }
 });
 let drag;
 board.onpointerdown=e=>{drag=[e.clientX,e.clientY,az,alt];board.setPointerCapture(e.pointerId)};
 board.onpointermove=e=>{if(drag){
    az=drag[2]-(e.clientX-drag[0])*.008;alt=clamp(drag[3]+(e.clientY-drag[1])*.006,-.3,1.45);draw();
 }};
 board.onpointerup=board.onpointercancel=()=>drag=null;
 board.onwheel=e=>{e.preventDefault();zoom=clamp(zoom*Math.exp(e.deltaY*.001),.42,2.3);draw()};
 choose(courses[0]);
 window.d1={choose,camera,seek,play,pause,get stage(){return stage},get duration(){return duration()},get time(){return time}};
}
main().catch(e=>{$('summary').textContent='3D 回放加载失败。请确认浏览器支持 WebGL 2 和 gzip 解码。'+e.message;throw e});
</script></html>
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    demo(args.out, args.weights, args.audit)
