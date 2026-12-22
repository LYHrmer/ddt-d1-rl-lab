"""Offline, synchronised side projection of two MuJoCo trajectories."""
import json


def write_replay(path, before, after):
    """Each frame contains t, target, vx, x, z, pitch, and four world-space legs."""
    for trace in (before, after):
        if len(trace) < 2 or any(a["t"] >= b["t"] for a, b in zip(trace, trace[1:])):
            raise ValueError("Expected at least two frames in chronological order")
    data = json.dumps([before, after], allow_nan=False, default=float, separators=(",", ":"))
    path.write_text(_PAGE.replace("__TRACES__", data.replace("<", r"\u003c")), encoding="utf-8")


_PAGE = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D1 轮足机器人 · 训练前后对比</title>
<style>
*{box-sizing:border-box}
body{margin:0;padding:clamp(12px,3vw,36px);background:#edf1f4;color:#162c3d;
 font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:auto}
header,.row,.keys,.controls{display:flex;align-items:center;gap:16px}
header,.row{justify-content:space-between;flex-wrap:wrap;gap:8px}
header{margin-bottom:18px}
h1,h2,p{margin:0}
h1{font-size:clamp(20px,3vw,28px);letter-spacing:-.02em}
h2{font-size:16px}
small,footer{color:#516678;font-size:12px}
small{letter-spacing:.06em}
section{border-radius:16px;background:white;box-shadow:0 6px 28px #19364e0a;overflow:hidden}
canvas{display:block;width:100%}
#scene{height:clamp(272px,33vw,340px);background:#102435}
.controls{padding:16px 20px;border-bottom:1px solid #e3eaf0;gap:12px;flex-wrap:wrap}
button,select{font:inherit;cursor:pointer;border:0;border-radius:8px;padding:7px 12px}
button{background:#123e48;color:white;min-width:84px}
select{background:#edf2f5;color:#162c3d}
input{accent-color:#00786f;flex:1;min-width:90px;cursor:pointer}
#time{font-size:13px}
.chart{padding:16px 20px 10px}
#plot{height:180px;cursor:crosshair}
.keys{font-size:13px;gap:14px}
.keys span:before{content:"";display:inline-block;vertical-align:middle;width:18px;
 margin-right:6px;border-top:3px solid var(--color)}
.keys span:first-child:before{border-top:2px dashed #344962}
footer{margin:12px 2px}
#score{font-size:16px;font-weight:650}
@media(max-width:560px){.controls,.chart{padding:12px}.controls{gap:8px}
 input{order:3;flex-basis:100%}#time{margin-left:auto}.keys{gap:10px}#plot{height:158px}}
</style>
<main>
<header>
 <div><small>MUJOCO　/　PPO　/　CPU</small><h1>D1 轮足机器人 · 平地速度跟踪</h1></div>
 <div><small>本次回放的平均绝对速度误差</small><div id="score"></div></div>
</header>
<section>
 <canvas id="scene" aria-label="两个策略在相同坐标系下的机器人侧视轨迹"></canvas>
 <div class="controls">
  <button id="play">▶ 播放</button>
  <input id="seek" type="range" min="0" value="0" step="0.02" aria-label="回放时间">
  <output id="time"></output>
  <select id="rate" aria-label="播放倍速"><option value=".25">0.25×</option><option value=".5">0.5×</option>
   <option value="1" selected>1×</option><option value="2">2×</option></select>
 </div>
 <div class="chart">
  <div class="row"><h2>前进速度 <small>m/s</small></h2>
   <div class="keys"><span>指令</span><span style="--color:#c4671d">训练前</span><span style="--color:#008477">训练后</span></div>
  </div>
  <canvas id="plot" aria-label="指令与两次实际速度随时间变化的曲线，点击可跳转"></canvas>
 </div>
</section>
<footer><span id="command"></span>根据 MuJoCo 仿真记录绘制。侧视图按真实坐标投影，机身与轮腿外形已简化。拖动进度条或点击曲线可定位到对应时刻。</footer>
</main>
<script>
'use strict';
const traces=__TRACES__;
const $=id=>document.getElementById(id);
const seek=$('seek'), play=$('play'), duration=Math.max(...traces.map(a=>a.at(-1).t));
const colors=['#ffb56d','#4ce4c3'], ink=['#c4671d','#008477'], names=['训练前','训练后'];
const samples=traces.flat(), speeds=samples.flatMap(f=>[f.vx,f.target]);
const xmin=Math.min(...samples.map(f=>f.x))-.62, xmax=Math.max(...samples.map(f=>f.x))+.62;
const lo=Math.min(0,...speeds), hi=Math.max(.1,...speeds);
const step=[.05,.1,.2,.25,.5,1,2,5,10].find(v=>v>=(hi-lo)/5)||Math.ceil((hi-lo)/5);
const low=Math.floor(lo/step)*step, high=Math.ceil(hi/step)*step;
$('score').textContent=traces.map((a,i)=>names[i]+' '+(a.slice(1).reduce((s,f)=>s+Math.abs(f.vx-f.target),0)/(a.length-1)).toFixed(3)).join('  →  ')+' m/s';
$('command').textContent='本段指令为 '+Math.max(...traces[0].map(f=>f.target)).toFixed(2)+' m/s，随后停车。';
seek.max=duration;
seek.step=+(traces[0][1].t-traces[0][0].t).toFixed(6);
function surface(id){
 const el=$(id), w=el.clientWidth, h=el.clientHeight, d=window.devicePixelRatio||1;
 if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){el.width=Math.round(w*d);el.height=Math.round(h*d)}
 const c=el.getContext('2d'); c.setTransform(d,0,0,d,0,0); c.clearRect(0,0,w,h);
 return [c,w,h];
}
function line(c,x,y,X,Y,color,width=1){
 c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(x,y);c.lineTo(X,Y);c.stroke();
}
function disk(c,x,y,r,color){
 c.fillStyle=color;c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fill();
}
// One world-space metre is one unit. The canvas y axis points downwards.
function robot(c,f,color){
 c.lineCap='round';
 function leg([a,b,w,angle],near){
   const tone=near?color:'#527083';
   line(c,a[0],-a[1],b[0],-b[1],'#0a141f',.077);
   line(c,a[0],-a[1],b[0],-b[1],tone,.052);
   line(c,b[0],-b[1],w[0],-w[1],'#9bb1c3',.034);
   for(const [x,z] of [a,b]){disk(c,x,-z,.046,tone);disk(c,x,-z,.023,'#203345')}
   c.save();c.translate(w[0],-w[1]);c.rotate(angle);
   disk(c,0,0,.087,'#06131f');disk(c,0,0,.064,'#9bb1c3');disk(c,0,0,.054,'#1c3445');
   for(let j=0;j<3;j++){line(c,0,0,.046,0,tone,.012);c.rotate(2*Math.PI/3)}
   disk(c,0,0,.018,tone);c.restore();
 }
 leg(f.legs[1],false);leg(f.legs[3],false);
 c.save();c.translate(f.x,-f.z);c.rotate(f.pitch);
 c.fillStyle='#708497';c.fillRect(-.34,.06,.68,.065);
 c.fillStyle='#e1e9ed';c.beginPath();c.roundRect(-.375,-.0875,.75,.175,.036);c.fill();
 c.fillStyle='#293e50';c.fillRect(-.17,-.067,.32,.132);
 c.fillStyle=color;c.fillRect(.349,-.055,.027,.079);
 c.scale(.001,.001);c.font='bold 90px sans-serif';c.textAlign='center';c.fillText('D1',-10,33);
 c.restore();leg(f.legs[0],true);leg(f.legs[2],true);
}
function fixed(v){return Math.abs(v)<.005?'0.00':v.toFixed(2)}
function scene(fs){
 const [c,w,h]=surface('scene'), lane=h/2, scale=Math.min((w-32)/(xmax-xmin),(lane-56)/.62);
 const left=(w-scale*(xmax+xmin))/2, dx=scale<85?1:.5;
 fs.forEach((f,i)=>{
   const y=lane*(i+1)-25;
   c.textAlign='center';c.font='11px system-ui';
   for(let x=Math.ceil((22-left)/(scale*dx))*dx; x<=(w-left-22)/scale; x+=dx){
     const p=left+x*scale;
     line(c,p,i*lane+37,p,y,x===0?'#40617a':'#203b50');
     c.fillStyle='#9db4c6';c.fillText(x+' m',p,y+16);
   }
   line(c,0,y,w,y,'#6e899e',1.5);
   if(i)line(c,0,lane,w,lane,'#314859');
   c.save();c.translate(left,y);c.scale(scale,scale);robot(c,f,colors[i]);c.restore();
   c.font='bold 14px system-ui';c.textAlign='left';c.fillStyle=colors[i];c.fillText(names[i],16,i*lane+24);
   c.font='13px system-ui';c.textAlign='right';c.fillStyle='#e6edf4';
   c.fillText('位置 '+fixed(f.x)+' m   ·   速度 '+fixed(f.vx)+' m/s',w-16,i*lane+24);
 });
}
function plot(t,fs){
 const [c,w,h]=surface('plot'), x=s=>42+s/duration*(w-64), y=v=>h-27-(v-low)/(high-low)*(h-47);
 c.font='12px system-ui';c.fillStyle='#526b7b';c.textAlign='right';
 for(let a=low;a<=high+1e-8;a+=step){
   line(c,x(0),y(a),x(duration),y(a),'#d8e3ea');c.fillText(+a.toFixed(2),34,y(a)+4);
 }
 c.textAlign='center';
 const n=w>480?8:4;
 for(let k=0;k<=n;k++){
   const s=k*duration/n;c.fillText(+s.toFixed(2)+' s',x(s),h-5);
 }
 function curve(frames,key,color,command){
   c.lineWidth=command?1.8:2.3;c.strokeStyle=color;c.setLineDash(command?[5,4]:[]);c.beginPath();
   frames.forEach((f,i)=>{
     if(command&&i)c.lineTo(x(frames[i-1].t),y(f[key]));
     c.lineTo(x(f.t),y(f[key]));
   });
   c.stroke();c.setLineDash([]);
 }
 traces.forEach((a,i)=>curve(a,'vx',ink[i],false));curve(traces[0],'target','#344962',true);
 line(c,x(t),9,x(t),h-24,'#71899a');
 fs.forEach((f,i)=>{disk(c,x(f.t),y(f.vx),5,'white');disk(c,x(f.t),y(f.vx),3.5,ink[i])});
}
let t=0, running=false, last=0;
function show(s){
 t=Math.max(0,Math.min(duration,s));seek.value=t;
 const fs=traces.map(a=>a.reduce((p,q)=>Math.abs(q.t-t)<Math.abs(p.t-t)?q:p));
 scene(fs);plot(t,fs);
 $('time').textContent=t.toFixed(2)+' / '+duration.toFixed(2)+' s';
 play.textContent=running?'Ⅱ 暂停':t>=duration?'↻ 重播':'▶ 播放';
}
let handle;
function pause(){running=false;cancelAnimationFrame(handle)}
function tick(now){
 const next=t+Math.max(0,now-last)*Number($('rate').value)/1000;last=now;
 if(next>=duration)pause();show(next);if(running)handle=requestAnimationFrame(tick);
}
play.onclick=()=>{
 if(running){pause();show(t);return}
 running=true;show(t>=duration?0:t);last=performance.now();handle=requestAnimationFrame(tick);
};
seek.oninput=()=>{pause();show(+seek.value)};
$('plot').onclick=e=>{pause();show(duration*(e.offsetX-42)/($('plot').clientWidth-64))};
window.addEventListener('resize',()=>show(t));show(0);
</script></html>"""
