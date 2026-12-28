"""Build an offline comparison of Phase and Feedback from the measured 50 Hz traces.

python -m d1_mac.feedback_plot ../D1-Feedback
"""
import argparse
import json
import math
from pathlib import Path

SOURCE = Path(__file__).parent/'results/stair_feedback/focus.json'
DT = .02
FIELDS = ('t', 'cmd', 'v', 'pitch', 'risk', 'capacity', 'front', 'rear')
METRICS = ('state', 'passed', 'active_steps', 'speed_rmse_mps', 'peak_pitch_deg')


def pack(rows):
    """Keep only chart data. Never fill in measurements after a failed trajectory."""
    result = []
    seen = set()
    for case in rows:
        name = case['name']
        if not name or name in seen:
            raise ValueError(f'Missing or duplicate case name {name}')
        seen.add(name)
        item = dict(name=name)
        for mode, key in (('previous', 'before'), ('current', 'after')):
            item[mode] = {k:case[mode][k] for k in METRICS}
            frames = []
            for i, frame in enumerate(case[key]):
                if not math.isclose(frame['t'], i*DT, abs_tol=1e-6):
                    raise ValueError(f'Unexpected 20 ms time grid for {name} {key} frame {i}')
                if not all(math.isfinite(frame[k]) for k in FIELDS):
                    raise ValueError(f'Non-finite frame in {name} {key}')
                valid = bool(frame.get('valid', True))
                if valid and any(not 0 <= frame[k] <= 1 for k in FIELDS[4:]):
                    raise ValueError(f'Invalid risk or headroom in {name} {key}')
                record = {k:round(frame[k], 6) for k in FIELDS}
                if valid and frame.get('score') is not None:
                    record['score'] = frame['score']
                    if bool(frame['active']) != (record['score'] > 0):
                        raise ValueError(f'Inconsistent decision score for {name} frame {i}')
                if 'changed' in frame:
                    record['changed'] = bool(frame['changed'])
                frames.append(dict(record, active=bool(frame['active']), valid=valid))
            if not frames:
                raise ValueError(f'Missing trace for {name} {key}')
            item[key] = frames
        if any(abs(a['cmd']-b['cmd'])>1e-5 for a,b in zip(item['before'],item['after'])):
            raise ValueError(f'Different commands for {name}')
        # A run that terminates during recovery has no observed exit.
        active = False
        counters = dict(entries=0, exits=0, forced_exits=0, checks=0, changes=0)
        for frame in item['after']:
            if frame['active'] != active:
                active = frame['active']
                counters['entries' if active else 'exits' if frame['valid'] else 'forced_exits'] += 1
            counters['checks'] += frame['valid']
            counters['changes'] += frame.get('changed', False)
        if any(k in case and case[k] != count for k,count in counters.items()):
            raise ValueError(f'Decision counters disagree with telemetry for {name}')
        result.append(item)
    if not result:
        raise ValueError('No cases to show')
    return result


def html(rows):
    data = json.dumps(pack(rows), separators=(',', ':'), allow_nan=False)
    return PAGE.replace('__TRACES__', data.replace('<', r'\u003c'))


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>本末科技 D1 · 台阶恢复决策对比</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--bg:#09151f;--card:#102433;--grid:#294455;--quiet:#a8becc;--ink:#eaf5fa;--old:#ffbb82;--new:#70e7ce}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1300px;margin:auto;padding:20px 22px}
header,.tools,.brand,.controls,.legend,.row,.events{display:flex;align-items:center;gap:10px}
header,.row{justify-content:space-between}
.logo{font-size:22px;font-weight:850;font-style:italic;line-height:1.2;padding:9px 12px;background:var(--new);border-radius:10px;color:#0b2430}
h1{font-size:22px;line-height:1.3;margin:0 0 3px}
small,footer,.desc{color:var(--quiet);font-size:12px}
button,select{font:inherit;color:var(--ink);background:#193446;border:1px solid #365366;padding:6px 11px;border-radius:7px;cursor:pointer}
select{min-width:130px;font-weight:650}
button:disabled{cursor:default;opacity:.4}
button:hover:not(:disabled),select:hover,button:focus-visible{border-color:var(--new)}
.panel{margin-top:14px;border:1px solid var(--grid);border-radius:13px;background:var(--card);overflow:hidden}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap}
th,td{padding:7px 16px;border-bottom:1px solid var(--grid)}
th:first-child,td:first-child{text-align:left}
th{color:var(--quiet);font-weight:500;font-size:12px}
td{font-size:15px}
tr:last-child td{border:none}
.old{color:var(--old)}.new{color:var(--new)}
.fail{color:#ff9f9f}.pass{color:var(--new)}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 294px}
.chart{padding:12px 16px 8px}
.legend{gap:18px;font-size:13px;margin:0 0 6px}
.legend span:before{display:inline-block;content:"";width:21px;vertical-align:middle;border-top:2px solid currentColor;margin-right:7px}
.legend .old:before{border-top-style:dashed}
.legend .cmd:before{border-top-style:dotted}
.legend small{margin-left:auto}
svg{display:block;width:100%;height:402px;touch-action:pan-y;cursor:crosshair;user-select:none}
text{fill:var(--quiet);font-size:11px}
text.title{font-size:13px;font-weight:600;fill:var(--ink)}
aside{padding:14px 16px;border-left:1px solid var(--grid);background:#0e202d}
time{font-size:21px;font-weight:650}
aside th,aside td{padding:6px 0;border:none}
aside td{font-size:14px}
aside td:first-child{color:var(--quiet);font-size:13px}
aside tbody tr:first-child td{border-top:1px solid var(--grid)}
aside tr.sub td{padding-left:6px;font-size:12px}
aside tr.sub td:first-child:before{content:'└ ';color:#7396a8}
.controls{padding:9px 15px;flex-wrap:wrap;border-top:1px solid var(--grid)}
#seek{min-width:150px;flex:1;cursor:ew-resize;accent-color:var(--new)}
#play{background:var(--new);color:#092129;font-weight:650;min-width:64px}
#now{min-width:106px;text-align:right}
.events{flex-wrap:wrap;margin-top:12px;gap:7px;max-height:120px;overflow:auto}
.events button{padding:5px 9px;font-size:13px}
.events button[aria-pressed=true]{background:#204d53;border-color:var(--new)}
footer{margin-top:12px;line-height:1.8}
@media(max-width:960px){
.wrap{grid-template-columns:1fr}aside{border:0;border-top:1px solid var(--grid)}
aside td,aside th{padding:3px 0}aside .desc{margin-bottom:0}
#summary th,#summary td{padding:7px 10px}
}
@media(max-width:720px){
main{padding:12px}header{align-items:flex-start;flex-direction:column}
h1{font-size:19px}.tools{width:100%}select{flex:1}
.chart{padding:10px}.legend{gap:11px;font-size:12px}.legend small{display:none}
#summary table,#summary tbody{display:block}
#summary thead{display:none}
#summary tr{display:grid;grid-template-columns:repeat(3,1fr);text-align:left}
#summary tr:first-child{border-bottom:1px solid var(--grid)}
#summary td{font-size:13px;text-align:left;border:none}
#summary td:first-child{grid-column:1 / -1;padding-bottom:0}
#summary td[data-label]:before{content:attr(data-label);display:block;color:var(--quiet);font-size:11px}
.controls{padding:9px 10px;gap:8px}
#seek{order:-1;flex-basis:100%;margin:6px 0}#now{flex:1;font-size:12px}
}
</style>
<main>
<header>
 <div class="brand"><span class="logo">D1</span><div><h1>台阶恢复决策对比</h1><small>本末科技 D1　·　四级 8 cm 台阶　·　MuJoCo 仿真</small></div></div>
 <div class="tools"><label for="case">工况</label><button id="prev" aria-label="上一工况">‹</button><select id="case"></select><button id="next" aria-label="下一工况">›</button></div>
</header>
<section id="summary" class="panel" aria-label="整段试验结果"></section>
<section class="panel">
 <div class="wrap">
  <div class="chart">
   <div class="legend"><span class="old">上轮 Phase</span><span class="new">本轮 Feedback</span><span class="cmd">指令</span><small>拖动时间线逐帧检查</small></div>
   <svg id="plot" role="img" aria-label="恢复时间线、估计车速、风险和可用推进余量的同步曲线"></svg>
  </div>
  <aside>
   <div class="row"><b>当前帧</b><time id="stamp"></time></div>
   <table><thead><tr><th>运动状态</th><th class="old">上轮</th><th class="new">本轮</th></tr></thead><tbody id="values"></tbody></table>
   <p class="desc"><span id="rule"></span>色带表示恢复区间，亮色表示实际改变指令。窗口结束不计入主动退出。窗口外不绘制风险和余量。</p>
  </aside>
 </div>
 <div class="controls">
  <button id="play">播放</button>
  <button id="back" aria-label="前一帧">−20 ms</button><button id="step" aria-label="后一帧">+20 ms</button>
  <input id="seek" type="range" aria-label="定位时间" min="0" step="1">
  <output id="now"></output>
 </div>
</section>
<div class="events" id="events"></div>
<footer>
时间从控制器首次调用算起，不含启动延迟。采样间隔 20 ms。图中车速为控制器估计值，整段跟速 RMSE 使用评估区间内仿真真实水平速度计算。<br>
失稳风险是模型分数，未校准为概率。推进余量综合考虑轮速补偿空间、接地承重和滑移，不能直接换算为牵引力。主动级数包括失败前达标的级数。
</footer>
</main>
<script>
'use strict';
const rows=__TRACES__, $=id=>document.getElementById(id), plot=$('plot'), picker=$('case');
const old='#ffbb82', fresh='#70e7ce', tick=.02, pct=n=>Math.round(100*n)+'%';
let row, idx, n, x, zero, width, timer, tracks, events, hasScore;
function transitions(samples){
 const moves=[];
 let active=false;
 samples.forEach((s,k)=>{
  if(s.active!==active){active=s.active;moves.push({k,active,forced:!active&&!s.valid})}
 });
 return moves;
}
function choose(i){
 stop();
 picker.selectedIndex=i;
 row=rows[i];
 tracks=[row.before,row.after];
 hasScore=row.after.some(s=>s.score!=null);
 $('rule').textContent=hasScore?'本轮决策得分大于零时选择恢复。':'';
 n=Math.max(...tracks.map(s=>s.length));
 $('seek').max=n-1;
 $('prev').disabled=i===0;$('next').disabled=i===rows.length-1;
 const labels=['策略','结果','四轮主动','速度 RMSE · m/s','峰值俯仰','介入 / 主动退出','修正 / 恢复 · s'];
 const pairs=[row.previous,row.current].map((m,j)=>{
  const changes=transitions(tracks[j]), enter=changes.filter(s=>s.active).length;
  const exits=changes.filter(s=>!s.active&&!s.forced).length;
  const state=m.passed?'通过':m.state==='fallen'?'翻倒':m.state==='stall'?'卡阶':'未完成';
  const values=[j?'<b class="new">本轮 Feedback</b>':'<b class="old">上轮 Phase</b>',
    '<b class="'+(m.passed?'pass':'fail')+'">'+state+'</b>',m.active_steps+' / 4',
    m.speed_rmse_mps.toFixed(3),m.peak_pitch_deg.toFixed(1)+'°',enter+' / '+exits,
    (tracks[j][0].changed==null?'—':(tick*tracks[j].filter(v=>v.changed).length).toFixed(2))+' / '+(tick*tracks[j].filter(v=>v.active).length).toFixed(2)];
  return '<tr>'+values.map((v,k)=>'<td'+(k?' data-label="'+labels[k]+'"':'')+'>'+v+'</td>').join('')+'</tr>';
 });
 $('summary').innerHTML='<table><thead><tr>'+labels.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+pairs.join('')+'</tbody></table>';
 events=transitions(row.after);
 $('events').innerHTML='<b>本轮决策</b>'+(events.length?events.map(e=>'<button data-k="'+e.k+'" class="'+(e.active?'new':'')+'">'+(tick*e.k).toFixed(2)+' s　'+(e.active?'介入':e.forced?'窗口结束':'退出')+'</button>').join(''):'<small>全程未选择恢复</small>');
 const risks=row.after.map(s=>s.valid?s.risk:0);
 idx=events.length?events[0].k:risks.indexOf(Math.max(...risks));
 render();
}
function render(){
 width=plot.clientWidth;zero=width<520?46:60;
 const right=width-11;
 x=k=>zero+(right-zero)*k/n;
 let parts=[];
 const put=(left,y,s,attr='')=>parts.push('<text x="'+left+'" y="'+y+'" '+attr+'>'+s+'</text>');
 const box=(l,t,w,h,c)=>parts.push('<rect x="'+l+'" y="'+t+'" width="'+w+'" height="'+h+'" rx="2" fill="'+c+'"/>');
 put(0,17,'恢复选择','class="title"');
 tracks.forEach((frames,j)=>{
  const color=j?fresh:old,y=25+j*18;
  put(zero-9,y+10,j?'本轮':'上轮','text-anchor="end" style="fill:'+color+'"');
  box(zero,y,x(frames.length)-zero,12,'#294455');
  for(const changed of [false,true]){
   const moves=transitions(frames.map(v=>({active:changed?v.changed===true:v.active})));
   for(let p=0;p<moves.length;p+=2){
    const start=x(moves[p].k),end=x(moves[p+1]?.k??frames.length);
    box(start,y,end-start,12,changed?color:color+'61');
   }
  }
 });
 const step=n*tick>(width<480?5:12)?2:1;
 for(let t=0;t<n*tick;t+=step){
  const xx=x(t/tick);box(xx,63,1,309,'#233e50');
  put(xx,393,t+' s','text-anchor="middle"');
 }
 const speed=tracks.flatMap(s=>s.flatMap(f=>[f.v,f.cmd]));
 const hi=Math.max(1,Math.ceil(2*Math.max(...speed))/2),lo=Math.min(0,Math.floor(2*Math.min(...speed))/2);
 const command=tracks[0].length===n?tracks[0]:tracks[1];
 function lines(field,title,top,h,low=0,high=1){
  put(0,top-9,title,'class="title"');
  const y=v=>top+h*(high-v)/(high-low);
  for(const v of [high,(high+low)/2,low]){
   put(zero-8,y(v)+4,field==='capacity'?pct(v):v,'text-anchor="end"');
   box(zero,y(v),right-zero,1,'#294455');
  }
  function path(s,key,color,dash,thickness){
   let d='',pen=false;
   s.forEach((f,i)=>{
    if(key!=='v'&&key!=='cmd'&&!f.valid){pen=false;return}
    d+=(pen?'L':'M')+x(i).toFixed(2)+','+y(f[key]).toFixed(2);
    pen=true;
   });
   parts.push('<path fill="none" stroke="'+color+'" stroke-width="'+thickness+'" stroke-dasharray="'+dash+'" d="'+d+'"/>');
  }
  path(row.after,field,fresh,'none',2.1);
  path(row.before,field,old,'5 4',1.7);
  if(field==='v')path(command,'cmd','#f2f8fd','2 4',1.6);
 }
 lines('v','估计车速 · m/s',89,86,lo,hi);
 lines('risk','失稳风险分数',211,60);
 lines('capacity','综合推进余量',307,65);
 plot.innerHTML=parts.join('')+'<line id="cursor" y1="21" y2="377" stroke="#eaf5fa" stroke-width="1.5"/>';
 seek(idx);
}
function seek(k){
 idx=Math.min(n-1,Math.max(0,Math.round(k)));
 $('seek').value=idx;
 const cursor=$('cursor');cursor.setAttribute('x1',x(idx));cursor.setAttribute('x2',x(idx));
 const t=(idx*tick).toFixed(2)+' s';
 $('stamp').textContent=t;
 $('now').textContent=t+' / '+((n-1)*tick).toFixed(2)+' s';
 const current=tracks.map(frames=>frames[idx]);
 const details=[
  ['恢复状态',s=>s.changed?'正修正':s.active?'已选中':s.valid?'未介入':'窗口外'],
  ['指令 · m/s',s=>s.cmd.toFixed(3)],
  ['估计车速 · m/s',s=>s.v.toFixed(3)],
  ['俯仰',s=>s.pitch.toFixed(1)+'°'],
  ['失稳风险',s=>s.valid?s.risk.toFixed(3):'—'],
  ['推进余量',s=>s.valid?pct(s.capacity):'—'],
  ['前轴',s=>s.valid?pct(s.front):'—',true],
  ['后轴',s=>s.valid?pct(s.rear):'—',true]
 ];
 if(hasScore)details.splice(1,0,['决策得分',s=>s.score==null?'—':(s.score>0?'+':'')+s.score.toPrecision(3)]);
 $('values').innerHTML=details.map(([key,fmt,sub],i)=>'<tr'+(sub?' class="sub"':'')+'><td>'+key+'</td>'+
  current.map((s,j)=>'<td class="'+(i?'':j?'new':'old')+'">'+(s?fmt(s):i?'—':'已结束')+'</td>').join('')+'</tr>').join('');
 $('events').querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.k)===idx));
 $('back').disabled=idx===0;$('step').disabled=idx===n-1;
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='播放'}
function go(k){stop();seek(k)}
$('play').onclick=()=>{
 if(timer){stop();return}
 if(idx===n-1)seek(0);
 $('play').textContent='暂停';
 timer=setInterval(()=>{seek(idx+1);if(idx===n-1)stop()},20);
};
$('back').onclick=()=>go(idx-1);
$('step').onclick=()=>go(idx+1);
$('events').onclick=e=>{if(e.target.dataset.k!==undefined)go(+e.target.dataset.k)};
$('seek').oninput=e=>go(+e.target.value);
function point(e){go((e.clientX-plot.getBoundingClientRect().left-zero)*n/(x(n)-zero))}
plot.onpointerdown=e=>{plot.setPointerCapture(e.pointerId);point(e)};
plot.onpointermove=e=>{if(plot.hasPointerCapture(e.pointerId))point(e)};
$('prev').onclick=()=>choose(picker.selectedIndex-1);
$('next').onclick=()=>choose(picker.selectedIndex+1);
picker.onchange=()=>choose(picker.selectedIndex);
rows.forEach((r,i)=>picker.add(new Option(r.name,i)));
window.addEventListener('resize',render);
choose(0);
</script>
</html>"""


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--source', type=Path, default=SOURCE)
    args = p.parse_args()
    data = json.loads(args.source.read_text(encoding='utf-8'))
    page = html(data['rows'])
    args.out.mkdir(exist_ok=True, parents=True)
    dest = args.out/'反馈对比.html'
    dest.write_text(page, encoding='utf-8')
    print(dest, len(data['rows']), 'cases')
