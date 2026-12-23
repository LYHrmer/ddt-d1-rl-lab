"""Paired #6570 replay using the factory D1 meshes and recorded MuJoCo poses.

    python -m d1_mac.hard_replay OUT --weights PATH [--html-only]

GIF/PNG export needs Pillow, Node.js, Playwright and Chrome. Set D1_CHROME
to override the macOS Chrome path. The finished HTML runs entirely offline.
"""
import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .confidence_holdout import cases
from .confidence_replay import ReplayLoads, SAMPLE_MS, plan_records
from .confidence_trace import stats
from .robust_replay import HERE, STEP_MS, collect
from .transfer_replay import cumulative

CASE = 6570
BASELINE = HERE/'results/efficient/fit/final.npz'
ARCHIVE = HERE/'results/efficient/common'
LO, HI = 4500, 5600
HTML = 'D1-Hard.html'


class WheelRates:
    """Record actual wheel joint velocities on the 50 Hz pose clock."""
    def __init__(self, p, *args):
        super().__init__(p, *args)
        self.rates = [self.read_rates(p)]

    @staticmethod
    def read_rates(p):
        return p.d.qvel[9::4].reshape(2, 2).mean(axis=1).tolist()

    def record(self, p, action):
        super().record(p, action)
        # qvel is already at the end of the 2 ms contact interval.
        if (self.sample['time_ms'] + SAMPLE_MS) % STEP_MS == 0:
            self.rates.append(self.read_rates(p))

    def metrics(self, p, term):
        return dict(super().metrics(p, term), wheel_rad_s=self.rates)


class WheelAudit(WheelRates, ReplayLoads):
    """Front-fourth and rear-third load analysis with 50 Hz wheel rates."""


def approaches():
    m = next(m for m in cases('combined') if m['case'] == CASE)
    if m['sensor_seed'] != m['noise_seed']:
        raise ValueError('Expected paired geometry and sensor seeds')
    return {key:dict(case=CASE, seed=m['seed'], speed=m['speed'], x=m['start'],
                     scenario=scenario, noise_seed=m['noise_seed'])
            for key, scenario in [('local', 'combined'), ('noise', 'terrain'), ('clean', 'clean')]}


def analyze(row, steps):
    if 'decisions' in row:
        row['decisions'] = plan_records(row['decisions'])
    trace = row.pop('trace')
    row.update(stats(row, steps, trace))
    row['impulses'] = {}
    for axle, key, expected in [('front4', 'front4_fx_n', row['front4_jx_ns']),
                                ('rear3', 'rear3_fz_n', row['rear3_upward_impulse_ns'])]:
        series = row['impulses'][axle] = cumulative(trace, key)
        np.testing.assert_allclose(series[-1][1] if series else 0., expected, atol=1.e-8, rtol=0.)
    window = [p for p in trace if LO <= p['time_ms'] <= HI]
    if len(window) != 1+(HI-LO)//SAMPLE_MS or not LO <= row['start_ms'] < row['end_ms'] <= HI:
        raise ValueError('Incomplete #6570 support trace')
    row['tread'] = [[p['front_tread_n'], p['rear_tread_n']] for p in window]
    row['target_tread'] = [[p['front4_tread_n'], p['rear3_tread_n']] for p in window]


def align(clip):
    # A later rollback can invalidate passage but cannot erase a crossing.
    row = clip['result']
    row['unpassed'] = row['uncrossed']
    row['uncrossed'] = next((s['step'] for s in clip['risers'] if not s['crossed']), None)
    if len(row['wheel_rad_s']) != clip['ticks']:
        raise ValueError('Mismatched wheel and pose clocks')


def verify_previous(report):
    summary = json.loads((ARCHIVE/'summary.json').read_text())
    if report['cases'] != approaches() or report['before_sha256'] != summary['after_sha256']:
        raise ValueError('Unexpected reference policy or approach')
    with (ARCHIVE/'episodes.csv').open() as source:
        saved = {r['suite']:r for r in csv.DictReader(source)
                 if r['mode']=='after' and int(r['case'])==CASE}
    for key, spec in report['cases'].items():
        r = saved[spec['scenario']]
        old = report['scenes'][key]['before']['result']
        for name in ('speed', 'start', 'steps_passed', 'steps_active', 'active_pass', 'park_pass',
                     'dropped_frames', 'camera_frames', 'traverse_mps', 'x_end', 'max_pitch_deg',
                     'rear_flex_times_ms', 'front_flex_times_ms'):
            value = r[name] if name.endswith('_times_ms') else float(r[name]) if r[name] else None
            if old[name] != value:
                raise ValueError(f'Mismatched archived {name} in {key}')
    ref = report['scenes']['local']['before']
    if ref['result']['uncrossed'] != 3 or ref['risers'][2]['rear_cross_ms'] is not None:
        raise ValueError('Failed to reproduce third-step stall')


# Keep the shared player intact. Insert only #6570-specific labels and telemetry.
TELEMETRY = """
   if(!ended && (mode==='follow'||mode==='side')){
     const rates=e.wheel_rad_s[Math.floor(time/dt+1e-8)];
     rect(18,60,153,82,'#ffffffdf',9);
     text('轮速 · rad/s',94,75,17,muted,620,'center');
     if(showLoads()){
       rect(w-171,60,153,82,'#ffffffdf',9);
       text('首次踏面承重',w-94,75,17,muted,620,'center');
     }
     for(const [i,tint] of [frontColor,rearColor].entries()){
       const y=101+i*25;
       text(i?'后轮':'前轮',34,y,18,tint,620);
       text(fixed(rates[i],2),155,y,19,tint,680,'right');
       if(showLoads()){
         const at=i?e.rear3_loaded_ms:e.front4_loaded_ms;
         const color=at!=null && at<=ms?tint:muted;
         text(i?'后三级':'前四级',w-162,y,16,color,620);
         text(at==null?'未达标':fixed(at/1000,3)+' s',w-28,y,17,color,680,'right');
       }
     }
   }
"""


def annotate(html):
    marker = "   const lost=e.dropped_ms.some("
    changes = {
        marker: TELEMETRY+marker,
        'window.d1={seek,choose,camera,pause,focus,':
            "if(!matchMedia('(prefers-reduced-motion: reduce)').matches){seek(2.6);play();}\n"
            " window.d1={seek,choose,camera,pause,focus,",
        '下列为每次规划相对本轮修正前的增量。':
            '下列为每次规划的触发距离与增益相对感知和双轴协同修正前的总变化。',
        "if(s.uncrossed!=null)return stepName(s.uncrossed)+'未通过';":
            "if(s.uncrossed!=null)return stepName(s.uncrossed)+'未越沿';\n"
            "  if(s.unpassed!=null)return stepName(s.unpassed)+'未达标';",
        '综合扰动时上轮后轮未触及第三级，取第二级落轮承重后首次后腿收腿指令，加上执行延迟定位。':
            '综合扰动下，上轮四轮越过第二级台沿，后轮触及第三级后未越沿，最终退回第二级台沿之前。'
            '轮速为前后轴各自两轮的平均关节角速度，每 20 ms 记录一次。'
            '首次踏面承重取同轴两轮首次满足判据的较晚时刻，到达时由灰色转为轴线颜色。'
            '若未触沿则用第二级后轮承重后首次后腿收腿指令加执行延迟定位。',
    }
    for source, replacement in changes.items():
        if html.count(source) != 1:
            raise ValueError('Unexpected replay template at '+source[:24])
        html = html.replace(source, replacement)
    return html


def demo(out, weights):
    encoder, report, scenes = collect(weights, BASELINE, approaches(), WheelAudit, analyze)
    for scene in scenes.values():
        for clip in scene['clips'].values():
            align(clip)
    verify_previous(report)
    report['transfer'] = dict(first='local', before='上轮策略', after='本轮策略', rear_step=3,
                              lo_ms=LO, hi_ms=HI, sample_ms=SAMPLE_MS)
    encoder.write(out, report, scenes, HTML)
    (out/HTML).write_text(annotate((out/HTML).read_text()))
    return report


def timeline(ticks, lo=LO, hi=HI):
    """Full trajectory, 1× climbing, 0.2× during transfer, faster on the flat."""
    keyframes = set()
    for start, stop, stride in ((0, 2500, 10), (2500, lo, 5), (lo, hi, 1),
                                (hi, 6600, 5), (6600, ticks*STEP_MS, 20)):
        keyframes.update(range(start//STEP_MS, min(ticks, stop//STEP_MS), stride))
    ticks_ms = [i*STEP_MS for i in sorted(keyframes | {ticks-1})]
    return [dict(ms=t, rate=(u-t)/100., duration=100)
            for t, u in zip(ticks_ms, ticks_ms[1:])] + [dict(ms=ticks_ms[-1], rate=0., duration=1000)]


CAPTURE = """
const {chromium}=require('playwright'), {pathToFileURL}=require('node:url');
const {readFileSync,writeFileSync}=require('node:fs'), {join}=require('node:path');
const [html,dir]=process.argv.slice(1);
const {timeline,preview}=JSON.parse(readFileSync(join(dir,'times.json')));
(async()=>{
 const browser=await chromium.launch({headless:true,
   executablePath:process.env.D1_CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
   args:['--enable-unsafe-swiftshader','--disable-background-networking']});
 try{
   const p=await browser.newPage({viewport:{width:1450,height:900},offline:true,deviceScaleFactor:1});
   const errors=[];
   p.on('pageerror',e=>errors.push(e.message.slice(0,160)));
   await p.goto(pathToFileURL(html).href);
   await p.waitForFunction(()=>!!window.d1,null,{timeout:20000});
   const end=await p.evaluate(()=>{
     for(const name of Object.keys(meta.scenes).reverse())d1.choose(name);
     return Math.round(d1.duration*1000);
   });
   if(end!==timeline.at(-1).ms)throw Error('Inconsistent episode duration');
   async function save(file,ms,rate){
     const png=await p.evaluate(({ms,rate})=>{
       d1.seek(ms/1000);
       const canvas=document.getElementById('board');
       if(rate!=null){
         const ctx=canvas.getContext('2d');
         ctx.textBaseline='middle';ctx.textAlign='center';ctx.fillStyle='#83ead2';
         ctx.font='600 22px system-ui';
         ctx.fillText(rate?'播放 '+rate+'×':'末帧',1070,34);
       }
       return canvas.toDataURL().split(',')[1];
     },{ms,rate});
     writeFileSync(join(dir,file+'.png'),Buffer.from(png,'base64'));
   }
   await save('preview',preview);
   await p.evaluate(()=>d1.camera('rear'));
   await save('rear',preview);
   await p.evaluate(()=>d1.camera('follow'));
   for(const {ms,rate} of timeline)await save(ms,ms,rate);
   if(errors.length)throw Error(errors.join(' / '));
 }finally{await browser.close()}
})().catch(e=>{console.error(String(e.stack).slice(0,600));process.exitCode=1});
"""


def capture(out, report):
    local = report['scenes']['local']
    frames = timeline(max(local[a]['ticks'] for a in ('before','after')))
    onset = local['before']['risers'][2]['rear_first_ms']
    preview = STEP_MS*round((onset+60)/STEP_MS)
    export(out, HTML, 'D1-Hard.gif', frames, preview)


def export(out, html, animation, frames, preview):
    """Render synchronized clips offline. Every animation frame uses an original pose."""
    from PIL import Image

    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        (tmp/'times.json').write_text(json.dumps(dict(timeline=frames, preview=preview)))
        subprocess.run(['node', '-e', CAPTURE, str(out/html), str(tmp)], check=True)
        for image in ('preview.png', 'rear.png'):
            (tmp/image).replace(out/image)

        def frame(r):
            with Image.open(tmp/f"{r['ms']}.png") as png:
                return png.convert('RGB').resize((960, 504), Image.Resampling.LANCZOS)

        # One global palette keeps the HUD and curves stable between frames.
        samples = Image.new('RGB', (960, 4*504))
        for j, i in enumerate((0, len(frames)//2, len(frames)*2//3, -1)):
            samples.paste(frame(frames[i]), (0, j*504))
        palette = samples.quantize(128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        tiles = [frame(r).quantize(palette=palette, dither=Image.Dither.NONE) for r in frames]
        gif = out/animation
        tiles[0].save(gif, save_all=True, append_images=tiles[1:], loop=0, disposal=1,
                      optimize=True, duration=[r['duration'] for r in frames])
        with Image.open(gif) as result:
            if result.n_frames != len(frames):
                raise ValueError('Missing animation frames')
            for i, r in enumerate(frames):
                result.seek(i)
                result.load()
                if result.info['duration'] != r['duration']:
                    raise ValueError('Mismatched GIF frame timing')
        print(f"{len(frames)} frames · {gif.stat().st_size/1.e6:.2f} MB", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--html-only', action='store_true', help='Skip the Chrome and Pillow export')
    args = parser.parse_args()
    report = demo(args.out, args.weights)
    if not args.html_only:
        capture(args.out, report)
