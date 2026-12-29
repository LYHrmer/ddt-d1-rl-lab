// Node + Playwright. No network requests or remote meshes are allowed.
// node d1_mac/keel_replay_frames.cjs <D1-Keel.html> <empty directory> [--still]
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const [html,out]=process.argv.slice(2),fps=20;
(async()=>{
  fs.mkdirSync(out,{recursive:true});
  assert(!fs.readdirSync(out).some(f=>/^\d+\.png$/.test(f)));
  const browser=await chromium.launch({channel:'chrome',headless:true,
    args:['--disable-background-networking','--enable-unsafe-swiftshader']});
  try{
    const p=await browser.newPage({viewport:{width:1440,height:1060}});
    const errors=[];
    p.on('pageerror',e=>{console.error(e.message);errors.push(e.message)});
    await p.route(/^https?:/,r=>{errors.push(r.request().url());return r.abort()});
    await p.goto(pathToFileURL(html).href,{timeout:120000});
    await p.waitForFunction(()=>window.replay,null,{timeout:120000});
    const count=await p.evaluate(()=>replay.count);
    assert(count>0);
    let index=0,coverScore=-Infinity;
    const frame=async t=>{
      const url=await p.evaluate(t=>{
        replay.seek(t);
        return document.querySelector('#screen').toDataURL('image/png');
      },t);
      return Buffer.from(url.split(',')[1],'base64');
    };
    const save=(png,n=1)=>{
      for(let j=0;j<n;j++)fs.writeFileSync(path.join(out,String(index++).padStart(4,'0')+'.png'),png);
    };
    for(let i=0;i<count;i++){
      await p.selectOption('#case',String(i));
      const run=await p.evaluate(()=>{
        const row=replay.row,[ref,r]=row.tracks;
        const ticks=r.frames.filter((f,i)=>f.stages?.includes('tuck')&&!r.frames[i-1]?.stages?.includes('tuck'));
        const gap=r.frames.slice(0,-1).find(f=>Math.abs(f.phases[0]-f.phases[1])===r.audit.phaseGap);
        const cross=r.frames.filter(f=>f.stages?.includes('tuck')&&Math.abs(f.x-f.railX[0])<.175);
        // Prefer high airborne poses near the first barrier, on a shared clock.
        const rank=f=>f.z-.18*Math.abs(f.x-f.railX[0]);
        const over=cross.sort((a,b)=>rank(b)-rank(a))[0];
        for(const a of row.tracks){
          for(const f of a.frames){
            if(f.poses.length!==36||f.railX.length!==row.base.boxes.length)
              throw Error('OEM geometry or barrier positions missing');
            if(![f.gap,f.estX,f.estY,f.estSpeed,f.estPitch,...f.knees].every(Number.isFinite))
              throw Error('Missing sensor estimate');
          }
        }
        const stops=row.tracks.map(t=>t.audit.brakeStart).filter(t=>t!==null);
        const brake=stops.length?Math.min(...stops):null;
        const nearest=row.tracks.flatMap(t=>t.frames).reduce((a,b)=>a.gap<=b.gap?a:b);
        return {key:row.name,closest:nearest.t,stop:row.stopping,ref:ref.policy,policy:r.policy,total:replay.total,brake,
                score:4*Number(ref.policy==='flux')+2*Number(r.fast)+Number(ref.fast)+
                    Number(r.audit.differentStageTicks>0)+Number(Boolean(over)),
                firstTuck:ticks[0]?.t,states:[ref.state,r.state],gap:r.audit.phaseGap&&gap.t,
                focus:brake===null?(over?.t??ticks[0]?.t??r.seconds):Math.min(replay.total,brake+.26)};
      });
      assert.equal(run.policy,'keel');
      assert(['flux','rule','axis','shared','late_brake'].includes(run.ref));
      assert(run.total>0&&run.focus>=0&&run.focus<=run.total);
      assert(/^[a-zA-Z0-9_-]+$/.test(run.key));
      for(const [id,time] of [['#peak',run.gap],['#jump',run.firstTuck],['#brake',run.brake]]){
        await frame(0);
        if(time!==undefined&&time!==null&&(id!=='#peak'||time>0)){
          await p.click(id);
          assert.equal(await p.evaluate(()=>replay.time),time);
        }else assert(await p.isDisabled(id));
      }
      await p.click('#closest');
      assert.equal(await p.evaluate(()=>replay.time),run.closest);
      await p.selectOption('#pair','imu');
      await frame(run.total);
      await p.selectOption('#pair','travel');
      await frame(run.total);
      await p.selectOption('#pair',run.brake!==null?'stop':'knees');
      const still=await frame(run.focus);
      assert.ok(still.length>100000);
      fs.writeFileSync(path.join(out,run.key+'.png'),still);
      if(run.score>coverScore){
        coverScore=run.score;
        fs.writeFileSync(path.join(out,'cover.png'),still);
        console.log('COVER',run.key,run.focus);
      }
      if(process.argv.includes('--still'))continue;
      const start=Math.max(0,run.focus-.54),end=Math.min(run.total,run.focus+.54);
      const clips=(i===0||run.stop)?[[0,start,1],[start,end,.5],[end,run.total,1]]:[[0,run.total,2]];
      for(const [a,b,rate] of clips){
        await p.selectOption('#rate',rate===.5?'.5':String(rate));
        for(let n=0;a+n*rate/fps<b-1.e-7;n++)save(await frame(a+n*rate/fps));
      }
      save(await frame(run.total),fps);
      console.log(run.key,run.ref,run.states,index);
    }
    await p.selectOption('#view','top');
    await p.selectOption('#view','follow');
    await p.selectOption('#view','cockpit');
    await p.selectOption('#view','side');
    await p.selectOption('#case','0');
    await p.click('#play');
    await p.waitForFunction(()=>replay.time>.10);
    await p.click('#play');
    await p.click('#start');
    assert.equal(await p.evaluate(()=>replay.time),0);
    assert.deepEqual(errors,[]);
    console.log('PASS',count,'pairs',index,'frames',fps,'fps');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
