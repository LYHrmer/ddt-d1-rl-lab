// Capture both arms from the same clock, including terminal holds and failure cases.
// node d1_mac/flux_replay_frames.cjs <D1-Flux.html> <empty output dir> [--still]
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const [html,out]=process.argv.slice(2);
const fps=20;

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
    let index=0;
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
        const ticks=r.frames.filter((f,i)=>f.mode==='tuck'&&r.frames[i-1]?.mode!=='tuck');
        const first=r.frames.findIndex(f=>f.mode==='tuck');
        const air=r.frames.slice(first).find(f=>f.mode==='tuck'&&f.actual.every(v=>v===0)&&
          f.x>=f.railX[0]);
        for(const a of row.tracks){
          for(const f of a.frames){
            if(f.poses.length!==36||f.railX.length!==row.orbit.sequence.length)
              throw Error('OEM geometry or barrier positions missing');
          }
        }
        return {key:row.name,ref:ref.policy,policy:r.policy,total:replay.total,
                firstTuck:ticks[0]?.t,states:[ref.state,r.state],
                focus:air?.t??ticks[0]?.t??r.seconds};
      });
      assert.equal(run.policy,'flux');
      assert(['pulse','fixed','no_memory','no_update'].includes(run.ref));
      assert(run.total>0 && run.focus>=0 && run.focus<=run.total);
      assert(/^[a-zA-Z0-9_-]+$/.test(run.key));
      await p.click('#peak');
      await p.selectOption('#pair','axles');
      await frame(0);
      await p.click('#jump');
      assert.equal(await p.evaluate(()=>replay.time),run.firstTuck??0);
      const still=await frame(run.focus);
      assert.ok(still.length>100000);
      fs.writeFileSync(path.join(out,run.key+'.png'),still);
      await frame(run.total);
      if(process.argv.includes('--still'))continue;
      const start=Math.max(0,run.focus-.54),end=Math.min(run.total,run.focus+.54);
      const clips=i<2 ? [[0,start,1],[start,end,.5],[end,run.total,1]] : [[0,run.total,2]];
      for(const [a,b,rate] of clips){
        await p.selectOption('#rate',rate===.5?'.5':String(rate));
        for(let n=0;a+n*rate/fps<b-1.e-7;n++)save(await frame(a+n*rate/fps));
      }
      save(await frame(run.total),fps);
      console.log(run.key,run.ref,run.states,index);
    }
    await p.selectOption('#view','top');
    await p.selectOption('#view','follow');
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
