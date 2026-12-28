// Render time-synchronized excerpts of real trajectories at 15 fps. No network assets.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const [html,out]=process.argv.slice(2);
const fps=15,pulse=process.argv.includes('--pulse'),tack=process.argv.includes('--tack'),reef=tack||process.argv.includes('--reef'),sail=reef||process.argv.includes('--sail'),arc=process.argv.includes('--arc');

(async()=>{
  fs.mkdirSync(out,{recursive:true});
  assert(!fs.readdirSync(out).some(f=>/^\d+\.png$/.test(f)));
  const browser=await chromium.launch({channel:'chrome',headless:true,
    args:['--disable-background-networking','--enable-unsafe-swiftshader']});
  try{
    const p=await browser.newPage({viewport:{width:1440,height:1000}});
    const errors=[];
    p.on('pageerror',e=>{console.error(e.message);errors.push(e.message)});
    await p.route(/^https?:/,r=>{errors.push(r.request().url());return r.abort()});
    await p.goto(pathToFileURL(html).href,{timeout:120000});
    await p.waitForFunction(()=>window.replay,null,{timeout:120000});
    const count=await p.evaluate(()=>replay.count);
    let index=0;
    for(let i=0;i<count;i++){
      await p.selectOption('#case',String(i));
      const run=await p.evaluate(()=>{
        const row=replay.row,track=row.tracks[1];
        const e=track.choices.find(e=>e.joint);
        return {switchAt:e?.switch!=null?e.t+.02*(e.switch-1):null,
          scanAt:e?.at!=null?e.t+.02*e.at:null,trim:e?.trim,key:row.name,policies:row.tracks.map(t=>t.policy),total:replay.total,
          newEnd:track.seconds,oldEnd:row.tracks[0].seconds,oldState:row.tracks[0].state,state:track.state,
          launch:track.choices[0]?.t,take:track.frames.find(f=>f.phase==='tuck')?.t,
          last:track.choices.at(-1)?.t,actions:track.choices.map(e=>e.a)};
      });
      if(pulse)assert.ok(['tack','prior','blind','no_com'].includes(run.policies[0])&&run.policies[1]==='pulse');
      else assert.deepEqual(run.policies,tack?[run.key.startsWith('safe@')?'safe':run.key.startsWith('tack_')?'rule':'reef','tack']:reef?[run.key.startsWith('reef_')?'rule':'sail','reef']:sail?[/^(blind|shift)/.test(run.key)?'rule':'arc','sail']:arc?['orbit','arc']:['sense','orbit']);
      assert.ok(run.total>0);
      await p.click('#peak');
      await p.selectOption('#pair','axles');
      const frame=async t=>{
        const url=await p.evaluate(t=>{
          replay.seek(t);
          return document.querySelector('#screen').toDataURL('image/png');
        },t);
        return Buffer.from(url.split(',')[1],'base64');
      };
      const still=await frame(pulse?(run.launch??0)+.54:sail&&run.oldState==='collision'?run.oldEnd-.14:run.take!=null?run.take+.085:run.last+6);
      assert.ok(still.length>100000);
      fs.writeFileSync(path.join(out,run.key+'.png'),still);
      if(process.argv.includes('--still'))continue;
      const save=(png,n=1)=>{
        for(let j=0;j<n;j++)fs.writeFileSync(path.join(out,String(index++).padStart(4,'0')+'.png'),png);
      };
      const focus=Math.max(0,Math.min(run.total-1,(run.launch??0)+.54));
      const clips=pulse?(i===0||i===1?
        [[0,focus-.54,1],[focus-.54,focus+.54,.5],[focus+.54,run.total,1]]:
        [[0,run.total,2]]):tack?[
        ...(() => {
          const cut=Math.min(run.newEnd,run.oldEnd);
          const t=run.switchAt??run.scanAt??Math.min(9,cut);
          const hits=run.state!=='finish'||run.oldState!=='finish';
          if(!hits)return [[Math.max(0,t-4),Math.min(run.total-2.4,t+4),2]];
          const windows=[[Math.max(0,cut-5),Math.min(run.total-2.4,cut+1),2]];
          if(run.trim&&Math.abs(t-cut)>4)windows.push([Math.max(0,t-2.5),Math.min(run.total-2.4,t+3),2]);
          return windows.filter(([a,b])=>b>a).sort((a,b)=>a[0]-b[0]);
        })(),
        [Math.max(0,run.total-2.4),run.total,1]
      ]:reef?[
        ...(run.oldState==='collision'||run.state==='collision'?
          [[Math.max(0,Math.min(run.newEnd,run.oldEnd)-6),Math.min(run.total-2.4,Math.min(run.newEnd,run.oldEnd)+1),2]]:
          [[5,13,2]]),
        [Math.max(0,run.total-2.4),run.total,1]
      ]:sail?[
        ...(run.state==='collision'?[[Math.max(0,run.newEnd-5),Math.min(run.total-2.4,run.newEnd+1),2]]:run.oldState==='collision'?[[Math.max(0,run.oldEnd-5),Math.min(run.total,run.oldEnd+1),2]]:[[4,11,2]]),
        [Math.max(0,run.total-2.4),run.total,1]
      ]:arc?[
        ...(run.oldState==='collision'?[[0,Math.min(run.oldEnd+1.2,run.total),4]]:[]),
        ...(run.take!=null&&i===0?[[run.take-.98,run.take+.86,.5]]:[]),
        ...(run.oldState==='veto'?[[run.oldEnd-2,run.total,2]]:[[Math.max(0,run.total-4),run.total,1]])
      ]:run.key==='test35'?[[run.take-1.35,run.take+1.1,.5],[run.last+.85,run.total,1]]:
        run.key==='test36'?[[run.last-1,run.total,2]]:run.key==='test9'?[[run.total-2.6,run.total,1]]:[];
      for(const [start,end,rate] of clips){
        await p.selectOption('#rate',rate===.5?'.5':String(rate));
        for(let t=start;t<end;t+=rate/fps)save(await frame(t));
        save(await frame(end),end===run.total?16:4);
      }
      console.log(run.key,run.actions,index);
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
