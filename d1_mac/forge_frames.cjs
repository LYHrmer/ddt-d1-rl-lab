// Capture the exact OEM poses in the paired player. 2x travel, 0.5x around jumps and impacts.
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
    await p.goto(pathToFileURL(html).href);
    await p.waitForFunction(()=>window.replay,null,{timeout:120000});
    const count=await p.evaluate(()=>replay.count);
    let index=0,filmed=0;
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
      const r=await p.evaluate(async i=>{
        if(i!==replay.index)await replay.pick(i);
        const {tracks:[a,b],film,name}=replay.row;
        if(a.frames[0].poses.length!==b.frames[0].poses.length||a.frames[0].poses.length<22||
            b.policy!=='forge'||a.frames.some((f,j)=>b.frames[j]&&JSON.stringify(f.railX)!==JSON.stringify(b.frames[j].railX)))
          throw Error('OEM mounts or rail clock mismatch');
        return {name,film,total:replay.total,ref:a.policy,jumps:b.actions.map(z=>(z.lift??(z.t+.39))+.115),
          events:[a,b].map(t=>t.audit.wheels.firstContact?.step*.002||t.audit.brakeStart).filter(v=>v!=null)};
      },i);
      if(!r.film)continue;
      await p.selectOption('#pair',filmed%4<2?'axle':filmed%4===2?'clearance':'effect');
      if(!filmed)fs.writeFileSync(path.join(out,'cover.png'),await frame(r.jumps[0]||1.5));
      const focus=[...r.events,...r.jumps.slice(-1)];
      let rate=null;
      for(let t=0;t<r.total-1e-7;t+=rate/fps){
        const next=focus.some(v=>Math.abs(v-t)<.42)?.5:2;
        if(next!==rate){rate=next;await p.selectOption('#rate',rate===.5?'.5':'2');}
        save(await frame(t));
      }
      save(await frame(r.total),fps);
      filmed++;console.log(r.name,r.ref,index);
    }
    const verify=async label=>{
      await p.selectOption('#subset',label);
      await p.waitForFunction(()=>Number(document.querySelector('#cases').value)===replay.index);
      return p.locator('#cases option').count();
    };
    assert.equal(await verify('全部失败'),58);
    assert.equal(await verify('翻倒'),9);
    assert.equal(await verify('漏跳碰撞'),3);
    assert.equal(await verify('全部'),count);
    assert.deepEqual(errors,[]);assert(filmed>=3);
    console.log('PASS',count,filmed,index);
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
