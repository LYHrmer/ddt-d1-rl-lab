/* Validate offline playback and optionally render 20 fps, synchronized on simulation time.
 * node d1_mac/sense_replay_frames.cjs D1-Sense.html NEW_DIRECTORY [--film]
 */
'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {pathToFileURL}=require('node:url');
const [html,dir,film]=process.argv.slice(2),fps=20;
const bytes=encoded=>Buffer.from(encoded.split(',')[1],'base64');
const getTime=page=>page.evaluate(()=>replay.time);

async function verify(page){
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.route(/^https?:/,route=>{errors.push(route.request().url());return route.abort()});
  await page.goto(pathToFileURL(html).href);
  await page.waitForFunction(()=>window.replay);
  const count=await page.evaluate(()=>replay.count);
  assert(count>=3);
  let n=0;
  for(let i=0;i<count;i++){
    await page.selectOption('#case',String(i));
    const run=await page.evaluate(()=>{
      const [old,now]=replay.row.tracks,scene=replay.row.name;
      const first=(r,f)=>r.frames.find(f)?.t;
      let key;
      if(scene==='LEAP'||scene==='CIRCUIT'){
        const take=first(now,f=>f.phase==='tuck'),land=first(now,f=>f.phase==='land');
        key=(take+land)/2;
      }else if(scene==='SLALOM'){
        key=first(now,f=>Math.abs(f.y)>.6);
      }else{
        const fail=[old,now].find(r=>r.state!=='finish');
        key=fail?fail.seconds-(fail.state==='fallen'?.06:.5):first(now,f=>f.x>2.08);
      }
      return {scene,key:key||replay.total/2,total:replay.total,modes:now.audit.modeTicks,
        t:now.audit.maxErrorTime,wheel:now.audit.maxErrorWheel,
        lengths:replay.row.tracks.map(r=>r.frames.length),samples:now.audit.samples,
        policies:[old.policy,now.policy]};
    });
    assert.equal(await getTime(page),0);
    assert.equal(run.samples,run.lengths[1]-1);
    assert.equal(run.samples,Object.values(run.modes).reduce((a,b)=>a+b));
    assert.deepEqual(run.policies,['delta','sense']);
    assert.ok(run.total>0&&run.key>0&&run.key<=run.total);
    assert.match(run.scene,/^[\w-]+$/);
    await page.click('#peak');
    assert.equal(await getTime(page),run.t);
    assert.equal(await page.inputValue('#pair'),run.wheel<2?'front':'rear');
    await page.selectOption('#pair','axles');
    if(i===0){
      await page.evaluate(()=>document.activeElement.blur());
      await page.keyboard.press('ArrowLeft');
      assert(Math.abs((await getTime(page))-Math.max(0,run.t-.02))<1e-8);
      const box=await page.locator('#screen').boundingBox();
      await page.mouse.click(box.x+(24+127+268)*box.width/1440,box.y+648*box.height/960);
      assert(Math.abs((await getTime(page))/run.total-.5)<.005);
    }
    // The shorter side must stop moving when its own recording ends.
    const stable=await page.evaluate(()=>{
      const a=replay.row.tracks.map(r=>r.seconds);
      if(a[0]===a[1])return true;
      const x=a[0]<a[1]?24:732;
      const sample=t=>{
        replay.seek(t);
        const c=document.querySelector('#screen').getContext('2d');
        return c.getImageData(x,166,684,394).data;
      };
      const start=sample(Math.min(...a)),end=sample(replay.total);
      return start.every((p,k)=>end[k]===p);
    });
    assert(stable);
    const show=t=>page.evaluate(t=>{
      replay.seek(t);
      return document.querySelector('#screen').toDataURL('image/png');
    },t);
    const png=bytes(await show(run.key));
    assert.equal(png.readUInt32BE(16),1440);
    assert.equal(png.readUInt32BE(20),960);
    assert(png.length>100000);
    fs.writeFileSync(path.join(dir,run.scene+'.png'),png);
    if(film){
      const pace=t=>run.scene==='CIRCUIT'?(t>=3.5&&t<20?2:1):
        run.scene==='LEAP'?.5:run.scene==='SLALOM'||run.scene.startsWith('SX')?2:1;
      let rate=pace(0);
      const setRate=rate=>page.selectOption('#rate',rate===.5?'.5':String(rate));
      await setRate(rate);
      const save=(data,copies=1)=>{
        for(let k=0;k<copies;k++)fs.writeFileSync(path.join(dir,String(n++).padStart(4,'0')+'.png'),data);
      };
      save(bytes(await show(0)),8);
      for(let t=rate/fps;t<run.total-1e-7;t+=rate/fps){
        if(pace(t)!==rate){
          rate=pace(t);
          await setRate(rate);
        }
        save(bytes(await show(t)));
      }
      save(bytes(await show(run.total)),20);
      await page.selectOption('#rate','1');
    }
    console.log(run.scene,run.total,'s',run.modes,n,'frames');
  }
  await page.selectOption('#case','0');
  await page.click('#play');await page.waitForFunction(()=>replay.time>.1);await page.click('#play');
  const paused=await getTime(page);
  await page.waitForTimeout(140);
  assert.equal(await getTime(page),paused);
  await page.click('#start');
  assert.equal(await getTime(page),0);
  for(const view of ['side','top','follow','cockpit','auto'])await page.selectOption('#view',view);
  for(const width of [1440,900,390,320]){
    await page.setViewportSize({width,height:920});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
  }
  assert.deepEqual(errors,[]);
  console.log('PASS',count,'comparisons, matched clocks, load diagnostics, camera and offline controls');
}
(async()=>{
  if(!html||!dir||film&&film!=='--film')throw Error('Expected HTML OUTPUT [--film]');
  fs.mkdirSync(dir,{recursive:true});
  if(film&&fs.readdirSync(dir).some(v=>/^\d{4}\.png$/.test(v)))throw Error('Choose an empty frames directory');
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking','--num-raster-threads=1']});
  try{await verify(await browser.newPage({viewport:{width:1440,height:1000}}))}
  finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
