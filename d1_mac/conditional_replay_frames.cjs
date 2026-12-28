/* Verify the local 3D replay. --film also writes numbered 20 fps frames for H.264 export. */
'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs'),path=require('node:path');
const [html,dir,film]=process.argv.slice(2),fps=20;
async function verify(page){
  const errors=[];
  page.on('pageerror',e=>{console.error(e);errors.push(e.message)});
  page.on('console',m=>{if(m.type()==='error'){console.error(m.text());errors.push(m.text())}});
  await page.route(/^https?:/,r=>{errors.push(r.request().url().slice(0,100));r.abort()});
  await page.goto(pathToFileURL(html).href+'?record');
  await page.waitForFunction(()=>window.replay||document.querySelector('#message').textContent.startsWith('无法'));
  assert.deepEqual(errors,[]);
  const state=()=>page.evaluate(()=>({t:replay.time,name:replay.selected,lengths:replay.lengths,
    short:replay.short,frames:replay.sample,focus:replay.focus,seconds:replay.seconds}));
  const save=async(name,t=null,rate=null)=>{
    const png=await page.evaluate(([v,r])=>{
      if(v!==null)replay.draw(v,r);
      return document.querySelector('#screen').toDataURL('image/png').split(',')[1];
    },[t,rate]);
    assert.ok(png.length>50000);
    fs.writeFileSync(path.join(dir,name+'.png'),Buffer.from(png,'base64'));
  };
  let frame=0;
  const count=await page.locator('#case option').count();
  for(let i=0;i<count;i++){
    await page.selectOption('#case',String(i));
    const {name,short,focus,seconds,lengths}=await state();
    const label=name+(short?'-fork':'');
    console.log(label,focus,seconds,lengths);
    assert.equal((await state()).t,0);
    await page.click('#focus');
    assert.equal((await state()).t,focus);
    await save(label);
    if(short){
      const a=await state();
      assert.deepEqual(a.lengths,[.4,.38]);
      assert.equal(await page.locator('#left option').count(),8);
      assert.equal(await page.locator('#table tr').count(),8);
      for(let k=0;k<8;k++){
        await page.selectOption('#left',String(k));
        const [f,g]=(await state()).frames;
        assert.deepEqual(f,g);
      }
      await page.click('#chosen');
      await page.click('#byPose');
      assert.equal(await page.inputValue('#plot'),'traction');
      assert.ok(Number(await page.inputValue('#left'))<4);
      assert.ok(Number(await page.inputValue('#right'))>=4);
      await page.selectOption('#plot','pitch');
      await page.click('#compare');
      assert.deepEqual((await state()).lengths,lengths);
    }
    for(const opt of await page.locator('#plot option:enabled').evaluateAll(list=>list.map(o=>o.value))){
      await page.selectOption('#plot',opt);
    }
    await page.evaluate(()=>{const at=document.querySelector('#at');at.value=at.max;at.dispatchEvent(new Event('input'))});
    const stopped=await state();
    assert.equal(stopped.t,seconds);
    assert.deepEqual(stopped.frames.map(s=>s.t),lengths);
    await page.click('#start');
    await page.keyboard.press('ArrowRight');
    assert.equal((await state()).t,.02);
    if(!short){
      await page.selectOption('#plot','wheel');
      await save(label+'-control',Math.max(.02,Math.min(...lengths)-1.18));
    }
    if(film){
      console.log('clip',i,'start frame',frame);
      const next=()=>String(frame++).padStart(4,'0');
      function pace(t){return short?.125:Math.abs(t-focus)<.7?.5:1.25}
      for(const mode of short?['compare','chosen','byPose']:['']){
        if(mode)await page.click('#'+mode);
        const key=mode==='compare'?'pitch':mode==='chosen'?'wheel':short||i===0?'traction':i===2?'speed':i===3?'wheel':'edge';
        await page.selectOption('#plot',key);
        const end=(await state()).seconds;
        for(let t=0;t<end;t+=pace(t)/fps)await save(next(),t,pace(t));
        const last=next();
        await save(last,end);
        for(let k=1;k<fps*1.4;k++)fs.copyFileSync(path.join(dir,last+'.png'),path.join(dir,next()+'.png'));
      }
    }
  }
  await page.selectOption('#case','0');await page.click('#start');
  await page.click('#play');await page.waitForFunction(()=>replay.time>.15);await page.click('#play');
  const paused=(await state()).t;await page.waitForTimeout(120);assert.equal((await state()).t,paused);
  for(const view of ['top','follow','cockpit','side'])await page.selectOption('#view',view);
  for(const width of [1440,900,390,320]){
    await page.setViewportSize({width,height:900});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
  }
  assert.deepEqual(errors,[]);
  console.log('PASS, paired replay, short-window controls, offline support, synchronized end frames and mobile width',frame,'film frames');
}
(async()=>{
  if(!html||!dir||film&&film!=='--film')throw Error('Expected HTML OUTPUT [--film]');
  fs.mkdirSync(dir,{recursive:true});
  if(film&&fs.readdirSync(dir).some(v=>/^\d{4}\.png$/.test(v)))throw Error('Choose an empty frames directory');
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking','--num-raster-threads=1']});
  try{await verify(await browser.newPage({viewport:{width:1440,height:1000}}))}
  finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
