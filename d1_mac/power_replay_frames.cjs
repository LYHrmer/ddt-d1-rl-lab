// Optional local Chrome + Playwright verification and silent film frames.
// node d1_mac/power_replay_frames.cjs PAIR.html DIRECTORY [--frames]
// Encode DIRECTORY/%04d.png at 20 fps. The export uses the same shared
// simulation clock for both cameras, slowing down near the selected action.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const [local,dir,flag]=process.argv.slice(2);
const fps=20;

async function verify(page){
  const errors=[];
  page.on('pageerror',e=>errors.push(e.message.slice(0,200)));
  page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,160))});
  await page.route(/^https?:/,route=>{errors.push('External request');return route.abort()});
  await page.goto(pathToFileURL(local).href+'?record');
  await page.waitForFunction(()=>document.getElementById('load').hidden||
    document.getElementById('load').textContent.startsWith('载入失败'),null,{timeout:45000});
  assert.deepEqual(errors,[]);
  const state=()=>page.evaluate(()=>({t:replay.time,duration:replay.duration,step:replay.step,
    kind:replay.kind,focus:replay.focus,lengths:replay.lengths,samples:replay.sample}));
  const save=async (name,time=null,rate=null)=>{
    const url=await page.evaluate(([t,r])=>{
      if(t!==null)window.replay.draw(t,r);
      return document.getElementById('screen').toDataURL('image/png').split(',')[1];
    },[time,rate]);
    fs.writeFileSync(path.join(dir,name+'.png'),Buffer.from(url,'base64'),{flag:'wx'});
  };
  const total=await page.locator('#case option').count();
  assert.ok(total>0);
  let n=0;
  for(let i=0;i<total;i++){
    if(total>1)await page.selectOption('#case',String(i));
    const {duration,focus,lengths,kind}=await state();
    await page.click('#focus');
    const shot=await state();
    assert.equal(shot.t,focus);
    for(const [j,f] of shot.samples.entries())assert.ok(Math.abs(f.t-Math.min(focus,lengths[j]))<1e-5);
    await save('compare-'+i);
    await page.click('#a');await page.click('#b');
    await page.evaluate(()=>{
      const s=document.getElementById('at');s.value=s.max;s.dispatchEvent(new Event('input'));
    });
    const end=await state();
    for(const [j,f] of end.samples.entries())assert.equal(f.t,lengths[j]);
    assert.equal(await page.locator('#play').innerText(),'重播');
    console.log('End samples',i,end.samples);
    if(flag!=='--frames')continue;
    const filename=()=>String(n++).padStart(4,'0');
    for(let t=0;t<duration;){
      const rate=kind==='jump'?(Math.abs(t-focus)<=.65?.2:1.5):(Math.abs(t-focus)<=.85?.5:1.25);
      await save(filename(),t,rate);
      t+=rate/fps;
    }
    const still=filename();
    await save(still,duration);
    for(let j=1;j<fps*1.5;j++)fs.copyFileSync(path.join(dir,still+'.png'),
      path.join(dir,filename()+'.png'),fs.constants.COPYFILE_EXCL);
    console.log(n,'frames at',fps,'fps');
  }
  await page.click('#play');await page.waitForFunction(()=>window.replay.time>.12);
  await page.click('#play');
  const paused=await state();await page.waitForTimeout(150);
  assert.equal((await state()).t,paused.t);
  for(const view of ['top','cockpit','follow','side'])await page.selectOption('#view',view);
  for(const width of [1440,1024,390,320]){
    await page.setViewportSize({width,height:900});
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
  }
  assert.deepEqual(errors,[]);
  console.log('PASS local WebGL replay, synchronization, hold, cameras, controls and responsive layout');
}

(async()=>{
  if(!local||!dir||(flag&&flag!=='--frames'))throw Error('Expected PAIR.html DIRECTORY [--frames]');
  fs.mkdirSync(dir,{recursive:true});
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking']});
  try{
    await verify(await browser.newPage({viewport:{width:1440,height:1050}}));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
