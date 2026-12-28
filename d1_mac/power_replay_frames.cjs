// Optional local Chrome + Playwright verification and silent film frames.
// node d1_mac/power_replay_frames.cjs PAIR.html DIRECTORY [--frames [--cases=0,1,4]]
// All cases are verified. The optional zero-based list limits the film only.
// Encode DIRECTORY/%04d.png at 20 fps. The export uses the same shared
// simulation clock for both cameras, slowing down near the selected action.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const [local,dir,flag,pick]=process.argv.slice(2);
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
  if(await page.locator('#auxiliary').isVisible())await page.click('#auxiliary summary');
  const selected=pick?pick.slice(8).split(',').map(Number):null;
  if(selected)assert.ok(selected.every(i=>Number.isInteger(i)&&i>=0&&i<total));
  if(await page.locator('#catalog').isVisible()){
    await page.click('#catalog summary');
    const buttons=page.locator('#episodes button');
    assert.equal(await buttons.count(),total);
    await buttons.last().click();
    assert.equal(await page.locator('#case').inputValue(),String(total-1));
    const jumped=await state();
    assert.equal(jumped.t,jumped.focus);
    await page.click('#catalog summary');
  }
  let n=0,clip=0;
  for(let i=0;i<total;i++){
    if(total>1)await page.selectOption('#case',String(i));
    const {duration,focus,lengths,kind}=await state();
    await page.click('#focus');
    const shot=await state();
    assert.equal(shot.t,focus);
    for(const [j,f] of shot.samples.entries())assert.ok(Math.abs(f.t-Math.min(focus,lengths[j]))<1e-5);
    await save('compare-'+i);
    const initial=await page.locator('#plot').inputValue();
    const joint=await page.locator('#jointControls').isVisible();
    const reserve=await page.locator('#slowThird').isVisible();
    const traction=await page.locator('#timing').isVisible();
    const margin=await page.locator('#tracking').isVisible();
    const phased=await page.locator('#phaseContact').isVisible();
    const settled=await page.locator('#decision').isVisible();
    const effect=await page.locator('#progress').isVisible();
    if(traction){
      assert.equal(initial,phased?'speed':'frontWheel');
      const controls=[['room','frontRoom'],['timing','speed'],['pitchRate','pitchRate'],['smoothLoad','frontMean']];
      if(margin)controls.push(['negRoom','frontNegRoom'],['nearRoom','frontGap'],['tracking','speedError']);
      if(phased)controls.push(['phaseContact','frontContact'],['stability','instability']);
      if(settled)controls.push(['authority','capacity'],['readiness','settleReady']);
      if(effect)for(const [id,key] of [['progress','progressMM'],['holdScore','effectValue'],['gain','effectGain']]){
        if(await page.locator('#'+id).isEnabled())controls.push([id,key]);
      }
      for(const [id,key] of controls){
        await page.click('#'+id);
        assert.equal(await page.locator('#plot').inputValue(),key);
        assert.equal((await state()).t,focus);
      }
    }
    if(phased){
      for(const [id,key] of [['peakRisk','instability'],['firstAlert','instability'],['firstRecovery','frontContact']]){
        const button=page.locator('#'+id);
        if(!await button.isVisible()||await button.isDisabled())continue;
        await page.click('#'+id);
        assert.equal(await page.locator('#plot').inputValue(),key);
        const [old,current]=(await state()).samples;
        if(settled)assert.ok(old.instability>=0&&old.instability<=1);
        else assert.equal(old.instability,undefined);
        assert.ok(current.phaseWindow&&current.instability>=0&&current.instability<=1);
        if(id==='firstRecovery')assert.ok(current.recovering&&current.phaseChanged);
        if(id==='firstAlert')assert.ok(current.instability>=current.phaseGate);
        await save(id+'-'+i);
      }
      await page.click('#focus');
    }
    if(reserve){
      await page.click('#slowThird');
      assert.equal(await page.locator('#rate').inputValue(),'.25');
      await page.waitForFunction(t=>replay.time>t,focus-1.35);
      await page.click('#play');
      await page.selectOption('#rate','1');
      await page.click('#focus');
      for(const [id,key] of [['third','thirdNs'],['room','frontRoom']]){
        await page.click('#'+id);
        assert.equal(await page.locator('#plot').inputValue(),key);
        assert.equal((await state()).t,focus);
      }
    }
    if(joint){
      for(const [id,value] of [['knees','frontKnee'],['wheels','frontWheel'],['loads','frontLoad'],['matched','matchedNs']]){
        if(id==='matched'&&!await page.locator('#matched').isVisible())continue;
        await page.click('#'+id);
        assert.equal(await page.locator('#plot').inputValue(),value);
        assert.equal((await state()).t,focus);
      }
    }
    if(await page.locator('#stages').isVisible()){
      for(const j of [0,1]){
        await page.selectOption('#track',String(j));
        if(settled&&await page.locator('#decision').isEnabled()){
          const menu=page.locator('#decision');
          const ticks=await menu.evaluate(s=>[...s.options].slice(1).map(o=>o.value));
          for(const sec of new Set([ticks[0],ticks[1]??ticks[0],ticks.at(-1)])){
            await menu.selectOption(sec);
            const f=(await state()).samples[j];
            assert.equal(f.t,Number(sec));
            assert.equal(await page.locator('#plot').inputValue(),'decisionShare');
            assert.ok(['enter','exit','forced'].includes(f.switchEvent));
            assert.equal(f.recovering,f.switchEvent==='enter');
            if(f.switchEvent==='exit')assert.ok(f.postExit&&(!j||f.settleRelease));
          }
        }
        if(traction){
          const events=[['firstCap','frontWheel'],['peakRate','pitchRate']];
          if(margin)events.push(['firstNeg','frontNegRoom'],['peakError','speedError']);
          if(effect)events.push(['worstLag','progressMM'],['firstReverse','speed']);
          for(const [id,key] of events){
            const button=page.locator('#'+id);
            if(await button.isDisabled())continue;
            await button.click();
            assert.equal(await page.locator('#plot').inputValue(),key);
            assert.ok((await state()).t<=lengths[j]);
            if(id==='worstLag'||id==='firstReverse'){
              const [old,current]=(await state()).samples;
              assert.ok(Number.isFinite(old.progressMM)&&Number.isFinite(current.progressMM));
              assert.equal(old.effectValue,undefined);
              const target=j?current:old;
              assert.ok(target.recovering);
              if(id==='worstLag')assert.ok(target.progressMM>0);
              else assert.ok(target.speed<0);
              if(j){
                assert.ok(Number.isFinite(current.effectLag)&&Math.abs(current.effectValue)<=1);
                assert.ok(current.effectGain>=0&&current.effectGain<=1.5);
              }
              await save(id+'-'+j+'-'+i);
            }
          }
        }
        const buttons=page.locator('#stages button');
        assert.equal(await buttons.count(),4);
        let previous=0;
        for(let k=0;k<4;k++){
          const button=buttons.nth(k);
          if(await button.isDisabled())continue;
          await button.click();
          const s=await state();
          assert.ok(s.t>=previous&&s.t<=lengths[j]);
          previous=s.t;
          assert.equal(await page.locator('#plot').inputValue(),'frontLoad');
        }
      }
      for(const [id,key] of [['ramp','speed'],['switch','switchGain']]){
        if(await page.locator('#'+id).isVisible()){
          await page.click('#'+id);
          const value=await page.locator('#plot').inputValue();
          assert.ok(value===key||id==='switch'&&value==='frontLoad');
          await save(id+'-'+i);
        }
      }
    }
    if(await page.locator('#event').isVisible()){
      await page.click('#event');
      const event=await state();
      assert.ok(event.t>0&&event.t<=duration);
      await save('event-'+i);
      if(await page.locator('#impactB').isVisible()){
        for(const id of ['impactA','impactB']){
          await page.click('#'+id);
          const impact=await state();
          assert.equal(await page.locator('#plot').inputValue(),'impact');
          assert.ok(impact.t>0&&impact.t<=duration);
          if(id==='impactB')assert.ok(impact.t>=event.t&&impact.t<=event.t+.42);
        }
        await save('impact-'+i);
      }
    }
    if(await page.locator('#closest').isVisible()){
      await page.click('#closest');
      assert.equal(await page.locator('#plot').inputValue(),'gap');
      await save('closest-'+i);
    }
    if(await page.locator('#edgeA').isVisible()){
      for(const [j,id] of ['edgeA','edgeB'].entries()){
        await page.click('#'+id);
        const peak=await state();
        assert.equal(await page.locator('#plot').inputValue(),'edgeN');
        assert.ok(peak.t>=0&&peak.t<=lengths[j]);
      }
      await save('edge-'+i);
      await page.click('#uncertain');
      assert.ok(['errorN','shareRisk'].includes(await page.locator('#plot').inputValue()));
      await save('risk-'+i);
    }
    for(const value of await page.locator('#plot option').evaluateAll(opts=>opts.map(o=>o.value))){
      await page.selectOption('#plot',value);
    }
    await page.click('#a');await page.click('#b');
    assert.equal(await page.locator('#plot').inputValue(),'p');
    await page.selectOption('#plot',initial);
    await page.evaluate(()=>{
      const s=document.getElementById('at');s.value=s.max;s.dispatchEvent(new Event('input'));
    });
    const end=await state();
    for(const [j,f] of end.samples.entries())assert.equal(f.t,lengths[j]);
    assert.equal(await page.locator('#play').innerText(),'重播');
    console.log('End samples',i,end.samples);
    if(flag!=='--frames'||(selected&&!selected.includes(i)))continue;
    const filename=()=>String(n++).padStart(4,'0');
    if(reserve){
      // First pass shows the full climb and both axle loads. Then revisit
      // the same contact window at one-quarter speed with wheel headroom.
      for(const [chart,from,until,rate] of [
        ['frontMean',0,duration,1],
        ['frontRoom',Math.max(0,focus-1.4),Math.min(duration,focus+.55),.25]
      ]){
        console.log('Clip',i,n,'chart',chart);
        await page.selectOption('#plot',chart);
        await page.selectOption('#rate',rate===1?'1':'.25');
        for(let k=0;from+k*rate/fps<until-1e-6;k++)await save(filename(),from+k*rate/fps,rate);
        const still=filename();
        await save(still,until,rate);
        for(let k=1;k<fps;k++)fs.copyFileSync(path.join(dir,still+'.png'),
          path.join(dir,filename()+'.png'),fs.constants.COPYFILE_EXCL);
        console.log(n,'frames at',fps,'fps');
      }
      await page.selectOption('#rate','1');
      continue;
    }
    if(joint){
      // Keep each chart fixed for a complete climb so the horizontal timing
      // of braking, actuation and measured loads can be read at a glance.
      const axes=effect?['speed','progressMM','upwardNs','speed']:
        settled?['speed','frontMean','upwardNs','speed']:phased?['speed','speedError','pitch','speed']:
        margin?['speed','frontWheel','frontGap','speedError']:
        traction?['frontWheel','speed','frontMean','pitchRate']:['frontLoad','frontKnee','frontWheel','speed'];
      const view=initial==='matchedNs'?initial:axes[clip++%axes.length];
      await page.selectOption('#plot',view);
      console.log('Clip',i,n,'chart',view);
    }
    for(let t=0;t<duration;){
      const rate=kind==='jump'?(Math.abs(t-focus)<=.65?.2:1.5):(t>=focus-1.35&&t<=focus+.85?.5:1.25);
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
  if(!local||!dir||(flag&&flag!=='--frames')||(pick&&!/^--cases=\d+(,\d+)*$/.test(pick))){
    throw Error('Expected PAIR.html DIRECTORY [--frames [--cases=0,1,4]]');
  }
  fs.mkdirSync(dir,{recursive:true});
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking']});
  try{
    await verify(await browser.newPage({viewport:{width:1440,height:1050}}));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
