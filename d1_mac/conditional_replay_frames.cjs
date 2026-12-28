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
  const save=async(name,t=null,rate=null,note=null)=>{
    const png=await page.evaluate(([v,r,caption])=>{
      if(v!==null)replay.draw(v,r);
      const source=document.querySelector('#screen');
      if(!caption)return source.toDataURL('image/png').split(',')[1];
      const canvas=source.cloneNode(),ctx=canvas.getContext('2d');
      ctx.drawImage(source,0,0);
      ctx.fillStyle='#0a151e';ctx.fillRect(0,source.height-47,1440,47);
      ctx.fillStyle='#70f2cf';ctx.font='600 22px -apple-system,"PingFang SC",sans-serif';
      ctx.fillText(caption,24,source.height-17,1392);
      return canvas.toDataURL('image/png').split(',')[1];
    },[t,rate,note]);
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
    const multi=await page.locator('#horizon').isVisible();
    const blend=await page.locator('#shift').isVisible();
    const chain=await page.locator('#forecast').isVisible();
    const delta=await page.locator('#uncertain').isVisible();
    if(await page.locator('#intervene').isVisible()){
      await page.click('#intervene');
      const s=await state(),tick=await page.evaluate(()=>replay.intervention);
      assert.equal(s.t,s.focus);assert.ok(Math.abs((tick+1)*.02-s.t)<1e-7);
      const [left,right]=s.frames;
      assert.equal(left.speed,right.speed);assert.equal(left.frontTorque,right.frontTorque);
      assert.notDeepEqual(left.deltaAction,right.deltaAction);
      assert.match(await page.textContent('#note'),/交还 Delta/);
      await save(label+'-branch');
      await page.keyboard.press('ArrowLeft');
      const [a,b]=(await state()).frames;
      assert.deepEqual(a,b);
      await page.click('#atEnd');
      assert.equal((await state()).t,s.seconds);
      await page.click('#intervene');
      assert.equal(await page.evaluate(()=>replay.intervention),null);
      assert.deepEqual((await state()).lengths,lengths);
    }
    if(blend||chain){
      assert.equal(await page.locator('#impulses tr').count(),2);
      assert.equal(await page.locator('#impulses td').count(),14);
      assert.equal(await page.locator('#impulses').evaluate(e=>/NaN|undefined/.test(e.textContent)),false);
    }
    let highlight=null,transfer=false,uncertain=false;
    if(delta){
      const prior=page.locator('#previousDecision');
      const times=await prior.evaluate(s=>Array.from(s.options,o=>o.value).slice(1));
      for(const [k,t] of times.entries()){
        await prior.selectOption(t);
        const left=(await state()).frames[0],win=await page.evaluate(()=>replay.previousWindow);
        assert.equal(left.t,+t);assert.equal(left.decisionNumber,k+1);
        assert.equal(win.prediction,left.prediction);
        assert.ok(Math.abs(win.decisionTime+.02-left.t)<1e-6);
        assert.equal(left.tractionStd,undefined);assert.equal(left.deltaAction,undefined);
        assert.match(await page.textContent('#selectedScores'),/三步估值/);
        await page.click('#atForecast');
        assert.equal((await state()).t,win.windowEnd);
      }
    }
    if(multi&&await page.locator('#decision').isEnabled()){
      const menu=page.locator('#decision');
      const options=await menu.evaluate(s=>Array.from(s.options,o=>o.value).slice(1));
      const gaps=[],shifts=[],errorsPerWindow=[],deviations=[];
      const fixed=await page.evaluate(()=>replay.fixedWeights);
      for(const [k,t] of options.entries()){
        await menu.selectOption(t);
        const r=await state(),left=r.frames[0],right=r.frames[1];
        assert.equal(r.t,+t);
        assert.equal(right.t,+t);
        assert.equal(right.decisionNumber,k+1);
        if(chain){
          const forecast=await page.evaluate(()=>replay.window);
          assert.ok(Math.abs(forecast.decisionTime+.02-right.t)<1e-6);
          assert.equal(forecast.chainAction,right.chainAction);
          assert.equal(forecast.prediction,right.prediction);
          assert.ok(Number.isFinite(forecast.realized)&&forecast.realized>=0);
          assert.ok(forecast.ticks>=1&&forecast.ticks<=10);
          if(delta){
            for(const f of [left,right]){
              assert.ok(Number.isFinite(f.frontRate)&&Number.isFinite(f.rearRate));
              assert.ok(f.frontNs>=0&&f.rearNs>=0);
            }
            assert.equal(left.mode==null,left.chainAction==null);
            assert.deepEqual(right.deltaAction,forecast.deltaAction);
            assert.equal(right.deltaAction.length,3);
            assert.equal(right.tractionStd,forecast.tractionStd);
            assert.ok(Number.isFinite(right.tractionStd)&&right.tractionStd>=0);
            assert.match(await page.textContent('#selectedScores'),/相对 A0 的估计增益.*±/);
            deviations.push(right.tractionStd);
          }else assert.equal(left.chainAction,undefined);
          assert.equal(right.ratePair.length,2);
          for(const f of [left,right]){
            assert.ok(Number.isFinite(f.frontTorque)&&Number.isFinite(f.rearTorque));
            assert.ok(f.positiveShare==null||f.positiveShare>=0&&f.positiveShare<=1);
          }
          errorsPerWindow.push(forecast.ticks===10?Math.abs(forecast.prediction-forecast.realized):-1);
          await page.click('#atForecast');
          assert.equal((await state()).t,forecast.windowEnd);
        }else if(blend){
          if(left.mode!=null)assert.deepEqual(left.blend,fixed);
          assert.equal(left.tractionValues,undefined);
          assert.equal(right.blend.length,3);
          assert.ok(right.blend.every(v=>Number.isFinite(v)&&v>=0&&v<=1));
          assert.ok(Math.abs(right.blend.reduce((a,v)=>a+v,0)-1)<1e-7);
          assert.equal(right.tractionValues.length,2);
          assert.ok(right.tractionValues.every(v=>Number.isFinite(v)&&Math.abs(v)<=1));
          for(const f of [left,right])assert.ok(Number.isFinite(f.frontTraction)&&Number.isFinite(f.rearTraction));
          shifts.push(right.blend.reduce((s,v,j)=>s+Math.abs(v-fixed[j]),0));
        }else assert.equal(left.horizons,undefined);
        assert.equal(right.horizons.length,3);
        assert.ok(right.horizons.every(v=>Number.isFinite(v)&&Math.abs(v)<=1));
        gaps.push(Math.max(...right.horizons)-Math.min(...right.horizons));
      }
      const valid=chain&&Math.max(...errorsPerWindow)>=0,values=chain?errorsPerWindow:gaps;
      const where=+options[values.indexOf(Math.max(...values))];
      if(chain&&!valid)await menu.selectOption(String(where));
      else await page.click(chain?'#forecast':'#spread');
      assert.equal((await state()).t,where);
      await save(label+(chain?'-forecast':'-horizons'));
      if(name==='blind-L33')highlight=where;
      for(const [key,target] of [['atShort',where-.02+.4],['atMiddle',where-.02+1.2],['atEnd',seconds],['atChoice',where]]){
        await page.click('#'+key);
        assert.ok(Math.abs((await state()).t-Math.min(seconds,target))<1e-6);
      }
      if(blend){
        await page.click('#shift');
        const at=+options[shifts.indexOf(Math.max(...shifts))];
        assert.equal((await state()).t,at);
        assert.match(await page.textContent('#selectedScores'),/牵引估值/);
        await save(label+'-weights');
        await page.selectOption('#plot','weights');
        await save(label+'-bands');
        await page.selectOption('#plot','traction');
        if(i<2)highlight=at;
      }
      if(chain){
        if(i<2&&valid)highlight=where;
        if(delta){
          await page.click('#uncertain');
          const largest=+options[deviations.indexOf(Math.max(...deviations))];
          assert.equal((await state()).t,largest);
          await save(label+'-uncertainty');
          if(i===0){highlight=largest;uncertain=true}
        }
        if(await page.locator('#transfer').isEnabled()){
          await page.click('#transfer');
          const r=await state(),f=r.frames[1];
          assert.ok(f.transferred>0&&f.delayedShare!=null);
          await page.selectOption('#plot','torque');
          await save(label+'-torque');
          if(i===1&&!delta){highlight=r.t;transfer=true}
        }
      }
    }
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
        const key=delta?['traction','traction','propulsion','angular','torque','edge'][i%6]:
          chain?(transfer?'torque':'traction'):blend?'traction':multi?['traction','speed','wheel','edge'][i%4]:
          mode==='compare'?'pitch':mode==='chosen'?'wheel':short||i===0?'traction':i===2?'speed':i===3?'wheel':'edge';
        await page.selectOption('#plot',key);
        const end=(await state()).seconds;
        for(let t=0;t<end;t+=pace(t)/fps){
          if(highlight!==null&&t>=highlight){
            console.log(uncertain?'Maximum uncertainty at frame':chain?(transfer?'Maximum transfer at frame':'Maximum prediction error at frame'):
              blend?'Maximum weight shift at frame':'Maximum horizon spread at frame',frame,highlight);
            const still=next(),at=(highlight-.02).toFixed(2);
            await save(still,highlight,null,uncertain?
              '本轮前轴预测不确定性最大    /    '+at+' s 决策    /    ± 为一倍标准差，两侧的蓝色区间分别对应该侧的预测时段':chain?(transfer?
              '单拍扭矩转移量最大    /    '+highlight.toFixed(2)+' s 周期结束    /    到达控制器的分配目标来自上一拍，实测值受电机上限和制动约束':
              '完整窗口中前轴冲量预测误差最大    /    '+at+' s 决策    /    蓝色区域为随后 200 ms，仿真实现值取自这个时段的接触记录'):blend?
              '本轮权重与上轮固定值差异最大的一次决策    /    '+at+' s    /    牵引估值表示相对偏好，下方曲线为接触力的前向切向分量':
              '本轮估值分差最大的一次决策    /    '+at+' s 做出选择，画面为该拍末帧    /    估值表示相对偏好，不能当作成功概率');
            for(let k=1;k<fps*2.5;k++)fs.copyFileSync(path.join(dir,still+'.png'),path.join(dir,next()+'.png'));
            highlight=null;
          }
          await save(next(),t,pace(t));
        }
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
