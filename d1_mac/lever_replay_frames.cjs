// Node + Playwright. No network requests or remote meshes are allowed.
// node d1_mac/lever_replay_frames.cjs <D1-Lever.html> <empty directory> [--still]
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
    let index=0,coverScore=-Infinity,filmed=0;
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
    const select=async i=>{
      await p.selectOption('#case',String(i));
      await p.waitForFunction(k=>replay.index===k,i,{timeout:30000});
    };
    for(let i=0;i<count;i++){
      await select(i);
      const run=await p.evaluate(()=>{
        const row=replay.row,[ref,r]=row.tracks;
        const ticks=r.frames.filter((f,i)=>f.stages?.includes('tuck')&&!r.frames[i-1]?.stages?.includes('tuck'));
        const gap=r.frames.slice(0,-1).find(f=>Math.abs(f.phases[0]-f.phases[1])===r.audit.phaseGap);
        const cross=r.frames.filter(f=>f.stages?.includes('tuck')&&Math.abs(f.x-f.railX[0])<.175);
        // Prefer high airborne poses near the first barrier, on a shared clock.
        const rank=f=>f.z-.18*Math.abs(f.x-f.railX[0]);
        const over=cross.sort((a,b)=>rank(b)-rank(a))[0];
        for(const a of row.tracks){
          if(a.wheels.length!==10*(a.frames.length-1)+1||a.wheels.some(w=>w.length!==8||!w.every(Number.isFinite)))
            throw Error('Missing 500 Hz wheel/calf samples');
          for(const f of a.frames){
            if(f.poses.length!==36||f.railX.length!==row.base.boxes.length)
              throw Error('OEM geometry or barrier positions missing');
            if(![f.energy,f.power,f.estX,f.estY,f.estSpeed,f.estPitch,...f.knees].every(Number.isFinite))
              throw Error('Missing sensor estimate or battery trace');
          }
        }
        const [a,b]=row.tracks.map(t=>t.audit.wheels);
        for(const e of r.audit.choices){
          const d=r.actions[e.index][e.key];
          if(row.probe&&!d.pred)continue;
          if(d.pred.length!==10||d.pred.some(p=>p.length!==16||!p.every(Number.isFinite)))
            throw Error('Incomplete Prism candidate table');
          if(d.pred.some(p=>p[11]-d.pred[d.index][11]>1e-6))
            throw Error('Choice is inconsistent with the score log');
        }
        const times=(r.plans||[]).map(d=>(d.tick-1)*.02);
        for(const a of row.tracks){
          if(a.frames.slice(0,-1).some(f=>f.sensor?.length!==24||!f.sensor.every(Number.isFinite)))
            throw Error('Missing feedback channels');
        }
        for(const [i,d] of (r.plans||[]).entries()){
          if(!(row.probe&&!d.pred)&&(d.pred.length!==7||d.pred.some(x=>x.length!==15||!x.every(Number.isFinite))))
            throw Error('Incomplete Span candidate table');
          if(d.pred?.some(x=>x[14]-d.pred[d.index][14]>1e-6))
            throw Error('Span decision differs from logged scores');
          if(r.paths[i]?.length!==24||r.paths[i].some(x=>x.length!==24||!x.every(Number.isFinite)))
            throw Error('Invalid forecast shape');
        }
        if(row.probe){
          const {event,measured}=row.probe;
          if(r.effects.length!==1||r.effects[0].index!==event.index||r.effects[0].tick!==event.tick||
             ref.effects.length!==1||ref.effects[0].index!==0||ref.effects[0].tick!==event.tick||
             !event.index||measured.length!==2||measured.some(a=>a.length!==17))
            throw Error('Missing paired intervention');
        }
        const events=row.probe?[row.probe.event]:r.effects;
        for(const d of events){
          const load=d.stage==='load',n=load?7:3,m=load?17:4,score=load?10:3;
          if(!load&&(d.stage!=='brake'||!Number.isInteger(d.option)||d.option<0||d.option>6))
            throw Error('Invalid approach action');
          if(d.pred.length!==n||d.pred.some(q=>q.length!==m||!q.every(Number.isFinite))||
             d.pred.some(q=>q[score]>d.pred[d.index][score]+1e-6)||d.tick*0.02>r.seconds+1e-6)
            throw Error('Inconsistent action-effect log');
        }
        const loads=events.filter(e=>e.stage==='load').map(e=>(e.tick-1)*.02);
        const braking=events.filter(e=>e.stage==='brake').map(e=>(e.tick-1)*.02);
        const prior=row.prior,priorTime=prior?.diagnosis.hit?.t??(prior?.warning?(prior.warning.tick-1)*.02:
                          prior?.stop?ref.audit.brakeStart:null);
        const transitions=r.audit.transitions.map(w=>[w.lift*.002,w.touch*.002]);
        const brakes=row.tracks.map(t=>t.audit.brakeStart).filter(t=>t!==null).sort((a,b)=>a-b);
        const changed=r.audit.choices.filter(e=>e.key==='decision'&&r.actions[e.index][e.key].index!==0);
        const firstChoice=r.audit.choices[0]?.t,secondChoice=r.audit.choices[1]?.t;
        const land=[a,b].flatMap(w=>w.landings.map(e=>e.step*.002)).sort((x,y)=>x-y)[0];
        const calf=Math.min(...a.minMm.slice(4))<=Math.min(...b.minMm.slice(4))?a:b;
        const closest=Math.min(...a.minMm.slice(2,4))<=Math.min(...b.minMm.slice(2,4))?a:b;
        const hits=[a,b].map(w=>w.firstContact).filter(Boolean).map(h=>h.step*.002);
        const hit=hits.length?Math.min(...hits):null;
        return {key:row.name,film:row.film,probe:Boolean(row.probe),loads,braking,priorTime,warnings:r.audit.warnings?.length||0,archive:row.split==='archive',closest:closest.rearStep*.002,
                ref:ref.policy,policy:r.policy,total:replay.total,hit,land,firstChoice,secondChoice,
                calf:calf.calfStep*.002,plan:times[0],brake:brakes[0],
                transition:transitions[0]?.[0],transitions:transitions,
                score:6*Number(ref.policy==='span')+3*Number(r.fast)+2*Number(ref.fast)+Number(Boolean(changed.length))+
                    Number(r.audit.differentStageTicks>0)+2*Number(Boolean(over))+3*Number(row.split!=='archive')+
                    (over?rank(over)+ref.frames.find(f=>f.t===over.t)?.z||0:0),
                firstTuck:ticks[0]?.t,states:[ref.state,r.state],gap:r.audit.phaseGap&&gap.t,
                focus:over?.t??ticks[0]?.t??closest.rearStep*.002};
      });
      assert.equal(run.policy,run.probe?'probeAction':'lever');
      assert.notEqual(run.ref,run.policy);
      assert(run.total>0&&run.focus>=0&&run.focus<=run.total);
      assert(/^[a-zA-Z0-9_-]+$/.test(run.key));
      assert.equal(await p.locator('#contrast tbody tr').count(),run.probe?8:0);
      assert.equal(await p.locator('#warningTable tbody button').count(),run.warnings);
      if(run.warnings){
        await p.locator('#warningTable tbody button').first().evaluate(b=>b.click());
        assert.equal(await p.locator('#effectTable tbody tr').count(),7);
      }
      for(const [id,ts,n] of [['#effect',run.loads,7],['#braking',run.braking,3]]){
        if(!ts.length){assert(await p.isDisabled(id));continue}
        await p.evaluate(()=>replay.seek(0));
        for(const t of ts){
          await p.locator(id).evaluate(b=>b.click());
          assert(Math.abs(await p.evaluate(()=>replay.time)-t)<1e-9);
          assert.equal(await p.locator('#effectTable tbody tr').count(),n);
          assert.equal(await p.locator('#effectTable tbody tr.active').count(),1);
        }
      }
      for(const [id,time] of [['#priorCue',run.priorTime],['#peak',run.gap],['#jump',run.firstTuck],['#contact',run.hit],['#calf',run.calf],['#landing',run.land],['#transition',run.transition],['#brake',run.brake],['#decision',run.firstChoice]]){
        await p.evaluate(()=>replay.seek(0));
        if(time!==undefined&&time!==null&&(id!=='#peak'||time>0)){
          await p.locator(id).evaluate(b=>b.click());
          assert(Math.abs(await p.evaluate(()=>replay.time)-time)<1.e-9);
        }else assert(await p.isDisabled(id));
      }
      if(!run.probe&&run.firstChoice!==undefined){
        assert.equal(await p.locator('#choices tbody tr').count(),10);
        assert.equal(await p.locator('#choices tbody tr.active').count(),1);
        if(run.secondChoice!==undefined){
          await p.click('#decision');
          assert(Math.abs(await p.evaluate(()=>replay.time)-run.secondChoice)<1.e-9);
          assert.equal(await p.locator('#choices tbody tr').count(),10);
        }
      }
      await p.evaluate(()=>replay.seek(0));
      if(run.plan!==undefined){
        await p.click('#plan');
        assert(Math.abs(await p.evaluate(()=>replay.time)-run.plan)<1.e-9);
        assert.equal(await p.locator('#options tbody tr').count(),run.probe?0:7);
        assert.equal(await p.locator('#options tbody tr.active').count(),run.probe?0:1);
        assert.equal(await p.locator('#path tbody tr').count(),24);
      }else assert(await p.isDisabled('#plan'));
      await p.click('#closest');
      assert(Math.abs(await p.evaluate(()=>replay.time)-run.closest)<1.e-9);
      if(!run.film)continue;
      filmed++;
      await p.selectOption('#view','side');
      for(const view of ['calves','feet','energy','effect','forecast']){
        await p.selectOption('#pair',view);
        await frame(run.total);
      }
      if(i===0){
        for(let k=0;k<24;k++)await p.selectOption('#firstChannel',String(k));
        await p.selectOption('#firstChannel','6');
        await p.selectOption('#secondChannel','23');
        await p.selectOption('#secondChannel','1');
      }
      await p.selectOption('#pair','knees');
      await frame(run.focus);
      await p.selectOption('#pair','imu');
      await frame(run.total);
      await p.selectOption('#pair','travel');
      await frame(run.total);
      await p.selectOption('#pair','clearance');
      await p.selectOption('#rate','1');
      const still=await frame(run.focus);
      assert.ok(still.length>100000);
      fs.writeFileSync(path.join(out,run.key+'.png'),still);
      if(run.score>coverScore){
        coverScore=run.score;
        fs.writeFileSync(path.join(out,'cover.png'),still);
        console.log('COVER',run.key,run.focus);
      }
      if(process.argv.includes('--still'))continue;
      // Keep the full route and a shared clock. At intervention time
      // compare counterfactual estimates, then inspect the physical result.
      const event=run.archive?run.transitions.at(-1):run.transitions[0];
      const windows=[];
      if(event)windows.push([event[0],event[1]+1.05,i<2||run.archive?1:2,'forecast']);
      if(run.brake!==undefined)windows.push([run.brake-.26,run.brake+.48,1,'effect']);
      const primary=run.archive?run.loads.findLast(t=>t<run.priorTime):run.loads[0];
      if(primary!==undefined)windows.push([primary,primary+1.15,1,'effect']);
      if(run.probe)windows.push([primary,run.total,1,'effect']);
      if(run.hit!==null)windows.push([run.hit-.28,run.hit+.18,.25,'detail']);
      const times=[...new Set([0,...windows.flatMap(w=>w.slice(0,2)).filter(v=>v>0&&v<run.total),run.total])].sort((a,b)=>a-b);
      if(run.archive)await p.selectOption('#view','rear');
      for(let j=0;j<times.length-1;j++){
        const a=times[j],b=times[j+1],t=(a+b)/2;
        const w=windows.findLast(v=>v[0]<=t&&v[1]>=t);
        const rate=w?.[2]??2,mode=w?.[3]??(i===5?'energy':'clearance');
        await p.selectOption('#pair',mode);
        await p.selectOption('#rate',rate===.25?'.25':String(rate));
        for(let n=0;a+n*rate/fps<b-1.e-7;n++)save(await frame(a+n*rate/fps));
      }
      save(await frame(run.total),fps);
      console.log(run.key,run.ref,run.states,index);
    }
    await p.selectOption('#view','top');
    await p.selectOption('#view','follow');
    await p.selectOption('#view','cockpit');
    await p.selectOption('#view','side');
    for(const key of await p.locator('#group option:enabled').evaluateAll(opts=>opts.map(o=>o.value))){
      await p.selectOption('#group',key);
      await p.waitForFunction(()=>replay.index>=0);
      assert.equal(await p.evaluate(k=>k==='all'||replay.row.split===k||Boolean(replay.row.prior?.[k])||
          (k==='warningMiss'&&replay.row.tracks[1].audit.warnings.some(w=>w.lower>=.020&&w.actual<.020)),key),true);
    }
    await p.selectOption('#group','all');
    await p.waitForFunction(()=>replay.index===0);
    await p.click('#play');
    await p.waitForFunction(()=>replay.time>.10);
    await p.click('#play');
    await p.click('#start');
    assert.equal(await p.evaluate(()=>replay.time),0);
    assert.deepEqual(errors,[]);
    console.log('FILM',filmed);
    console.log('PASS',count,'pairs',index,'frames',fps,'fps');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
