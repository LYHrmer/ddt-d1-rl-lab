// Node + Playwright. No network requests or remote meshes are allowed.
// node d1_mac/cedar_replay_frames.cjs <D1-Cedar.html> <empty directory> [--still]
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
        const times=timesFor(ref);
        if(r.plans.length||!r.continuous)throw Error('Right controller differs from Cedar');
        for(const a of row.tracks){
          if(a.frames.slice(0,-1).some(f=>f.sensor?.length!==24||!f.sensor.every(Number.isFinite)))
            throw Error('Missing feedback channels');
        }
        for(const [i,d] of (ref.plans||[]).entries()){
          if(d.pred&&(d.pred.length!==7||d.pred.some(x=>x.length!==15||!x.every(Number.isFinite))))
            throw Error('Incomplete Span candidate table');
          if(d.pred?.some(x=>x[14]-d.pred[d.index][14]>1e-6))
            throw Error('Span decision differs from logged scores');
          if(ref.paths[i]&&(ref.paths[i].length!==24||ref.paths[i].some(x=>x.length!==24||!x.every(Number.isFinite))))
            throw Error('Invalid forecast shape');
        }
        if(row.probe){
          const tick=row.probe.event.tick;
          for(let i=0;i<tick;i++){
            const f=r.frames[i],g=ref.frames[i];
            if(JSON.stringify(i===tick-1?f.sensor:f)!==JSON.stringify(i===tick-1?g.sensor:g))
              throw Error('Mismatch before intervention at '+i);
          }
        }
        const events=signals(r)||[];
        for(const [i,d] of events.entries()){
          if(!phases[d.stage]||!(d.gate>=0&&Number.isFinite(d.gate))||
             d.u.length!==fields.length||!d.u.every(Number.isFinite)||
             d.tick!==i+1||d.tick*.02>r.seconds+1e-6||
             d.q.length!==2||d.raw.length!==fields.length||!d.raw.every(Number.isFinite)||
             d.limited!==d.u.filter((x,k)=>Math.abs(d.raw[k]-x)>1.e-5).length)
            throw Error('Invalid controller record at step '+d.tick);
        }
        if(events.length+1!==r.frames.length)throw Error('Missing 50 Hz event');
        for(const a of row.tracks){
          const n=a.frames.length-1,s=a.audit.servo;
          if(n!==s.issued||n*5!==s.pulses)throw Error('Motor count');
          const counts=new Array(16).fill(0);
          for(const [i,f] of a.frames.slice(0,-1).entries()){
            const m=f.servo;
            for(const arr of [m.peak,m.target,...(a.continuous?[m.base,...(i?[m.delta]:[])]:[])]){
              if(arr.length!==16||!arr.every(Number.isFinite))throw Error('Missing torque or target');
            }
            for(let j=0;j<16;j++){
              if(m.peak[j]>s.limit[j]+1.e-6||Math.abs(m.target[j])>s.scale[j]+1.e-6)
                throw Error('Motor limit exceeded');
              counts[j]+=saturation(m,j);
            }
          }
          if(counts.some((v,j)=>v!==s.saturated[j]))throw Error('Servo totals');
        }
        const loads=eventTimes(r,'load'),braking=eventTimes(r,'brake'),active=eventTimes(r,'act'),recovery=eventTimes(r,'recover');
        const prior=row.prior,priorTime=prior?.diagnosis.hit?.t??(prior?.fall?prior.diagnosis.peak.t:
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
        return {key:row.name,film:row.film,probe:Boolean(row.probe),loads,braking,priorTime,branch:row.probe?stampAction(row.probe.event):null,active,recovery,archive:row.split==='archive',closest:closest.rearStep*.002,
                ref:ref.policy,policy:r.policy,total:replay.total,hit,land,firstChoice,secondChoice,firstPred:Boolean(r.actions[0]?.decision?.pred),planPred:Boolean(ref.plans?.find((_,j)=>Boolean(ref.paths[j]))?.pred),
                calf:calf.calfStep*.002,plan:times[0],brake:brakes[0],
                transition:transitions[0]?.[0],transitions:transitions,
                score:6*Number(ref.policy==='pivot')+3*Number(r.fast)+2*Number(ref.fast)+Number(Boolean(changed.length))+
                    Number(r.audit.differentStageTicks>0)+2*Number(Boolean(over))+3*Number(row.split!=='archive')+
                    (over?rank(over)+ref.frames.find(f=>f.t===over.t)?.z||0:0),
                firstTuck:ticks[0]?.t,states:[ref.state,r.state],gap:r.audit.phaseGap&&gap.t,
                focus:over?.t??ticks[0]?.t??closest.rearStep*.002};
      });
      assert.equal(run.policy,run.probe?'probeAction':'cedar');
      assert.notEqual(run.ref,run.policy);
      assert(run.total>0&&run.focus>=0&&run.focus<=run.total);
      assert(/^[a-zA-Z0-9_-]+$/.test(run.key));
      await p.evaluate(()=>{
        const row=replay.row,r=row.tracks[1],events=signals(r)||[],buttons=$('effectTable').querySelectorAll('tbody button');
        const check=(v,msg)=>{if(!v)throw Error(row.name+' / '+msg)};
        const close=t=>Math.abs(replay.time-t)<1e-9;
        check(Boolean($('contrast').querySelectorAll('tbody tr').length)===Boolean(row.probe),'comparison table');
        check(Boolean($('incident').querySelectorAll('tbody button').length)===Boolean(row.prior),'incident table');
        if(row.prior){
          const b=$('incident').querySelector('tbody button');b.click();check(close(+b.textContent),'incident link');
        }
        const stops=$('stopping').querySelectorAll('tbody button');
        check(stops.length===r.frames.filter(f=>f.mode==='brake').length,'brake log count');
        if(stops.length){
          stops[stops.length-1].click();
          check(close(r.seconds-.02),'last brake link');
        }
        const flights=row.tracks.flatMap(r=>r.audit.flight||[]);
        check($('flightTable').querySelectorAll('tbody tr').length===flights.length,'flight rows');
        const labels=$('flightTable').querySelectorAll('tbody button');
        check(labels.length===flights.length+flights.filter(Boolean).length,'flight link count');
        if(labels.length){
          const b=labels[labels.length-1];b.click();check(close(+b.textContent),'flight link');
        }
        const axes=$('motorAxes').querySelectorAll('tbody button');
        check(axes.length===32,'motor table');
        axes[21].click();
        check($('pair').value==='drive'&&+$('motor').value===10,'motor selector');
        check($('motorAxes').querySelectorAll('tbody tr.active').length===2,'motor pair');
        check(buttons.length===events.length,'event count');
        for(const [i,b] of buttons.entries())
          check(closeButton(b,events[i]),'event time at '+i);
        function closeButton(b,d){return Math.abs(+b.textContent-stampAction(d))<1e-9}
        for(const [id,key] of [['effect','load'],['braking','brake'],['act','act'],['keep','keep'],['recovery','recover'],['flip','flip'],['limited','limited'],['slow','slow']]){
          const ts=effectTimes(key),b=$(id);
          check(b.disabled===!ts.length,id+' status');
          if(!ts.length)continue;
          replay.seek(0);
          b.click();
          check(close(ts.find(t=>t>.001)??ts[0]),id+' link');
          check($('effectTable').querySelectorAll('tbody tr.active').length===events.filter(e=>close(stampAction(e))).length,id+' selected');
        }
        if(events.length){
          buttons[buttons.length-1].click();
          check(close(stampAction(events.at(-1))),'last action link');
          check(buttons[buttons.length-1].closest('tr').classList.contains('active'),'last row selected');
        }
        check(!/\b(undefined|NaN)\b/.test(document.body.innerText),'missing labels');
      });
      for(const [id,time] of [['#priorCue',run.priorTime],['#peak',run.gap],['#jump',run.firstTuck],['#contact',run.hit],['#calf',run.calf],['#landing',run.land],['#transition',run.transition],['#brake',run.brake],['#decision',run.firstChoice]]){
        await p.evaluate(()=>replay.seek(0));
        if(time!==undefined&&time!==null&&(id!=='#peak'||time>0)){
          await p.locator(id).evaluate(b=>b.click());
          assert(Math.abs(await p.evaluate(()=>replay.time)-time)<1.e-9);
        }else assert(await p.isDisabled(id));
      }
      if(run.firstChoice!==undefined&&run.firstPred){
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
        assert.equal(await p.locator('#options tbody tr').count(),run.planPred?7:0);
        assert.equal(await p.locator('#options tbody tr.active').count(),run.planPred?1:0);
        assert.equal(await p.locator('#path tbody tr').count(),24);
      }else assert(await p.isDisabled('#plan'));
      await p.click('#closest');
      assert(Math.abs(await p.evaluate(()=>replay.time)-run.closest)<1.e-9);
      if(!run.film)continue;
      filmed++;
      await p.selectOption('#view','side');
      for(const view of ['calves','feet','energy','effect','drive',...(run.plan!==undefined?['forecast']:[])]){
        await p.selectOption('#pair',view);
        await frame(run.total);
      }
      if(i===0){
        await p.selectOption('#pair','drive');
        for(let k=0;k<16;k++)await p.selectOption('#motor',String(k));
        await p.selectOption('#motor','10');
      }
      if(i===0&&run.plan!==undefined){
        await p.selectOption('#pair','forecast');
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
      if(process.argv.includes('--still')){
        await p.selectOption('#pair','drive');
        fs.writeFileSync(path.join(out,run.key+'-drive.png'),await frame(run.focus));
        await p.selectOption('#pair','effect');
        fs.writeFileSync(path.join(out,run.key+'-motion.png'),await frame(run.focus));
        if(run.brake!==undefined)
          fs.writeFileSync(path.join(out,run.key+'-brake.png'),await frame(run.brake+.22));
        continue;
      }
      // A shared clock from t=0 to the later of the two final poses.
      // Slow down around interventions, first contact and historical failures.
      const windows=[];
      const nearest=xs=>run.archive?xs.findLast(t=>t<run.priorTime):xs[0];
      const transition=run.archive?run.transitions.at(-1):run.transitions[0];
      if(transition&&i%3===0)windows.push([transition[0],transition[1]+.70,1,'drive']);
      const action=nearest(run.loads)??nearest(run.recovery)??nearest(run.active);
      if(action!==undefined)windows.push([action-.12,action+1.20,1,'effect']);
      if(action!==undefined&&['additive','frozen_gate'].includes(run.ref))
        windows.push([action+.10,action+1.20,.5,'drive']);
      if(run.brake!==undefined)windows.push([run.brake-.26,run.brake+1.38,1,'effect']);
      if(run.probe)windows.push([run.branch-.08,run.total,1,'effect']);
      if(run.brake!==undefined&&run.key.includes('pair_stop'))windows.push([run.brake+1.38,run.total,2,'effect']);
      if(run.archive&&run.states.includes('fallen'))windows.push([run.priorTime-.62,run.priorTime+.18,.25,'imu']);
      if(run.hit!==null)windows.push([run.hit-.28,run.hit+.18,.25,'detail']);
      const times=[...new Set([0,...windows.flatMap(w=>w.slice(0,2)).filter(v=>v>0&&v<run.total),run.total])].sort((a,b)=>a-b);
      if(run.archive&&run.states.includes('collision'))await p.selectOption('#view','rear');
      for(let j=0;j<times.length-1;j++){
        const a=times[j],b=times[j+1],t=(a+b)/2;
        const w=windows.findLast(v=>v[0]<=t&&v[1]>=t);
        const rate=w?.[2]??2,mode=w?.[3]??(run.states.every(s=>s==='finish')&&i%2?'energy':'clearance');
        await p.selectOption('#pair',mode);
        await p.selectOption('#rate',rate===.25?'.25':rate===.5?'.5':String(rate));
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
      assert.equal(await p.evaluate(k=>k==='all'||replay.row.split===k||Boolean(replay.row.prior?.[k]),key),true);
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
