// node d1_mac/test_sail_ui.cjs SITE OUT [OFFLINE_HTML]
// Supply the pinned local vendor files through Playwright, never through Pages.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
const flags=['cedar','pivot','lever','span','prism','vault','keel','axis','flux','pulse','reef','tack'];
const [site,out,offline]=process.argv.slice(2).filter(x=>!flags.some(k=>x==='--'+k));
const policy=flags.find(k=>process.argv.includes('--'+k))||'sail';
const advanced=['keel','vault','prism','span','lever','pivot','cedar'].includes(policy);
const railsMode=policy==='flux'||policy==='axis'||advanced;
(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true,
    args:['--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await browser.newPage({viewport:{width:1440,height:1020}});
    const errors=[],requests=[];
    const url=offline?pathToFileURL(offline).href:'https://localhost/'+policy+'.html';
    p.on('pageerror',e=>{errors.push(e.message);console.log(e.message.slice(0,140))});
    let warm=false,segments=0,corrupt=0,interrupted=0;
    await p.route(/^https?:/,async route=>{
      const href=route.request().url();
      if(!offline&&href===url)return route.fulfill({path:path.join(site,policy+'.html'),contentType:'text/html'});
      const file=path.basename(href);
      requests.push(file);
      if(warm||offline||!/(robot\.xml|\.STL)$/.test(file)){
        errors.push(href);
        return route.abort();
      }
      const headers={'Access-Control-Allow-Origin':'*'};
      const range=route.request().headers().range;
      // Interrupt transfers on both transports for Pivot and Cedar.
      // the cockpit must visibly wait, then remount without user intervention.
      if((policy==='pivot'||policy==='cedar')&&file==='R_hip.STL'&&interrupted<7){
        interrupted++;
        return route.abort();
      }
      if(range&&file!=='docking_Link.STL'){
        const [,lo,hi]=range.match(/^bytes=(\d+)-(\d+)$/);
        const mesh=fs.readFileSync(path.join('.d1-mjcf','meshes',file));
        const body=mesh.subarray(Number(lo),Number(hi)+1);
        if(file==='base_link.STL'&&Number(lo)>0&&!corrupt){body[0]^=1;corrupt++}
        segments++;
        headers['Content-Range']='bytes '+lo+'-'+hi+'/'+mesh.length;
        return route.fulfill({body,headers,status:206});
      }
      if(href.includes('raw.githubusercontent.com')){
        if(file==='robot.xml')return route.abort();
        if(file==='base_link.STL')return route.fulfill({body:'invalid STL',headers});
      }
      return route.fulfill({path:path.join('.d1-mjcf',file==='robot.xml'?'':'meshes',file),headers});
    });
    const ready=()=>p.waitForFunction(()=>typeof packet!=='undefined'&&packet?.status==='ready'&&
      document.querySelector('#modelDetail')?.dataset.model==='oem',null,{timeout:70000});
    await p.goto(url,{timeout:120000});
    if(!offline&&(policy==='pivot'||policy==='cedar')){
      await p.waitForFunction(()=>document.querySelector('#modelDetail')?.dataset.model==='failed',null,{timeout:70000});
      assert.equal(interrupted,7);
      assert.equal(await p.evaluate(()=>packet?.t),0);
      assert.equal(await p.getAttribute('#modelDetail','data-mounts'),null);
    }
    await ready();
    if(!offline&&(policy==='pivot'||policy==='cedar')){
      await p.waitForFunction(()=>!document.querySelector('#runLocal').disabled);
      console.log('OEM recovered automatically, interrupted requests',interrupted);
    }
    assert.equal(await p.getAttribute('#modelDetail','data-mounts'),'22');
    assert.equal(await p.inputValue('#challenge'),policy);
    console.log('OEM',await p.getAttribute('#modelDetail','data-mounts'),requests);
    if(!offline){
      assert.equal(new Set(requests).size,12);
      assert.ok(requests.length>=14);
      assert.ok(segments>80);
      assert.equal(corrupt,1);
      console.log('verified range requests',segments,'corrupted',corrupt);
      warm=true;
      await p.reload();await ready();
      console.log('verified warm cache without upstream');
    }
    await p.click('#side');
    await p.screenshot({path:path.join(out,offline?'offline.png':'cold.png')});
    if(railsMode){
      await p.evaluate(()=>{
        window.trajectory=[];
        const sample=()=>{
          const r=typeof packet==='undefined'?null:packet;
          if(r?.flux&&(!trajectory.length||r.t>trajectory.at(-1).t)){
            trajectory.push({t:r.t,rail:r.boxes.map(b=>b.x),n:r.orbitActions.length,stage:r.flux.stage,
              updates:r.flux.updates,velocity:r.flux.velocity,range:r.flux.range,axis:r.axis,keel:r.keel,vault:r.vault,prism:r.prism,span:r.span?.plans.at(-1),lever:r.lever?.effects.at(-1),pivot:r.pivot?.effects.at(-1),cedar:r.cedar?.effects.at(-1)});
          }
          requestAnimationFrame(sample);
        };
        sample();
      });
    }
    await p.click('#runLocal');
    await p.waitForFunction(()=>packet?.orbitActions?.length>=1);
    if(railsMode){
      await p.waitForFunction(()=>packet?.flux?.stage==='tuck'&&packet.flux.phase>=24&&packet.flux.updates>0&&
        document.querySelector('#pilotV').textContent==='2.10'&&
        document.querySelector('#senseMode').textContent.includes('收腿')&&
        document.querySelector('#fluxSpeed').textContent.includes('m/s'));
      const a=await p.evaluate(()=>packet.flux);
      assert.ok(a.rates.every(Number.isFinite)&&a.com.every(Number.isFinite)&&a.tracked);
      console.log(policy,a);
      await p.screenshot({path:path.join(out,offline?'offline-action.png':'cold-action.png')});
    }
    if(policy==='pulse'){
      const data=await p.evaluate(()=>[packet.pulse,packet.speed,packet.t]);
      console.log('Pulse',data);
      await p.waitForFunction(()=>document.querySelector('#senseMode').textContent.includes('跳越')&&
        document.querySelector('#pilotV').textContent==='2.10'&&
        document.querySelector('footer span').textContent.includes('2.10'));
      assert.ok(data[0].rates.every(Number.isFinite)&&data[0].com.every(Number.isFinite));
      await p.screenshot({path:path.join(out,offline?'offline-action.png':'cold-action.png')});
    }
    if(policy==='reef'||policy==='tack'){
      if(policy==='tack')await p.waitForFunction(()=>packet.reefPlan?.brake>0,null,{timeout:85000});
      const choice=await p.evaluate(()=>packet.reefPlan);
      console.log('joint action',choice);
      assert.ok(choice&&choice.a>0&&choice.gate>0&&choice.v>0);
      await p.screenshot({path:path.join(out,offline?'offline-action.png':'cold-action.png')});
    }
    console.log('first action',await p.evaluate(()=>packet.orbitActions));
    await p.waitForFunction(()=>['finish','collision','fallen','veto','offset','stall','timeout'].includes(packet?.status)||packet?.t>83,null,{timeout:340000});
    const r=await p.evaluate(()=>[packet.status,packet.t,packet.orbitActions,packet.y]);
    console.log(r);
    assert.equal(r[0],'finish');
    assert.equal(r[2].length,railsMode?3:4);
    if(railsMode){
      const data=await p.evaluate(()=>window.trajectory);
      const {rails}=JSON.parse(fs.readFileSync(path.join(site,'controller.json'),'utf8'))[policy+'Terrain'];
      assert.equal(rails.length,3);
      if(policy==='axis'||advanced){
        assert.ok(data.every(a=>a.axis?.samples===Math.round(500*a.t)+100));
        assert.ok(data.some(a=>Math.abs(a.axis.axles[0]-a.axis.axles[1])>1e-5));
        assert.ok(data.every(a=>a.axis.travel.every(Number.isFinite)));
        assert.ok((await p.textContent('#senseMode')).includes(policy[0].toUpperCase()+policy.slice(1)));
        if(advanced)assert.ok(data.some(a=>a.keel.fixes>0&&a.keel.rolls>0));
        if(policy==='cedar'){
          const {effects,feedback}=await p.evaluate(()=>packet.cedar);
          assert.equal(feedback.length,effects.length-1);
          assert.equal(effects.length,Math.round(r[1]*50));
          assert.equal(await p.locator('#spanEpoch option[value^=c]').count(),effects.length);
          for(const stage of ['cruise','load','push','tuck','extend','recover'])assert.ok(effects.some(e=>e.stage===stage));
          assert.ok(effects.every((e,j)=>e.tick===j+1&&e.gate>=0&&e.gate<=1&&e.u.length===8&&e.raw.length===8&&
            e.limited===e.raw.filter((v,k)=>Math.abs(v-e.u[k])>1e-5).length));
          const flips=effects.filter((e,i)=>i&&!!e.gate!==!!effects[i-1].gate).length;
          assert.ok(flips>0);
          const poses=await p.evaluate(()=>packet.cedarPoses.map(({x,z,t,railX})=>[x,z,t,...railX]));
          assert.equal(poses.length,effects.length);
          assert.ok(poses.every((row,i)=>row[2]===i*.02&&row.every(Number.isFinite)));
          const a=effects.reduce((i,e,j)=>e.stage==='tuck'&&Math.abs(e.raw[3]-e.u[3])>.0001&&
            (i<0||poses[j][1]>poses[i][1])?j:i,-1);
          assert.ok(a>0);
          console.log('Cedar commands, switches, limited',effects.length,flips,effects.filter(e=>e.limited).length);
          const atEnd=await p.evaluate(()=>[packet.x,packet.t,packet.axis.samples,packet.status]);
          await p.selectOption('#spanEpoch','c'+a);
          await p.waitForSelector('#cedarReplay');
          assert.ok((await p.textContent('#spanLabel')).includes('收腿'));
          assert.ok((await p.textContent('#reviewTime')).includes(poses[a][2].toFixed(2)));
          await p.click('#reviewPrev');
          assert.equal(await p.inputValue('#spanEpoch'),'c'+(a-1));
          await p.click('#reviewNext');
          assert.equal(await p.inputValue('#spanEpoch'),'c'+a);
          assert.deepEqual(await p.evaluate(()=>[packet.x,packet.t,packet.axis.samples,packet.status]),atEnd);
          for(const signal of ['frontThigh','rearThigh','frontKnee','frontWheel','rearWheel','gate',
            'wheels','knees','posture','timing','brake','kneeTorque','wheelTorque','thighTorque','rearKnee']){
            await p.selectOption('#spanSignal',signal);
            assert.ok((await p.getAttribute('#spanPath','data-key')).includes('|'+signal+'|'+a+'|'));
            assert.ok(!(await p.getAttribute('#spanPath','aria-label')).includes('NaN'));
          }
          const deg=v=>(180*v/Math.PI).toFixed(2);
          const row={
            actuator:e=>[(100*e.gate).toFixed(1)+'%',deg(e.raw[3]),deg(e.u[3]),String(e.limited),(1000*e.lead).toFixed(1)],
            torque:e=>{
              const {first,peak}=feedback[e.tick-1],counts=[0,0,0,0,0];
              for(let j=0;j<16;j++)if(Math.abs(e.issued[j]-e.base[j])>1e-6){
                counts[0]++;
                counts[1]+=first[j]>1e-6;
                counts[2]+=peak[j]>1e-6;
                counts[3]+=peak[j]>=(j%4===3 ? .04 : .8);
                counts[4]+=peak[j]>=(j%4===3 ? .2 : 4);
              }
              return counts.map(String);
            },
            legs:e=>[...e.u.slice(0,4),e.u[7]].map(deg),
            drive:e=>[e.raw[4],e.u[4],e.raw[5],e.u[5],e.u[6]].map(v=>v.toFixed(2)),
            approach:e=>[e.visible?'有':'无',(1000*e.lead).toFixed(1),...e.q.map(v=>v.toFixed(2)),['继续','减速','制动'][e.index]]
          };
          for(const [width,n] of [[390,15],[980,6],[1440,1]]){
            await p.setViewportSize({width,height:1020});
            assert.ok(await p.evaluate(()=>document.querySelector('#cedarReplay').getBoundingClientRect().right<=
              document.querySelector('#scene').getBoundingClientRect().right));
            if(width===390)await p.screenshot({path:path.join(out,offline?'offline-phone.png':'cold-phone.png'),fullPage:true});
            await p.selectOption('#spanOther',String(n));
            for(const [mode,fmt] of Object.entries(row)){
              await p.selectOption('#spanMetric',mode);
              for(const [sel,e] of [['#spanBest',effects[a]],['#spanCompare',effects[a-n]]])
                assert.deepEqual(await p.locator(sel+' td').allTextContents(),fmt(e));
              const overflow=await p.evaluate(()=>{
                const t=document.querySelector('#spanTable'),legend=document.querySelector('#spanLegends');
                return Math.max(t.scrollWidth-t.clientWidth,t.getBoundingClientRect().right-innerWidth,
                  legend.scrollWidth-legend.clientWidth,...[...t.querySelectorAll('td,th')].map(cell=>cell.scrollWidth-cell.clientWidth));
              });
              console.log('Cedar table overflow',width,mode,overflow);
              assert.ok(overflow<=1);
            }
          }
          await p.selectOption('#spanSignal','kneeTorque');
          await p.selectOption('#spanMetric','torque');
          await p.selectOption('#spanEpoch','c'+(effects.length-1));
          assert.ok((await p.getAttribute('#spanPath','aria-label')).includes('下一拍'));
          await p.selectOption('#spanEpoch','');
          assert.deepEqual(await p.locator('#spanBest td').allTextContents(),row.torque(effects.at(-2)));
          await p.selectOption('#spanEpoch','c'+a);
          await p.screenshot({path:path.join(out,offline?'offline-torque.png':'cold-torque.png')});
          await p.selectOption('#spanSignal','rearKnee');
          await p.selectOption('#spanMetric','actuator');
          await p.screenshot({path:path.join(out,offline?'offline-revised.png':'cold-revised.png')});
          await p.locator('#spanPath').click({position:{x:32,y:12}});
          assert.equal(await p.inputValue('#spanEpoch'),'c0');
          // Selection changes synchronously, controls follow in requestAnimationFrame.
          await p.waitForFunction(()=>document.querySelector('#reviewPrev').disabled&&
            document.querySelector('#reviewTime').textContent.includes('0.00 s'),null,{timeout:5000});
          assert.ok(await p.isDisabled('#reviewPrev'));
          await p.click('#reviewExit');
          assert.equal(await p.inputValue('#spanEpoch'),'');
          await p.waitForSelector('#cedarReplay',{state:'hidden'});
          assert.deepEqual(await p.evaluate(()=>packet.cedar.effects),effects);
        }
        if(policy==='pivot'){
          const {effects,cut,decisions}=await p.evaluate(()=>packet.pivot);
          const corrections=effects.filter(e=>e.stage!=='brake');
          console.log('Pivot hold, applied, visible',corrections.filter(e=>e.gate===0).length,
            corrections.filter(e=>e.u.some(Boolean)).length,corrections.filter(e=>e.visible).length);
          assert.equal(await p.locator('#spanEpoch option[value^=p]').count(),effects.length);
          for(const stage of ['load','flight','recover','approach','brake'])assert.ok(effects.some(e=>e.stage===stage));
          for(const e of corrections){
            assert.ok(e.x.length===36&&e.x.every(Number.isFinite));
            assert.ok(e.u.length===8&&e.u.every(Number.isFinite));
            assert.ok(decisions.some(d=>d.tick===e.anchor&&d.adv===e.adv));
            const factor=e.adv===null?1:Math.min(1,Math.max(0,(e.adv-cut)*8));
            assert.equal(e.gate,Math.min(1,Math.max(0,e.margin)*2)*factor);
            if(!e.gate)assert.ok(e.u.every(v=>!v));
          }
          const a=effects.findIndex(e=>e.stage==='recover'&&corrections.some(d=>d.tick===e.tick-1));
          const choice=effects[a],other=corrections.find(e=>e.tick===choice.tick-1);
          await p.selectOption('#spanEpoch','p'+a);
          assert.ok((await p.textContent('#spanLabel')).includes('恢复'));
          await p.selectOption('#spanOther','1');
          for(const signal of ['hips','knees','wheels','gate']){
            await p.selectOption('#spanSignal',signal);
            assert.ok((await p.getAttribute('#spanPath','data-key')).includes('|'+signal+'|'+a+'|'));
            assert.ok(!(await p.getAttribute('#spanPath','aria-label')).includes('NaN'));
          }
          for(const width of [390,980,1440]){
            await p.setViewportSize({width,height:1020});
            for(const [mode,i,k] of [['legs',4,180/Math.PI],['drive',7,1],['benefit',null,1],['feedback',6,1]]){
              await p.selectOption('#spanMetric',mode);
              for(const [sel,e] of [['#spanBest',choice],['#spanCompare',other]]){
                assert.equal(await p.textContent(sel+' td:first-of-type'),(100*e.gate).toFixed(1)+'%');
                assert.equal(await p.textContent(sel+' td:last-child'),(i===null?e.margin:e.u[i]*k).toFixed(2));
                if(i===null)assert.equal(await p.textContent(sel+' td:nth-of-type(3)'),e.adv?.toFixed(3)??'—');
              }
              const overflow=await p.evaluate(()=>{
                const t=document.querySelector('#spanTable'),legend=document.querySelector('#spanLegends');
                return Math.max(t.scrollWidth-t.clientWidth,t.getBoundingClientRect().right-innerWidth,
                  legend.scrollWidth-legend.clientWidth,...[...t.querySelectorAll('td,th')].map(cell=>cell.scrollWidth-cell.clientWidth));
              });
              console.log('Pivot table overflow',width,mode,overflow);
              assert.ok(overflow<=1);
            }
          }
          await p.locator('#spanPath').click({position:{x:32,y:12}});
          assert.equal(await p.inputValue('#spanEpoch'),'p'+effects.indexOf(corrections[0]));
          const b=effects.findIndex(e=>e.stage==='brake');
          await p.selectOption('#spanEpoch','p'+b);
          assert.equal(await p.inputValue('#spanMetric'),'brake');
          assert.equal(await p.textContent('#spanBest td:last-child'),['继续','减速','制动'][effects[b].index]);
          assert.ok((await p.getAttribute('#spanPath','aria-label')).includes('进近方案评分'));
          await p.selectOption('#spanEpoch','');
          assert.equal(await p.inputValue('#spanMetric'),'feedback');
          assert.deepEqual(await p.evaluate(()=>packet.pivot.effects),effects);
        }
        if(policy==='lever'){
          const {effects,options}=await p.evaluate(()=>packet.lever);
          console.log('Lever selected',effects.map(e=>[e.tick,e.stage,e.index,e.option]));
          assert.equal(effects.filter(e=>e.stage==='load').length,3);
          assert.equal(options.length,7);
          for(const {stage,index,x,pred} of effects){
            const load=stage==='load';
            assert.ok(load||stage==='brake');
            assert.ok(x.length===(load?72:20)&&x.every(Number.isFinite));
            assert.ok(pred[index]&&pred.length===(load?7:3)&&pred.every(r=>r.length===(load?17:4)&&r.every(Number.isFinite)));
          }
          const a=effects.findIndex(e=>e.stage==='load'),b=effects.findIndex(e=>e.stage==='brake');
          const choice=effects[a],other=(choice.index+1)%options.length;
          await p.selectOption('#spanEpoch','e'+a);
          assert.ok((await p.textContent('#spanLabel')).includes('预压'));
          const trim=options[choice.index][5];
          if(trim)assert.ok((await p.textContent('#navHelp')).includes(trim+' rad/s'));
          await p.selectOption('#spanOther',String(other));
          for(const signal of ['e2','e16','e7']){
            await p.selectOption('#spanSignal',signal);
            assert.ok((await p.getAttribute('#spanPath','data-key')).includes('|'+signal+'|'+other+'|'));
            assert.ok(!(await p.getAttribute('#spanPath','aria-label')).includes('NaN'));
          }
          await p.selectOption('#spanSignal','e1');
          for(const width of [390,980,1440]){
            await p.setViewportSize({width,height:1020});
            for(const [mode,i,k] of [['contact',1,1000],['risks',8,100],['lower',0,1000],['next',4,100]]){
              await p.selectOption('#spanMetric',mode);
              for(const [sel,n] of [['#spanBest',choice.index],['#spanCompare',other]])
                assert.equal(await p.textContent(sel+' td:first-of-type'),
                  (choice.pred[n][i]*k).toFixed(1)+(k===100?'%':''));
              if(mode==='next')assert.equal(await p.textContent('#spanBest td:last-child'),(100*choice.pred[choice.index][16]).toFixed(1)+'%');
              const layout=await p.evaluate(()=>{
                const t=document.querySelector('#spanTable');
                return [t.scrollWidth-t.clientWidth,t.getBoundingClientRect().right-innerWidth,
                  ...[...t.querySelectorAll('td,th')].map(cell=>cell.scrollWidth-cell.clientWidth)];
              });
              console.log('Lever table overflow',width,mode,Math.max(...layout));
              assert.ok(Math.max(...layout)<=1);
            }
          }
          assert.ok(b>=0);
          await p.selectOption('#spanEpoch','e'+b);
          assert.ok((await p.textContent('#spanLabel')).includes('执行 #'+effects[b].option));
          assert.equal(await p.inputValue('#spanMetric'),'stop');
          assert.equal(await p.isVisible('#spanBest td:last-child'),false);
          assert.equal(await p.textContent('#spanBest td:first-of-type'),
            (effects[b].pred[effects[b].index][0]*100).toFixed(1)+'%');
          assert.deepEqual(await p.evaluate(()=>packet.lever.effects),effects);
        }
        if(policy==='span'||policy==='lever'||policy==='pivot'){
          const plans=await p.evaluate(()=>packet.span.plans);
          console.log('Span selected',plans.map(d=>[d.tick,d.stage,d.index]));
          for(const stage of ['air','land'])assert.equal(plans.filter(d=>d.stage===stage).length,3);
          assert.ok(plans.some(d=>d.stage==='approach'));
          assert.ok(plans.every(d=>d.path.length===24&&d.path.every(r=>r.length===24&&r.every(Number.isFinite))));
          assert.ok(plans.every(d=>d.pred.length===7&&d.pred.every(r=>r.length===15&&r.every(Number.isFinite))));
          assert.ok(await p.isVisible('#spanTable'));
          assert.ok(await p.isVisible('#spanPath'));
          const target=plans.findIndex(r=>r.stage==='air');
          await p.selectOption('#spanEpoch',(policy==='span'?'':'s')+target);
          assert.ok((await p.textContent('#spanLabel')).includes('腾空'));
          const choice=plans[target],other=choice.index===0?1:0;
          if(choice.index!==6)await p.selectOption('#spanOther','6');
          const stopRow=choice.index===6?'#spanBest':'#spanCompare';
          assert.equal(await p.textContent(stopRow+' td:last-child'),'—');
          await p.selectOption('#spanOther',String(other));
          assert.equal(await p.textContent('#spanCompare td:first-of-type'),(100*choice.pred[other][0]).toFixed(1)+'%');
          for(const signal of ['knees','speed','pitch']){
            await p.selectOption('#spanSignal',signal);
            assert.ok((await p.getAttribute('#spanPath','data-key')).includes('|'+signal+'|'));
          }
          for(const [mode,i] of [['pose',3],['danger',9],['result',0]]){
            await p.selectOption('#spanMetric',mode);
            assert.equal(await p.textContent('#spanBest td:first-of-type'),(100*choice.pred[choice.index][i]).toFixed(1)+'%');
          }
          assert.deepEqual(await p.evaluate(()=>packet.span.plans),plans);
          for(const width of [390,980,1440]){
            await p.setViewportSize({width,height:1020});
            const layout=await p.evaluate(()=>{
              const t=document.querySelector('#spanTable');
              return [t.scrollWidth-t.clientWidth,t.getBoundingClientRect().right-innerWidth,
                ...[...t.querySelectorAll('td,th')].map(cell=>cell.scrollWidth-cell.clientWidth)];
            });
            console.log('Span table overflow',width,Math.max(...layout));
            assert.ok(Math.max(...layout)<=1);
          }
          if(policy!=='span'){
            assert.ok((await p.textContent('#spanLabel')).includes('Span · '));
            await p.selectOption('#spanEpoch','');
            assert.equal(await p.isVisible('#spanBest td:last-child'),true);
          }
        }
        if(policy==='prism'){
          const forecasts=await p.evaluate(()=>packet.prism.forecasts);
          assert.equal(forecasts.length,3);
          for(const {initial,revised} of forecasts){
            for(const {index,pred} of [initial,revised]){
              assert.ok(pred.length>1&&pred[index]);
              assert.ok(pred.every(r=>r.length===16&&r.every(Number.isFinite)));
            }
          }
          const best=forecasts.at(-1).revised;
          const other=await p.locator('#prismOther option').evaluateAll(els=>els.map(el=>el.value));
          assert.equal(other.length,best.pred.length-1);
          assert.ok(!other.includes(String(best.index)));
          assert.ok((await p.textContent('#pilotExtra')).includes('组预测'));
          assert.ok(await p.isVisible('#prismTable'));
          await p.selectOption('#prismOther',other.at(-1));
          assert.equal(await p.textContent('#prismCompare td:first-of-type'),
            (100*best.pred[Number(other.at(-1))][0]).toFixed(1));
          for(const offset of [12,6,0]){
            await p.selectOption('#prismMode',String(offset));
            const values=await p.locator('#prismBest td').allTextContents();
            assert.deepEqual(values.slice(0,4),best.pred[best.index].slice(offset,offset+4).map(x=>(100*x).toFixed(1)));
          }
          assert.deepEqual(await p.evaluate(()=>packet.prism.forecasts),forecasts);
          console.log('selected',forecasts.map(f=>[f.initial.index,f.revised.index]));
          for(const width of [390,980,1440]){
            await p.setViewportSize({width,height:1020});
            const layout=await p.evaluate(()=>{
              const t=document.querySelector('#prismTable');
              return [t.scrollWidth-t.clientWidth,t.getBoundingClientRect().right-innerWidth,
                ...[...t.querySelectorAll('td,th')].map(cell=>cell.scrollWidth-cell.clientWidth)];
            });
            console.log('prediction table overflow',width,Math.max(...layout));
            assert.ok(Math.max(...layout)<=1);
          }
        }
        if(policy==='vault'){
          assert.equal(await p.evaluate(()=>packet.vault.forecasts.length),3);
          assert.ok((await p.textContent('#pilotExtra')).includes('净空预测'));
          for(const n of [1,2,3]){
            assert.ok(data.some(a=>a.n===n&&a.vault?.gaps?.length===2&&a.vault.gaps.every(Number.isFinite)));
          }
        }
      }
      assert.ok(data.length>50);
      for(const sample of data){
        assert.equal(sample.rail.length,3);
        for(const [i,[x,a,w,b]] of rails.entries())
          assert.ok(Math.abs(sample.rail[i]-(x+a*Math.sin(w*sample.t+b)))<1e-9);
      }
      const cycles=await p.evaluate(()=>packet.flux.cycles);
      assert.equal(cycles.length,3);
      for(const [i,cycle] of cycles.entries()){
        console.log('jump',i+1,cycle);
        assert.deepEqual(cycle.stages,['load','push','tuck','extend','recover']);
        assert.ok(cycle.updates>0&&cycle.duration>0);
        assert.ok(data.some(a=>a.n===i+1&&a.updates>0&&Math.abs(a.velocity)>.01));
        assert.ok(data.some(a=>a.n===i+1&&a.range>0&&a.range<1.6));
      }
      assert.ok(await p.evaluate(()=>packet.x>=packet.goal&&Math.abs(packet.y)<.29&&packet.flux.stage==='cruise'));
      fs.writeFileSync(path.join(out,offline?'offline-trajectory.json':'web-trajectory.json'),JSON.stringify(data));
    }
    await p.click('#reset');await ready();
    assert.deepEqual(await p.evaluate(()=>packet.orbitActions),[]);
    if(railsMode)assert.deepEqual(await p.evaluate(()=>packet.flux.cycles),[]);
    if(policy==='axis'||advanced){
      await p.click('#runLocal');
      await p.waitForFunction(()=>packet?.t>=.75&&packet.status==='driving');
      await p.keyboard.press('Space');
      await p.waitForFunction(()=>packet?.axis?.braking>=100||['collision','fallen'].includes(packet?.status),null,{timeout:65000});
      const stop=await p.evaluate(()=>[packet.status,packet.axis]);
      console.log('manual stop',stop);
      assert.equal(stop[0],'veto');
      assert.equal(stop[1].braking,100);
      assert.equal(stop[1].reason,'manual');
      assert.ok(stop[1].rest>=.4);
      await p.click('#reset');await ready();
      assert.equal(await p.evaluate(()=>packet.axis.samples),100);
      if(advanced){
        await p.selectOption('#challenge',policy+'_stop');
        await p.waitForFunction(id=>packet?.challenge===id&&packet.status==='ready',policy+'_stop');
        await p.click('#runLocal');
        await p.waitForFunction(()=>packet?.axis?.braking>=100||['collision','fallen'].includes(packet?.status),null,{timeout:80000});
        const result=await p.evaluate(()=>[packet.status,packet.axis,packet.keel,packet.orbitActions]);
        console.log('autonomous stop',result);
        assert.equal(result[0],'veto');
        assert.equal(result[1].braking,100);
        if(policy==='cedar'&&result[1].reason==='forecast'){
          const decision=await p.evaluate(()=>packet.cedar.effects.find(e=>e.index===2));
          assert.ok(decision.visible&&decision.stage==='brake'&&decision.q[1]>0);
        }else if((policy==='span'||policy==='lever'||policy==='pivot')&&result[1].reason==='forecast'){
          const plan=await p.evaluate(()=>packet.span.plans.at(-1));
          assert.ok(plan.x[26]>=2&&plan.x[19]<=.14);
          if(policy==='lever'||policy==='pivot'){
            const e=await p.evaluate(id=>packet[id].effects.at(-1),policy);
            assert.ok(e.tick===plan.tick&&e.stage==='brake'&&e.index===2&&e.option===6);
          }else assert.equal(plan.index,6);
        }else{
          assert.equal(result[1].reason,'envelope');
          assert.ok(result[2].bound>0&&result[2].closing>0);
        }
        assert.ok(result[1].rest>=.4&&result[2].gap>0);
        assert.deepEqual(result[3],[]);
        assert.ok((await p.textContent('#navHelp')).includes('不计通关'));
        if(policy==='pivot'||policy==='cedar'){
          const trace=await p.evaluate(id=>packet[id].stopTrace,policy);
          if(policy==='cedar')assert.equal(trace.length,await p.evaluate(()=>packet.axis.reason==='forecast'?100:0));
          if(trace.length){
            assert.equal(trace.length,100);
            assert.ok(trace.every(([tick,decel,lean,u],i)=>tick===trace[0][0]+i&&decel>0&&Math.abs(lean)<=.17&&u>=0));
            assert.equal(await p.inputValue('#spanSignal'),'stopping');
            assert.equal(await p.textContent('#spanBest td:nth-of-type(2)'),trace.at(-1)[1].toFixed(3));
            assert.equal(await p.textContent('#spanCompare td:nth-of-type(4)'),trace.at(-2)[3].toFixed(2));
            assert.ok((await p.getAttribute('#spanPath','aria-label')).includes('制动中的轮速指令'));
            console.log(policy,'brake updates',trace.length,trace[0],trace.at(-1));
          }
        }
        await p.screenshot({path:path.join(out,offline?'offline-brake.png':'cold-brake.png')});
        await p.selectOption('#challenge',policy);
        await p.waitForFunction(id=>packet?.challenge===id&&packet.status==='ready'&&!packet.axis.braking,policy);
        assert.equal(await p.getAttribute('#modelDetail','data-mounts'),'22');
      }
      if(policy==='span'||policy==='lever'||policy==='pivot'||policy==='cedar'){
        await p.selectOption('#challenge',policy+'_pair_stop');
        await p.waitForFunction(id=>packet?.challenge===id&&packet.status==='ready',policy+'_pair_stop');
        await p.click('#runLocal');
        await p.waitForFunction(()=>packet?.axis?.braking>=100||['collision','fallen','finish'].includes(packet?.status),null,{timeout:120000});
        const [status,axis,keel,actions,last]=await p.evaluate(()=>[packet.status,packet.axis,packet.keel,packet.orbitActions,packet.cedar?.effects.find(e=>e.index===2)??packet.span?.plans.at(-1)]);
        console.log('stop after first jump',status,axis,keel,actions,last?.index);
        assert.equal(status,'veto');
        assert.equal(axis.braking,100);
        assert.ok(axis.rest>=.4&&keel.gap>0);
        assert.deepEqual(actions,['jump']);
        if(policy==='cedar'&&axis.reason==='forecast'){
          assert.ok(last.visible&&last.stage==='brake'&&last.q[1]>0);
        }else if(axis.reason==='forecast'){
          assert.ok(last.x[26]>=2&&last.x[19]<=.14);
          if(policy==='lever'||policy==='pivot'){
            const e=await p.evaluate(id=>packet[id].effects.at(-1),policy);
            assert.ok(e.tick===last.tick&&e.stage==='brake'&&e.index===2&&e.option===6);
          }else assert.equal(last.index,6);
        }
        else assert.ok(axis.reason==='envelope'&&keel.bound>0);
        assert.ok((await p.textContent('#navHelp')).includes('不计通关'));
        if(policy==='pivot'||policy==='cedar'){
          const trace=await p.evaluate(id=>packet[id].stopTrace,policy);
          if(policy==='cedar')assert.equal(trace.length,await p.evaluate(()=>packet.axis.reason==='forecast'?100:0));
          if(trace.length){
            assert.equal(trace.length,100);
            assert.ok(trace.every(([tick,decel,lean,u],i)=>tick===trace[0][0]+i&&decel>0&&Math.abs(lean)<=.17&&u>=0));
            assert.equal(await p.inputValue('#spanSignal'),'stopping');
            assert.equal(await p.textContent('#spanBest td:nth-of-type(2)'),trace.at(-1)[1].toFixed(3));
            assert.equal(await p.textContent('#spanCompare td:nth-of-type(4)'),trace.at(-2)[3].toFixed(2));
            assert.ok((await p.getAttribute('#spanPath','aria-label')).includes('制动中的轮速指令'));
            console.log(policy,'brake updates',trace.length,trace[0],trace.at(-1));
          }
        }
        await p.screenshot({path:path.join(out,offline?'offline-pair.png':'cold-pair.png')});
        for(const id of ['prism','span','lever','pivot','cedar'].slice(0,policy==='cedar'?5:policy==='pivot'?4:policy==='lever'?3:2)){
          await p.selectOption('#challenge',id);
          await p.waitForFunction(id=>packet?.challenge===id&&packet.status==='ready',id);
          assert.equal(await p.isVisible('#prismTable'),id==='prism');
          assert.equal(await p.isVisible('#spanTable'),['span','lever','pivot','cedar'].includes(id));
          assert.equal(await p.getAttribute('#modelDetail','data-mounts'),'22');
        }
        assert.equal(await p.evaluate(()=>packet.cedar?.effects.length??packet.span.plans.length),0);
      }
      if(policy==='prism'){
        for(const id of ['vault','prism']){
          await p.selectOption('#challenge',id);
          await p.waitForFunction(id=>packet?.challenge===id&&packet.status==='ready',id);
          assert.equal(await p.isVisible('#prismTable'),id==='prism');
          assert.equal(await p.getAttribute('#modelDetail','data-mounts'),'22');
        }
        assert.equal(await p.evaluate(()=>packet.prism.forecasts.length),0);
      }
      await p.selectOption('#route','flat');
      await p.waitForFunction(()=>packet?.course==='flat'&&packet.status==='ready'&&!packet.axis);
      console.log('legacy route restored');
    }
    assert.deepEqual(errors,[]);
    console.log('reset OK');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
