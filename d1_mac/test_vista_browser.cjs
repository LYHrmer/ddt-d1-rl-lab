// Usage: node d1_mac/test_vista_browser.cjs SITE OUTPUT [public|path/to/offline.html] [revision]
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),http=require('node:http');
const {chromium}=require('playwright');
const [site,out,mode,rev]=process.argv.slice(2);
(async()=>{
  const started=Date.now();
  const online=mode==='public';
  let base='https://lyhrmer.github.io/ddt-d1-rl-lab/',server;
  if(!mode){
    server=http.createServer((req,res)=>{
      const file=path.resolve(site,'.'+new URL(req.url,'http://localhost').pathname);
      if(!file.startsWith(path.resolve(site)+path.sep)||!fs.existsSync(file)||!fs.statSync(file).isFile()){
        res.writeHead(404);return res.end();
      }
      res.setHeader('content-type',file.endsWith('.html')?'text/html; charset=UTF-8':
        file.endsWith('.js')?'text/javascript':'application/octet-stream');
      fs.createReadStream(file).pipe(res);
    });
    await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
    base='http://127.0.0.1:'+server.address().port+'/';
  }
  const url=mode&&!online?pathToFileURL(mode).href:
    base+'vista-start.html?route=nav_hub&challenge=vista&stairPolicy=vista&build='+(rev||'local');
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking','--disable-quic','--enable-unsafe-swiftshader']});
  const p=await browser.newPage({viewport:{width:1440,height:1040}});
  const errors=[];
  p.on('pageerror',e=>{errors.push(e.message);console.log('error',e.message.slice(0,180))});
  p.on('requestfailed',r=>console.log('request failed',r.url().split('/').pop().slice(0,48),r.failure()?.errorText));
  const shot=name=>p.screenshot({path:path.join(out,name+'.png')});
  try{
    if(online){
      let ok=false;
      for(let i=0;i<20&&!ok;i++){
        try{
          const r=await p.goto(url+'&attempt='+i,{timeout:55000,waitUntil:'domcontentloaded'});
          ok=r.ok()&&fs.readFileSync(path.join(site,'vista-start.html')).equals(await r.body());
        }catch(e){console.log(e.message.slice(0,120))}
        if(!ok)await p.waitForTimeout(15000);
      }
      assert(ok,'Pages did not serve the published build');
      console.log('published HTML matched');
    }else await p.goto(url,{waitUntil:'domcontentloaded',timeout:65000});
    await p.waitForFunction(()=>typeof packet!=='undefined'&&packet?.status==='ready',null,{timeout:mode&&!online?150000:2100000});
    assert.equal(await p.evaluate(()=>packet.challenge),'vista');
    await p.click('#side');
    await p.waitForFunction(()=>document.querySelector('#modelDetail').dataset.model==='oem',null,{timeout:mode&&!online?150000:2100000});
    const mounts=async()=>assert.equal(await p.getAttribute('#modelDetail','data-mounts'),'22');
    await mounts();console.log('original D1 ready, 22 mounts, elapsed seconds',(Date.now()-started)/1000);
    await shot('ready');
    await p.click('#runLocal');
    await p.waitForFunction(()=>packet?.flux?.stage==='tuck'||['fallen','collision','veto'].includes(packet?.status),null,{timeout:150000});
    await shot('action');
    await p.waitForFunction(()=>['finish','fallen','collision','offset','veto','stall','timeout'].includes(packet?.status),null,{timeout:300000});
    const result=await p.evaluate(()=>{
      const e=packet.cedar.effects;
      return {state:packet.status,x:packet.x,y:packet.y,actions:packet.orbitActions,n:e.length,t:packet.t,
        spatial:e.filter(a=>a.spatial).length,advances:e.filter(a=>a.jumpQ>0).length,
        cadence:e.filter(a=>a.cadence&&Math.abs(a.cadence-1)>1.e-5).length,
        differing:e.filter(a=>a.u[2]!==a.u[3]).length,mode:document.querySelector('#senseMode').textContent};
    });
    console.log('run',result);
    assert.equal(result.state,'finish');assert(Math.abs(result.y)<.29);
    assert.deepEqual(result.actions,['jump','jump','jump']);
    assert(result.mode.includes('Vista')&&result.n===Math.round(result.t*50)&&result.spatial&&result.cadence&&result.differing);
    const jump=await p.evaluate(()=>packet.cedar.effects.findIndex(e=>e.jumpQ!=null));
    assert(jump>0);await p.selectOption('#spanEpoch','c'+jump);
    await p.selectOption('#spanMetric','spatial');
    for(const line of ['reach','coverage','cadence'])await p.selectOption('#spanSignal',line);
    await p.waitForSelector('#cedarReplay');
    await shot('review');
    await p.setViewportSize({width:390,height:940});
    await shot('phone');
    await p.setViewportSize({width:1440,height:1040});
    await p.click('#reset');
    await p.waitForFunction(()=>!reset&&packet?.status==='ready');
    for(const lane of ['vista','vista_stop','vista_pair_stop']){
      if(lane!=='vista')await p.selectOption('#challenge',lane);
      await p.waitForFunction(k=>packet?.challenge===k&&packet.status==='ready',lane);
      await mounts();await p.click('#runLocal');
      if(lane==='vista'){
        await p.waitForFunction(()=>packet?.t>.75&&packet.status==='driving');
        await p.keyboard.press('Space');
      }
      await p.waitForFunction(()=>packet?.axis?.braking>=100||['collision','fallen','finish'].includes(packet?.status),null,{timeout:220000});
      const [status,axis,gap,actions]=await p.evaluate(()=>[packet.status,packet.axis,packet.keel.gap,packet.orbitActions]);
      console.log(lane,status,axis.reason,axis.braking,axis.rest,gap,actions);
      assert.equal(status,'veto');assert(axis.braking===100&&axis.rest>=.4);
      if(lane==='vista')assert.equal(axis.reason,'manual');
      else{
        assert(['forecast','envelope'].includes(axis.reason)&&gap>0);
        assert.deepEqual(actions,lane.endsWith('pair_stop')?['jump']:[]);
      }
      await shot(lane);
    }
    await mounts();assert.deepEqual(errors,[]);
    if(online){
      const start=Date.now();
      await p.reload({waitUntil:'domcontentloaded',timeout:90000});
      await p.waitForFunction(()=>typeof packet!=='undefined'&&packet?.challenge==='vista'&&
        document.querySelector('#modelDetail')?.dataset.model==='oem',null,{timeout:600000});
      await mounts();assert.deepEqual(errors,[]);
      console.log('warm reload seconds',(Date.now()-start)/1000);
    }
    console.log('PASS');
  }catch(e){
    console.log(await p.evaluate(()=>document.body.innerText.slice(0,350)).catch(()=>null));
    await shot('error').catch(()=>{});throw e;
  }finally{await browser.close();server?.close()}
})().catch(e=>{console.error(e);process.exit(1)});
