// Usage: node d1_mac/test_forge_browser.cjs SITE OUTPUT [public|bundle|path/to/offline.html] [revision]
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),http=require('node:http');
const {chromium}=require('playwright');
const [site,out,mode,rev]=process.argv.slice(2);
(async()=>{
  const started=Date.now();
  const online=mode==='public'||mode==='bundle';
  const entry=mode==='bundle'?'forge.html':'forge-start.html';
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
    base+entry+'?route=nav_hub&challenge=forge&stairPolicy=forge&build='+(rev||'local');
  const config={channel:'chrome',headless:true,args:['--disable-background-networking','--disable-quic','--enable-unsafe-swiftshader']};
  if(process.env.D1_FORGE_HTTP1)config.args.push('--disable-http2');
  const viewport={width:1440,height:1040};
  const persistent=online&&process.env.D1_FORGE_PROFILE;
  // Optional dedicated test profile retains only the browser's own HTTP
  // and verified caches across a timeout. No preloaded model or route mocking.
  const browser=persistent?await chromium.launchPersistentContext(persistent,{...config,viewport}):await chromium.launch(config);
  const p=persistent?await browser.newPage():await browser.newPage({viewport});
  const errors=[];
  p.on('pageerror',e=>{errors.push(e.message);console.log('error',e.message.slice(0,180))});
  p.on('requestfailed',r=>console.log('request failed',r.url().split('/').pop().slice(0,48),r.failure()?.errorText));
  // Observe long downloads without changing cache, timing or controls.
  const progress=online?setInterval(async()=>{
    const state=await p.evaluate(()=>['status','info','modelDetail'].map(id=>document.getElementById(id)?.textContent?.slice(0,90)).filter(Boolean)).catch(()=>[]);
    console.log('loading',Math.round((Date.now()-started)/1000),state.join(' / '));
  },30000):null;
  const shot=name=>p.screenshot({path:path.join(out,name+'.png')});
  try{
    if(online){
      let ok=false;
      for(let i=0;i<(mode==='bundle'?3:20)&&!ok;i++){
        try{
          const r=await p.goto(url+'&attempt='+i,{timeout:mode==='bundle'?1200000:55000,waitUntil:'domcontentloaded'});
          ok=r.ok()&&fs.readFileSync(path.join(site,entry)).equals(await r.body());
        }catch(e){console.log(e.message.slice(0,120))}
        if(!ok)await p.waitForTimeout(15000);
      }
      assert(ok,'Pages did not serve the published build');
      console.log('published HTML matched',entry);
    }else await p.goto(url,{waitUntil:'domcontentloaded',timeout:65000});
    await p.waitForFunction(()=>typeof packet!=='undefined'&&packet?.status==='ready',null,{timeout:mode&&!online?150000:2100000});
    assert.equal(await p.evaluate(()=>packet.challenge),'forge');
    await p.click('#side');
    await p.waitForFunction(()=>document.querySelector('#modelDetail').dataset.model==='oem',null,{timeout:mode&&!online?150000:2100000});
    const mounts=async()=>assert.equal(await p.getAttribute('#modelDetail','data-mounts'),'22');
    await mounts();console.log('original D1 ready, 22 mounts, elapsed seconds',(Date.now()-started)/1000);
    await shot('ready');
    await p.click('#runLocal');
    await p.waitForFunction(()=>packet?.flux?.stage==='gru'||['fallen','collision','veto'].includes(packet?.status),null,{timeout:150000});
    await shot('action');
    await p.waitForFunction(()=>['finish','fallen','collision','offset','veto','stall','timeout'].includes(packet?.status),null,{timeout:300000});
    const result=await p.evaluate(()=>{
      const e=packet.kite;
      return {state:packet.status,x:packet.x,y:packet.y,actions:packet.orbitActions,n:e.length,t:packet.t,decisions:e.filter(v=>v.intent==="launch").length,
        corrections:e.filter(a=>Number.isFinite(a.forgeLead)&&Math.abs(a.forgeLead)>1e-9).length,
        active:e.filter(a=>a.stage==='gru').length,
        differing:e.filter(a=>a.motor[1]!==a.motor[4]).length,mode:document.querySelector('#senseMode').textContent};
    });
    console.log('run',result);
    assert(result.corrections>0);assert.equal(result.state,'finish');assert(Math.abs(result.y)<.29);
    assert.deepEqual(result.actions,['jump','jump','jump']);
    assert(result.mode.includes('Forge')&&result.n===Math.round(result.t*50)&&result.decisions===3&&result.active&&result.differing);
    const jump=await p.evaluate(()=>packet.kite.findIndex(e=>e.stage==="gru")+22);
    assert(jump>0);await p.selectOption('#spanEpoch','c'+jump);
    for(const line of ['0','2','1'])await p.selectOption('#spanSignal',line);
    await p.waitForSelector('#cedarReplay');
    await shot('review');
    await p.setViewportSize({width:390,height:940});
    await shot('phone');
    await p.setViewportSize({width:1440,height:1040});
    await p.click('#reset');
    await p.waitForFunction(()=>!reset&&packet?.status==='ready');
    for(const lane of ['forge','forge_stop','forge_pair_stop']){
      if(lane!=='forge')await p.selectOption('#challenge',lane);
      await p.waitForFunction(k=>packet?.challenge===k&&packet.status==='ready',lane);
      await mounts();await p.click('#runLocal');
      if(lane==='forge'){
        await p.waitForFunction(()=>packet?.t>.75&&packet.status==='driving');
        await p.keyboard.press('Space');
      }
      await p.waitForFunction(()=>packet?.axis?.braking>=100||['collision','fallen','finish'].includes(packet?.status),null,{timeout:220000});
      const [status,axis,gap,actions]=await p.evaluate(()=>[packet.status,packet.axis,packet.keel.gap,packet.orbitActions]);
      console.log(lane,status,axis.reason,axis.braking,axis.rest,gap,actions);
      assert.equal(status,'veto');assert(axis.braking===100&&axis.rest>=.4);
      if(lane==='forge')assert.equal(axis.reason,'manual');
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
      await p.waitForFunction(()=>typeof packet!=='undefined'&&packet?.challenge==='forge'&&
        document.querySelector('#modelDetail')?.dataset.model==='oem',null,{timeout:600000});
      await mounts();assert.deepEqual(errors,[]);
      console.log('warm reload seconds',(Date.now()-start)/1000);
    }
    console.log('PASS');
  }catch(e){
    console.log(await p.evaluate(()=>document.body.innerText.slice(0,350)).catch(()=>null));
    await shot('error').catch(()=>{});throw e;
  }finally{clearInterval(progress);await browser.close();server?.close()}
})().catch(e=>{console.error(e);process.exit(1)});
