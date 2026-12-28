// node d1_mac/test_sense_ui.cjs SITE OUT   (Playwright, Chrome, local D1 XML)
const {chromium}=require('playwright');
const path=require('node:path'),assert=require('node:assert/strict');
const http=require('node:http'),fs=require('node:fs');
const [site,out]=process.argv.slice(2);

(async()=>{
  const server=http.createServer((req,res)=>{
    const bundle=process.argv.includes('--bundle');
    const file=new URL(req.url,'http://localhost').pathname.slice(1)||(bundle?'arc.html':'index.html');
    if(bundle&&file!=='arc.html')return res.writeHead(404).end();
    if(!/^(?:arc.html|index.html|controller.json|mujoco\/(?:mujoco.js|part-\d+.bin))$/.test(file))return res.writeHead(404).end();
    const mime={'.html':'text/html; charset=utf-8','.js':'text/javascript','.json':'application/json','.bin':'application/octet-stream'};
    res.writeHead(200,{'Content-Type':mime[path.extname(file)]});
    res.end(fs.readFileSync(path.join(site,file)));
  });
  await new Promise(done=>server.listen(0,'127.0.0.1',done));
  const url='http://127.0.0.1:'+server.address().port+'/?';
  let browser;
  try{
    browser=await chromium.launch({executablePath:process.env.CHROME||'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      headless:true,args:['--enable-unsafe-swiftshader','--disable-background-networking','--disable-quic']});
    const p=await browser.newPage({viewport:{width:1440,height:1020}});
    const errors=[];
    await p.route('**/robot.xml',route=>route.fulfill({path:'.d1-mjcf/robot.xml',contentType:'application/xml'}));
    const oem=process.argv.includes('--oem');
    if(oem)await p.route('**/meshes/*.STL',route=>route.fulfill({
      path:path.join('.d1-mjcf/meshes',path.basename(route.request().url())),
      headers:{'Access-Control-Allow-Origin':'*'},contentType:'application/octet-stream'}));
    p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
    const wait=f=>p.waitForFunction(f,null,{timeout:90000});
    const shot=name=>p.screenshot({path:path.join(out,name+'.png'),fullPage:true});
    const ready=()=>wait(()=>typeof packet!=='undefined'&&!reset&&packet?.status==='ready');
    const arc=process.argv.includes('--arc');
    if(arc||process.argv.includes('--orbit')){
      const key=arc?'arc':'orbit';
      await p.goto(url+'route=nav_hub&challenge='+key+'&stairPolicy='+key);
      await ready();
      assert.equal(await p.inputValue('#challenge'),key);
      if(oem){
        await wait(()=>document.querySelector('#modelDetail').dataset.model==='oem');
        await p.click('#modelDetail');
        assert.equal(await p.getAttribute('#modelDetail','data-model'),'proxy');
        await p.click('#modelDetail');
        assert.equal(await p.getAttribute('#modelDetail','data-model'),'oem');
        await p.click('#side');
        await shot('oem');
      }
      await p.click('#runLocal');
      await wait(()=>packet?.orbitActions?.length>=1);
      await shot(key+'-start');
      await p.waitForFunction(()=>['finish','collision','fallen'].includes(packet?.status)||packet?.t>65,null,{timeout:300000});
      await shot(key+'-end');
      const row=await p.evaluate(()=>({status:packet.status,t:packet.t,x:packet.x,y:packet.y,corrections:packet.corrections,actions:packet.orbitActions}));
      console.log(JSON.stringify(row));
      assert.equal(row.status,'finish');
      assert.deepEqual(row.actions,arc?['right','step','jump','left']:['roll','step','jump','detour']);
      await p.click('#reset');
      await ready();
      assert.deepEqual(await p.evaluate(()=>packet.orbitActions),[]);
      assert.equal(await p.inputValue('#stairPolicy'),key);
      console.log('Reset OK');
      assert.deepEqual(errors,[]);
      return;
    }
    await p.goto(url+'route=stairs_80&stairRamp=AE81&stairPolicy=sense');
    await ready();
    assert.equal(await p.inputValue('#stairPolicy'),'sense');
    assert.equal(await p.inputValue('#stairRamp'),'AE81');
    assert.ok(await p.isDisabled('#speed'));
    await p.click('#side');
    for(const mode of ['sense','delta']){
      if(mode==='delta'){
        await p.selectOption('#stairPolicy',mode);
        await wait(()=>packet&&!reset&&!packet.estimatedLoads&&packet.status==='ready');
      }
      await p.keyboard.down('w');
      await wait(()=>packet.t>3.7||packet.status==='fallen');
      await shot('AE81-'+mode+'-shift');
      await wait(()=>packet.stairs.complete||packet.status==='fallen'||packet.t>20);
      await p.keyboard.up('w');
      const result=await p.evaluate(()=>({x:packet.x,t:packet.t,status:packet.status,complete:packet.stairs.complete,
        loads:packet.estimatedLoads,counts:packet.senseCounts,steps:packet.stairs.steps}));
      console.log(mode,JSON.stringify(result));
      await shot('AE81-'+mode);
      if(mode==='sense'){
        assert.equal(result.loads.length,4);
        assert.ok(result.complete&&result.counts.stairs>0);
      }else assert.equal(result.status,'fallen');
    }
    await p.goto(url+'route=nav_hub&challenge=leap&stairPolicy=sense');
    await ready();
    await p.click('#runLocal');
    await wait(()=>packet?.jumpPhase==='tuck'||packet?.jumpPhase==='aborted');
    await shot('sense-air');
    await wait(()=>nav.state==='arrived'||packet?.jumpPhase==='aborted');
    const jump=await p.evaluate(()=>({state:nav.state,counts:packet.senseCounts,landing:packet.landing,
      collision:packet.status==='collision',x:packet.x,position:packet.sensePose}));
    console.log('leap',JSON.stringify(jump));
    assert.ok(jump.state==='arrived'&&jump.counts.jump>0&&jump.landing.count>0&&!jump.collision);
    assert.deepEqual(errors,[]);
    console.log('PASS');
  }finally{await browser?.close();server.close()}
})();
