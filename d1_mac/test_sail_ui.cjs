// node d1_mac/test_sail_ui.cjs SITE OUT [OFFLINE_HTML]
// Supply the pinned local vendor files through Playwright, never through Pages.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
const [site,out,offline]=process.argv.slice(2);
(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true,
    args:['--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await browser.newPage({viewport:{width:1440,height:1020}});
    const errors=[],requests=[];
    const url=offline?pathToFileURL(offline).href:'https://localhost/sail.html';
    p.on('pageerror',e=>{errors.push(e.message);console.log(e.message.slice(0,140))});
    let warm=false;
    await p.route(/^https?:/,async route=>{
      const href=route.request().url();
      if(!offline&&href===url)return route.fulfill({path:path.join(site,'sail.html'),contentType:'text/html'});
      const file=path.basename(href);
      requests.push(file);
      if(warm||offline||!/(robot\.xml|\.STL)$/.test(file)){
        errors.push(href);
        return route.abort();
      }
      const headers={'Access-Control-Allow-Origin':'*'};
      if(href.includes('raw.githubusercontent.com')){
        if(file==='robot.xml')return route.abort();
        if(file==='base_link.STL')return route.fulfill({body:'invalid STL',headers});
      }
      return route.fulfill({path:path.join('.d1-mjcf',file==='robot.xml'?'':'meshes',file),headers});
    });
    const ready=()=>p.waitForFunction(()=>typeof packet!=='undefined'&&packet?.status==='ready'&&
      document.querySelector('#modelDetail')?.dataset.model==='oem',null,{timeout:70000});
    await p.goto(url,{timeout:120000});
    await ready();
    assert.equal(await p.getAttribute('#modelDetail','data-mounts'),'22');
    assert.equal(await p.inputValue('#challenge'),'sail');
    console.log('OEM',await p.getAttribute('#modelDetail','data-mounts'),requests);
    if(!offline){
      assert.equal(new Set(requests).size,12);
      assert.ok(requests.length>=14);
      warm=true;
      await p.reload();await ready();
      console.log('verified warm cache without upstream');
    }
    await p.click('#side');
    await p.screenshot({path:path.join(out,offline?'offline.png':'cold.png')});
    await p.click('#runLocal');
    await p.waitForFunction(()=>packet?.orbitActions?.length>=1);
    console.log('first action',await p.evaluate(()=>packet.orbitActions));
    await p.waitForFunction(()=>['finish','collision','fallen'].includes(packet?.status)||packet?.t>83,null,{timeout:340000});
    const r=await p.evaluate(()=>[packet.status,packet.t,packet.orbitActions,packet.y]);
    console.log(r);
    assert.equal(r[0],'finish');
    assert.equal(r[2].length,4);
    await p.click('#reset');await ready();
    assert.deepEqual(await p.evaluate(()=>packet.orbitActions),[]);
    assert.deepEqual(errors,[]);
    console.log('reset OK');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
