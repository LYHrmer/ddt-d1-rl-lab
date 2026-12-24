// Optional browser test, run from the repo root with Playwright and Chrome.
// node d1_mac/test_drive_loading.cjs .mac-cache/site
// Each case uses a fresh cache and the unmodified generated HTML. Route only
// to local files so faults cannot accidentally fetch a second remote copy.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {gunzipSync}=require('node:zlib');
const {chromium}=require('playwright');
const site=path.resolve(process.argv[2]||'.mac-cache/site');
const engine=path.join(site,'mujoco');
const parts=fs.readdirSync(engine).filter(f=>/^part-\d\d\.bin$/.test(f)).sort();
assert.equal(parts.length,16);
const packed=Buffer.concat(parts.map(f=>fs.readFileSync(path.join(engine,f))));
assert.equal(packed.readUInt32LE(4),0,'gzip timestamp must be deterministic');
assert.deepEqual(gunzipSync(packed),fs.readFileSync(path.join(engine,'mujoco.wasm')));

async function check(browser,scenario){
  const page=await browser.newPage();
  const network=[],errors=[];
  let active=0,peak=0;
  const count=suffix=>network.filter(url=>url.endsWith(suffix)).length;
  page.on('pageerror',e=>errors.push(e.message));
  if(scenario==='legacy')await page.addInitScript(()=>{globalThis.DecompressionStream=undefined});
  await page.route('**/*',async route=>{
    const url=new URL(route.request().url()),f=url.pathname;
    if(f.endsWith('/robot.xml'))return route.fulfill({path:'.d1-mjcf/robot.xml'});
    if(url.host!=='localhost')return route.abort();
    const file=path.join(site,f==='/'?'index.html':f);
    if(!fs.existsSync(file))return route.abort();
    network.push(f);
    if(f.endsWith('.bin')){
      assert.match(url.search,/^\?v=[0-9a-f]{12}$/);
      peak=Math.max(peak,++active);
      await new Promise(resolve=>setTimeout(resolve,35));
      active--;
      if(scenario==='missing'&&f.endsWith('part-00.bin'))return route.fulfill({status:404});
      if(scenario==='corrupt'&&f.endsWith('part-01.bin')&&count(f)===1){
        return route.fulfill({body:'corrupt'});
      }
      if(scenario==='network'&&f.endsWith('part-02.bin')&&count(f)===1){
        return route.abort('timedout');
      }
    }
    return route.fulfill({path:file});
  });
  try{
    await page.goto('http://localhost/?route=nav_hub&motionSeed=42&challenge=peak');
    await page.waitForFunction(()=>packet?.status==='ready',null,{timeout:15000});
    const full=['legacy','missing'].includes(scenario);
    assert.equal(count('.wasm'),Number(full));
    assert.equal(count('drive_adapter.js'),0);
    assert.ok(peak<=3);
    if(!full){
      assert.equal(count('.bin'),parts.length+Number(scenario!=='clean'));
      assert.ok(parts.every(part=>count(part)>=1));
    }
    if(scenario==='legacy')assert.equal(count('.bin'),0);
    await page.click('#runLocal');
    await page.waitForFunction(()=>packet?.t>.35);
    assert.deepEqual(errors,[]);
    console.log('PASS',scenario,{parts:count('.bin'),peak,wasm:count('.wasm')});
  }finally{await page.close()}
}

(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader']});
  try{
    for(const scenario of ['clean','corrupt','network','missing','legacy'])await check(browser,scenario);
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
