const {chromium}=require('playwright'),assert=require('node:assert/strict'),path=require('node:path');
const [site,offline,policy='sail']=process.argv.slice(2);
const entry=policy==='sail'?'start.html':policy+'-start.html';
(async()=>{
 const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader','--disable-background-networking']});
 try{
  const p=await browser.newPage({viewport:{width:1440,height:1020}});
  let warm=false,bad=true,missing,attempts=0;
  const errors=[];
  p.on('pageerror',e=>{errors.push(e.message);console.error(e.message.slice(0,120))});
  await p.route(/^https?:/,async r=>{
    const file=new URL(r.request().url()).pathname.slice(1).replace('LYHrmer/ddt-d1-rl-lab/gh-pages/','');
    if(file===entry)return r.fulfill({path:path.join(site,file),contentType:'text/html'});
    if(!warm&&/^sail-parts\/[a-f0-9]{64}\.bin$/.test(file)){
      missing??=file;
      attempts++;
      if(bad&&file===missing)return r.fulfill({body:'invalid'});
      return r.fulfill({path:path.join(site,file)});
    }
    errors.push(file);
    return r.abort();
  });
  await p.goto('https://localhost/'+entry);
  await p.waitForFunction(()=>!document.querySelector('#retry')?.disabled);
  const count=await p.evaluate(()=>document.querySelector('#status').textContent.split('/').at(-1).trim());
  const n=Number(count);
  assert.ok(n>=30);assert.equal(attempts,n+2);
  await p.setInputFiles('#local',offline);
  await p.waitForFunction(()=>document.querySelector('#result').textContent.length>0);
  const status=await p.textContent('#result');
  console.log(status);
  assert.ok(status.startsWith('12'));
  bad=false;
  await p.click('#retry');
  const ready=()=>p.waitForFunction(()=>typeof packet!=='undefined'&&packet?.status==='ready'&&
    document.querySelector('#modelDetail')?.dataset.model==='oem',null,{timeout:50000});
  await ready();
  assert.equal(attempts,n+3);
  warm=true;
  await p.reload();await ready();
  assert.equal(await p.inputValue('#challenge'),policy);
  assert.equal(await p.getAttribute('#modelDetail','data-mounts'),'22');
  assert.deepEqual(errors,[]);
  console.log('PASS all intact blocks reused on retry, warm blocks & 12 OEM assets without network');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
