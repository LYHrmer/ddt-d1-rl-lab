// Verify that an interrupted OEM transfer can continue across a page reload.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
const transport=require('./reef_mesh_index.json');
const data=fs.readFileSync('.d1-mjcf/meshes/base_link.STL');
const digest=crypto.createHash('sha256').update(data).digest('hex');
const entry='https://localhost/mesh-check';
const source=fs.readFileSync(path.join(__dirname,'drive_oem.js'),'utf8');

(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking']});
  try{
    const page=await browser.newPage();
    let offline=true;
    const ranges=[];
    await page.route(/^https?:/,async route=>{
      if(route.request().url()===entry)return route.fulfill({contentType:'text/html',body:'<!doctype html>'});
      const range=route.request().headers().range;
      if(!range)return route.abort();
      const [,lo,hi]=range.match(/^bytes=(\d+)-(\d+)$/);
      if(offline&&Number(lo)>=2*transport.block)return route.abort();
      ranges.push(Number(lo));
      return route.fulfill({status:206,body:data.subarray(Number(lo),Number(hi)+1),
        headers:{'Content-Range':'bytes '+lo+'-'+hi+'/'+data.length}});
    });
    const open=async()=>{
      await page.goto(entry);
      await page.addScriptTag({content:source});
      return page.evaluate(async ({digest,size,transport})=>{
        const bytes=await d1Verified(['/mesh.STL'],digest,size,transport);
        return bytes.byteLength;
      },{digest,size:data.length,transport});
    };
    await assert.rejects(open(),/D1 上游下载或校验失败/);
    assert.deepEqual(ranges,[0,transport.block]);
    offline=false;
    assert.equal(await open(),data.length);
    assert.deepEqual(ranges,transport.parts[digest].map((_,i)=>i*transport.block));
    offline=true;
    const n=ranges.length;
    assert.equal(await open(),data.length);
    assert.equal(ranges.length,n);
    console.log('PASS',n,'verified chassis ranges, interrupted after two, resumed without duplication');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
