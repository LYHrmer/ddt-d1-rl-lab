// Exercise every supplemental comparison without network access.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader','--disable-background-networking']});
  try{
    const p=await browser.newPage({viewport:{width:1440,height:1060}});
    const errors=[];
    p.on('pageerror',e=>errors.push(e.message));
    await p.route(/^https?:/,r=>{errors.push(r.request().url());return r.abort()});
    await p.goto(pathToFileURL(process.argv[2]).href);
    await p.waitForFunction(()=>window.replay,null,{timeout:120000});
    const count=await p.evaluate(async()=>{
      for(let j=0;j<replay.count;j++){
        await replay.pick(j);
        const [a,b]=replay.row.tracks;
        if(b.policy!=='handoff'||a.frames[0].poses.length!==36||b.frames[0].poses.length!==36||
           a.frames.some((f,i)=>b.frames[i]&&JSON.stringify(f.railX)!==JSON.stringify(b.frames[i].railX)))
          throw Error('mesh or clock mismatch');
        for(const t of [0,replay.total*.5,replay.total])replay.seek(t);
      }
      return replay.count;
    });
    assert.deepEqual(errors,[]);
    console.log('PASS',count,'offline pairs, OEM mounts and aligned rails');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
