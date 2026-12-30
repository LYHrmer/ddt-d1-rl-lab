// A 200 response to a Range request must be consumed once and validated.
const assert=require('node:assert/strict'),fs=require('node:fs'),crypto=require('node:crypto');
globalThis.location=new URL('https://localhost/driver');
require('./drive_oem.js');
const transport=require('./reef_mesh_index.json');
const data=fs.readFileSync('.d1-mjcf/meshes/base_link.STL');
const digest=crypto.createHash('sha256').update(data).digest('hex');
assert(transport.parts[digest].length>2);
(async()=>{
  let cached=new Map(),n=0;
  globalThis.caches={open:async()=>({
    match:async key=>cached.get(key)?.clone(),
    put:async(key,r)=>cached.set(key,r)
  })};
  globalThis.fetch=async(url,opts)=>{
    n++;assert.equal(opts.headers.Range,'bytes=0-'+(transport.block-1));
    return new Response(data);
  };
  const load=()=>d1Verified(['/mesh.STL'],digest,data.length,transport);
  assert.deepEqual(Buffer.from(await load()),data);
  assert.deepEqual(Buffer.from(await load()),data);
  assert.equal(n,1);
  cached.clear();
  const wrong=Buffer.from(data);
  wrong[300]^=1;
  globalThis.fetch=async()=>new Response(wrong);
  await assert.rejects(load(),/D1 上游下载或校验失败/);
  assert.equal(cached.size,0);
  globalThis.fetch=async()=>new Response(data.subarray(1));
  await assert.rejects(load(),/D1 上游下载或校验失败/);
  assert.equal(cached.size,0);
  console.log('PASS 200 fallback, single transfer, verified reload, corrupt and truncated STL rejected');
})().catch(e=>{console.error(e);process.exitCode=1});
