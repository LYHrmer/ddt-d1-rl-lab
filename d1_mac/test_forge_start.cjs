// Execute the actual public loader with interrupted, corrupt and slow streams.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const assert=require('node:assert/strict'),crypto=require('node:crypto').webcrypto;
const site=process.argv[2];
const page=fs.readFileSync(path.join(site,'forge-start.html'),'utf8');
const {parts}=JSON.parse(page.match(/const \{parts,assets\}=(.*);/)[1]);
const script=page.split('<script>')[1].split('</script>')[0];
async function test(persistent){
  const nodes={},hits=new Map(),saved=new Map();
  let complete=0,damaged=true,assembled;
  const document={getElementById:id=>nodes[id]??={},querySelector:()=>({}),
    open(){},write(s){assembled=s},close(){complete++}};
  const mock=async url=>{
    const sha=url.split('/').at(-1).slice(0,-4);
    const n=(hits.get(sha)||0)+1;hits.set(sha,n);
    if(sha===parts[0]&&damaged&&(persistent||n<4))throw Error('disconnect');
    if(sha===parts[1]&&n===1)return new Response(Uint8Array.of(7));
    const data=fs.readFileSync(path.join(site,'sail-parts',sha+'.bin'));
    if(sha===parts[2]&&n===1)return new Response(data.subarray(0,data.length-1));
    if(sha===parts[3]&&n===1)return new Response(new Uint8Array(192*1024+1));
    return new Response(new ReadableStream({start(c){
      c.enqueue(data.subarray(0,100));c.enqueue(data.subarray(100));c.close();
    }}));
  };
  const ctx={document,location:{href:'https://localhost/forge-start.html'},URL,crypto,
    Blob,Response,AbortController,DecompressionStream,fetch:mock,
    caches:{open:async()=>({match:async k=>saved.get(k)?.clone(),put:async(k,v)=>saved.set(k,v)})},
    setTimeout:(f,ms)=>setTimeout(f,ms<=6000?0:ms),clearTimeout};
  await vm.runInNewContext(script,ctx);
  if(!complete)console.log(nodes.info,nodes.status,hits.size,saved.size);
  if(persistent){
    assert.equal(complete,0);assert.equal(hits.get(parts[0]),12);
    assert.equal(saved.size,parts.length-1);assert(!nodes.retry.disabled);
    damaged=false;
    await Promise.all([nodes.retry.onclick(),nodes.retry.onclick()]);
  }
  assert.equal(complete,1);assert.equal(saved.size,parts.length);
  assert(assembled.includes('forge_pair_stop'));
  for(let i=1;i<parts.length;i++)assert.equal(hits.get(parts[i]),i<4?2:1);
  assert.equal(hits.get(parts[0]),persistent?13:4);
  console.log('PASS',persistent?'bounded retry + manual resume':'automatic recovery',parts.length,'verified blocks');
}
test(false).then(()=>test(true)).catch(e=>{console.error(e);process.exitCode=1});
