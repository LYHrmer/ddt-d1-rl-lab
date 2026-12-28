"""Pack a personal offline test page from verified local assets. Never publish it."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
from .fetch_meshes import MESHES,mesh_dir,verify_meshes


def pack(site,out,public=False,policy="arc"):
    files=[site/'controller.json']
    if not public:
        verify_meshes()
        files.extend(mesh_dir()/k for k in MESHES)
        files.append(mesh_dir().parent/'robot.xml')
    files.extend(site/'mujoco'/k for k in ('mujoco.js','mujoco.wasm','LICENSE','LICENSES_THIRD_PARTY.md'))
    def encode(path):
        return base64.b64encode(gzip.compress(path.read_bytes(),5,mtime=0)).decode()
    bundle=json.dumps({p.name:encode(p) for p in files})
    source=(site/'index.html').read_text()
    sha=hashlib.sha256((site/'mujoco/mujoco.wasm').read_bytes()).hexdigest()
    assert sha in source and source.count('return load();')==1
    # Replace transport only. XML, STL and engine still pass their release checks.
    boot="""<script>
    const archive=ARCHIVE;
    window.fetch=async path=>{
      const key=new URL(path,location.href).pathname.split('/').pop();
      if(!Object.hasOwn(archive,key))throw Error('Missing offline resource '+key);
      const bytes=Uint8Array.from(atob(archive[key]),c=>c.charCodeAt(0));
      return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')));
    };
    window.localEngine=async()=>URL.createObjectURL(new Blob([await (await fetch('mujoco.js')).text()],{type:'text/javascript'}));
    </script>""".replace('ARCHIVE',bundle)
    if public:
        assert not any(name.endswith(('.STL','.xml')) for name in json.loads(bundle))
        boot=boot.replace('window.fetch=async path=>','const remoteFetch=window.fetch.bind(window); window.fetch=async (path,opts)=>')
        boot=boot.replace("throw Error('Missing offline resource '+key)",'return remoteFetch(path,opts)')
        source=source.replace("if(!enginePack||","if(window.localEngine||!enginePack||")
    source=source.replace('<head>','<head>'+boot).replace('<link rel="modulepreload" href="./mujoco/mujoco.js">','')
    source=source.replace("const js=new URL('mujoco.js',base);","const js=new URL(await window.localEngine());")
    source=source.replace('return load();',"""const wasmBinary=new Uint8Array(await (await fetch('mujoco.wasm')).arrayBuffer());await verifyEngine(wasmBinary,'"""+sha+"""');return load({wasmBinary,locateFile:k=>k});""")
    source=source.replace('new URLSearchParams(location.search)',"new URLSearchParams(location.search||'?route=nav_hub&challenge=arc&stairPolicy=arc')")
    out.write_text(source.replace('challenge=arc&stairPolicy=arc','challenge='+policy+'&stairPolicy='+policy))


if __name__=='__main__':
    pack(*map(Path,sys.argv[1:]))
