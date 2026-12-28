"""One-request application bundle for slow networks. No vendor models included."""
import base64
import gzip
from pathlib import Path
import sys
from .arc_local import pack


def build(site,policy='arc'):
    # Both transports use the same renderer, weights and engine digest.
    packed=site/(policy+'.html')
    pack(site,packed,public=True,policy=policy)
    raw=packed.read_bytes()
    page=base64.b64encode(gzip.compress(raw,6,mtime=0)).decode()
    packed.write_text(("""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>本末科技 D1 · Arc</title>
<body style="background:#0b1723;color:#d8edf4;font:17px system-ui;padding:5vw">
<p>正在解压 D1 驾驶引擎和 Arc 控制器…</p>
<script>
(async()=>{
 const bytes=Uint8Array.from(atob('"""+page+"""'),c=>c.charCodeAt(0));
 const html=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
 document.open();document.write(html);document.close();
})().catch(()=>document.querySelector('p').textContent='无法解压，请使用新版 Chrome 或 Safari。');
</script></body></html>""").replace("· Arc","· "+policy.title()).replace("和 Arc ","和 "+policy.title()+" "))


if __name__=='__main__':
    build(Path(sys.argv[1]))
