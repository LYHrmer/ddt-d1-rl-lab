"""Split the same public packed page; include only digests for OEM assets."""
import gzip,hashlib,json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from .arc_local import pack
from .fetch_meshes import MESHES
from d1_gpu_lab import assets


def build(root):
    folder=root/'sail-parts'
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'site.html'
        pack(root,path,public=True,policy='sail')
        stream=gzip.compress(path.read_bytes(),6,mtime=0)
    parts=[]
    block=192*1024
    for start in range(0,len(stream),block):
        buf=stream[start:start+block]
        parts.append(hashlib.sha256(buf).hexdigest())
        (folder/(parts[-1]+'.bin')).write_bytes(buf)
    hashes={k:digest for k,(_,digest) in MESHES.items()}
    hashes['robot.xml']=assets.ROBOT_SHA
    template=Path(__file__).with_suffix('.html').read_text()
    (root/'start.html').write_text(template.replace('__INDEX__',json.dumps(dict(parts=parts,assets=hashes))))


if __name__=='__main__':
    build(Path(sys.argv[1]))
