"""Generate only transport checksums from authenticated local vendor files."""
from hashlib import sha256
import json
from pathlib import Path
from .fetch_meshes import MESHES,mesh_dir


def index():
    block=224*1024
    parts={}
    for name,(size,digest) in MESHES.items():
        data=(mesh_dir()/name).read_bytes()
        if len(data)!=size or sha256(data).hexdigest()!=digest:
            raise ValueError(name)
        if size>block:
            parts[digest]=[sha256(data[i:i+block]).hexdigest() for i in range(0,size,block)]
    return dict(block=block,parts=parts)


if __name__=='__main__':
    Path(__file__).with_name('reef_mesh_index.json').write_text(json.dumps(index(),indent=2)+'\n')
