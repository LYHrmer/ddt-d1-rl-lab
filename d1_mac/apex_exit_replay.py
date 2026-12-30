"""Separate, inspectable trajectory pairs for the exit diagnostic."""
import sys,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .apex_exit_eval import digest,read,save,simulate
from .apex_replay import make,write,assets
from .span_review import missed

def capture(item):
    return make(item,simulate,'handoff')

def generate(out):
    assert digest()==read('exit_lock')
    selected=[]
    pool=read('exit_stress')['rows']
    for ref in ('apex','timeout_exit','direct'):
        for a,b in ((False,True),(True,False),(False,False),(True,True)):
            candidates=[r for r in pool if r['runs'][ref]['fast']==a and r['runs']['handoff']['fast']==b]
            if not candidates:continue
            row=max(candidates,key=lambda r:(missed(r['runs'][ref]),len(r['runs']['handoff']['actions'])))
            selected.append(('stress',row,ref,False))
    bundle=assets()
    with ProcessPoolExecutor(3) as workers:
        rows=list(workers.map(capture,[(bundle[2],item) for item in selected]))
    data=write(out,bundle,rows,True)
    data['sha256']=hashlib.sha256((out/'D1-Apex-Exit.html').read_bytes()).hexdigest()
    save('exit_replay',data)
    print(len(rows),'exit pairs',flush=True)

if __name__=='__main__':generate(Path(sys.argv[1]))
