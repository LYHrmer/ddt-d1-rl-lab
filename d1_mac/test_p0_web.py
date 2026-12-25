"""Exercise the actual deployed comparison controls on both simulator engines."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def bench(site,out):
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    jobs=[dict(map=course,x=15.5,y=-8,dt=dt,choice=None,preference='eco',mode=mode,name=course)
          for dt in [60,40] for course in ['linkHub','linkChain','linkRoll']
          for mode in ['energy','robust','peak','mean']]
    with TemporaryDirectory() as tmp:
        filename=Path(tmp)/'bench.jsonl'
        filename.write_text(''.join(json.dumps(r)+'\n' for r in jobs))
        ps=[]
        for native in [True,False]:
            for i in range(3):
                path=Path(tmp)/f'{native}-{i}.log'
                with path.open('w') as f:
                    cmd=['node','d1_mac/test_route_cost.mjs',str(site),'--strict',
                         '--jobs='+str(filename),f'--shard={i}/3']
                    if native:
                        cmd.append('--native')
                    ps.append((path,subprocess.Popen(cmd,stdout=f,env=dict(os.environ,PYTHON=sys.executable))))
        codes=[p.wait() for _,p in ps]
        if any(codes):
            raise RuntimeError(codes)
        rows=[json.loads(line) for path,_ in ps for line in path.read_text().splitlines()]
    assert len(rows)==2*len(jobs)
    keys=['map','dt','mode','engine','decision','actual','success','seconds','distance']
    metrics=['batteryJ','peakW','peak100W']
    def key(r):
        return tuple(r[k] for k in keys[:3])
    with out.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(keys+metrics+['Jm'])
        for task in jobs:
            matches=sorted((r for r in rows if key(task)==key(r)),key=lambda r:r['engine'])
            a,b=matches
            assert a['engine']=='native' and b['engine']=='wasm' and a['decision']==b['decision']
            for r in matches:
                assert r['success'] and r['completed']
                if r['mode']!='energy':
                    assert r['route']['predicted'].get('p0')
                e=r['energy']
                assert e['peakW']>=e['peak100W']>0 and e['overloadJ']==0
                w.writerow([r[k] for k in keys]+[round(e[k],5) for k in metrics]+
                           [round(e['batteryJ']/r['distance'],5)])
    print(len(rows),'automatic arrivals across both engines, route choices matched')


if __name__=='__main__':
    bench(*sys.argv[1:])
