"""Post hoc fall audit. Plant rotations are recorded after stepping, never fed back."""
from concurrent.futures import ProcessPoolExecutor
import math,json
import numpy as np
from .forge_eval import read,save,check,simulate
from .axis_replay import pitch

def measure(row):
    def replay(mode):
        frames=[]
        def record(world,a,first):
            if first:return
            p=world.p
            r=p.d.xmat[p.b]
            frames.append([a.tick*.02,a.stage,pitch(r),math.degrees(math.atan2(r[7],r[8])),
                           float(p.d.qpos[2]),a.reason])
        result=simulate(row['scene'],mode,record)
        assert json.loads(json.dumps(result,default=lambda x:x.item()))==row['runs'][mode]
        e=result['actions'][-1] if result['actions'] else {}
        end=e['t']+.02*e['duration'] if 'duration' in e else None
        return dict(state=result['state'],timeSinceRelease=None if end is None else result['end']['t']-end,
                    peakPitch=max(abs(t[2]) for t in frames),peakRoll=max(abs(t[3]) for t in frames),
                    ending=frames[-25:])
    return dict(name=row['scene']['name'],speed=row['scene']['speed'],
                runs={k:replay(k) for k in ('forge','no_power','first_stage','echo')})

def main():
    check()
    rows=read('test')['rows']+read('stress')['rows']
    falls=[r for r in rows if r['runs']['forge']['state']=='fallen']
    with ProcessPoolExecutor(2) as pool:cases=list(pool.map(measure,falls))
    print('cases',len(cases))
    for r in cases:
        a=r['runs']['forge']
        print(r['name'],a['ending'][-1][1],round(a['timeSinceRelease'],2) if a['timeSinceRelease'] is not None else None,
              round(a['peakRoll'],1),round(a['peakPitch'],1),r['runs']['no_power']['state'])
    save('falls',dict(scope='post hoc, conditioned on Forge falls',rows=cases))
if __name__=='__main__':main()
