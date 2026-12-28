"""Historical failure diagnosis only. Reference positions are never actor inputs."""
import json
from concurrent.futures import ProcessPoolExecutor
from .reef_flex_eval import read,actor,trial
from .tack_policy import ROOT


def measure(g):
    samples=[]
    def trace(s,initial):
        if s.sense.bypass and (s.p.tick%10==0 or s.terminal):
            values=[s.p.d.time,*s.sensors.travel[:2],*s.sensors.velocity[:2],
                    s.sense.yaw,*s.sense.bypass,*s.p.d.qpos[:2]]
            samples.append([round(float(v),4) for v in values])
    r=trial(g['scene'],actor('reef'),trace)
    assert g['runs']['reef']==r
    return r['name'],samples


if __name__=='__main__':
    with ProcessPoolExecutor(5) as p:
        rows=dict(p.map(measure,[g for g in read('regress')['rows'] if not g['runs']['reef']['passed']]))
    (ROOT/'look.json').write_text(json.dumps(rows))
