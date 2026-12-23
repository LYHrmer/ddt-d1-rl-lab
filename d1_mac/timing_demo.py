"""Regenerate the original stall with both old and learned timing."""
from pathlib import Path
import argparse
import json
import hashlib

from .mixed import DT, START, K_TASK_A, US, VS, T_BODY_CAMERA, course, episode, Driver
from .timing import TimingDriver
from .timing_eval import Recorder, archived, verify, key


def demo(out,weights):
    out.mkdir(exist_ok=True,parents=True)
    speed,seed,x,layout,offset,grade = .60,43,.083,203,-.17,3.5
    metrics = {}
    data = dict(dt=DT,timing=True,camera=dict(K=K_TASK_A.tolist(),origin_body=T_BODY_CAMERA.tolist(),
                pitch_deg=30,us=US.tolist(),vs=VS.tolist()),scenes={})
    reference = archived('episodes.csv')
    for kind,drive in [('stairs',5.),('mixed',8.5)]:
        world = course(kind,seed=layout,grade=grade,offset=offset)
        metrics[kind] = {}
        clips,rear2 = {},{}
        # Keep the renderer slot names for backward compatibility. Both modes
        # use P1. The second slot now holds the old rule-based timing.
        for slot in ('auto','wheels'):
            agent = TimingDriver(seed,weights) if slot=='auto' else Driver(seed)
            mode = 'timing' if slot=='auto' else 'auto'
            control = Recorder(agent,mode)
            result,detail,frames = episode(world,control,speed,START+round(drive/speed/DT),x,True)
            control.annotate(result,detail)
            case = dict(kind=kind,seed=seed,layout=layout,offset=offset,grade_deg=grade if kind=='mixed' else 0.)
            if mode=='auto':
                verify({**case,**result},reference[key({**case,**result})])
            metrics[kind][mode] = dict(**case,result=result,risers=detail)
            if kind=='stairs':
                rear2[slot] = detail[1]['rear_flex_ms']
            print(kind,mode,result['steps_passed'],result['steps_active'],result['park_pass'],
                  'second rear flex',rear2.get(slot),flush=True)
            clips[slot] = frames
        data['scenes'][kind] = dict(profile=world.profile,clips=clips,rear2_ms=rear2)
    metrics['weights_sha256'] = hashlib.sha256(weights.read_bytes()).hexdigest()
    (out/'demo.json').write_text(json.dumps(metrics,indent=2,allow_nan=False)+'\n')
    (out/'trace.json').write_text(json.dumps(data,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path,default=Path(__file__).parent/'results/timing/timing.npz')
    args = parser.parse_args()
    demo(args.out,args.weights)
