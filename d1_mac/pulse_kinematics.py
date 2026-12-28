"""Fixed first-order mass model compiled at the encoder home pose."""
import json
import numpy as np
import mujoco as mj
from .pulse_env import example,create
from .pulse_policy import ROOT


def linearize():
    p=create(example()).p
    d=p.d
    d.qpos[3:7]=[1,0,0,0]
    d.qpos[7:]=np.tile([0,.8,-1.5,0],4)
    mj.mj_forward(p.m,d)
    r=d.subtree_com[p.b]-d.geom_xpos[p.w].mean(0)
    jac=np.zeros((3,p.m.nv))
    buf=np.zeros_like(jac)
    mj.mj_jacSubtreeCom(p.m,d,jac,p.b)
    for w in p.w:
        mj.mj_jacGeom(p.m,d,buf,None,w)
        jac-=buf/4
    # Ignore wheel rotation, including vendor hub eccentricity of a few microns.
    jac[:,9:22:4]=0
    return np.column_stack([r-jac[:,6:22]@d.qpos[7:23],jac[:,6:22]])


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/'kinematics.json').write_text(json.dumps(linearize().tolist()))
