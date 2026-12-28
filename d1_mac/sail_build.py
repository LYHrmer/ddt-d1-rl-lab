"""Extend the sealed Arc modules in the deployed build, leaving their hashes intact."""
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build


def extend(sources):
    adapter=sources['drive_adapter.js']
    for old,new in [
        ('this.orbit=weights.arcEnabled?', 'this.orbit=weights.sailEnabled?new Sail(weights,flankCloud):weights.arcEnabled?'),
        ("'orbit','arc']", "'orbit','arc','sail']"),
        ("['arc','orbit'", "['sail','arc','orbit'"),
        ('...params,arcEnabled:',"...params,sailEnabled:mode==='sail',arcEnabled:"),
        ('if(this.orbit?.bypass)[speed,vy,yaw_rate]', 'if(this.orbit?.sail&&this.orbit.bypass)this.vector.heading=0;\n      if(this.orbit?.bypass)[speed,vy,yaw_rate]'),
    ]:
        assert old in adapter
        adapter=adapter.replace(old,new)
    sources['drive_adapter.js']="import {Sail} from './sail_policy.js';\nimport {flankCloud} from './jump_vision.js';\n"+adapter
    vision=sources['jump_vision.js']
    begin=vision.index('  const {d,cam,rot,yaw}',vision.index('export function lateralSpace'))
    end=vision.index('  const p=expose',begin)
    sources['jump_vision.js']+="\nexport function flankCloud(sim){\n"+vision[begin:end]+"""  return expose(sim,origin,rotation,[c*x+s*y,c*y-s*x,z],c,s,flank);
}
"""


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'sail')
    pack(site,out,policy='sail')
