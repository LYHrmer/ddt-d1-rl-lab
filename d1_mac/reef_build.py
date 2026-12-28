"""Publish the joint option alongside the prior modes. Keep their source seals."""
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks
from .sail_build import extend as prior


def extend(sources):
    prior(sources)
    js=sources['drive_adapter.js']
    for old,new in [
        ('this.orbit=weights.sailEnabled?', 'this.orbit=weights.reefEnabled?new Reef(weights,flankCloud):weights.sailEnabled?'),
        ("'arc','sail']", "'arc','sail','reef']"),
        ("['sail','arc','orbit'", "['reef','sail','arc','orbit'"),
        ('...params,sailEnabled:',"...params,reefEnabled:mode==='reef',sailEnabled:"),
        ('if(actor.orbit)extra.orbitActions=', 'if(actor.orbit?.profile)extra.reefPlan=actor.orbit.profile;\n  if(actor.orbit)extra.orbitActions='),
    ]:
        assert old in js
        js=js.replace(old,new)
    sources['drive_adapter.js']="import {Reef} from './reef_policy.js';\n"+js


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'reef')
    pack(site,out,policy='reef')
    chunks(site,'reef')
