"""Keep all prior controllers selectable on Pages."""
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks
from .reef_build import extend as earlier


def extend(sources):
    earlier(sources)
    js=sources['drive_adapter.js']
    for old,new in [
        ('this.orbit=weights.reefEnabled?', 'this.orbit=weights.tackEnabled?new Tack(weights,flankCloud):weights.reefEnabled?'),
        ("'sail','reef']", "'sail','reef','tack']"),
        ("['reef','sail'", "['tack','reef','sail'"),
        ('...params,reefEnabled:',"...params,tackEnabled:mode==='tack',reefEnabled:"),
    ]:
        assert old in js
        js=js.replace(old,new)
    sources['drive_adapter.js']="import {Tack} from './tack_policy.js';\n"+js


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'tack')
    pack(site,out,policy='tack')
    chunks(site,'tack')
