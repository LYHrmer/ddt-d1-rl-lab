"""Build the Lever lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/lever'
MODULES=('lever_driver.js','lever_io.js','lever_policy.js','lever_value.js')


def add(data):
    data['lever']=dict(data['span'],lever=json.loads((ROOT/'actor.json').read_text()))
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='lever'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['lever'+kind]=dict(data['span'+kind],challenge=challenge)


def inject(sources):
    from .lever_policy import OPTIONS
    marker='/* Lever options */null'
    policy=sources['lever_policy.js']
    if policy.count(marker)!=1 or not OPTIONS:
        raise ValueError('Lever action table missing or already injected')
    table=json.dumps(OPTIONS,allow_nan=False,separators=(',',':'))
    sources['lever_policy.js']=policy.replace(marker,table)


def extend(sources):
    inject(sources)
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['lever','lever_stop','lever_pair_stop'].includes(challenge)){
    if(!leverSession||reset||leverSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      leverSession?.dispose();
      const terrain=challenge==='lever'?params.leverTerrain:
        challenge==='lever_stop'?params.leverStopTerrain:params.leverPairStopTerrain;
      leverSession=new LeverSession(M,robot,terrain,params.lever,now);
    }
    return leverSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(leverSession){leverSession.dispose();leverSession=null}
  if(stairPolicy==='lever')throw Error('Lever 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Lever entry point changed')
    head="import {LeverSession} from './lever_driver.js';\nlet leverSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'lever')
    pack(site,out,policy='lever')
    chunks(site,'lever')
