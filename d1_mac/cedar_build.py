"""Build the Cedar lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/cedar'
MODULES=('cedar_driver.js','cedar_io.js','cedar_policy.js','cedar_value.js')


def add(data):
    actor=json.loads((ROOT/'actor.json').read_text())
    data['cedar']=dict(data['span'],cedar={k:actor[k] for k in ('model','predict')})
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='cedar'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['cedar'+kind]=dict(data['span'+kind],challenge=challenge)


def extend(sources):
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['cedar','cedar_stop','cedar_pair_stop'].includes(challenge)){
    if(!cedarSession||reset||cedarSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      cedarSession?.dispose();
      const terrain=challenge==='cedar'?params.cedarTerrain:
        challenge==='cedar_stop'?params.cedarStopTerrain:params.cedarPairStopTerrain;
      cedarSession=new CedarSession(M,robot,terrain,params.cedar,now);
    }
    return cedarSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(cedarSession){cedarSession.dispose();cedarSession=null}
  if(stairPolicy==='cedar')throw Error('Cedar 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Cedar entry point changed')
    head="import {CedarSession} from './cedar_driver.js';\nlet cedarSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'cedar')
    pack(site,out,policy='cedar')
    chunks(site,'cedar')
