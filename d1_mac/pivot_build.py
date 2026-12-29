"""Build the Pivot lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/pivot'
MODULES=('pivot_driver.js','pivot_io.js','pivot_policy.js','pivot_value.js')


def add(data):
    data['pivot']=dict(data['span'],pivot=json.loads((ROOT/'actor.json').read_text()))
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='pivot'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['pivot'+kind]=dict(data['span'+kind],challenge=challenge)


def extend(sources):
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['pivot','pivot_stop','pivot_pair_stop'].includes(challenge)){
    if(!pivotSession||reset||pivotSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      pivotSession?.dispose();
      const terrain=challenge==='pivot'?params.pivotTerrain:
        challenge==='pivot_stop'?params.pivotStopTerrain:params.pivotPairStopTerrain;
      pivotSession=new PivotSession(M,robot,terrain,params.pivot,now);
    }
    return pivotSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(pivotSession){pivotSession.dispose();pivotSession=null}
  if(stairPolicy==='pivot')throw Error('Pivot 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Pivot entry point changed')
    head="import {PivotSession} from './pivot_driver.js';\nlet pivotSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'pivot')
    pack(site,out,policy='pivot')
    chunks(site,'pivot')
