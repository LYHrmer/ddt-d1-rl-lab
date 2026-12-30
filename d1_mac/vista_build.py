"""Build the Vista lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/vista'
MODULES=('vista_driver.js','vista_io.js','vista_policy.js')


def add(data):
    actor=json.loads((ROOT/'actor.json').read_text())
    heads=dict(stop=actor['heads']['stop'])
    data['vista']=dict(data['span'],cedar=dict(model=actor['free']['model'],predict=actor['motor']['predict']),
                       vista=dict(heads=heads,reach=actor['reach']))
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='vista'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['vista'+kind]=dict(data['span'+kind],challenge=challenge)


def extend(sources):
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['vista','vista_stop','vista_pair_stop'].includes(challenge)){
    if(!vistaSession||reset||vistaSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      if(cedarSession){cedarSession.dispose();cedarSession=null}
      vistaSession?.dispose();
      const terrain=challenge==='vista'?params.vistaTerrain:
        challenge==='vista_stop'?params.vistaStopTerrain:params.vistaPairStopTerrain;
      vistaSession=new VistaSession(M,robot,terrain,params.vista,now);
    }
    return vistaSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(vistaSession){vistaSession.dispose();vistaSession=null}
  if(stairPolicy==='vista')throw Error('Vista 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Vista entry point changed')
    head="import {VistaSession} from './vista_driver.js';\nlet vistaSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'vista')
    pack(site,out,policy='vista')
    chunks(site,'vista')
