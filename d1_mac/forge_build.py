"""Build the Forge lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/forge'
MODULES=('forge_driver.js','forge_io.js','forge_policy.js')


def add(data):
    actor=json.loads((ROOT/'actor.json').read_text())
    data['forge']=dict(data['nova'],forge=actor['forge'])
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='forge'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['forge'+kind]=dict(data['span'+kind],challenge=challenge)


def extend(sources):
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['forge','forge_stop','forge_pair_stop'].includes(challenge)){
    if(!forgeSession||reset||forgeSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      if(spanSession){spanSession.dispose();spanSession=null}
      if(leverSession){leverSession.dispose();leverSession=null}
      if(pivotSession){pivotSession.dispose();pivotSession=null}
      if(cedarSession){cedarSession.dispose();cedarSession=null}
      if(vistaSession){vistaSession.dispose();vistaSession=null}
      if(kiteSession){kiteSession.dispose();kiteSession=null}
      if(apexSession){apexSession.dispose();apexSession=null}
      if(novaSession){novaSession.dispose();novaSession=null}
      if(echoSession){echoSession.dispose();echoSession=null}
      forgeSession?.dispose();
      const terrain=challenge==='forge'?params.forgeTerrain:
        challenge==='forge_stop'?params.forgeStopTerrain:params.forgePairStopTerrain;
      forgeSession=new ForgeSession(M,robot,terrain,params.forge,now);
    }
    return forgeSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(forgeSession){forgeSession.dispose();forgeSession=null}
  if(stairPolicy==='forge')throw Error('Forge 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Forge entry point changed')
    head="import {ForgeSession} from './forge_driver.js';\nlet forgeSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'forge')
    pack(site,out,policy='forge')
    chunks(site,'forge')
