"""Build the Nova lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/nova'
MODULES=('nova_driver.js','nova_io.js','nova_policy.js')


def add(data):
    actor=json.loads((ROOT/'actor.json').read_text())
    fields=('boundary','encoder','terminal','theta')
    data['nova']=dict(data['kite'],nova={k:actor[k] for k in fields})
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='nova'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['nova'+kind]=dict(data['span'+kind],challenge=challenge)


def extend(sources):
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['nova','nova_stop','nova_pair_stop'].includes(challenge)){
    if(!novaSession||reset||novaSession.spec.challenge!==challenge){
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
      novaSession?.dispose();
      const terrain=challenge==='nova'?params.novaTerrain:
        challenge==='nova_stop'?params.novaStopTerrain:params.novaPairStopTerrain;
      novaSession=new NovaSession(M,robot,terrain,params.nova,now);
    }
    return novaSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(novaSession){novaSession.dispose();novaSession=null}
  if(stairPolicy==='nova')throw Error('Nova 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Nova entry point changed')
    head="import {NovaSession} from './nova_driver.js';\nlet novaSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'nova')
    pack(site,out,policy='nova')
    chunks(site,'nova')
