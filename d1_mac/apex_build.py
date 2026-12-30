"""Build the Apex lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/apex'
MODULES=('apex_driver.js','apex_io.js','apex_policy.js')


def add(data):
    actor=json.loads((ROOT/'actor.json').read_text())
    fields=('center','scale','actions','heads','blend','smooth')
    data['apex']=dict(data['kite'],apex={k:actor[k] for k in fields})
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='apex'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['apex'+kind]=dict(data['span'+kind],challenge=challenge)


def extend(sources):
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['apex','apex_stop','apex_pair_stop'].includes(challenge)){
    if(!apexSession||reset||apexSession.spec.challenge!==challenge){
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
      apexSession?.dispose();
      const terrain=challenge==='apex'?params.apexTerrain:
        challenge==='apex_stop'?params.apexStopTerrain:params.apexPairStopTerrain;
      apexSession=new ApexSession(M,robot,terrain,params.apex,now);
    }
    return apexSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(apexSession){apexSession.dispose();apexSession=null}
  if(stairPolicy==='apex')throw Error('Apex 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Apex entry point changed')
    head="import {ApexSession} from './apex_driver.js';\nlet apexSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'apex')
    pack(site,out,policy='apex')
    chunks(site,'apex')
