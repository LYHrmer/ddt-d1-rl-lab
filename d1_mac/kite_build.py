"""Build the Kite lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/kite'
MODULES=('kite_driver.js','kite_io.js','kite_policy.js')


def add(data):
    actor=json.loads((ROOT/'actor.json').read_text())
    vault=data['vault']
    fields=('motor','balance','fk','goal','flow','keel','vault','gap')
    params={k:vault[k] for k in fields}
    # Ship only the timing calibration and balance tail of the old bank.
    params['motor']=params['motor'][:3]+params['motor'][-4:]
    data['kite']=dict(params,kite={k:actor[k] for k in ('body','adjust','route','reach','stop')})
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='kite'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['kite'+kind]=dict(data['span'+kind],challenge=challenge)


def extend(sources):
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['kite','kite_stop','kite_pair_stop'].includes(challenge)){
    if(!kiteSession||reset||kiteSession.spec.challenge!==challenge){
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
      kiteSession?.dispose();
      const terrain=challenge==='kite'?params.kiteTerrain:
        challenge==='kite_stop'?params.kiteStopTerrain:params.kitePairStopTerrain;
      kiteSession=new KiteSession(M,robot,terrain,params.kite,now);
    }
    return kiteSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(kiteSession){kiteSession.dispose();kiteSession=null}
  if(stairPolicy==='kite')throw Error('Kite 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Kite entry point changed')
    head="import {KiteSession} from './kite_driver.js';\nlet kiteSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'kite')
    pack(site,out,policy='kite')
    chunks(site,'kite')
