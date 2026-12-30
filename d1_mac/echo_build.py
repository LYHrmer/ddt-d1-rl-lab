"""Build the Echo lanes on the same OEM plant, terrain and telemetry as Span."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/echo'
MODULES=('echo_driver.js','echo_io.js','echo_policy.js')


def add(data):
    actor=json.loads((ROOT/'actor.json').read_text())
    data['echo']=dict(data['nova'],echo=actor['echo'])
    for kind,suffix in [('Terrain',''),('StopTerrain','_stop'),('PairStopTerrain','_pair_stop')]:
        challenge='echo'+suffix
        data['navChallenges']['nav_hub'][challenge]=[]
        data['echo'+kind]=dict(data['span'+kind],challenge=challenge)


def extend(sources):
    # Terrain is passed to the plant alone. All three lanes use the same controller.
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['echo','echo_stop','echo_pair_stop'].includes(challenge)){
    if(!echoSession||reset||echoSession.spec.challenge!==challenge){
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
      echoSession?.dispose();
      const terrain=challenge==='echo'?params.echoTerrain:
        challenge==='echo_stop'?params.echoStopTerrain:params.echoPairStopTerrain;
      echoSession=new EchoSession(M,robot,terrain,params.echo,now);
    }
    return echoSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(echoSession){echoSession.dispose();echoSession=null}
  if(stairPolicy==='echo')throw Error('Echo 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Echo entry point changed')
    head="import {EchoSession} from './echo_driver.js';\nlet echoSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'echo')
    pack(site,out,policy='echo')
    chunks(site,'echo')
