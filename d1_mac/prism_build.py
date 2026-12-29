"""Deploy the Prism policy on the same two sensor-only courses as Vault."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/prism'
MODULES=('prism_driver.js','prism_io.js','prism_policy.js','prism_value.js')


def add(data):
    data['navChallenges']['nav_hub'].update(prism=[],prism_stop=[])
    data['prism']=dict(data['vault'],prism=json.loads((ROOT/'actor.json').read_text()))
    data['prismTerrain']=dict(data['vaultTerrain'],challenge='prism')
    data['prismStopTerrain']=dict(data['vaultStopTerrain'],challenge='prism_stop')


def inject(sources):
    from .prism_policy import OPTIONS
    assert all(len(row)==11 for row in OPTIONS)
    marker='/* Prism options */null'
    policy=sources['prism_policy.js']
    if policy.count(marker)!=1:
        raise ValueError('Prism action injection point changed')
    table=json.dumps(OPTIONS,allow_nan=False,separators=(',',':'))
    sources['prism_policy.js']=policy.replace(marker,table)


def extend(sources):
    inject(sources)
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&(challenge==='prism'||challenge==='prism_stop')){
    if(!prismSession||reset||prismSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      prismSession?.dispose();
      const terrain=challenge==='prism'?params.prismTerrain:params.prismStopTerrain;
      prismSession=new PrismSession(M,robot,terrain,params.prism,now);
    }
    return prismSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(prismSession){prismSession.dispose();prismSession=null}
  if(stairPolicy==='prism')throw Error('Prism 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Prism adapter entry changed')
    head="import {PrismSession} from './prism_driver.js';\nlet prismSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'prism')
    pack(site,out,policy='prism')
    chunks(site,'prism')
