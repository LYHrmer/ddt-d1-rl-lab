"""Deploy Span with the same sensor boundary and brake scorer as Prism."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/span'
MODULES=('span_driver.js','span_io.js','span_policy.js','span_value.js')


def add(data):
    data['navChallenges']['nav_hub'].update(span=[],span_stop=[],span_pair_stop=[])
    data['span']=dict(data['prism'],span=json.loads((ROOT/'actor.json').read_text()))
    data['spanTerrain']=dict(data['prismTerrain'],challenge='span')
    data['spanStopTerrain']=dict(data['prismStopTerrain'],challenge='span_stop')
    # Change only the height of rail two. No route ID or stop hint is
    # included in the controller parameters.
    movers=[dict(b) for b in data['spanTerrain']['movers']]
    movers[1].update(z=.10,hz=.10)
    data['spanPairStopTerrain']=dict(data['spanTerrain'],movers=movers,challenge='span_pair_stop')


def inject(sources):
    from .span_policy import OPTIONS
    marker='/* Span options */null'
    policy=sources['span_policy.js']
    if policy.count(marker)!=1:
        raise ValueError('Span action injection point changed')
    table=json.dumps(OPTIONS,allow_nan=False,separators=(',',':'))
    sources['span_policy.js']=policy.replace(marker,table)


def extend(sources):
    inject(sources)
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&['span','span_stop','span_pair_stop'].includes(challenge)){
    if(!spanSession||reset||spanSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      if(vaultSession){vaultSession.dispose();vaultSession=null}
      if(prismSession){prismSession.dispose();prismSession=null}
      spanSession?.dispose();
      const terrain=challenge==='span'?params.spanTerrain:
        challenge==='span_stop'?params.spanStopTerrain:params.spanPairStopTerrain;
      spanSession=new SpanSession(M,robot,terrain,params.span,now);
    }
    return spanSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(spanSession){spanSession.dispose();spanSession=null}
  if(stairPolicy==='span')throw Error('Span 仅支持移动横障和主动制动试验道');
"""
    adapter=sources['drive_adapter.js']
    if adapter.count(marker)!=1:
        raise ValueError('Span adapter entry changed')
    head="import {SpanSession} from './span_driver.js';\nlet spanSession;\n"
    sources['drive_adapter.js']=head+adapter.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'span')
    pack(site,out,policy='span')
    chunks(site,'span')
