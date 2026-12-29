"""Keep the released Axis runtime intact. Inject the Keel controller only at build time."""
import json
import math
from pathlib import Path
import sys

from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT = Path(__file__).parent/'results/keel'
MODULES = ('keel_driver.js','keel_io.js','keel_sensor.js','keel_policy.js')


def add(data):
    data['navChallenges']['nav_hub'].update(keel=[],keel_stop=[])
    data['keel'] = dict(data['axis'],keel=json.loads((ROOT/'actor.json').read_text())['w'])
    # A separate demonstration lane. The first rail is 20 cm high and
    # approaching. No stop request or rail properties reach the policy.
    cruise = data['axisTerrain']
    movers = [dict(box) for box in cruise['movers']]
    rails = [list(r) for r in cruise['rails']]
    x,a,w,phi = rails[0] = [3.90,.18,2.,.15]
    movers[0].update(x=x+a*math.sin(phi),z=.1,hz=.1)
    data['keelTerrain'] = dict(cruise,challenge='keel')
    data['keelStopTerrain'] = dict(cruise,movers=movers,rails=rails,challenge='keel_stop')


def extend(sources):
    # Share the exact same sensor sampling schedule, queue, actuator limits,
    # power-off reset, collision scorer and monitored stop suffix as Axis.
    driver = sources['axis_driver.js']
    for old,new in [
        ('constructor(M,robot,terrain,weights,now){','constructor(M,robot,terrain,weights,now,Controller=AxisController){'),
        ('new AxisController(weights)','new Controller(weights)'),
        ('if(controller.policy.veto){','if(controller.policy.veto){\n          this.brakeSample?.();'),
    ]:
        if driver.count(old)!=1:
            raise ValueError('Axis runtime changed: '+old)
        driver=driver.replace(old,new)
    sources['axis_driver.js'] = driver
    sources['axis_vision.js'] += '\nexport {roi};\n'
    js = sources['drive_adapter.js']
    marker = '  const now=performance.now();'
    if js.count(marker)!=1:
        raise ValueError('Keel dispatch point changed')
    dispatch = """
  if(course==='nav_hub'&&(challenge==='keel'||challenge==='keel_stop')){
    if(!keelSession||reset||keelSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      keelSession?.dispose();
      const terrain=challenge==='keel'?params.keelTerrain:params.keelStopTerrain;
      keelSession=new KeelSession(M,robot,terrain,params.keel,now);
    }
    return keelSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(keelSession){keelSession.dispose();keelSession=null}
  if(stairPolicy==='keel')throw Error('Keel 仅支持移动横障和主动制动试验道');
"""
    sources['drive_adapter.js'] = "import {KeelSession} from './keel_driver.js';\nlet keelSession;\n" + js.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'keel')
    pack(site,out,policy='keel')
    chunks(site,'keel')
