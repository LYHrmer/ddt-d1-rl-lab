"""Axis web deployment. The terrain and controller are separate payloads."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from .arc_local import pack
from .arc_web import build
from .axis_sensor import install
from .sail_start import build as chunks

ROOT = Path(__file__).parent/'results/axis'
MODULES = ('axis_driver.js','axis_io.js','axis_vision.js','axis_sensor.js','axis_policy.js')


def add(data):
    doc = ET.Element('mujoco')
    install(doc)
    sensors = ET.tostring(doc.find('sensor'), encoding='unicode')
    data['navChallenges']['nav_hub']['axis'] = []
    data['axis'] = dict(data['flux'],axis=json.loads((ROOT/'actor.json').read_text())['w'])
    # Use precisely the same independent demonstration course as Flux.
    data['axisTerrain'] = dict(data['fluxTerrain'],sensors=sensors)


def extend(sources):
    js = sources['drive_adapter.js']
    marker = '  const now=performance.now();'
    if js.count(marker)!=1:
        raise ValueError('Axis dispatch point changed')
    dispatch = """
  if(course==='nav_hub'&&challenge==='axis'){
    if(!axisSession||reset){
      if(sim){sim.dispose();sim=null}
      axisSession?.dispose();
      axisSession=new AxisSession(M,robot,params.axisTerrain,params.axis,now);
    }
    return axisSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(axisSession){axisSession.dispose();axisSession=null}
  if(stairPolicy==='axis')throw Error('Axis 仅支持连续移动横障试验道');
"""
    sources['drive_adapter.js'] = "import {AxisSession} from './axis_driver.js';\nlet axisSession;\n" + js.replace(marker,marker+dispatch)


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'axis')
    pack(site,out,policy='axis')
    chunks(site,'axis')
