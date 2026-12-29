"""Compile two Vault lanes with the same measured inputs and motor loop as Keel."""
import json
from pathlib import Path
import sys
from .arc_local import pack
from .arc_web import build
from .sail_start import build as chunks

ROOT=Path(__file__).parent/'results/vault'
MODULES=('vault_driver.js','vault_io.js','vault_policy.js','vault_gap.js')


def add(data):
    data['navChallenges']['nav_hub'].update(vault=[],vault_stop=[])
    data['vault']=dict(data['keel'],vault=json.loads((ROOT/'actor.json').read_text())['w'],
                       gap=json.loads((ROOT/'gap.json').read_text()))
    data['vaultTerrain']=dict(data['keelTerrain'],challenge='vault')
    data['vaultStopTerrain']=dict(data['keelStopTerrain'],challenge='vault_stop')


def extend(sources):
    # Only the deployed controller class changes. Preserve defaults for Keel.
    # Expose the existing simulation-free I/O loop to the native parity test.
    def edit(file,old,new):
        if sources[file].count(old)!=1:
            raise ValueError('Vault dependency changed: '+file+' '+old)
        sources[file]=sources[file].replace(old,new)
    # Invoke the extra lead after the current depth observation updates
    # the track. Keel keeps its original horizon when no hook is present.
    sources['keel_policy.js'] += '\nexport {fit};\n'
    edit('keel_policy.js','+.018*w[2]*this.relief;',
         '+.018*w[2]*this.relief+(this.horizonAdjust?.(pos,v)??0);')
    edit('keel_io.js','constructor(weights){','constructor(weights,Policy=Keel){')
    edit('keel_io.js','new Keel(structuredClone(weights))','new Policy(structuredClone(weights))')
    edit('keel_driver.js','constructor(M,robot,terrain,weights,now){',
         'constructor(M,robot,terrain,weights,now,Controller=KeelController){')
    edit('keel_driver.js','super(M,robot,terrain,weights,now,KeelController);',
         'super(M,robot,terrain,weights,now,Controller);')
    marker='  const now=performance.now();'
    dispatch="""
  if(course==='nav_hub'&&(challenge==='vault'||challenge==='vault_stop')){
    if(!vaultSession||reset||vaultSession.spec.challenge!==challenge){
      if(sim){sim.dispose();sim=null}
      if(axisSession){axisSession.dispose();axisSession=null}
      if(keelSession){keelSession.dispose();keelSession=null}
      vaultSession?.dispose();
      const terrain=challenge==='vault'?params.vaultTerrain:params.vaultStopTerrain;
      vaultSession=new VaultSession(M,robot,terrain,params.vault,now);
    }
    return vaultSession.drive(now,{speed,side,turn,stop,paused},opticalGrid,navigationRanges);
  }
  if(vaultSession){vaultSession.dispose();vaultSession=null}
  if(stairPolicy==='vault')throw Error('Vault 仅支持移动横障和主动制动试验道');
"""
    edit('drive_adapter.js',marker,marker+dispatch)
    sources['drive_adapter.js']="import {VaultSession} from './vault_driver.js';\nlet vaultSession;\n"+sources['drive_adapter.js']


if __name__=='__main__':
    site,out=map(Path,sys.argv[1:])
    build(site,'vault')
    pack(site,out,policy='vault')
    chunks(site,'vault')
