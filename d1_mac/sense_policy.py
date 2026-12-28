"""One local driver. No world coordinates, obstacle IDs or contact truth in decision inputs."""
from collections import Counter
from functools import lru_cache
import json
import numpy as np
from .sense_estimator import predict,ROOT
from .fusion_policy import Fusion
from .sense_fk import Kinematics


class LocalPolicy:
    def __init__(self):
        self.fk=Kinematics()
        self.preview=Fusion()
        self.mode='stop'
        self.counts=Counter()
        self.loads=self.hubs=[0.]*4
        self.v=None

    def sample(self,packet,orientation,initial_speed):
        self.loads=predict(packet)
        self.hubs,axles,measured=self.fk.measure(packet,orientation)
        if self.v is None:
            self.v=initial_speed
        self.v+=min(.11,max(-.11,measured-self.v))
        return self.v,axles

    def active(self,key):
        self.mode=key
        self.counts[key]+=1

    def command(self,c,hint,x,y,r,speed,travel):
        """Request a crossing from fresh camera data, holding only the motor sequence."""
        c.odom=travel
        if c.global_route and c.phase in ('','done','aborted'):
            # A route supplies alignment/permission for a new corridor, never its skill.
            return 'scan' if hint=='scan' else None
        if c.phase in ('done','aborted'):
            return None
        if c.skill:
            return c.skill
        if x<=0. or y or r:
            return 'detour' if c.phase=='scan' else None
        if c.ticks<21 or (hint=='scan' and c.ticks<30):
            return 'scan'
        rail=c.view
        if not rail or rail['clipped'] or rail['landing']!='clear':
            return 'detour'
        key=option(rail,speed)
        if key=='jump' and (sum(self.loads)<65. or rail['height']>.12 or rail['depth']>.085):
            return 'detour'
        return dict(roll='roll',stairs='step',jump='jump',avoid='detour')[key]

    def arbitrate(self,c,plan,x,y,r,speed):
        """Return one velocity proposal and the selected option."""
        if c and c.phase not in ('','done','aborted'):
            self.active(dict(jump='jump',step='stairs').get(c.skill,'roll'))
            return x,y,r
        if not (x or y or r):
            self.active('stop')
            return x,y,r
        terrain=plan.get('terrain',False)
        wall=plan['detected'] or plan.get('stage')=='align' or plan['vy'] or plan['yaw_rate']
        choice=option(None,speed,terrain,bool(wall),bool(y or r))
        self.active(choice)
        if x>0 and not y and not r:
            if choice=='avoid':
                return plan['vx'],plan['vy'],plan['yaw_rate']
            if choice=='stairs':
                return plan['vx'],0.,0.
        return x,y,r


@lru_cache(None)
def router():
    params=json.loads((ROOT/'router.json').read_text())
    if params['options']!=['roll','stairs','jump','avoid']:
        raise ValueError('Invalid Sense actions')
    return (params['options'],np.array(params['centre']),np.array(params['scale']),
            [(np.array(w),np.array(b)) for w,b in params['layers']])


def option(view,speed,terrain=False,wall=False,turn=False):
    options,centre,scale,layers=router()
    if view:
        obs=[view[k] for k in ('height','depth','width','distance')]+[speed,view['landing']=='clear']
        x=np.concatenate(((np.asarray(obs)-centre)/scale,[1.,0.,0.,0.]))
    else:
        x=np.array([0.]*7+[terrain,wall,turn])
    for i,(w,b) in enumerate(layers):
        x=np.einsum('ij,j->i',w,x)+b
        if i<2:
            x=np.tanh(x)
    return options[int(x.argmax())]
