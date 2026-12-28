"""Conditional amplitude improvement for Reef. Trained from same-prefix returns."""
import json
from functools import lru_cache
from .reef_policy import ROOT as BASE,Reef,PROFILES,inputs
from .arc_policy import infer

ROOT=BASE.parent/'reef_flex'
TIGHT=.285


def features(o,s,w,side,k):
    x=inputs(o,s,w,side,k)
    return [x[0],x[1],x[3],x[6],x[7],x[8],x[9],s[0],o[1]*5,(o[6]-.6)*4,
            abs(o[4])*12, o[25]*(1-2*side)*10]


@lru_cache(None)
def model():
    return json.loads((ROOT/'policy.json').read_text())


class Flex(Reef):
    def __init__(self,forced=None,variant='flex'):
        super().__init__(variant=variant)
        self.force_tight=forced
        self.tight=False

    def choose(self,obs):
        a=super().choose(obs)
        self.tight=False
        if self.config is not None:
            if self.force_tight is not None:
                self.tight=self.force_tight
            else:
                self.tight=narrow(obs,self.sweep,self.wall,a-3,self.config,self.mode_name,model())
        return a

    def control(self,c,x,y,r,speed,travel):
        n=len(self.events)
        result=super().control(c,x,y,r,speed,travel)
        if len(self.events)>n and self.config is not None:
            e=self.events[-1]
            width=PROFILES[self.config][0]
            e['amplitude']=TIGHT if self.tight else width
            centre,target,d=self.bypass
            self.bypass=(centre,target+(1 if e['a']==3 else -1)*(e['amplitude']-width),d)
        return result


def compact_score(x,net):
    bids=[infer(layers,x) for layers in net['advantage']]
    mean=sum(bids)/len(bids)
    sd=(sum((z-mean)**2 for z in bids)/len(bids))**.5
    return mean,sd


def narrow(o,s,w,side,k,variant,net):
    if variant=='tight':
        return True
    x=features(o,s,w,side,k)
    if variant in ('rule','matched'):
        j,sign,t=net['fixed']
        return bool(x[j]*sign>=t)
    mu,sd=compact_score(x,net)
    return bool(mu-net['risk']*sd>net['hurdle'])
