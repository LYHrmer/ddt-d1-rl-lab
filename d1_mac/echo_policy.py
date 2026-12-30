"""Deployed 50 Hz residual GRU. No simulator, reward, critic or imagined sensor inputs."""
import numpy as np
from .echo_action import Interface

HIDDEN=16

def cell(w,x,h):
    wi,wh,bi,bh,m,b,y,c=w
    a=np.einsum('ij,j->i',wi,x)+bi
    d=np.einsum('ij,j->i',wh,h)+bh
    gates=1./(1.+np.exp(-np.clip(a[:32]+d[:32],-60,60)))
    candidate=np.tanh(a[32:]+gates[:16]*d[32:])
    h=candidate+gates[16:]*(h-candidate)
    state=np.concatenate([x,h])
    z=np.tanh(np.einsum('ij,j->i',m,state)+b)
    return h,np.tanh(np.einsum('ij,j->i',y,z)+c)

class Echo(Interface):
    def __init__(self,net,goal,mode='echo'):
        # Bypass every historical replacement branch. Only the named
        # counterfactual tests below can substitute actions.
        super().__init__(net,goal,'echo')
        self.branch=mode
        self.weights=list(map(np.asarray,net['echo'] if 'echo' in net else net['nova']['echo']))
        self.core=np.zeros(HIDDEN)
        self.online_noise=None
        self.bias=net['nova'].get('bias')
        self.history_log=None

    def policy(self,x):
        if self.branch=='no_state':self.core.fill(0.)
        self.core,u=cell(self.weights,x,self.core)
        if self.branch=='no_timing':u[:2]=0.
        if self.branch=='no_motor':u[2:]=0.
        if self.branch=='fixed_lead':u[0]=self.bias
        if self.online_noise is not None:u=self.online_noise(self,x,u)
        if self.history_log is not None:self.history_log(self,x,u)
        return u

    def finished(self):
        if self.branch in ('no_carry','no_echo_carry'):self.core.fill(0.)
        if self.branch=='no_carry':self.route_h.fill(0.)

    def compose(self,prior,x):
        if self.branch=='mean':return np.array(self.bank['all'])
        if self.branch=='matched':
            i=np.argmin(np.sum((self.h-self.bank['centres'])**2,axis=1))
            return np.array(self.bank['means'][i])
        return super().compose(prior,x)
