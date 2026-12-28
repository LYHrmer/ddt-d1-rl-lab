"""D1 recovery motor command layer shared by exploration, training and inference."""
import numpy as np
from .grip_blend import Blend
from .grip_reserve import CAP
from .grip_split_value import FEATURES

# Requested front/rear wheel-rate increments (rad/s) and positive-drive
# fraction at the front axle. -1 retains the independent motor PD split.
ACTIONS=((0.,0.,-1.),(.95,-.45,.72),(-.45,.95,.28),(.75,.75,.62),
         (-.65,-.65,.50),(1.35,.25,.78),(.15,1.15,.35),(.0,.0,.72),
         (.0,.0,.30),(-.20,-1.20,.65),(1.15,-.95,.50))
OBS=FEATURES+('base_pose','base_mode','pose_advantage','drive_advantage',
              'weight_400','weight_1200','value_400','value_1200','value_finish',
              'traction_400','traction_finish','last_front','last_rear','last_split')


class Drive(Blend):
    def __init__(self,disable=None):
        self.disabled=disable
        super().__init__()

    def clear_command(self):
        self.chain_action=0
        self.chain_value=0.
        self.front_prediction=0.
        self.rate_pair=(0.,0.)
        self.drive_share=-1.
        self.chain_state=None

    def clear_settle(self):
        super().clear_settle()
        self.clear_command()

    def shape_response(self,on,*args):
        super().shape_response(on,*args)
        if not on or self.settle_age==1:
            self.clear_command()

    def choose_motor(self,state):
        raise NotImplementedError

    def select(self,obs):
        pose,mode=super().select(obs)
        self.chain_state=tuple(map(float,(*obs,pose,mode,*self.advantages,*self.blend_weights[:2],
                                      *self.horizons,*self.traction_values,*ACTIONS[self.chain_action])))
        self.chain_action,self.chain_value,self.front_prediction=self.choose_motor(self.chain_state)
        return pose,mode

    def motor_command(self):
        return ACTIONS[self.chain_action]

    def step(self,*args):
        u=super().step(*args)
        self.drive_share=-1.
        self.rate_pair=(0.,0.)
        if not self.in_recovery or self.settle_age<2:
            return u
        f,r,share=self.motor_command()
        if not (-1.35<=f<=1.35 and -1.35<=r<=1.35 and (share==-1. or 0.22<=share<=.78)):
            raise ValueError('Invalid axle command')
        a,b=self.contact_phase
        # Current contact confidence interpolates the rate request each
        # tick, including between decisions. No motion command in free swing.
        out=u.copy()
        if self.disabled!='rate':
            out[2]=np.clip(u[2]+f*a,-CAP[2],CAP[2])
            out[5]=np.clip(u[5]+r*b,-CAP[5],CAP[5])
        self.rate_pair=(float(out[2]-u[2]),float(out[5]-u[5]))
        if a>0 and b>0 and self.disabled!='torque':
            self.drive_share=share
        self.applied_phase=out
        return out
