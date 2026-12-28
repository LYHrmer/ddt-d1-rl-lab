"""Camera-anchored execution of a single skill. No access to course geometry."""
from math import hypot
from statistics import median

from .jump_motor import jump_action, motor_weights, power_weights, trigger_distance, knee_load
from .jump_vision import jump_vision
from .jump_recovery import recovery_weights, conditioned
from .jump_impact import impact_weights,blend,soften


class Crossing:
    def __init__(self, global_route=False, power=True, recovery=True, impact=True, deskew=False):
        self.deskew = global_route or deskew
        self.global_route = global_route
        self.odom = None
        self.weights = (recovery_weights() if recovery else power_weights()) if power else motor_weights()
        if power and recovery and impact:
            self.weights = impact_weights()
        self._reset()

    def _reset(self):
        self.compliance = None
        self.load = 0.
        self.program = self.weights
        self.centre = self.direction = self.start_y = None
        self.confirmed = self.released = False
        self.frames = []
        self.view = self.skill = self.frame = self.takeoff = None
        self.phase = ''
        self.ticks = 0
        self.stamp = -1
        self.dx = 0.

    def _xy(self, plant):
        return self.odom if self.odom is not None else plant.d.qpos[:2]

    def _odometry(self, plant):
        # Each corridor is transverse to X. Project the camera's forward
        # distance onto its signed normal, including heading error but not
        # pitch. Subtract odometry on that same axis even when going west.
        x = float(self._xy(plant)[0])
        if not self.global_route:
            return x,1.
        r = plant.d.xmat[plant.b]
        return self.direction*x,self.direction*r[0]/max(1e-9,hypot(r[0],r[3]))

    def _observe(self, plant):
        return jump_vision(plant,transverse=True) if self.deskew else jump_vision(plant)

    def capture(self, plant):
        if self.global_route and self.direction is None:
            return
        if self.stamp == plant.tick:
            return
        self.stamp = plant.tick
        view = self._observe(plant)
        if not view:
            self.view = None
            return
        x,alignment = self._odometry(plant)
        self.frames.append((view['distance']*alignment+x,view['depth'],view))
        self.frames = self.frames[-5:]
        # Reproject past centres with odometry. Use the latest landing scan.
        self.centre = median(p for p,_,_ in self.frames)
        self.view = {**view,'distance':(self.centre-x)/alignment,
                     'depth':median(d for _,d,_ in self.frames)}
        # A very low face may disappear partway across one scanline as
        # the body rolls. Retain the widest consistent return of this scan.
        if self.deskew:
            spans = [v['width'] for p,_,v in self.frames
                     if abs(p-self.centre)<.05 and abs(v['height']-view['height'])<.008]
            self.view['width'] = max(spans,default=view['width'])

    def abort(self):
        self.phase,self.frame = 'aborted',None
        return 0.,0.,0.

    def update(self, plant, request, x, y, yaw, speed, rot):
        if self.global_route:
            if not request:
                self.released = True
            # A held scan must not restart itself after a timeout or veto.
            if request=='scan' and (self.phase in ('','done') or
                                    self.phase=='aborted' and self.released):
                self._reset()
                self.direction = 1. if rot[0,0]>=0 else -1.
                self.start_y = float(self._xy(plant)[1])
            if (request and request!='detour' and self.frame is None and
                    self.phase not in ('done','aborted')):
                if (self.direction is None or self.direction*rot[0,0]<.98 or
                        (self.phase not in ('step','roll') and abs(rot[1,0])>.045) or
                        abs(self._xy(plant)[1]-self.start_y)>.13):
                    return self.abort()
        if self.phase=='scan' and request=='detour':
            self.phase,self.skill = 'done','detour'
            return x,y,yaw
        if self.phase in ('done','aborted'):
            return (0.,0.,0.) if request else (x,y,yaw)
        if not request or x<=0 or y or yaw:
            if self.phase:
                self.abort()
            return x,y,yaw
        if not self.skill:
            if self.ticks%5==0:
                self.capture(plant)
            self.phase = 'scan'
            self.ticks += 1
            if request=='scan':
                return (x,0.,0.) if self.ticks<=32 else self.abort()
            if self.ticks<=20 or not self.view or self.view['landing']!='clear':
                return self.abort()
            self.skill = request
        if request!=self.skill:
            return self.abort()
        station,alignment = self._odometry(plant)
        self.dx = (self.centre-station)/alignment
        if not self.global_route and self.frame is None and (abs(self._xy(plant)[1])>.09 or rot[0,0]<.98):
            return self.abort()
        if request in ('roll','step'):
            self.phase = 'done' if self.dx<-.82 else request
            return .80,0.,0.
        manual = request=='manual'
        w = None if manual else self.weights
        pace = 1.2 if manual else w['runupMps']
        if self.frame is None:
            # Independent veto just before precompression. At this range the
            # edges may leave the image, so use only longitudinal geometry.
            if self.dx<1.1 and not manual and not self.confirmed:
                latest = self._observe(plant)
                if (not latest or latest['landing']!='clear' or
                        abs(latest['distance']-self.dx)>.04 or
                        abs(latest['height']-self.view['height'])>.015 or
                        abs(latest['depth']-self.view['depth'])>.035):
                    return self.abort()
                self.confirmed = True
            threshold = .74 if manual else trigger_distance(speed,w)
            if self.dx>threshold:
                self.phase = 'runup'
                return pace,0.,0.
            if self.dx<threshold-.047 or abs(speed-pace)>.105 or rot[2,2]<.997:
                return self.abort()
            self.frame = 0
            if not manual and 'loaded' in w:
                self.load = knee_load(plant.d.qpos)
                self.program = conditioned(w,plant.d.qpos)
            elif not manual:
                self.program = w
            self.takeoff = [self.dx,speed]
        else:
            self.frame += 1
        if self.frame>=50:
            self.phase,self.frame = 'done',None
            return x,y,yaw
        ends = (14,19,29,50) if manual else w['ends']
        self.phase = next(name for name,end in zip(('crouch','push','tuck','land'),ends)
                          if self.frame<end)
        return pace,0.,0.

    def override(self,wheel,steer,legs,delta):
        if self.phase=='step':
            from .jump_step import step_delta
            return wheel,steer,None,step_delta(self.dx,.80)
        if self.frame is not None and self.skill=='jump':
            wheel,legs = jump_action(self.frame,self.program,self.load)
            return wheel,0.,legs,delta
        return wheel,steer,legs,delta

    def absorb(self,pitch,rate,wheel,legs):
        if self.frame==31 and 'impact' in self.program:
            self.compliance = blend(self.program['impact'],pitch,rate)
        return soften(self.frame,rate,wheel,legs,self.compliance)

    def snapshot(self,d):
        return dict(rail=self.view,skill=self.skill,jumpPhase=self.phase,
                    airborne=bool(d.ncon==0),trigger=self.takeoff)
