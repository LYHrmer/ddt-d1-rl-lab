"""Camera-anchored execution of a single skill. No access to course geometry."""
from statistics import median

from .jump_motor import jump_action, motor_weights, trigger_distance
from .jump_vision import jump_vision


class Crossing:
    def __init__(self):
        self.frames = []
        self.view = self.skill = self.frame = self.takeoff = None
        self.phase = ''
        self.ticks = 0
        self.stamp = -1
        self.dx = 0.

    def capture(self, plant):
        if self.stamp == plant.tick:
            return
        self.stamp = plant.tick
        view = jump_vision(plant)
        if not view:
            self.view = None
            return
        x = float(plant.d.qpos[0])
        self.frames.append((view,x))
        self.frames = self.frames[-5:]
        # Reproject past centres with odometry. Use the latest landing scan.
        self.centre = median(v['distance']+p for v,p in self.frames)
        self.view = {**view,'distance':self.centre-x,
                     'depth':median(v['depth'] for v,p in self.frames)}

    def abort(self):
        self.phase,self.frame = 'aborted',None
        return 0.,0.,0.

    def update(self, plant, request, x, y, yaw, speed, rot):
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
        self.dx = self.centre-float(plant.d.qpos[0])
        if self.frame is None and (abs(plant.d.qpos[1])>.09 or rot[0,0]<.98):
            return self.abort()
        if request in ('roll','step'):
            self.phase = 'done' if self.dx<-.82 else request
            return .80,0.,0.
        manual = request=='manual'
        w = None if manual else motor_weights()
        pace = 1.2 if manual else w['runupMps']
        if self.frame is None:
            # Independent veto just before precompression. At this range the
            # edges may leave the image, so use only longitudinal geometry.
            if self.dx<1.1 and not manual and not getattr(self,'confirmed',False):
                latest = jump_vision(plant)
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
            wheel,legs = jump_action(self.frame)
            return wheel,0.,legs,delta
        return wheel,steer,legs,delta

    def snapshot(self,d):
        return dict(rail=self.view,skill=self.skill,jumpPhase=self.phase,
                    airborne=bool(d.ncon==0),trigger=self.takeoff)
