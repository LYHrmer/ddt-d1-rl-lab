"""Fixed depth fan and local grid geometry shared by both map backends."""
import math


NX, NY, RESOLUTION = 15, 7, .10
MAP_SHAPE = (3, NX, NY)
MAP_WIDTH = math.prod(MAP_SHAPE)
X_MIN, X_MAX, Y_MIN, Y_MAX = -.40, 1., -.30, .30
GRID_XY = tuple((round(X_MIN + i*RESOLUTION, 2), round(Y_MIN + j*RESOLUTION, 2))
                for i in range(NX) for j in range(NY))
DEPTH_ORIGIN = (.36, 0., .055)
DEPTH_PITCH_DEG = (15, 24, 34, 45, 57, 70)
DEPTH_YAW_DEG = tuple(range(-40, 41, 8))
DEPTH_DIRECTIONS = tuple((math.cos(p)*math.cos(y), math.cos(p)*math.sin(y), -math.sin(p))
                         for p in map(math.radians, DEPTH_PITCH_DEG)
                         for y in map(math.radians, DEPTH_YAW_DEG))
RAY_MIN, RAY_MAX = .12, 2.50
SAMPLE_TICKS, DELAY_TICKS = 5, 2
WHEEL_RADIUS = .087
NOMINAL_HEIGHT = .452374
VAR_MIN, VAR_MAX = .01**2, .25
VAR_MEAS = .015**2
SIGMA_PROCESS, MOTION_VARIANCE = .02, .001
MIN_SUPPORT = .05
HEIGHT_SCALE = .30
