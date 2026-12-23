"""Terrain feedback with multi-column riser consensus and a shared local ground tilt."""
import numpy as np
from .elevation import ElevationMap

VERSION = 'D1-robust-v1'


def robust_faces(x,y,h,valid):
    ok = valid & (np.abs(y)<.47)
    # A vertical return projects to similar x across adjacent image rows.
    r,c = np.nonzero(ok[1:] & ok[:-1] & (np.abs(np.diff(x,axis=0))<.006)
                      & (np.diff(h,axis=0)<-.003))
    if len(r)<8:
        return []
    pos = .5*(x[r,c]+x[r+1,c])
    order = np.argsort(pos)
    found = []
    for ids in np.split(order,np.flatnonzero(np.diff(pos[order])>.016)+1):
        if ids.size<8:
            continue
        edge = np.median(pos[ids])
        inliers = ids[np.abs(pos[ids]-edge)<.010]
        if np.unique(c[inliers]).size<8:
            continue
        edge = np.median(pos[inliers])
        d = x-edge
        before = ok & (d<-.018)&(d>-.15)
        after = ok & (d>.018)&(d<.15)
        paired = (before.sum(0)>=2)&(after.sum(0)>=2)
        if paired.sum()<8:
            continue
        # Fit parallel support planes to cancel IMU tilt in the measured rise.
        left,right = before&paired,after&paired
        support = left|right
        u,v,z = d[support],y[support],h[support]
        side = right[support].astype(float)
        design = np.column_stack((np.ones_like(u),u,v,side))
        fit = np.linalg.lstsq(design,z,rcond=None)[0]
        base,sx,sy,rise = fit
        if not .012<rise or abs(sx)>.09 or abs(sy)>.09:
            continue
        residual = np.abs(z-(base+u*sx+v*sy+side*rise))
        if np.mean(residual<.006)<.92:
            continue
        # Opposite surfaces and real samples in the vertical gap are both needed.
        wall = ok & (np.abs(d)<.012)
        dz = h[wall]-base-sy*y[wall]-sx*d[wall]
        col = np.nonzero(wall)[1]
        if np.unique(col[(dz>.005)&(dz<rise-.005)]).size>=8:
            found.append((float(edge),float(rise)))
    return found


class RobustMap(ElevationMap):
    detect = staticmethod(robust_faces)


def configure(driver):
    driver.map = driver.lift.terrain = RobustMap()
    # A small tolerance above the old cutoff keeps a noisy 54 mm reading usable.
    prior = driver.lift.prior
    prior.max_rise = prior.base.max_rise = prior.base.prior.max_rise = .058
