"""Observations at the first nonzero propulsion correction, after updating the filters."""

FEATURES=('requested','pitch','pitch_rate','deficit','balance','risk','braking',
          'uncertainty','edge_gain','front_slip','rear_slip','normal','intensity')

def context(a,body,speed,axle,force):
    return [float(x) for x in (body[0],body[3],body[4],a.error,a.share,a.risk,a.braking,
            a.uncertainty,a.coord_gain,axle[0]-speed,axle[1]-speed,sum(force),a.intensity)]

def enabled(tree,x):
    while 'enable' not in tree:
        tree=tree['left'] if x[tree['feature']]<=tree['split'] else tree['right']
    return tree['enable']
