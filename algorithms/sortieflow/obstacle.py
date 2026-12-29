"""A forward circular arc with linear height, parametrized by horizontal arclength."""
from math import atan, atan2, copysign, cos, hypot, pi, sin, sqrt, tan
from algorithms.common.constraints.limits import FixedWingPlanningConstraints
from algorithms.common.search.geometry import PLANNING_MARGIN_M
from algorithms.common.search.heuristic import roundtrip_estimate

LIMITS = FixedWingPlanningConstraints()
SLOPES = tan(LIMITS.flight_path_min_rad), tan(LIMITS.flight_path_max_rad)
T = 3.0
EPS = 1.e-10  # metres, numerical face-contact tolerance


def offset(c, s, k, length):
    """End displacement in world coordinates; stable in the straight limit."""
    a = 0.5*k*length
    chord = length*sin(a)/a if a else length
    u, v = chord*cos(a), chord*sin(a)
    return c*u-s*v, s*u+c*v


def roots(v, w, k, face):
    """Face coordinate v sin(kl)/k + w (1-cos(kl))/k = face.
    Solve for q=tan(kl/2)/k, monotone for the entire guide arc (|kl|<pi).
    """
    a = k*(2*w-k*face)
    disc = v*v+a*face
    if disc < -1.e-14:
        return ()
    r = v+copysign(sqrt(max(0., disc)), v)
    if not r:
        return (0.,) if face == 0 else ()
    if a == 0:
        return (face/r,)
    return (face/r, -r/a)


def contact(c, s, k, slope, length, box):
    """First contact with a closed inflated box relative to the arc origin."""
    x0,x1,y0,y1,z0,z1 = box
    low, high = 0., length
    if slope:
        a,b = z0/slope, z1/slope
        low,high = max(low,min(a,b)),min(high,max(a,b))
    elif not z0 <= 0 <= z1:
        return length
    if low > high:
        return length
    x,y = offset(c,s,k,low) if low else (0.,0.)
    if x0-EPS <= x <= x1+EPS and y0-EPS <= y <= y1+EPS:
        return low
    # After entry into the z slab, all possible entries must touch an x or y face.
    q0 = tan(0.5*k*low)/k if k else low/2
    q1 = tan(0.5*k*high)/k if k else high/2
    best = None
    for v,w,a,b,other_v,other_w,u0,u1 in (
            (c,-s,x0,x1,s,c,y0,y1),(s,c,y0,y1,c,-s,x0,x1)):
        for face in (a,b):
            for q in roots(v,w,k,face):
                if q < q0-EPS or q > q1+EPS:
                    continue
                other = 2*q*(other_v+other_w*k*q)/(1+(k*q)**2)
                if u0-EPS <= other <= u1+EPS and (best is None or q < best):
                    best = q
    if best is None:
        return length
    dist = 2*atan(k*best)/k if k else 2*best
    return max(low,min(high,dist))


def arc(c,s,dx,dy,dz,v,cap):
    """Fit the free circle first. Cap curvature, flight-path slope and travel time."""
    chord = hypot(dx,dy)
    if chord == 0.:
        return 0.,0.,0.
    lateral = c*dy-s*dx
    angle = atan2(lateral,c*dx+s*dy)
    assert abs(angle) < pi/2
    distance = chord*angle/sin(angle) if angle else chord
    k = max(-cap,min(cap,2*lateral/(chord*chord)))
    slope = max(SLOPES[0],min(SLOPES[1],dz/distance))
    length = min(distance, T*v/hypot(1.,slope))
    return k,slope,length


class ObstacleEstimate:
    def __init__(self, boxes, generator, gravity):
        self.guides = generator
        self.bank_limit = float(gravity)*tan(LIMITS.roll_max_rad)
        self.boxes = []
        for x,y,z,a,b,d in boxes.tolist():
            a,b,d = a+PLANNING_MARGIN_M,b+PLANNING_MARGIN_M,d+PLANNING_MARGIN_M
            self.boxes.append((x-a,x+a,y-b,y+b,z-d,z+d))

    def __call__(self, state, returning, goal, home, radius):
        base = roundtrip_estimate(state, returning, goal, home, radius)
        return base + self.penalty(state, returning, goal, home, radius, base)

    def penalty(self,state,returning,goal,home,radius,base, *, details=None):
        x,y,z,v,chi,gamma = (float(a) for a in state[:6])
        aim = home if returning else goal
        c,s = cos(chi),sin(chi)
        reach = T*v
        local = [(a-x,b-x,u-y,w-y,d-z,e-z) for a,b,u,w,d,e in self.boxes
                 if a-x <= reach and b-x >= -reach and u-y <= reach and w-y >= -reach
                 and d-z <= reach and e-z >= -reach]
        if not local and details is None:
            return 0.
        cap = min(1./LIMITS.minimum_turn_radius_m,self.bank_limit/(v*v*cos(gamma)))
        pts = self.guides(state,aim)
        total = 0.
        for px,py,pz in pts.tolist():
            k,slope,length = arc(c,s,px-x,py-y,pz-z,v,cap)
            if not length:
                if details is not None:
                    details.append((0.,0.,0.,0.))
                continue
            dx,dy = offset(c,s,k,length)
            # Expand chord AABB by the arc sagitta. This only excludes impossible hits.
            sag = 2*sin(k*length/4)**2/abs(k) if k else 0.
            pad = sag+EPS
            x0,x1,y0,y1 = min(0.,dx)-pad,max(0.,dx)+pad,min(0.,dy)-pad,max(0.,dy)+pad
            d = length
            for box in local:
                if box[0] <= x1 and box[1] >= x0 and box[2] <= y1 and box[3] >= y0:
                    d = min(d,contact(c,s,k,slope,d,box))
            if d == length and details is None:
                continue
            end = (x+dx,y+dy,z+length*slope,v,chi+k*length)
            phase = returning or (end[0]-goal[0])**2+(end[1]-goal[1])**2+(end[2]-goal[2])**2 <= 4.
            future = roundtrip_estimate(end,phase,goal,home,radius)
            progress = min(length,max(0.,base-future))
            lost = progress*(1.-d/length)
            total += lost
            if details is not None:
                details.append((length,d,progress,lost))
        return total/len(pts)
