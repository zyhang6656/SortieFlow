"""Schur elimination for free flight in still air.

Each node stores 18 base channels plus rotor phase, shaft rate, common
aileron angle, two flap angles and six hinge rates.
"""
import math
import numpy as np
import jax
import jax.numpy as jnp
from control.high_level import _energy_feedforward_throttle, interpolate_trim
from dynamics.compact_equation_plant import CompactEquationPlane
from dynamics.reference import DT as H, MOTOR, SURFACES, GRAVITY, JOINT_LIMIT


STEPS_PER_COMMAND = 25
G = -GRAVITY[2]
V = MOTOR.max_rot_velocity
D = MOTOR.turning_direction
S = D*V/MOTOR.rotor_velocity_slowdown_sim



def aero(vx,vy,vz,p,q,r,angles):
    # All six have the same coefficient slopes. Five xz sections and one xy section.
    f = SURFACES[0]
    def section(s, deflection, rudder):
        x,y,z = s.cp
        u = vx+q*z-r*y
        v = vy+r*x-p*z
        w = vz+p*y-q*x
        normal,span = (v,w) if rudder else (w,v)
        sq = u*u+normal*normal
        valid = (u>0.) & (sq>1e-24) & (sq+span*span>1e-4)
        alpha = s.alpha0-jnp.arctan2(jnp.where(valid,normal,0.),jnp.where(valid,u,1.))
        alpha = jnp.where(jnp.abs(alpha)>math.pi/2,alpha-jnp.sign(alpha)*math.pi,alpha)
        speed = jnp.sqrt(jnp.where(valid,sq,1.))
        sweep = speed/jnp.sqrt(jnp.where(valid,sq+span*span,1.))
        inside = jnp.clip(alpha,-f.alpha_stall,f.alpha_stall)
        outside = alpha-inside
        lift = f.cla*inside+f.cla_stall*outside
        lift = jnp.where(lift*alpha<0.,0.,lift)*sweep+s.control_gain*deflection
        drag = jnp.abs(f.cda*inside+f.cda_stall*outside)*sweep
        weight = jnp.where(valid,.5*s.air_density*s.area*speed,0.)
        fx = -weight*(lift*normal+drag*u)
        fn = weight*(lift*u-drag*normal)
        fy,fz = (fn,0.) if rudder else (0.,fn)
        return fx,fy,fz,y*fz-z*fy,z*fx-x*fz,x*fy-y*fx
    return tuple(map(sum,zip(*(section(s,d,i==5) for i,(s,d) in enumerate(zip(SURFACES,angles))))))


def make_transition(trim, gains, xml_path):
    """Return two pure functions, unpack(x29) and tick(carry, command).

    Unpack at each rollout boundary. Keep tick's full first result across
    planning edges, and expose its second result as the 29 state channels.
    Use JAX x64, vmap over trajectories, and scan over commands.
    """
    plant = CompactEquationPlane(H,aero_integration='explicit',xml_path=xml_path)
    mass = plant.mass
    K = gains
    uniform = np.array_equal(trim.speeds_m_s, np.arange(10.,21.,2.))
    np.testing.assert_allclose(plant.hinge_inertia,1e-6)
    np.testing.assert_allclose(plant.parameters.damping[7:],1.)
    np.testing.assert_allclose(plant.parameters.stiffness[7:],[20,20,0,0,20,20])
    ix,iy,iz = map(float,plant.fixed_inertia)
    cx = float(plant.center[0])
    arm = float(plant.parameters.anchor[4,0])
    rotor = np.asarray(plant.rotor_inertia)
    ax,by,cz = np.diag(rotor)
    cross = rotor[0,2]
    inertia = 1.e-6
    mu = inertia/(inertia+H)
    c0,s0 = math.cos(1.57),math.sin(1.57)
    up,down = (math.exp(-H/t) for t in (MOTOR.time_constant_up,MOTOR.time_constant_down))

    def prepare(cmd):
        bank,climb,speed = cmd
        a0,e0,r0,h0 = interpolate_trim(trim,speed)
        ff = _energy_feedforward_throttle(h0,speed,climb,mass_kg=mass,gains=K)
        return bank,climb,speed,a0,e0,r0,ff

    def step(state,command):
        (X,Y,Z,w,x,y,z,ve,vn,vu,p,q,r,m,h,theta,shaft,joints,rates) = state
        r00,r01,r02 = 1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)
        r10,r11,r12 = 2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)
        r20,r21,r22 = 2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)
        u,v,b = (r00*ve+r10*vn+r20*vu,r01*ve+r11*vn+r21*vu,r02*ve+r12*vn+r22*vu)
        phi = jnp.arctan2(r21,r22)
        gamma = jnp.arctan2(vu,jnp.sqrt(ve*ve+vn*vn))
        va = jnp.sqrt(ve*ve+vn*vn+vu*vu)
        bank,climb,speed,a0,base_e,r0,ff = command
        turn = jnp.clip(phi,-math.pi/3,math.pi/3)
        turn_speed = speed*jnp.sqrt(jnp.cos(turn))
        if uniform:
            t = jnp.clip(.5*turn_speed-5,0.,5.)
            i = jnp.minimum(t.astype(jnp.int32),4)
            elev = trim.elevator_rad
            e0 = elev[i]+(t-i)*(elev[i+1]-elev[i])
        else:
            e0 = interpolate_trim(trim,turn_speed)[1]
        scale = G/jnp.maximum(va,K.minimum_turn_speed_m_s)
        a = jnp.clip(a0+K.roll_error_to_aileron*(bank-phi)-K.roll_rate_damping*p,*JOINT_LIMIT)
        e = jnp.clip(base_e+K.turn_compensation*(e0-base_e)+K.flight_path_error_to_elevator*(climb-gamma)+K.pitch_rate_damping*(
                q+K.turn_compensation*scale*jnp.sin(turn)*jnp.tan(turn)),*JOINT_LIMIT)
        rud = jnp.clip(r0+K.yaw_rate_tracking*(scale*jnp.sin(phi)+r),*JOINT_LIMIT)
        h1 = jnp.clip(ff+K.airspeed_error_to_throttle*(speed-va),0.,1.)
        # Thrust uses old shaft speed. Filter uses the previous command.
        c,s = jnp.cos(theta),jnp.sin(theta)
        m1 = h+jnp.where(h>m,up,down)*(m-h)
        spin = S*m1
        real = jnp.abs(shaft)*MOTOR.rotor_velocity_slowdown_sim
        raw = MOTOR.motor_constant*real*real
        thrust = raw*jnp.clip(1-jnp.abs(u)/MOTOR.max_relative_airspeed,0.,1.)
        lateral,vertical = v+r*arm,b-q*arm
        drag = -real*MOTOR.rotor_drag_coefficient
        mx,my,mz = thrust*s0, -thrust*s*c0+drag*lateral, thrust*c*c0+drag*vertical
        reaction = -D*raw*MOTOR.moment_constant
        rolling = -D*real*MOTOR.rolling_moment_coefficient
        fx,fy,fz,tx,ty,tz = aero(u,v,b,p,q,r,joints)
        fx,fy,fz = fx+mx,fy+my,fz+mz
        tx = tx+reaction*s0
        ty = ty-reaction*s*c0+rolling*lateral-arm*mz+cx*fz
        tz = tz+reaction*c*c0+rolling*vertical+arm*my-cx*fy

        # The rotor rotates about x. Eliminate its spin, then solve p and (q,r).
        xy,xz = -cross*s,cross*c
        yy,zz,yz = by*c*c+cz*s*s,cz*c*c+by*s*s,(by-cz)*s*c
        ru = p+spin
        lx,ly,lz = ax*ru+xy*q+xz*r,xy*ru+yy*q+yz*r,xz*ru+yz*q+zz*r
        gx = spin*(xy*r-xz*q)+q*lz-r*ly
        gy = spin*(yy*r-yz*q)+r*lx-ru*lz
        gz = spin*(yz*r-zz*q)+ru*ly-q*lx
        bx,byy,bz = ix*p,iy*q+inertia*sum(rates[:5]),iz*r+inertia*rates[5]
        forces = tuple(k*(target-pos)-rate for k,target,pos,rate in
                       zip((20,20,0,0,20,20),(-a,a,0.,0.,e,rud),joints,rates))
        dp = H*(tx-q*bz+r*byy)/ix
        ry = H*(ty-gy+xy*gx/ax-r*bx+p*bz-mu*sum(forces[:5]))
        rz = H*(tz-gz+xz*gx/ax-p*byy+q*bx-mu*forces[5])
        aa = iy-5*mu*inertia+yy-xy*xy/ax
        dd = iz-mu*inertia+zz-xz*xz/ax
        off = yz-xy*xz/ax
        det = aa*dd-off*off
        dq,dr = (dd*ry-off*rz)/det,(aa*rz-off*ry)/det
        shaft1 = spin+(-H*gx-ax*dp-xy*dq-xz*dr)/ax
        rates1 = tuple(rate+(H*force-inertia*dw)/(inertia+H)
                       for rate,force,dw in zip(rates,forces,(dq,dq,dq,dq,dq,dr)))
        joints1 = tuple(pos+H*rate for pos,rate in zip(joints,rates1))
        du = H*(fx/mass+cx*(q*q+r*r))
        dv = H*(fy/mass-cx*p*q)-dr*cx
        dw = H*(fz/mass-cx*p*r)+dq*cx
        ve,vn,vu = (ve+r00*du+r01*dv+r02*dw, vn+r10*du+r11*dv+r12*dw,
                    vu+r20*du+r21*dv+r22*dw-H*G)
        p,q,r = p+dp,q+dq,r+dr
        norm = jnp.sqrt(jnp.maximum(p*p+q*q+r*r,1.e-24))
        cc,ss = jnp.cos(.5*H*norm), jnp.sin(.5*H*norm)/norm
        Q = (cc*w-ss*(x*p+y*q+z*r),cc*x+ss*(w*p+y*r-z*q),
             cc*y+ss*(w*q+z*p-x*r),cc*z+ss*(w*r+x*q-y*p))
        scale = 1/jnp.sqrt(sum(i*i for i in Q))
        return (X+H*ve,Y+H*vn,Z+H*vu,*(i*scale for i in Q),ve,vn,vu,p,q,r,
                m1,h1,theta+H*shaft1,shaft1,joints1,rates1)

    def tick(st,cmd):
        held = prepare(cmd)
        end = jax.lax.fori_loop(0,STEPS_PER_COMMAND,lambda i,current:step(current,held),st)
        pos = end[-2]
        visible = jnp.stack([*end[:13],(pos[1]-pos[0])/2,pos[4],pos[5],end[13],end[14]])
        return end,jnp.stack([*visible,end[15],end[16],(pos[0]+pos[1])/2,pos[2],pos[3],*end[-1]])

    def unpack(x):
        a,e,r,m,h,theta,shaft,common,left,right = x[13:23]
        return (*x[:13],m,h,theta,shaft,(common-a,common+a,left,right,e,r),tuple(x[23:]))
    return unpack,tick
