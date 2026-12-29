// Analytic 16-direction estimate, in the same guide and obstacle order as geometry.py.
#include <math.h>
#include <stddef.h>
#include <float.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double tau = 2. * pi;
inline double lo(double a,double b) { return b<a?b:a; }
inline double hi(double a,double b) { return b>a?b:a; }
inline double clip(double a,double x,double b) { return hi(a,lo(b,x)); }
inline double sq(double x) { return x*x; }

struct Vec { double x,y,z; };
struct Arc { double k,slope,length; };
struct Rect { double x0,x1,y0,y1,z0,z1; };
struct Config {
    Vec goal,home;
    double radius,bank,curvature,lower,upper,seconds,eps;
};
static_assert(sizeof(Config)==13*sizeof(double));
static_assert(sizeof(Rect)==6*sizeof(double));

inline void displacement(double c,double s,double k,double length,double& x,double& y) {
    const double a=0.5*k*length;
    const double sa=sin(a), chord=a?length*sa/a:length;
    const double u=chord*cos(a),v=chord*sa;
    x=c*u-s*v; y=s*u+c*v;
}

// If the two libm implementations could round to opposite sides of a branch,
// report it to the caller for exact reevaluation by the original Python kernel.
inline bool boundary(double a,double b,double scale) {
    return fabs(a-b)<=64.*DBL_EPSILON*(1.+fabs(a)+fabs(b)+scale);
}
inline double route(double x,double y,double heading,bool returning,const Config& z,bool& sensitive) {
    const Vec& goal=returning?z.home:z.goal;
    const double dx=goal.x-x,dy=goal.y-y;
    if(returning) {
        const double gate=hypot(dx,dy);
        sensitive|=boundary(gate,2.,fabs(x)+fabs(y));
        if(gate<=2.) return 0.;
    }
    const double sn=sin(heading),cs=cos(heading),r=z.radius;
    double best=INFINITY;
    for(int sign=-1;sign<=1;sign+=2) {
        const double a=dx+sign*r*sn,b=dy-sign*r*cs;
        const double d=hypot(a,b);
        sensitive|=boundary(d,r,fabs(x)+fabs(y));
        if(d<r) continue;
        const double course=atan2(b,a)+sign*asin(r/d);
        double theta=fmod(sign*(course-heading),tau);
        if(theta<0.) theta+=tau;
        if(tau-theta<1e-12) theta=0.;
        double dist=r*theta+sqrt(hi(0.,sq(d)-sq(r)));
        if(!returning) dist+=route(goal.x,goal.y,course,true,z,sensitive);
        best=lo(best,dist);
    }
    return best;
}

inline double contact(double c,double s,double k,double slope,double length,
                      const Rect& b,double eps) {
    double low=0.,high=length;
    if(slope!=0.) {
        const double l=b.z0/slope,h=b.z1/slope;
        low=hi(low,lo(l,h)); high=lo(high,hi(l,h));
    } else if(b.z0>0. || b.z1<0.) return length;
    if(low>high) return length;
    double x=0.,y=0.;
    if(low!=0.) displacement(c,s,k,low,x,y);
    if(b.x0-eps<=x && x<=b.x1+eps && b.y0-eps<=y && y<=b.y1+eps) return low;
    const double q0=k?tan(.5*k*low)/k:low/2.;
    const double q1=k?tan(.5*k*high)/k:high/2.;
    double best=INFINITY;
    // Solve for tan(k*l/2)/k on the four possible entry faces.
    for(int side=0;side<2;++side) {
        const double v=side?s:c,w=side?c:-s,ov=side?c:s,ow=side?-s:c;
        const double u0=side?b.x0:b.y0,u1=side?b.x1:b.y1;
        for(int i=0;i<2;++i) {
            const double face=side?(i?b.y1:b.y0):(i?b.x1:b.x0);
            const double a=k*(2.*w-k*face),disc=v*v+a*face;
            if(disc < -1.e-14) continue;
            const double r=v+copysign(sqrt(hi(0.,disc)),v);
            if(!r && face!=0.) continue;
            for(int j=0;j<((r && a)?2:1);++j) {
                const double q=j?-r/a:(r?face/r:0.);
                if(q<q0-eps || q>q1+eps) continue;
                const double other=2.*q*(ov+ow*k*q)/(1.+sq(k*q));
                if(u0-eps<=other && other<=u1+eps && q<best) best=q;
            }
        }
    }
    if(!isfinite(best)) return length;
    return clip(low,k?2.*atan(k*best)/k:2.*best,high);
}

inline Arc fit(double c,double s,double dx,double dy,double dz,double speed,double cap,const Config& z) {
    const double chord=hypot(dx,dy);
    if(!chord) return {0.,0.,0.};
    const double lateral=c*dy-s*dx, angle=atan2(lateral,c*dx+s*dy);
    const double distance=angle?chord*angle/sin(angle):chord;
    const double k=clip(-cap,2.*lateral/(chord*chord),cap);
    const double slope=clip(z.lower,dz/distance,z.upper);
    return {k,slope,lo(distance,z.seconds*speed/hypot(1.,slope))};
}

inline double evaluate(const double* f,bool back,const Config& z,const Rect* boxes,
                       size_t count,Rect* local,Vec* points,bool& sensitive) {
    const double x=f[0],y=f[1],h=f[2],v=f[3],psi=f[4],gamma=f[5];
    const double base=route(x,y,psi,back,z,sensitive);
    const Vec& aim=back?z.home:z.goal;
    const double reach=z.seconds*v;
    size_t n=0;
    for(size_t j=0;j<count;++j) {
        const Rect& b=boxes[j];
        if(b.x0-x<=reach && b.x1-x>=-reach && b.y0-y<=reach && b.y1-y>=-reach &&
           b.z0-h<=reach && b.z1-h>=-reach)
            local[n++]={b.x0-x,b.x1-x,b.y0-y,b.y1-y,b.z0-h,b.z1-h};
    }
    if(!n && !points) return base;
    const double cs=cos(psi),sn=sin(psi);
    const double cap=lo(z.curvature,z.bank/(v*v*cos(gamma)));
    const double ax=aim.x-x,ay=aim.y-y,az=aim.z-h;
    const double angle=atan2(ay,ax)-psi,bearing=atan2(sin(angle),cos(angle));
    const double horizontal=sqrt(ax*ax+ay*ay),distance=sqrt(ax*ax+ay*ay+az*az);
    sensitive|=boundary(distance,2.,0.) || boundary(distance,45.,0.) || boundary(fabs(bearing),.9,0.);
    double sum=0.;
    for(int i=0;i<16;++i) {
        const double range=i==15?clip(12.,horizontal,45.):(i<5?15.:(i<10?28.:40.));
        const double turn=i==15?clip(-.85,bearing,.85):((i%5-2)*(i/5+1)*6)*(pi/180.);
        const double heading=psi+turn;
        Vec p={x+range*cos(heading),y+range*sin(heading),h+clip(-range*.05,az,range*.05)};
        if(i==15 && 2.<distance && distance<=45. && fabs(bearing)<.9) p=aim;
        if(points) points[i]=p;
        const Arc a=fit(cs,sn,p.x-x,p.y-y,p.z-h,v,cap,z);
        if(!a.length) continue;
        double dx,dy;
        displacement(cs,sn,a.k,a.length,dx,dy);
        const double pad=(a.k?2.*sq(sin(a.k*a.length/4.))/fabs(a.k):0.)+z.eps;
        const double x0=lo(0.,dx)-pad,x1=hi(0.,dx)+pad,y0=lo(0.,dy)-pad,y1=hi(0.,dy)+pad;
        double d=a.length;
        for(size_t j=0;j<n;++j) {
            const Rect& b=local[j];
            if(b.x0<=x1 && b.x1>=x0 && b.y0<=y1 && b.y1>=y0)
                d=lo(d,contact(cs,sn,a.k,a.slope,d,b,z.eps));
        }
        if(d==a.length) continue;
        const double ex=x+dx,ey=y+dy,eh=h+a.length*a.slope;
        const double gate=sq(ex-z.goal.x)+sq(ey-z.goal.y)+sq(eh-z.goal.z);
        if(!back) sensitive|=boundary(gate,4.,fabs(ex)+fabs(ey)+fabs(eh));
        const bool phase=back || gate<=4.;
        const double future=route(ex,ey,psi+a.k*a.length,phase,z,sensitive);
        const double progress=clip(0.,base-future,a.length);
        sum+=progress*(1.-d/a.length);
    }
    return base+sum/16.;
}
} // namespace

// One scratch rectangle per input obstacle. All storage is owned by the caller.
API void scores(const double* states,const unsigned char* phases,size_t rows,size_t stride,
                const Config* config,const Rect* boxes,size_t count,Rect* local,
                double* out,Vec* points,unsigned char* flags) {
    for(size_t i=0;i<rows;++i) {
        bool sensitive=false;
        out[i]=evaluate(states+i*stride,phases[i]!=0,*config,boxes,count,local,points?points+i*16:nullptr,sensitive);
        flags[i]=sensitive;
    }
}
