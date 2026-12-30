"""Angular-contact ball bearing at speed: Hertz contacts, ball centrifugal load, ball gyroscopic moment (outer-race control),
centrifugal growth of the inner ring, inner/outer ring heating, and either constant-force or fixed-position preload.
The real bearing is unpublished, so this is run for a family of 70 mm bore class bearings."""
import numpy as np
from scipy.optimize import brentq,fsolve
Es,nu=2.06e11,.3
def ballstate(X,Y,Fc,Mgf,K,B,D,u0):
    """unknowns ball centre (x,y). Mgf: function(ao)->gyroscopic moment; friction reaction 2M/D shared at the outer race (outer race control)."""
    def eq(u):
        x,y=u*B;lo=np.hypot(x,y);li=np.hypot(X-x,Y-y);do=lo-B;di=li-B
        Qo=K*max(do,0)**1.5;Qi=K*max(di,0)**1.5;so,co=x/lo,y/lo;si,ci=(X-x)/li,(Y-y)/li
        T=2*Mgf(np.arctan2(x,y))/D
        return [(Qo*so-T*co-Qi*si)/50.,(Qo*co+T*so-Qi*ci-Fc)/50.]
    s,_,ok,_=fsolve(eq,u0,full_output=True,xtol=1e-11);x,y=s*B;li=np.hypot(X-x,Y-y);Qi=K*max(li-B,0)**1.5
    return s,Qi*(X-x)/li,Qi*(Y-y)/li,ok==1 and Qi>0
class Brg:
    def __init__(s,a0,ball,D=.0119,dm=.090,Z=21,f=.52,di=.070,do_i=.080):
        s.a0=np.radians(a0);s.D,s.dm,s.Z=D,dm,Z;s.rho=3200 if ball=='ceramic' else 7800;s.K=3.3e10*(1.13 if ball=='ceramic' else 1.);s.A=(2*f-1)*D;s.B=s.A/2;s.di=di
    def run(s,rpms,Fa,mode='constant',dT=0.,ring=True):
        """returns radial stiffness at each rpm. dT: extra inner-over-outer ring temperature at 16,000 rpm (grows as n^1.5)"""
        out=[];u0=np.array([np.sin(s.a0),np.cos(s.a0)]);da=0.
        for step,rpm in enumerate(np.r_[0,rpms]):
            Om=rpm*2*np.pi/60;g=s.D*np.cos(s.a0)/s.dm;wm=.5*Om*(1-g);m=s.rho*np.pi/6*s.D**3;Fc=m*s.dm/2*wm**2
            wr=.5*Om*(s.dm/s.D)*(1-g*g);J=m*s.D**2/10;Mg=lambda ao:J*wr*wm*np.sin(ao)
            grow=(7800*Om**2*(s.dm/2-s.D/2)**3/Es) if ring else 0.
            heat=11.5e-6*dT*(rpm/16000.)**1.5*(s.dm/2)
            Y=s.A*np.cos(s.a0)+grow+heat;X0=s.A*np.sin(s.a0)
            def ax(d,dy=0.,u=u0):return ballstate(X0+d,Y+dy,Fc,Mg,s.K,s.B,s.D,u)
            if step==0:
                ds=np.linspace(0,6e-5,60);v=[];u=u0
                for d in ds:
                    q=ax(d,0,u);u=q[0];v.append(q[1]*s.Z-Fa)
                k=np.where(np.diff(np.sign(v))>0)[0][0];da=brentq(lambda d:ax(d)[1]*s.Z-Fa,ds[k],ds[k+1]);d_fix=da
            elif mode=='constant':
                # continuation in speed from last da
                ds=da+np.linspace(2e-5,-1.2e-4,240);v=[];u=u0;ok=[]
                for d in ds:
                    q=ax(d,0,u)
                    if q[3]:u=q[0]
                    v.append(q[1]*s.Z-Fa);ok.append(q[3])
                U=u
                k=[j for j in range(len(ds)-1) if ok[j] and v[j]>0>=v[j+1]]
                if not k:out.append(np.nan);continue
                j=k[0];da=ds[j]+(ds[j+1]-ds[j])*v[j]/(v[j]-v[j+1])
            q=ax(da);u0=q[0] if q[3] else u0;h=3e-8;kr=s.Z/2*(ax(da,h)[2]-ax(da,-h)[2])/2/h if q[3] else np.nan;out.append(kr)
        return np.array(out)
if __name__=='__main__':
    r=np.array([2500,5000,7500,10000,12000,14000,16000.])
    for ball in('steel','ceramic'):
        for a0 in(15,25):
            for Fa in(300,600,1200):
                b=Brg(a0,ball)
                for mode,dT in(('constant',0),('fixed',0),('fixed',8)):
                    k=b.run(r,Fa,mode,dT);print(ball,a0,Fa,mode,dT,'k0 %.2e'%k[0],(k[1:]/k[0]).round(2))
