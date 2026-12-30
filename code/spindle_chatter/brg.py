"""Radial stiffness of an angular-contact bearing vs speed, constant preload (ball equilibrium, Hertz contacts, centrifugal load; gyroscopic moment neglected).
The measured spindle's bearings are unpublished: this is an ASSUMED 70 mm bore class bearing, used only to judge plausibility.
Ball state solved through the outer contact angle ao (one unknown): Qo=(Qi cos ai+Fc)/cos ao etc. reduced to a 1-D root."""
import numpy as np
from scipy.optimize import brentq
def ball(X,Y,Fc,K,B):
    """ball centre (x,y) from the outer curvature centre. Axial balance Qo sin ao = Qi sin ai; radial Qo cos ao = Qi cos ai + Fc."""
    def inner(ao):
        def g(Qo):
            lo=B+(Qo/K)**(2/3);x,y=lo*np.sin(ao),lo*np.cos(ao);li=np.hypot(X-x,Y-y);Qi=K*max(li-B,0)**1.5;return Qo*np.sin(ao)-Qi*(X-x)/li,Qi,(X-x)/li,(Y-y)/li
        lo_,hi_=0.,1e5
        Qo=brentq(lambda q:g(q)[0],lo_,hi_,xtol=1e-7) if g(lo_)[0]*g(hi_)[0]<0 else 0.
        _,Qi,s,c=g(Qo);return Qo*np.cos(ao)-Qi*c-Fc,Qi,s,c
    a0=np.arctan2(X,Y);G=np.linspace(1e-4,a0*1.02+1e-3,40);v=[inner(a)[0] for a in G]
    for i in range(39,0,-1):
        if v[i]*v[i-1]<0:
            a=brentq(lambda t:inner(t)[0],G[i-1],G[i],xtol=1e-12);r,Qi,s,c=inner(a);return Qi*s,Qi*c,r
    return np.nan,np.nan,1.
def brg(rpm,Fa,a0,D=.0119,dm=.090,Z=21,rho=7800,K=3.3e10,f=.52):
    A=(2*f-1)*D;B=A/2;Om=rpm*2*np.pi/60;wm=.5*Om*(1-D*np.cos(a0)/dm);Fc=rho*np.pi/6*D**3*dm/2*wm**2
    q=lambda da,dr=0.:ball(A*np.sin(a0)+da,A*np.cos(a0)+dr,Fc,K,B)
    F=lambda da:q(da)[0]*Z-Fa
    ds=np.linspace(-1.0e-4,6e-5,33);v=np.array([F(d) for d in ds]);i=[j for j in range(32) if v[j]<0<v[j+1]]
    if not i:return np.nan,Fc
    da=brentq(F,ds[i[-1]],ds[i[-1]+1],xtol=1e-13);h=5e-8
    # small radial shift dr: ball at azimuth p sees dr cos p; sum cos^2 = Z/2 ; inner radial stiffness = Z/2 d(Qi cos ai)/dY
    return Z/2*(q(da,h)[1]-q(da,-h)[1])/2/h,Fc
def go(s,Fa,a,r):return brg(s,Fa,a,rho=r)
if __name__=='__main__':
    from multiprocessing import Pool
    C=[(a,Fa,nm,r) for a in (15,25) for Fa in (200,500,1000) for nm,r in (('steel',7800),('ceramic',3200))]
    J=[(s,Fa,np.radians(a),r) for a,Fa,nm,r in C for s in (1,1e4,1.6e4)]
    with Pool(4) as p:R=p.starmap(go,J)
    for i,(a,Fa,nm,_) in enumerate(C):
        k=R[3*i:3*i+3];print(a,'deg',Fa,'N',nm,'k0 %.2e'%k[0][0],'ratio 10k %.2f 16k %.2f'%(k[1][0]/k[0][0],k[2][0]/k[0][0]),'Fc@10k %.0f N/ball'%k[1][1])
