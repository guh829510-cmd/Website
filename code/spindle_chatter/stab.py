import numpy as np
KT,KR=527e6,-33/527.;NT=4
def alpha(ps,pe,Kr):
    F=lambda p:.5*np.array([[np.cos(2*p)-2*Kr*p+Kr*np.sin(2*p),-np.sin(2*p)-2*p+Kr*np.cos(2*p)],[-np.sin(2*p)+2*p+Kr*np.cos(2*p),-np.cos(2*p)-2*Kr*p-Kr*np.sin(2*p)]])
    return F(pe)-F(ps)
def lobes(f,Hxx,Hxy,rpm,ps=0,pe=np.pi,Kt=KT,Kr=KR,N=NT,kmax=60):
    """zero-order (Altintas-Budak) limit depth [m] and chatter frequency on speed grid rpm. H on fine grid f."""
    A=alpha(ps,pe,Kr);P=np.empty((len(f),2,2),complex);P[:,0,0]=Hxx;P[:,1,1]=Hxx;P[:,0,1]=Hxy;P[:,1,0]=-Hxy
    # (I+Lam*Phi)=0 ; Phi=A@P
    ev=np.linalg.eigvals(A[None]@P);b=np.full(len(rpm),np.inf);fc=np.zeros(len(rpm));w=2*np.pi*f
    # sort branches for continuity
    for j in range(1,len(f)):
        if abs(ev[j,0]-ev[j-1,0])+abs(ev[j,1]-ev[j-1,1])>abs(ev[j,1]-ev[j-1,0])+abs(ev[j,0]-ev[j-1,1]):ev[j]=ev[j,::-1]
    for q in (0,1):
        L=-1/ev[:,q];k=L.imag/L.real;a=-2*np.pi*L.real/(N*Kt)*(1+k*k);psi=np.arctan(k);eps=np.pi-2*psi
        for m in range(kmax):
            n=60*w/(N*(eps+2*np.pi*m))
            for j in range(len(f)-1):
                if a[j]>0 and a[j+1]>0 and max(a[j],a[j+1])<.2:
                    lo,hi=sorted((n[j],n[j+1]));s=np.where((rpm>=lo)&(rpm<=hi))[0]
                    if len(s) and hi-lo<2000:
                        t=(rpm[s]-n[j])/(n[j+1]-n[j]+1e-30);v=a[j]+t*(a[j+1]-a[j]);u=v<b[s];b[s[u]]=v[u];fc[s[u]]=f[j]
    return b,fc
def floquet(modes,b,rpm,ps=0,pe=np.pi,Kt=KT,Kr=KR,N=NT,m=80):
    """Independent check: full-discretisation, 0th-order-in-delay semi-discretisation. modes=[(fn,zeta,k)], x=y."""
    from scipy.linalg import expm
    n=len(modes);T=60/(N*rpm);dt=T/m;nm=2*n;wn=np.array([2*np.pi*q[0] for q in modes]);z=np.array([q[1] for q in modes]);mm=np.array([q[2] for q in modes])/wn**2
    A0=np.block([[np.zeros((nm,nm)),np.eye(nm)],[-np.diag(np.tile(wn**2,2)),-np.diag(np.tile(2*z*wn,2))]])
    B=np.zeros((2*nm,2));B[nm:nm+n,0]=1/mm;B[nm+n:,1]=1/mm;C=np.zeros((2,2*nm));C[0,:n]=1;C[1,n:nm]=1
    D=np.eye(2*nm+2*m)
    for i in range(m):
        W=np.zeros((2,2))
        for tq in ((i+.25)/m,(i+.75)/m):
            for t in range(N):
                p=(2*np.pi/N*(tq+t))%(2*np.pi)
                if ps<=p<=pe:
                    s,c=np.sin(p),np.cos(p);W+=.5*np.array([[-(s*c+Kr*s*s),-(c*c+Kr*s*c)],[(s*s-Kr*s*c),(s*c-Kr*c*c)]])
        W*=b*Kt;Ai=A0+B@W@C;E=expm(np.block([[Ai,-B@W],[np.zeros((2,2*nm+2))]])*dt);P=E[:2*nm,:2*nm];R=E[:2*nm,2*nm:]
        S=np.zeros_like(D);S[:2*nm,:2*nm]=P;S[:2*nm,2*nm+2*m-2:2*nm+2*m]+=R/2;S[:2*nm,2*nm+2*m-4:2*nm+2*m-2]+=R/2
        S[2*nm:2*nm+2,:2*nm]=C;S[2*nm+2:,2*nm:-2]=np.eye(2*m-2);D=S@D
    return max(abs(np.linalg.eigvals(D)))
if __name__=='__main__':
    modes=[(780,.05,1.2e7),(1700,.03,3e7)];f=np.arange(300,3500,2.);w=2*np.pi*f
    H=sum(1/k/(1-(f/fn)**2+2j*z*f/fn) for fn,z,k in modes);R=np.array([8000.,9000,10000,11250,12500,15000])
    b,fc=lobes(f,H,0*H,R)
    for r,x in zip(R,b):
        lo,hi=x*.5,x*2
        for _ in range(9):
            mid=(lo+hi)/2
            if floquet(modes,mid,r)>1:hi=mid
            else:lo=mid
        print('%6.0f rpm zero-order %.3f mm  Floquet %.3f mm  diff %.1f%%'%(r,x*1e3,hi*1e3,100*(x/hi-1)))
