"""Axisymmetric FE contact model of an HSK-A63 joint. Step 1 (harmonic 0): interference, drawbar force, claw and body centrifugal load, unilateral contact.
Step 2 (harmonic 1): small bending vibration linearised about that contact state. No FRF data are used. Units mm, N, MPa, tonne/mm3."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,scipy.sparse as sp
from scipy.sparse.linalg import splu
E,NU,RHO=2.05e5,.29,7.85e-9
RT=lambda z:24-(np.clip(z,0,40)-6.3)/20
G3=np.array([-.6**.5,0,.6**.5]);W3=np.array([5,8,5])/9
def shp(x,e):
    N=np.array([(1-x)*(1-e)*(-x-e-1)/4,(1+x)*(1-e)*(x-e-1)/4,(1+x)*(1+e)*(x+e-1)/4,(1-x)*(1+e)*(-x+e-1)/4,(1-x*x)*(1-e)/2,(1+x)*(1-e*e)/2,(1-x*x)*(1+e)/2,(1-x)*(1-e*e)/2])
    h=1e-6;return N
def dshp(x,e):
    a=np.array([(1-e)*(2*x+e)/4,(1-e)*(2*x-e)/4,(1+e)*(2*x+e)/4,(1+e)*(2*x-e)/4,-x*(1-e),(1-e*e)/2,-x*(1+e),-(1-e*e)/2])
    b=np.array([(1-x)*(x+2*e)/4,(1+x)*(2*e-x)/4,(1+x)*(2*e+x)/4,(1-x)*(2*e-x)/4,-(1-x*x)/2,-e*(1+x),(1-x*x)/2,-e*(1-x)]);return a,b
class Body:
    def __init__(s,zs,rs,rmap,exist):
        """zs, rs: corner stations; rmap(r station,z) -> actual radius; exist(zc,rc): element mask"""
        z2=np.sort(np.r_[zs,(zs[1:]+zs[:-1])/2]);r2=np.sort(np.r_[rs,(rs[1:]+rs[:-1])/2]);idx=-np.ones((len(z2),len(r2)),int);el=[]
        for i in range(len(zs)-1):
            for j in range(len(rs)-1):
                if exist((zs[i]+zs[i+1])/2,(rs[j]+rs[j+1])/2):
                    a,b=2*i,2*j;el.append([(a,b),(a+2,b),(a+2,b+2),(a,b+2),(a+1,b),(a+2,b+1),(a+1,b+2),(a,b+1)])
        k=0;X=[]
        for e in el:
            for a,b in e:
                if idx[a,b]<0:idx[a,b]=k;k+=1;X.append((z2[a],rmap(r2[b],z2[a])))
        s.X=np.array(X);s.el=np.array([[idx[q] for q in e] for e in el]);s.n=k;s.z2,s.r2,s.idx=z2,r2,idx
    def node(s,z,r):return s.idx[abs(s.z2-z).argmin(),abs(s.r2-r).argmin()]
    def K(s,h):
        """stiffness, dofs (ur,uz,ut); u=ur cos, uz cos, ut sin (h=1) or ur,uz (h=0). Also centrifugal load per w^2"""
        c=E/(1+NU)/(1-2*NU);D=np.zeros((6,6));D[:3,:3]=c*NU;D[range(3),range(3)]=c*(1-NU);D[range(3,6),range(3,6)]=E/2/(1+NU);I_,J_,V=[],[],[];f=np.zeros(3*s.n);fac=2*np.pi if h==0 else np.pi
        X=s.X[s.el];Ke=np.zeros((len(X),24,24));fe=np.zeros((len(X),24))
        for a,wa in zip(G3,W3):
            for b,wb in zip(G3,W3):
                N=shp(a,b);dx,dy=dshp(a,b);Jm=np.stack([np.stack([X[:,:,0]@dx,X[:,:,1]@dx],1),np.stack([X[:,:,0]@dy,X[:,:,1]@dy],1)],1);dt=np.linalg.det(Jm);g=np.linalg.solve(Jm,np.broadcast_to(np.array([dx,dy]),(len(X),2,8)));dz,dr=g[:,0],g[:,1];r=X[:,:,1]@N
                B=np.zeros((len(X),6,24));Nr=N[None]/r[:,None]
                B[:,0,0::3]=dr;B[:,1,1::3]=dz;B[:,2,0::3]=Nr;B[:,2,2::3]=h*Nr;B[:,3,0::3]=dz;B[:,3,1::3]=dr;B[:,4,0::3]=-h*Nr;B[:,4,2::3]=dr-Nr;B[:,5,1::3]=-h*Nr;B[:,5,2::3]=dz
                w=wa*wb*abs(dt)*r*fac;Ke+=np.einsum('e,eki,kl,elj->eij',w,B,D,B,optimize=True);fe[:,0::3]+=(w*r*RHO)[:,None]*N
        d=(3*s.el[:,:,None]+np.arange(3)).reshape(len(X),24);np.add.at(f,d,fe);return sp.coo_matrix((Ke.ravel(),(np.repeat(d,24,1).ravel(),np.tile(d,(1,24)).ravel())),shape=(3*s.n,3*s.n)).tocsr(),f
def lin(*a):
    o=[a[0]]
    for q,n in a[1:]:o+=list(np.linspace(o[-1],q,n+1)[1:])
    return np.array(o,float)
class HSK:
    def __init__(s,Ro=55.,m=1):
        q=lambda k:max(1,int(round(k*m)));RS=24.
        zh=lin(-40.,(-12,q(5)),(-3,q(4)),(0,q(3)),(3,q(3)),(20,q(14)),(23,q(3)),(28,q(5)),(32,q(3)));rh=lin(6.,(17,q(4)),(18.5,q(1)),(24,q(4)),(26.5,q(2)),(31.5,q(4)))
        def rm(r,z):
            t=RT(z)
            return 18.5+(r-18.5)*(t-18.5)/5.5 if 18.5<r<=24 else (t+(r-24)*(26.5-t)/2.5 if 24<r<26.5 else r)
        s.h=Body(zh,rh,rm,lambda z,r:(z<0) or (z<3 and r<24) or (3<z<23 and 18.5<r<24) or (z>23 and 17<r<24))
        zs=lin(0.,(3,q(3)),(20,q(14)),(23,q(3)),(28,q(5)),(32,q(3)),(40,q(4)),(110,q(12)));rs=lin(24.,(26.5,q(2)),(31.5,q(4)),(Ro,q(5)))
        rm2=lambda r,z:RT(z)+(r-24)*(26.5-RT(z))/2.5 if r<26.5 else r
        s.s=Body(zs,rs,rm2,lambda z,r:True);s.nh=3*s.h.n;s.N=3*(s.h.n+s.s.n);s.Ro=Ro
        s.K0,s.f0=[],[]
        for h in(0,1):
            a,b=s.h.K(h),s.s.K(h);s.K0.append(sp.block_diag([a[0],b[0]]).tocsr());s.f0.append(np.r_[a[1],b[1]])
        # contact pairs with tributary areas (Simpson weights on quadratic edges)
        def pairs(P):
            P=np.array(P);n=len(P);w=np.zeros(n)
            for i in range(0,n-2,2):L=np.hypot(*(P[i+2]-P[i]));w[i]+=L/6;w[i+1]+=4*L/6;w[i+2]+=L/6
            return w*2*np.pi*P[:,1]
        zt=[z for z in s.h.z2 if 3-1e-9<=z<=28+1e-9];rf=[r for r in s.h.r2 if r>=26.5-1e-9]
        s.pt=[(s.h.node(z,24),s.s.node(z,24)) for z in zt];s.pf=[(s.h.node(0,r),s.s.node(0,r)) for r in rf];s.At=pairs([s.h.X[a] for a,_ in s.pt]);s.Af=pairs([s.h.X[a] for a,_ in s.pf]);s.zt=np.array(zt)
        c,q_=1/np.hypot(1,.05),.05/np.hypot(1,.05);s.nt=(c,q_)   # outward normal of the taper: r and z parts
        s.P=[(a,b,A,c,q_,0) for (a,b),A in zip(s.pt,s.At)]+[(a,b,A,0.,1.,1) for (a,b),A in zip(s.pf,s.Af)]   # face: holder presses in +z
        s.fix=s.nh+np.concatenate([3*s.s.idx[-1][s.s.idx[-1]>=0]+k for k in range(3)])
        s.claw=[s.h.node(z,18.5) for z in(20,21.5,23)] if m>0 else None
    def gv(s,p):
        a,b,A,nr,nz,_=p;return [3*a,3*a+1,s.nh+3*b,s.nh+3*b+1],np.array([nr,nz,-nr,-nz])
    def preload(s,rpm,di=12e-3,F=18e3,rad=.58,lam=1e-3,p0=1.,Fc30=18.76e3):
        """di: diametral interference (mm) at the taper when the faces touch; F: drawbar force; rad: radial/axial claw force; lam: contact layer, p=p0(exp(g/lam)-1)"""
        w=rpm*np.pi/30;free=np.setdiff1d(np.arange(s.N),np.r_[s.fix,np.arange(2,s.N,3)]);f=s.f0[0]*w*w;Fd=F+Fc30*(rpm/3e4)**2
        for a,wt in zip(s.claw,(1/6,4/6,1/6)):f[3*a]+=Fd*rad*wt;f[3*a+1]+=Fd*wt
        g0=np.array([di/2*p[3] if not p[5] else 0. for p in s.P]);A=np.array([p[2] for p in s.P]);n=len(s.P);C=sp.lil_matrix((n,s.N))
        for i,p in enumerate(s.P):
            d,v=s.gv(p);C[i,d]=v
        C=C.tocsr();Cf=C[:,free];K=s.K0[0][free][:,free];u=np.zeros(len(free));reg=1e-3*sp.eye(len(free));ff=f[free]
        # flexibility form: K is singular for the holder (axial rigid motion), so keep a soft ground spring; contact solved by damped Newton on layer law
        lu=splu((K+reg*1e2).tocsc());U=lu.solve(Cf.T.toarray());uf=lu.solve(ff);S=Cf@U;gf=Cf@uf+g0
        def law(p):return lam*np.log1p(np.maximum(p,0)/p0)
        # unknown pressures p>=0: penetration g = gf - S (A p); layer closure g = lam ln(1+p/p0) if p>0 else g<=0
        p=np.full(n,20.);act=np.ones(n,bool)
        for it in range(200):
            q=np.where(act)[0];r=gf[q]-S[np.ix_(q,q)]@(A[q]*p[q])-law(p[q]);J=S[np.ix_(q,q)]*A[q]+np.diag(lam/(p0+p[q]));dp=np.linalg.solve(J,r);st=min(1,.7*np.min(np.where(dp<0,(p[q]+p0*.9)/np.maximum(-dp,1e-12),1e9)));p[q]=p[q]+st*dp
            pn=np.where(act,p,0.);off=act&(p<0)
            g=gf-S@(A*np.maximum(pn,0));on=(~act)&(g>1e-9)
            if abs(dp).max()<1e-6 and not off.any() and not on.any():break
            if abs(dp).max()<1e-2 or off.any():act=(act&~off)|on;p[off]=0
            p[on]=1e-3
        q=np.where(act,np.maximum(p,0),0);s.u=np.zeros(s.N);s.u[free]=uf-U@(A*q)   # displacement field, for plots
        s.it=it;return np.where(act,np.maximum(p,0),0),A,u
    def flex(s,p,lam=1e-3,p0=1.,tang='stick',tied=False,mu=.15):
        """harmonic-1 compliance [deflection, slope] at the holder end z=-40 for unit force and moment"""
        rows=[];kk=[]
        for i,q in enumerate(s.P):
            a,b,A,nr,nz,face=q;kn=1e9*A if tied else (p[i]+p0)/lam*A if p[i]>0 else 0.
            if kn==0:continue
            kn=kn/2;ktf=0.8*2*(1-NU)/(2-NU)/.8 if (tang=='stick' or tied) else (0.83 if (tang=='face' and face) else 0.)
            d=[3*a,3*a+1,s.nh+3*b,s.nh+3*b+1];rows.append((d,[nr,nz,-nr,-nz]));kk.append(kn)
            if ktf:
                rows.append((d,[-nz,nr,nz,-nr]));kk.append(ktf*kn);rows.append(([3*a+2,s.nh+3*b+2],[1,-1]));kk.append(ktf*kn)
        C=sp.lil_matrix((len(rows),s.N))
        for i,(d,v) in enumerate(rows):C[i,d]=v
        C=C.tocsr();K=(s.K0[1]+C.T@sp.diags(kk)@C).tocsr();free=np.setdiff1d(np.arange(s.N),s.fix);lu=splu(K[free][:,free].tocsc())
        nd=s.h.idx[0];nd=nd[nd>=0];X=s.h.X[nd,1];wt=np.gradient(X)*X;wt/=wt.sum();L=np.zeros((s.N,2));L[3*nd,0]=wt/2;L[3*nd+2,0]=-wt/2;L[3*nd+1,1]=wt*X/(wt@X**2)
        # u = ur cos, ut sin; translation w: ur=w, ut=-w. slope: uz = -slope*r (z measured into the spindle)
        x=lu.solve(L[free]);return L[free].T@x
if __name__=='__main__':
    import time;t=time.time();H=HSK();print('nodes',H.h.n+H.s.n,'%.1f s'%(time.time()-t))
    Ct=H.flex(None,tied=True);print('tied',Ct)
    for rpm in(0,5000,10000,16000,20000,30000):
        p,A,_=H.preload(rpm);n=len(H.pt);print(rpm,'it',H.it,'taper p',p[:n:6].round(1),'taper N',(p[:n]*A[:n]).sum().round(),'face N',(p[n:]*A[n:]).sum().round(),'C/Ct stick',(np.diag(H.flex(p))/np.diag(Ct)).round(3),'slip',(np.diag(H.flex(p,tang='face'))/np.diag(Ct)).round(3))
    print('%.1f s'%(time.time()-t))
