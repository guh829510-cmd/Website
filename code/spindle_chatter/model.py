"""Spindle with physical damping: viscous film damping in the bearings (does not rotate), ring-seat friction (does not rotate),
friction in the taper joint (rotates with the shaft, so its sign follows w - Omega). q = x+iy, forward whirl = +w."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from rotor import assemble
from data import load,DATA
E,RHO,NU=2.0e11,7800,.29
CARB,RC,NC=5.5e11,14500,.22
def sec(do,di,L,Eo,Ei,ro,ri):
    l=[(do,di,Eo,ro,NU if Eo<3e11 else NC)]
    if Ei:l.append((di,0,Ei,ri,NC))
    return (l,L)
BLANK=[sec(.0254,0,.127,CARB,0,RC,0),sec(.0627,.0254,.0255,E,CARB,7850,RC),sec(.042,.0254,.0206,E,0,7850,0),sec(.042,.0351,.0115,E,0,7850,0),sec(.042,0,.034,E,0,7850,0)]
MILL=[sec(.0147,0,.0483,CARB,0,RC,0),sec(.0191,0,.0278,CARB,0,RC,0)]+[sec(d,.0191,.0131,E,CARB if i<2 else 0,7850,RC if i<2 else 0) for i,d in enumerate((.0341,.0362,.0383,.0404))]+[sec(.0414,.0191,.0109,E,0,7850,0),sec(.0414,0,.0376,E,0,7850,0)]
P={'Ds':(.05,.13),'db':(.02,.045),'a':(.02,.15),'sp':(.02,.07),'L':(.18,.5),'tail':(.03,.12),'mrot':(.05,8),
   'kf':(3e7,3e9),'kr':(2e7,2e9),'kj':(1.5e6,1.4e7),'kjt':(3e9,3e10),
   'cf':(3e2,8e3),'cr':(3e2,8e3),'eb':(.001,.15),'ej':(.001,.3),'ejt':(.001,.3),
   'mh':(60,600),'rg':(.08,.5),'zc':(1e-3,.4),'f1':(68,82),'f2':(130,146),'eh':(.02,.25),
   'La':(.03,.13),'Da':(.045,.075),'Ls':(.008,.045),'Dn':(.066,.13),'mc':(8,90),'rgc':(.05,.3),'kcf':(8e7,3e10),'kcr':(3e7,3e10),'ec':(.01,.2)}
NAMES=list(P);I={k:j for j,k in enumerate(NAMES)};LO=np.log([P[k][0] for k in NAMES]);HI=np.log([P[k][1] for k in NAMES])
def art(x):
    p=np.exp(x);return [([(p[I['Da']],0,E,RHO,NU)],p[I['La']]),([(.0527,0,E,RHO,NU)],p[I['Ls']])]
def build(x,front,lm=.022,flg=.012,split=False):
    p=dict(zip(NAMES,np.exp(x)));K1,M1,G1,z1,e1=assemble(front+[([(.063,0,E,RHO,NU)],flg)],lm)
    sh=lambda L:([(p['Ds'],p['db'],E,RHO,NU)],L)
    K2,M2,G2,z2,e2=assemble([([(p['Dn'],.042,E,RHO,NU)],p['a']),sh(p['sp']),sh(p['L']),sh(p['sp']),sh(p['tail'])],.04)
    n1,n2=len(K1),len(K2);N=n1+n2+4;Z=lambda:np.zeros((N,N));K,M,G,Hs,Hr,C,KB,KJ=[Z() for _ in range(8)]
    for A,B in ((K,(K1,K2)),(M,(M1,M2)),(G,(G1,G2))):A[:n1,:n1]=B[0];A[n1:n1+n2,n1:n1+n2]=B[1]
    def add(A,i,j,k):A[i,i]+=k;A[j,j]+=k;A[i,j]-=k;A[j,i]-=k
    add(KJ,n1-2,n1,p['kjt']);add(KJ,n1-1,n1+1,p['kj']);add(Hr,n1-2,n1,p['kjt']*p['ejt']);add(Hr,n1-1,n1+1,p['kj']*p['ej'])
    mid=n1+2*((e2[2]+e2[3])//2);M[mid,mid]+=p['mrot'];ih=N-2;ic=N-4;zc=p['zc'];zg=(z2[e2[1]]+z2[e2[4]])/2
    for nd,k,c in ((e2[1],p['kf']/2,p['cf']/2),(e2[2],p['kf']/2,p['cf']/2),(e2[3],p['kr']/2,p['cr']/2),(e2[4],p['kr']/2,p['cr']/2)):
        b=np.zeros(N);b[n1+2*nd]=1;b[ic]=-1;b[ic+1]=-(z2[nd]-zg);bb=np.outer(b,b);KB+=k*bb;Hs+=k*p['eb']*bb;C+=c*bb
    for nd,k in ((e2[1],p['kcf']),(e2[4],p['kcr'])):
        b=np.zeros(N);b[ic]=1;b[ic+1]=z2[nd]-zg;b[ih]=-1;b[ih+1]=-(z2[nd]-zc);bb=np.outer(b,b);K+=k*bb;Hs+=k*p['ec']*bb
    M[ic,ic]+=p['mc'];M[ic+1,ic+1]+=p['mc']*p['rgc']**2
    J=p['mh']*p['rg']**2;M[ih,ih]+=p['mh'];M[ih+1,ih+1]+=J;mt=p['mh']+M1[::2,::2].sum()+M2[::2,::2].sum()
    for d,k in ((ih,mt*(2*np.pi*p['f1'])**2),(ih+1,J*(2*np.pi*p['f2'])**2)):K[d,d]+=k;Hs[d,d]+=k*p['eh']
    K+=KB+KJ
    M[ih,ih]=max(M[ih,ih],1.)
    return (K,M,G,Hs,Hr,C,KB,KJ) if split else (K,M,G,Hs,Hr,C)
def tip(x,front,rpm,f,full=False,gyro=1.):
    K,M,G,Hs,Hr,C=build(x,front);w=2*np.pi*np.asarray(f,float);Om=rpm*2*np.pi/60;N=len(K);F=np.zeros((N,1));F[0]=1
    def h(s):
        A=(K+1j*s*Hs)[None]+1j*np.sign(s*w-Om)[:,None,None]*Hr[None]+1j*(s*w)[:,None,None]*C[None]-(w**2)[:,None,None]*M[None]+(gyro*s*Om*w)[:,None,None]*G[None]
        return np.linalg.solve(A,np.broadcast_to(F.astype(complex),(len(w),N,1)))[:,0,0]
    a=h(1)
    if rpm==0:return (a,0*a) if full else a
    b=np.conj(h(-1));return ((a+b)/2,(a-b)/2j) if full else (a+b)/2
FQ=np.r_[np.arange(50,200,6),np.arange(200,700,20),np.arange(700,1300,10),np.arange(1300,2300,40)].astype(float)
WT=np.where(FQ<200,.35,np.where(FQ<700,.8,np.where(FQ<1300,1.,.6)))
FB=np.r_[np.arange(60,200,10),np.arange(200,400,20),np.arange(400,700,8),np.arange(700,1450,25),np.arange(1450,2300,60)].astype(float)
WB=np.where(FB<200,.2,1.);SA,SB=1e-8,6e-8
_FILT=dict(np.load(DATA+'modal.npz')) if os.path.exists(DATA+'modal.npz') else None
def meas(fig,k,fq=FQ):
    f,H=_FILT[f'{fig}_{k}_x'],_FILT[f'{fig}_{k}_H'];return np.interp(fq,f,H.real)+1j*np.interp(fq,f,H.imag)
def resid(h,m,w,s):
    r=(h-m)*w/s;return np.r_[r.real,r.imag]
def nrmse(h,m,sel):return np.sqrt((abs(h-m)[sel]**2).mean()/(abs(m)[sel]**2).mean())
MA={k:meas(5,k) for k in('0','10000','16000')};MB={k:meas(7,k,FB) for k in('0','10000')}
SELB=(FB>200)&(FB<1500)
def ra(x,k):return resid(tip(x,art(x),int(k),FQ),MA[k],WT,SA)
def rb(x,k):return resid(tip(x,BLANK,int(k),FB),MB[k],WB,SB)
def errs(x,k):return nrmse(tip(x,art(x),int(k),FQ),MA[k],FQ>200),(nrmse(tip(x,BLANK,int(k),FB),MB[k],SELB) if k in MB else np.nan)
def lsq(x0,free,fun,nfev,lo=None,hi=None):
    from scipy.optimize import least_squares
    v=[I[k] for k in free]
    def full(p):x=x0.copy();x[v]=p;return x
    l=LO[v] if lo is None else lo;h=HI[v] if hi is None else hi
    s=least_squares(lambda p:fun(full(p)),np.clip(x0[v],l+1e-6,h-1e-6),bounds=(l,h),loss='soft_l1',max_nfev=nfev,x_scale=.3);return full(s.x),s.cost
