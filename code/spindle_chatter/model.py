import numpy as np
from rotor import assemble
from data import load,DATA
E,RHO,NU=2.0e11,7800,.29
ART=[([(.0633,0,E,RHO,NU)],.0628),([(.0527,0,E,RHO,NU)],.0163)]
CARB,RC,NC=5.5e11,14500,.22
def sec(do,di,L,Eo,Ei,ro,ri):
    l=[(do,di,Eo,ro,NU if Eo<3e11 else NC)]
    if Ei:l.append((di,0,Ei,ri,NC))
    return (l,L)
BLANK=[sec(.0254,0,.127,CARB,0,RC,0),sec(.0627,.0254,.0255,E,CARB,7850,RC),sec(.042,.0254,.0206,E,0,7850,0),sec(.042,.0351,.0115,E,0,7850,0),sec(.042,0,.034,E,0,7850,0)]
MILL=[sec(.0147,0,.0483,CARB,0,RC,0),sec(.0191,0,.0278,CARB,0,RC,0)]+[sec(d,.0191,.0131,E,CARB if i<2 else 0,7850,RC if i<2 else 0) for i,d in enumerate((.0341,.0362,.0383,.0404))]+[sec(.0414,.0191,.0109,E,0,7850,0),sec(.0414,0,.0376,E,0,7850,0)]
# name: (low, high)
P={'Ds':(.065,.11),'db':(.02,.045),'a':(.03,.11),'sp':(.02,.07),'L':(.18,.5),'tail':(.03,.12),'mrot':(.05,8),
   'kf':(5e7,3e9),'ef':(.005,.6),'kr':(2e7,2e9),'er':(.005,.6),'kj':(1e5,3e7),'ej':(.002,.5),'kjt':(2e8,2e10),
   'mh':(60,600),'rg':(.08,.5),'zc':(0,.4),'f1':(68,82),'f2':(130,146),'eh':(.02,.25)}
NAMES=list(P);LO=np.log([P[k][0]+1e-12 for k in NAMES]);HI=np.log([P[k][1] for k in NAMES])
def build(x,front,lm=.022,flg=.012):
    p=dict(zip(NAMES,np.exp(x)));K1,M1,G1,z1,e1=assemble(front+[([(.063,0,E,RHO,NU)],flg)],lm)
    sh=lambda L:([(p['Ds'],p['db'],E,RHO,NU)],L)
    K2,M2,G2,z2,e2=assemble([sh(p['a']),sh(p['sp']),sh(p['L']),sh(p['sp']),sh(p['tail'])],.04)
    n1,n2=len(K1),len(K2);N=n1+n2+2;K=np.zeros((N,N),complex);M=np.zeros((N,N));G=M.copy()
    for A,B in ((K,(K1,K2)),(M,(M1,M2)),(G,(G1,G2))):A[:n1,:n1]=B[0];A[n1:n1+n2,n1:n1+n2]=B[1]
    def spring(i,j,k):K[i,i]+=k;K[j,j]+=k;K[i,j]-=k;K[j,i]-=k
    spring(n1-2,n1,p['kjt']*(1+.01j));spring(n1-1,n1+1,p['kj']*(1+1j*p['ej']))
    # rotor (motor) lumped mass at mid span: spread as added tube inertia, translational only
    mid=n1+2*((e2[2]+e2[3])//2);M[mid,mid]+=p['mrot']
    ih=N-2;zc=p['zc']
    for nd,k,eta in ((e2[1],p['kf']/2,p['ef']),(e2[2],p['kf']/2,p['ef']),(e2[3],p['kr']/2,p['er']),(e2[4],p['kr']/2,p['er'])):
        b=np.zeros(N);b[n1+2*nd]=1;b[ih]=-1;b[ih+1]=-(z2[nd]-zc);K+=k*(1+1j*eta)*np.outer(b,b)
    J=p['mh']*p['rg']**2;M[ih,ih]+=p['mh'];M[ih+1,ih+1]+=J
    mt=p['mh']+M1[::2,::2].sum()+M2[::2,::2].sum()
    # f1: mainly translation, f2: mainly rotation of the headstock on the machine
    K[ih,ih]+=mt*(2*np.pi*p['f1'])**2*(1+1j*p['eh']);K[ih+1,ih+1]+=J*(2*np.pi*p['f2'])**2*(1+1j*p['eh'])
    return K,M,G,n1
def tip(x,front,rpm,f,full=False):
    K,M,G,_=build(x,front);w=2*np.pi*np.asarray(f,float);Om=rpm*2*np.pi/60;N=len(K);F=np.zeros((N,1),complex);F[0]=1
    def h(s):
        A=K.real[None]+1j*s*K.imag[None]-(w**2)[:,None,None]*M[None]+s*(Om*w)[:,None,None]*G[None]
        return np.linalg.solve(A,np.broadcast_to(F,(len(w),N,1)))[:,0,0]
    if rpm==0:
        a=h(1);return (a,0*a) if full else a
    a,b=h(1),np.conj(h(-1));return ((a+b)/2,(a-b)/2j) if full else (a+b)/2
FQ=np.r_[np.arange(50,200,6),np.arange(200,700,20),np.arange(700,1300,10),np.arange(1300,2300,25)].astype(float)
WT=np.where(FQ<200,.12,np.where(FQ<700,.8,np.where(FQ<1300,1.,.7)))
def meas(fig,k,fq=FQ):
    f,H=load(fig,k);return np.interp(fq,f,H.real)+1j*np.interp(fq,f,H.imag)
def resid(h,m,w=WT,s=1e-8):
    r=(h-m)*w/s;return np.r_[r.real,r.imag]
def nrmse(h,m,sel):return np.sqrt((abs(h-m)[sel]**2).mean()/(abs(m)[sel]**2).mean())
