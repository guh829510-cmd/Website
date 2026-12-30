"""Stability limits with the damped models, against the 18 cutting tests (never fitted). Parameters from the 10,000 rpm two-FRF fit and the 16,000 rpm bar fit."""
import time,stab
from causes import *
from cutting_tests import T
A=dict(np.load(DATA+'causes.npz'));B=dict(np.load(DATA+'causes_both.npz'))
RG=np.array(sorted({9000,10000,11250,12500,13750,15000}|set(range(8000,16001,500))))
BR={8000:(2,2.5),9000:(3,4),10000:(5,99),11250:(4.5,99),12500:(3,99),13750:(3,3.5),15000:(2,4)}
HS=['standstill']+list(HY);BANDS=(2300,4500)
def par(n,h,rpm,blind=False):
    x0=XX[n]
    if h=='standstill' or not HY[h]:return x0
    S=A if blind else B
    g=lambda D,k:D['x'][(D['n']==n)&(D['k']==k)&(D['h']==h)][0]
    a,b=g(S,'10000'),g(A,'16000')
    return np.array([np.interp(rpm**2,[0,1e8,2.56e8],[u,v,w]) for u,v,w in zip(x0,a,b)])
def lob1(f,Hxx,Hxy,rpm,Kt=stab.KT,Kr=stab.KR,N=4,kmax=60):
    A_=stab.alpha(0,np.pi,Kr);P=np.empty((len(f),2,2),complex);P[:,0,0]=P[:,1,1]=Hxx;P[:,0,1]=Hxy;P[:,1,0]=-Hxy;ev=np.linalg.eigvals(A_[None]@P)
    for j in range(1,len(f)):
        if abs(ev[j]-ev[j-1]).sum()>abs(ev[j]-ev[j-1][::-1]).sum():ev[j]=ev[j,::-1]
    best=(np.inf,0.)
    for q in (0,1):
        L=-1/ev[:,q];k=L.imag/L.real;a=-2*np.pi*L.real/(N*Kt)*(1+k*k);eps=np.pi-2*np.arctan(k)
        n=60*2*np.pi*f/(N*(eps+2*np.pi*np.arange(kmax)[:,None]));s=n-rpm
        m,j=np.where((s[:,:-1]*s[:,1:]<=0)&(abs(n[:,1:]-n[:,:-1])<3000)&(a[:-1]>0)&(a[1:]>0))
        if len(j):
            t=-s[m,j]/(s[m,j+1]-s[m,j]);v=a[j]+t*(a[j+1]-a[j]);i=v.argmin()
            if v[i]<best[0]:best=(v[i],f[j[i]])
    return best
ff=np.arange(300,4500,3.)
def cj(a):
    n,h,r,bl=a;Hx,Hy=tip(par(n,h,r,bl),MILL,0 if h=='standstill' else r,ff,True);return [lob1(ff[ff<=b],Hx[ff<=b],Hy[ff<=b],r) for b in BANDS]
def miss(v):return np.array([max(lo-x,0,x-hi) for x,(lo,hi) in zip(v,BR.values())])
if __name__=='__main__':
    t=time.time();J=[(n,h,int(r),False) for h in HS for n in IDX for r in RG]
    with Pool(4) as p:R=np.array(p.map(cj,J,chunksize=4)).reshape(len(HS),len(IDX),len(RG),len(BANDS),2)
    np.savez(DATA+'cut.npz',R=R,RG=RG,HS=HS);print('%.0f s'%(time.time()-t));rl=RG.tolist();j=[rl.index(r) for r in BR];Q=[q for q in range(len(rl)) if 9500<=rl[q]<=15000]
    for bi,b in enumerate(BANDS):
        print('chatter search to',b,'Hz')
        for i,h in enumerate(HS):
            v=np.minimum(R[i,:,:,bi,0]*1e3,20);m=np.array([miss(q[j]).mean() for q in v]);ok=[sum((v[k,rl.index(r)]>d)==(c=='S') for r,d,c in T if c!='M') for k in range(len(IDX))]
            print('  %-26s limits'%h,np.median(v,0)[j].round(1),'miss %.2f [%.2f %.2f] ok/11 %s'%(np.median(m),m.min(),m.max(),[int(o) for o in ok]),'best speed',int(np.median([rl[Q[q[Q].argmax()]] for q in v])),'fc8000 %.0f'%np.median(R[i,:,0,bi,1]),'11250>13750:',int((v[:,rl.index(11250)]>v[:,rl.index(13750)]).sum()))
