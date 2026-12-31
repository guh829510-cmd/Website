"""Zero-order stability limits (circular tool, forward and backward whirl) and the 18 cutting tests, which are never fitted.
Usage: python stability.py cartR.npz"""
import sys
from hypotheses import *
import stab
from cutting_tests import T
BR={8000:(2,2.5),9000:(3,4),10000:(5,99),11250:(4.5,99),12500:(3,99),13750:(3,3.5),15000:(2,4)}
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
def miss(v):return np.array([max(lo-x,0,x-hi) for x,(lo,hi) in zip(v,BR.values())])
def cj(a):
    p,r,h=a;x=p[0] if h=='standstill' else np.array([np.interp(r*r,[0,1e8,2.56e8],q) for q in zip(*p)]);f=np.arange(300,4500,3.);Hx,Hy=tip(x,MILL,0 if h=='standstill' else r,f,True);return [lob1(f[f<=b],Hx[f<=b],Hy[f<=b],r)[0]*1e3 for b in(1500,2300,4500)]+[lob1(f[f<=1500],Hx[f<=1500],Hy[f<=1500],r)[1]]
if __name__=='__main__':
    R=dict(np.load(DATA+sys.argv[1]))
    with Pool(2) as pl:
        for k,z in sorted(R.items(),key=lambda q:q[1][0]):
            P_=parts(z[1:],k.split('_')[0])
            for h in('standstill','speed'):
                v=np.array(pl.map(cj,[(P_,r,h) for r in BR]));print(k,'%.0f'%z[0],h,'fc8000 %.0f'%v[0,3],*['| to %d: %s miss %.2f'%(b,np.minimum(v[:,i],20).round(1).tolist(),miss(v[:,i]).mean()) for i,b in enumerate((1500,2300,4500))],flush=True)
