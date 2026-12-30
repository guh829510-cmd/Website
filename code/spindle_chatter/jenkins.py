"""Release the taper friction bound to the largest loss factor a sliding Coulomb joint can have (4/pi = 1.27) and compare the fit with the joint's own law.
Elastic / perfectly plastic joint: secant stiffness ratio r = Xs/X, loss factor = (4/pi)(1 - r)."""
import model
from causes import *
import causes
B0=dict(np.load(DATA+'causes_both.npz'));A0=dict(np.load(DATA+'causes.npz'))
def j2(a):
    n,k,cap=a;x0=XX[n];S=B0 if k=='10000' else A0;h='taper joint';xs=S['x'][(S['n']==n)&(S['k']==k)&(S['h']==h)][0]
    v=HY[h];lo=LO[[I[q] for q in v]].copy();hi=np.array([x0[I['kj']]+.05,x0[I['kjt']]+.05,np.log(cap),np.log(cap)]);lo[0]=x0[I['kj']]-4.6;lo[1]=x0[I['kjt']]-4.6
    fun=(lambda x:np.r_[ra(x,k),rb(x,k)]) if k=='10000' else (lambda x:ra(x,k))
    x,c=lsq(xs,v,fun,18,lo,hi);return n,k,cap,c,np.exp(x[I['kjt']]-x0[I['kjt']]),np.exp(x[I['kj']]-x0[I['kj']]),np.exp(x[I['ejt']]),np.exp(x[I['ej']]),*errs(x,k),x
if __name__=='__main__':
    J=[(n,k,c) for k in('10000','16000') for c in(.6,1.27) for n in IDX]
    with Pool(4) as p:R=p.map(j2,J,chunksize=1)
    np.savez(DATA+'jenkins.npz',v=np.array([[r[0],int(r[1]),*r[2:10]] for r in R]),x=[r[10] for r in R])
    for k in('10000','16000'):
        for c in(.6,1.27):
            q=np.array([r[3:10] for r in R if r[1]==k and r[2]==c]);print(k,'cap',c,'cost %.1f kjt ratio %.2f [%.2f %.2f] kj ratio %.2f ejt %.2f [%.2f %.2f] ej %.3f bar %.2f tool %.2f'%(np.median(q[:,0]),np.median(q[:,1]),q[:,1].min(),q[:,1].max(),np.median(q[:,2]),np.median(q[:,3]),q[:,3].min(),q[:,3].max(),np.median(q[:,4]),np.median(q[:,5]),np.median(q[:,6])),'| sliding law at that stiffness ratio: %.2f'%(4/np.pi*(1-np.median(q[:,1]))))
