import sys,time
from model import *
from multiprocessing import Pool
f0=lambda x:np.r_[ra(x,'0'),rb(x,'0')]
def one(seed):
    r=np.random.default_rng(seed);X=LO+(HI-LO)*r.random((40,len(LO)));x=X[np.argmin([np.minimum(f0(x)**2,9).sum() for x in X])]
    x,c=lsq(x,NAMES,f0,25);return c,x
def more(a):
    x,c=lsq(a,NAMES,f0,60);return c,x
if __name__=='__main__':
    t=time.time()
    with Pool(4) as p:
        R=[]
        for r in p.imap_unordered(one,range(48)):R.append(r)
        R.sort(key=lambda r:r[0]);print('stage 1 %.0f s'%(time.time()-t),[int(r[0]) for r in R[:20]],flush=True)
        Q=sorted(p.imap_unordered(more,[r[1] for r in R[:20]]),key=lambda r:r[0])
    np.savez(DATA+'fit0.npz',c=[q[0] for q in Q],x=[q[1] for q in Q]);print('%.0f s'%(time.time()-t))
    for c,x in Q:print(int(c),np.round(errs(x,'0'),3),{k:float('%.2g'%v) for k,v in zip(NAMES,np.exp(x)) if k in('Ds','a','kf','kr','kj','kjt','cf','cr','eb','ej','ejt','mh','La','Da')})
