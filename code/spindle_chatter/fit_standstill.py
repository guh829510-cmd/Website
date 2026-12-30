import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,time
from multiprocessing import Pool
from scipy.optimize import least_squares
from joint_model import *
def one(seed):
    r=np.random.default_rng(seed);X=LO+(HI-LO)*r.random((40,len(LO)));x=X[np.argmin([(np.minimum(r0(x)**2,9)).sum() for x in X])]
    s=least_squares(r0,x,bounds=(LO,HI),loss='soft_l1',max_nfev=30,x_scale=.3);return seed,e0(s.x),s.x,s.cost
if __name__=='__main__':
    a,b=map(int,sys.argv[1:3]);t=time.time()
    with Pool(4) as p:R=[r for r in p.imap_unordered(one,range(a,b))]
    R.sort(key=lambda r:r[3]);np.savez(DATA+f'j_{a}.npz',c=[r[3] for r in R],e=[r[1] for r in R],x=[r[2] for r in R]);print('t %.0f'%(time.time()-t))
    for r in R[:8]:print('%.0f'%r[3],np.round(r[1],3),{k:float('%.2g'%v) for k,v in zip(NAMES,np.exp(r[2])) if k in('Ds','a','kf','kr','kj','La','Da','Ls')})
