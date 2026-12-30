import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import time
from multiprocessing import Pool
from scipy.optimize import least_squares
from joint_model import *
d=[np.load(DATA+f'j_{s}.npz') for s in (0,100)];c=np.concatenate([q['c'] for q in d]);X=np.concatenate([q['x'] for q in d])[np.argsort(c)]
def go(x):
    s=least_squares(r0,np.clip(x,LO+1e-6,HI-1e-6),bounds=(LO,HI),loss='soft_l1',max_nfev=60,x_scale=.3);return s.cost,e0(s.x),s.x
if __name__=='__main__':
    t=time.time()
    with Pool(4) as p:R=sorted(p.imap_unordered(go,X[:16]),key=lambda r:r[0])
    np.savez(DATA+'jr.npz',c=[r[0] for r in R],e=[r[1] for r in R],x=[r[2] for r in R]);print('t %.0f'%(time.time()-t))
    for r in R:print('%.0f'%r[0],np.round(r[1],3),{k:float('%.2g'%v) for k,v in zip(NAMES,np.exp(r[2])) if k in('Ds','a','kf','kr','kj','La','Da','Ls')})
