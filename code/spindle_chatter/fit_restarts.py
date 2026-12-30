import sys
from hypotheses import *
if __name__=='__main__':
    t=time.time();R=dict(np.load(DATA+'cartR.npz'));rng=np.random.default_rng(5);F={};J=[]
    for h,k in(('bearing','bearing_0_20'),('bearing','bearing_3_20'),('bearing','bearing_2_20'),('joint','joint_7_20')):
        for j in range(2 if h=='bearing' else 2):J.append((h,f'{k}p{j}',R[k][1:]+rng.normal(size=len(R[k])-1)*.25,30))
    with Pool(2) as p:
        for h,i,c,x in p.imap_unordered(job,J,chunksize=1):F[i]=np.r_[c,x];np.savez(DATA+'more.npz',**F);print('%.0f s'%(time.time()-t),i,'%.0f'%c,*rep(h,x),flush=True)
