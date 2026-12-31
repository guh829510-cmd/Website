"""Rival hypotheses in the same housing model, same data, same optimiser: joint held inside the contact-model range, damping only."""
import hypotheses as A
from hypotheses import *
A.SP.update({'jointFE':(['kj','kjt'],['ej','ejt']),'damping':([],['cf','cr','eb'])})
_parts=A.parts
def parts2(z,h):
    o=_parts(z,h)
    if h=='jointFE':
        v,lo,hi,_,_=setup(h);[x.__setitem__(v,np.clip(x[v],lo[v],hi[v])) for x in o]
    return o
A.parts=parts2
if __name__=='__main__':
    t=time.time();R=dict(np.load(DATA+'cartR.npz'));n=len(LO);J=[]
    for k in('bearing_0_20','bearing_3_3'):
        for h in('jointFE','damping'):J.append((h,f'{h}_{k[8:]}',np.r_[R[k][1:n+1],np.tile([-.3]*len(A.SP[h][0])+[.3]*len(A.SP[h][1]),2)],40))
    F={}
    with Pool(4) as p:
        for h,i,c,x in p.imap_unordered(job,J,chunksize=1):F[i]=np.r_[c,x];np.savez(DATA+'rivals.npz',**F);print('%.0f s'%(time.time()-t),i,'cost %.0f'%c,*rep(h,x),'peaks',[int(np.arange(600,1300)[(-tip(q,art(q),r,np.arange(600.,1300)).imag).argmax()]) for q,r in zip(A.parts(x,h),(0,1e4,1.6e4))],flush=True)
