import sys
from hypotheses import *
if __name__=='__main__':
    t=time.time();O={}
    for q in(0,1,2):
        try:O.update(dict(np.load(DATA+f'cart{q}.npz')))
        except Exception:pass
    for q in sys.argv[2:]:O.update(dict(np.load(DATA+q)))
    B=sorted([k for k in O if k[0]=='b'],key=lambda k:O[k][0])[:5];J=sorted([k for k in O if k[0]=='j'],key=lambda k:O[k][0])[:3]
    F={}
    with Pool(4) as p:
        for h,i,c,x in p.imap_unordered(job,[(k.split('_')[0],k,O[k][1:],45) for k in B+J],chunksize=1):
            F[i]=np.r_[c,x];np.savez(DATA+sys.argv[1],**F);print('%.0f s'%(time.time()-t),i,'cost %.0f'%c,*rep(h,x),{k:float('%.2g'%np.exp(x[I[k]])) for k in('Ds','Dn','db','a','sp','kf','kr','kj','kjt','ej','ejt','mc','rgc','kcf','kcr','cf','cr','eb','ec')},flush=True)
