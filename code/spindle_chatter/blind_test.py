"""Blind test with clean starts: structures fitted at 0 rpm only (fitA), housing added at default values, then 0 + 10,000 rpm."""
from blind_tools import *
AD=np.log([30.,.12,2e9,5e8,.05])
def go(a):
    h,i,x0,j=a;rng=np.random.default_rng(j);nv=len(SP[h][0])+len(SP[h][1]);x=np.r_[x0,AD]+(rng.normal(size=len(LO))*.15 if j else 0)
    h,i,c,x=fit2((h,i,np.r_[x,[-.7]*len(SP[h][0]),[0.]*(nv-len(SP[h][0]))],45));n=len(LO);xa=x[:n];v,lo,hi,_,_=setup(h);x1=xa.copy();x1[v]+=x[n:];nk=len(SP[h][0]);w=v[nk:];x1[w]=np.clip(x1[w],lo[w],hi[w]);return h,i,c,x,xa,x1
if __name__=='__main__':
    t=time.time();G=dict(np.load(DATA+'blind.npz'));O={k:G[k] for k in G if k[:3]=='fam'};A=dict(np.load(DATA+'fit0.npz'))['x']
    J=[('bearing',f'b{i}_{j}',Z['x'][i],j) for j in(0,1) for i in range(4)]+[('joint',f'j{i}',np.r_[A[i],A[i][I['Ds']]],0) for i in(0,2,6,7)];F={}
    with Pool(4) as p:
        for h,i,c,x,xa,x1 in p.imap_unordered(go,J,chunksize=1):
            F[i]=np.r_[c,x];np.savez(DATA+'clean.npz',**F);r=np.exp(x[len(LO):len(LO)+2]);v=setup(h)[0]
            def pr(q):y=x1.copy();y[v[:2]]=xa[v[:2]]+np.log(q);return '%d/%.2f'%(pk(y,16000),errs(y,'16000')[0])
            s='kept '+pr(r)
            if h=='bearing':
                for k,q in O.items():
                    q=q[q[:,2].argsort()]
                    if q[0,2]<=r[0]<=q[-1,2]:s+=' | %s r16 %.2f %s'%(k[4:],np.interp(r[0],q[:,2],q[:,3]),pr([np.interp(r[0],q[:,2],q[:,3]),1.]))
            print('%.0f s'%(time.time()-t),i,'cost %.0f r10'%c,r.round(2),'peak/err at 16k:',s,flush=True)
