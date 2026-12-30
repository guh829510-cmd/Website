"""Cutting-test prediction. Parameters: 0 rpm joint fit, 10k rpm joint fit (artifact+blank), 16k rpm artifact fit; interpolated in speed^2.
Nothing here is fitted to cutting tests. Chatter search limited to the identified band (<=2300 Hz)."""
from lobes import *
c=dict(np.load(DATA+'comb.npz'));HS2=['standstill','gyro only','taper joint','front bearing','both bearings','joint+front','all three']
RG=np.array(sorted({8000,9000,10000,11250,12500,13750,15000}|set(range(8000,16001,500))));KTS=(1.,)
def par2(n,h,rpm,mode='sq'):
    x0=XX[n]
    if h in('standstill','gyro only'):return x0
    a=c['x'][(c['n']==n)&(c['h']==h)][0];b=z['x'][(z['n']==n)&(z['rpm']==16000)&(z['h']==h)][0]
    q=(lambda r:r**2) if mode=='sq' else (lambda r:r)
    return np.array([np.interp(q(rpm),[0,q(1e4),q(1.6e4)],[u,v,w]) for u,v,w in zip(x0,a,b)])
fb=f[f<=2300]
def job(a):
    n,h,rpm,mode=a;Hx,Hy=tip(par2(n,h,rpm,mode),MILL,0 if h=='standstill' else rpm,fb,True)
    return [lob1(fb,Hx,Hy,rpm,Kt=stab.KT*s) for s in (.85,1.,1.15)]
def score(b,rl):return [int(sum((b[k,rl.index(r)]>d)==(q=='S') for r,d,q in T if q!='M')) for k in range(len(b))]
if __name__=='__main__':
    t=time.time();out={}
    rl=RG.tolist();TR=sorted({r for r,*_ in T})
    J=[(n,h,r,'sq') for h in HS2 for n in IDX for r in RG]
    with Pool(4) as p:
        R=np.array(p.map(job,J,chunksize=4)).reshape(len(HS2),len(IDX),len(RG),3,2)
        JL=[(n,h,r,'lin') for h in HS2[2:] for n in IDX for r in TR];L=np.array(p.map(job,JL,chunksize=4)).reshape(len(HS2)-2,len(IDX),len(TR),3,2)
    np.savez(DATA+'lob.npz',R=R,RG=RG,L=L,TR=TR,HS=HS2);print('t %.0f'%(time.time()-t))
    for i,h in enumerate(HS2):
        b=R[i,...,1,0]*1e3;j=[rl.index(r) for r in TR];s=score(b,rl);print('%-13s'%h,'med',np.median(b,0)[j].round(1),'ok/11',s,'med',np.median(s),'majority',score(np.median(b,0)[None],rl),'Kt-15/+15:',np.median(score(R[i,...,0,0]*1e3,rl)),np.median(score(R[i,...,2,0]*1e3,rl)),'lin' if i>1 else '',np.median(score(L[i-2,...,1,0]*1e3,TR)) if i>1 else '','fc8000 %.0f [%.0f %.0f]'%(np.median(R[i,:,0,1,1]),R[i,:,0,1,1].min(),R[i,:,0,1,1].max()))
