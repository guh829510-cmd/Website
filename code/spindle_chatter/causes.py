"""Which mechanism explains the change with speed? Each uses physically bounded damping. Fitted to the test bar at one speed; tool blank stays blind."""
import sys,time
from model import *
from multiprocessing import Pool
Z=np.load(DATA+'fit0.npz');XX=Z['x'];CC=Z['c']
HY={'nothing (gyroscopic only)':[],'damping only':['cf','cr','eb','ej','ejt'],'bearings':['kf','kr','cf','cr','eb'],'taper joint':['kj','kjt','ej','ejt'],'taper joint + bearings':['kj','kjt','ej','ejt','kf','kr','cf','cr','eb']}
def pick(n=8):
    """distinct solutions: skip near-duplicates of a better one"""
    o=[]
    for i in range(len(XX)):
        if all(np.abs(XX[i]-XX[j])[[I['kf'],I['kr'],I['kj'],I['Ds'],I['kjt']]].max()>.1 for j in o):o.append(i)
        if len(o)==n:break
    return o
IDX=pick()
def bounds(x0,h):
    v=[I[k] for k in HY[h]];lo=LO[v].copy();hi=HI[v].copy()
    for a,j in enumerate(v):
        if NAMES[j][0]=='k':lo[a]=x0[j]-4.6;hi[a]=x0[j]+(np.log(2.5) if NAMES[j] in('kf','kr') else .05)   # bearings may stiffen (fixed preload)
    return lo,hi
def job(a):
    n,k,h,both=a;x0=XX[n]
    if not HY[h]:return a,0.,x0,errs(x0,k)
    fun=(lambda x:np.r_[ra(x,k),rb(x,k)]) if both else (lambda x:ra(x,k));lo,hi=bounds(x0,h);best=None
    for st in(0.,-1.):
        x1=x0.copy()
        for q in HY[h]:
            if q[0]=='k':x1[I[q]]+=st
        r=lsq(x1,HY[h],fun,18,lo,hi)
        if best is None or r[1]<best[1]:best=r
    return a,best[1],best[0],errs(best[0],k)
if __name__=='__main__':
    both=len(sys.argv)>1;t=time.time();J=[(n,k,h,both) for h in list(HY)[::-1] for n in IDX for k in(('10000',) if both else('10000','16000'))]
    with Pool(4) as p:R=p.map(job,J,chunksize=1)
    np.savez(DATA+('causes_both.npz' if both else 'causes.npz'),n=[r[0][0] for r in R],k=[r[0][1] for r in R],h=[r[0][2] for r in R],c=[r[1] for r in R],x=[r[2] for r in R],e=[r[3] for r in R]);print('%.0f s, models'%(time.time()-t),IDX,'0 rpm errors',[np.round(errs(XX[n],'0'),2).tolist() for n in IDX])
    pf=np.arange(300,700,3.);pa=np.arange(600,1300,3.);pkb=lambda x,k:pf[(-tip(x,BLANK,k,pf).imag).argmax()];pka=lambda x,k:pa[(-tip(x,art(x),k,pa).imag).argmax()]
    for k in('10000','16000'):
        for h in HY:
            q=[r for r in R if r[0][1]==k and r[0][2]==h]
            if not q:continue
            e=np.array([r[3] for r in q]);print(k,'%-26s bar err %.2f [%.2f %.2f] bar peak %4.0f | tool err %.2f [%.2f %.2f]'%(h,np.median(e[:,0]),e[:,0].min(),e[:,0].max(),np.median([pka(r[2],int(k)) for r in q]),*( (np.median(e[:,1]),e[:,1].min(),e[:,1].max()) if k=='10000' else (0,0,0))),'tool peaks',[int(pkb(r[2],10000)) for r in q] if k=='10000' else '')
            if HY[h]:print('        ',{v:np.round([np.exp(f([r[2][I[v]]-(XX[r[0][0]][I[v]] if v[0]=='k' else 0) for r in q])) for f in(np.min,np.median,np.max)],3 if v[0]=='e' else 2).tolist() for v in HY[h]})
