from lobes import *
from causes import HY,F1,W1,B1,bs,i
A1=meas(5,'10000',F1);F2=np.r_[np.arange(60,200,30),np.arange(200,400,40),np.arange(400,700,12),np.arange(700,1450,50)].astype(float);W2=np.where(F2<200,.12,1.);B2=meas(7,'10000',F2)
def fit(a):
    n,h=a;x0=XX[n];A=art(x0);v=[i(k) for k in HY[h]]
    def full(p):x=x0.copy();x[v]=p;return x
    fr=lambda p:np.r_[resid(tip(full(p),A,10000,F1),A1,W1),resid(tip(full(p),BLANK,10000,F2),B2,W2,SB)]
    lo=np.array([x0[j]-4.6 if NAMES[j][0]=='k' else np.log(.002) for j in v]);hi=np.array([x0[j]+.05 if NAMES[j][0]=='k' else np.log(1.5) for j in v]);best=None
    for st in (0,-1.):
        s=least_squares(fr,np.clip([x0[j]+(st if NAMES[j][0]=='k' else .3) for j in v],lo+1e-6,hi-1e-6),bounds=(lo,hi),loss='soft_l1',max_nfev=20)
        if best is None or s.cost<best.cost:best=s
    x=full(best.x);return n,h,best.cost,nrmse(tip(x,A,10000,FQ),meas(5,'10000'),FQ>200),nrmse(tip(x,BLANK,10000,FB),B1,bs),x
from scipy.optimize import least_squares
if __name__=='__main__':
    t=time.time();hs=[h for h in HY if h!='gyro only']
    with Pool(4) as p:R=p.map(fit,[(n,h) for h in hs[::-1] for n in IDX],chunksize=1)
    np.savez(DATA+'comb.npz',n=[r[0] for r in R],h=[r[1] for r in R],c=[r[2] for r in R],ea=[r[3] for r in R],eb=[r[4] for r in R],x=[r[5] for r in R]);print('t %.0f'%(time.time()-t))
    for h in hs:
        q=sorted([r for r in R if r[1]==h],key=lambda r:r[0]);print(h,'cost',[int(r[2]) for r in q],'art',np.round([r[3] for r in q],2),'blank',np.round([r[4] for r in q],2))
        for k in HY[h]:
            if k[0]=='k':print('    ',k,'0rpm',['%.1e'%np.exp(XX[r[0]][i(k)]) for r in q],'10k',['%.1e'%np.exp(r[5][i(k)]) for r in q])
