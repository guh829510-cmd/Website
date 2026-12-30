import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,time
from multiprocessing import Pool
from scipy.optimize import least_squares
from joint_model import *
i=NAMES.index;IDX=[0,3,6,9,10,11,12,14]
HY={'gyro only':[],'rear bearing':['kr','er'],'taper joint':['kj','ej'],'front bearing':['kf','ef'],'joint+front':['kj','ej','kf','ef'],'both bearings':['kf','ef','kr','er'],'all three':['kj','ej','kf','ef','kr','er']}
XX=np.load(DATA+'jr.npz')['x'];B1=meas(7,'10000',FB);bs=(FB>200)&(FB<1500)
F1=np.r_[np.arange(60,200,20),np.arange(200,700,40),np.arange(700,1300,20),np.arange(1300,2300,50)].astype(float);W1=np.where(F1<200,.12,np.where(F1<700,.8,np.where(F1<1300,1.,.7)))
pk=np.arange(300,700,4.)
def job(a):
    n,rpm,hy=a;x0=XX[n];A=art(x0);m=meas(5,str(rpm),F1);v=[i(k) for k in HY[hy]]
    def full(p):x=x0.copy();x[v]=p;return x
    x=x0
    if v:
        lo=np.array([x0[j]-4.6 if NAMES[j][0]=='k' else np.log(.002) for j in v]);hi=np.array([x0[j]+.05 if NAMES[j][0]=='k' else np.log(1.5) for j in v]);best=None
        for st in (0,-1.):
            p0=np.clip(np.array([x0[j]+(st if NAMES[j][0]=='k' else .3) for j in v]),lo+1e-6,hi-1e-6)
            s=least_squares(lambda p:resid(tip(full(p),A,rpm,F1),m,W1),p0,bounds=(lo,hi),loss='soft_l1',max_nfev=20)
            if best is None or s.cost<best.cost:best=s
        x=full(best.x)
    e=nrmse(tip(x,A,rpm,FQ),meas(5,str(rpm)),FQ>200);eb=pb=np.nan
    if rpm==10000:eb=nrmse(tip(x,BLANK,rpm,FB),B1,bs);pb=pk[(-tip(x,BLANK,rpm,pk).imag).argmax()]
    return a,e,eb,pb,x
if __name__=='__main__':
    t=time.time();J=[(a,r,h) for h in list(HY)[::-1] for a in IDX for r in (10000,16000)]
    with Pool(4) as p:R=p.map(job,J,chunksize=1)
    np.savez(DATA+'hj.npz',n=[r[0][0] for r in R],rpm=[r[0][1] for r in R],h=[r[0][2] for r in R],e=[r[1] for r in R],eb=[r[2] for r in R],pb=[r[3] for r in R],x=[r[4] for r in R]);print('t %.0f'%(time.time()-t),'measured blank peak 10k:',pk[(-meas(7,'10000',pk).imag).argmax()],'0:',pk[(-meas(7,'0',pk).imag).argmax()])
    print('no-change baseline (0 rpm blank vs 10k blank) %.3f'%nrmse(B0,B1,bs))
    for rpm in (10000,16000):
        for h in HY:
            q=[r for r in R if r[0][1]==rpm and r[0][2]==h];e=[r[1] for r in q];eb=[r[2] for r in q]
            rat={k:np.round(np.exp([np.min(z:=[r[4][i(k)]-XX[r[0][0]][i(k)] for r in q]),np.median(z),np.max(z)]),2).tolist() for k in HY[h] if k[0]=='k'}
            print(rpm,'%-14s art %.3f [%.3f %.3f] | blind blank %.3f [%.3f %.3f] pk %s'%(h,np.median(e),min(e),max(e),np.median(eb),min(eb),max(eb),[int(r[3]) for r in q] if rpm==10000 else ''),rat)
