"""Fit 0 and 10,000 rpm only, then predict the 16,000 rpm test bar. The 16,000 rpm data are not seen by either hypothesis."""
import sys
from hypotheses import *
import bearing as BR_
R=dict(np.load(DATA+'cartR.npz'))
RP=np.array([2500,5000,7500,10000,12000,14000,16000.])
def fam():
    """for each bearing type: r16 as a function of r10 along the preload axis"""
    o={}
    for ball in('steel','ceramic'):
        for a0 in(15,20,25):
            q=[]
            for Fa in np.geomspace(150,2500,22):
                k=BR_.Brg(a0,ball).run(RP,Fa);q.append((Fa,k[0],k[4]/k[0],k[7]/k[0]))
            q=np.array(q);o[(ball,a0)]=q[np.isfinite(q).all(1)]
    return o
def fit2(a):
    h,i,x,nf=a;v,lo,hi,dl,du=setup(h);n=len(LO)+len(v);z=x[:n];L=np.r_[lo,dl];U=np.r_[hi,du];f=lambda q:res(np.r_[q,q[len(LO):]],h,('0','10000'))
    s=least_squares(f,np.clip(z,L+1e-6,U-1e-6),bounds=(L,U),loss='soft_l1',max_nfev=nf,x_scale=.3);return h,i,s.cost,s.x
pa=np.arange(600,1300,1.)
pk=lambda x,r:pa[(-tip(x,art(x),r,pa).imag).argmax()]
if __name__=='__main__':
    t=time.time();J=[('bearing','bearing_0_20'),('joint','joint_7_20'),('joint','joint_2_20'),('bearing','bearing_3_20'),('bearing','bearing_2_20'),('bearing','bearing_3_3')]
    with Pool(4) as p:F_=p.map_async(fit2,[(h,k,R[k][1:],25) for h,k in J],chunksize=1);O=fam();F_=F_.get()
    np.savez(DATA+'blind.npz',**{i:np.r_[c,x] for h,i,c,x in F_},**{'fam_%s_%d'%k:v for k,v in O.items()});print('%.0f s'%(time.time()-t))
    print('measured 16k peak',pa[(-meas(5,'16000',pa).imag).argmax()])
    n=len(LO)
    for h,i,c,x in F_:
        x0=x[:n];v,*_=setup(h);x1=x0.copy();x1[v]+=x[n:];nk=len(SP[h][0]);w=v[nk:];lo,hi=setup(h)[1:3];x1[w]=np.clip(x1[w],lo[w],hi[w]);r=np.exp(x[n:n+nk]);print(i,'cost %.0f'%c,'0/10k bar %.2f %.2f tool %.2f %.2f'%(errs(x0,'0')[0],errs(x1,'10000')[0],errs(x0,'0')[1],errs(x1,'10000')[1]),'ratios at 10k',r.round(3),'kf0 %.2e'%np.exp(x0[I['kf']]))
        def pr(ra16,lab):
            y=x1.copy();y[v[:nk]]=x0[v[:nk]]+np.log(ra16);print('     16k from %-34s'%lab,np.round(ra16,2),'peak %d err %.2f'%(pk(y,16000),errs(y,'16000')[0]))
        pr(r,'10k values kept')
        if h=='joint':pr(np.maximum(1-(1-r)*2.56,.02),'speed squared');pr(r*0+[1,1],'contact FE (no change)')
        else:
            for k,q in O.items():
                o=np.argsort(q[:,2]);rr=q[o]
                if rr[0,2]<=r[0]<=rr[-1,2]:
                    r16=np.interp(r[0],rr[:,2],rr[:,3]);Fa=np.interp(r[0],rr[:,2],rr[:,0]);k0=np.interp(r[0],rr[:,2],rr[:,1]);pr(np.array([r16,1.]),'%s %d deg, %d N, k0 %.2e'%(*k,Fa,k0))
