import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from modal import *
from multiprocessing import Pool
import warnings;warnings.filterwarnings('ignore')
def era_scan(f,H,s,lo,hi):
    """discrepancy principle: smallest Hankel rank whose residual reaches the Kramers-Kronig noise level"""
    b=(f>lo)&(f<hi)
    for r in range(4,61,4):
        F,_,sv=cadzow(f,H,r=r,it=1);e=np.sqrt(np.mean(abs(F-H)[b]**2)/2)
        if e<=1.15*s:return F,r,e
    return F,r,e
def ident(f,H,s,lo,hi,nmax=4):
    """number of modes by BIC, starting poles from residual peaks, ML refinement"""
    best=None;b=(f>=lo)&(f<=hi);m=2*b.sum()/4  # /4: digitised samples are correlated over about 4 lines
    f0,z0=[],[];tr=[];res=H.copy()
    for n in range(1,nmax+1):
        cand=[]
        fb=f[b];g=-res.imag[b];pk=[fb[i] for i in np.argsort(-abs(g)) ]
        pick=[]
        for q in pk:
            if all(abs(q-u)>25 for u in list(f0)+pick) and lo+20<q<hi-20:pick.append(q)
            if len(pick)==3:break
        for q in pick:
            for zz in(.04,.12):
                try:cand.append(nls(f,H,list(f0)+[q],list(z0)+[zz],lo,hi))
                except Exception:pass
        if not cand:break
        fn,zt,e=min(cand,key=lambda c:c[2]);f0,z0=list(fn),list(zt);bic=m*np.log(e*e)+4*n*np.log(m);tr.append((n,e,bic,fn,zt))
        F=np.zeros(len(f),complex);F[b]=lsfd(f,H,fn,zt,lo,hi)[1];res=np.where(b,H-F,0)
    return tr
def crit(tr,s):
    """smallest order whose residual is within 1.3 times the noise level (guards against fitting noise)"""
    ok=[q for q in tr if q[1]<=1.3*s];return ok[0] if ok else tr[-1]
def job(a):
    fig,k,lo,hi=a;f,H=raw(fig,k);Hc,s,d=causal(f,H);Hs,r,e=era_scan(f,Hc,s,lo,hi);T=ident(f,Hs,s,lo,hi);t=crit(T,s);fn,zt=t[3],t[4]
    F,A=lsfd(f,Hs,fn,zt,lo,hi)[1:];b=(f>=lo)&(f<=hi);rng=np.random.default_rng(1);B=[]
    from scipy.ndimage import gaussian_filter1d
    # parametric bootstrap with correlated noise of the measured size (residual level of the fit if larger)
    sg=max(s,t[1])
    for _ in range(40):
        n=gaussian_filter1d(rng.normal(size=(2,b.sum())),2,axis=1);n*=sg/n.std();G=H*0;G[b]=F+n[0]+1j*n[1]
        q=nls(f,G,fn,zt,lo,hi);B.append(np.r_[q[0],q[1]])
    return a,s,r,e,[(q[0],q[1],q[2]) for q in T],fn,zt,A,np.std(B,0),abs(H[b]).max()
def synth(seed):
    f=np.arange(40,2500,DF);rng=np.random.default_rng(seed);w=2*np.pi*f;tru=[(75,.08,.004),(138,.06,.009),(990,.05,.1),(1075,.05,.4),(1850,.05,.12)]
    H=sum(r/((2*np.pi*q)**2-w**2+2j*zt*2*np.pi*q*w) for q,zt,r in tru);from scipy.ndimage import gaussian_filter1d
    n=gaussian_filter1d(rng.normal(size=(2,len(f))),2,axis=1);n*=1e-9/n.std();Hn=H+n[0]+1j*n[1];Hc,s,_=causal(f,Hn);Hs,r,e=era_scan(f,Hc,s,700,1500)
    b=(f>700)&(f<1500);t=crit(ident(f,Hs,s,700,1500),s);return s,r,np.sqrt(np.mean(abs(Hn-H)[b]**2)/2),np.sqrt(np.mean(abs(Hs-H)[b]**2)/2),t[3],t[4]
if __name__=='__main__':
    with Pool(4) as p:
        R=p.map_async(job,[(5,'0',650,1450),(5,'10000',500,1450),(5,'16000',450,1450),(7,'0',300,900),(7,'10000',300,900)],chunksize=1)
        S=p.map_async(synth,range(40),chunksize=1);S=S.get();R=R.get()
    print('synthetic truth 990/5.0%, 1075/5.0%, noise 1.0e-9')
    D=np.array([(s[4][np.argmin(abs(s[4]-1075))],100*s[5][np.argmin(abs(s[4]-1075))],len(s[4]),s[2],s[3]) for s in S])
    print('  40 trials: orders chosen',np.bincount(D[:,2].astype(int)).tolist(),'| dominant mode f %.0f +- %.1f, zeta %.2f +- %.2f %%'%(D[:,0].mean(),D[:,0].std(),D[:,1].mean(),D[:,1].std()),'| noise %.1e -> %.1e'%(D[:,3].mean(),D[:,4].mean()))
    sv={}
    for a,s,r,e,T,fn,zt,A,sd,pk in R:
        n=len(fn);print(a,'noise %.1f%% of peak, rank %d, filter residual %.1e vs noise %.1e'%(100*s/pk,r,e,s),'| fit residual per order',[(t[0],'%.1e'%t[1],round(t[2])) for t in T])
        for j in np.argsort(fn):print('    %.0f +- %.0f Hz  zeta %.1f +- %.1f %%  |R| %.2e'%(fn[j],sd[j],100*zt[j],100*sd[n+j],np.hypot(A[2*j],A[2*j+1])))
        sv['%d_%s_f'%a[:2]]=fn;sv['%d_%s_z'%a[:2]]=zt;sv['%d_%s_sd'%a[:2]]=sd;sv['%d_%s_A'%a[:2]]=A;sv['%d_%s_s'%a[:2]]=s
    for fig,k in((5,'0'),(5,'10000'),(5,'16000'),(7,'0'),(7,'10000')):
        f,H=raw(fig,k);Hc,s,_=causal(f,H);F,r,e=era_scan(f,Hc,s,300,2200);sv['%d_%s_H'%(fig,k)]=F;sv['%d_%s_x'%(fig,k)]=f;print(fig,k,'full-band filter rank',r,'residual/noise %.2f'%(e/s))
    np.savez(DATA+'modal.npz',**sv)
