"""One spindle, all five FRFs at three speeds, competing hypotheses. Everything except the listed terms is the same at all speeds."""
import sys,time
from model import *
from scipy.optimize import least_squares
from multiprocessing import Pool
Z=dict(np.load(DATA+'fitA.npz'));X0=dict(np.load(DATA+'fit0.npz'))['x']
def old(i):x=np.r_[X0[i],0.];x[I['Dn']]=x[I['Ds']];return x
SP={'bearing':(['kf','kr'],['cf','cr']),'front':(['kf'],['cf','cr']),'joint':(['kj','kjt'],['ej','ejt'])}
def setup(h):
    v=[I[q] for q in SP[h][0]+SP[h][1]];lo,hi=LO.copy(),HI.copy()
    if h=='joint':
        for q,a,b in(('kj',1e5,1e8),('kjt',5e6,3e10),('ej',.001,1.27),('ejt',.001,1.27)):lo[I[q]],hi[I[q]]=np.log(a),np.log(b)
    nk=len(SP[h][0]);dl=np.r_[[-5.]*nk,[-3.5]*(len(v)-nk)];du=np.r_[[np.log(2.5) if h!='joint' else .05]*nk,[3.5]*(len(v)-nk)];return v,lo,hi,dl,du
def parts(z,h):
    v,lo,hi,_,_=setup(h);n=len(LO);x0=z[:n];o=[x0]
    for i in(0,1):
        x=x0.copy();x[v]+=z[n+i*len(v):n+(i+1)*len(v)];nk=len(SP[h][0]);w=v[nk:];x[w]=np.clip(x[w],lo[w],hi[w]);o.append(x)
    return o
def res(z,h,sp=('0','10000','16000')):
    p=parts(z,h);r=[]
    for x,k in zip(p,('0','10000','16000')):
        if k in sp:
            r.append(ra(x,k))
            if k in MB:r.append(rb(x,k))
    return np.concatenate(r)
def job(a):
    h,i,x,nf=a;v,lo,hi,dl,du=setup(h);z=x if len(x)>len(LO) else np.r_[x,np.tile([-.7]*len(SP[h][0])+[0.]*(len(v)-len(SP[h][0])),2)]
    L=np.r_[lo,dl,dl];U=np.r_[hi,du,du];s=least_squares(res,np.clip(z,L+1e-6,U-1e-6),bounds=(L,U),loss='soft_l1',max_nfev=nf,x_scale=.3,args=(h,));return h,i,s.cost,s.x
def rep(h,z):
    p=parts(z,h);e=[errs(x,k) for x,k in zip(p,('0','10000','16000'))];v=[I[q] for q in SP[h][0]]
    return 'bar %.2f %.2f %.2f tool %.2f %.2f'%(e[0][0],e[1][0],e[2][0],e[0][1],e[1][1]),{NAMES[q]:[round(float(np.exp(p[j][q]-p[0][q])),3) for j in(1,2)] for q in v}
