"""Sensitivity of the critical mode to every model parameter, beam mesh convergence, energy split, and how many parameter combinations the FRFs determine."""
from design import *
import model
from scipy.linalg import eigh
fine=np.arange(700,1300,.25);pf=lambda x,r:fine[(-tip(x,art(x),r,fine).imag).argmax()]
def models():
    R=dict(np.load(DATA+'cartR.npz'));R.update({k:v for k,v in np.load(DATA+'more.npz').items()});return [(k,R[k][1:]) for k in sorted(R,key=lambda k:R[k][0]) if k[0]=='b' and R[k][0]<262]
def sens(z):
    p=parts(z,'bearing');o=[]
    for x,r in((p[0],0),(p[1],10000)):
        f0=pf(x,r);g=[]
        for j in range(len(LO)):
            a,b=x.copy(),x.copy();a[j]-=.05;b[j]+=.05;g.append((pf(b,r)-pf(a,r))/.1/f0)
        o.append(g)
    return o
def energy(x):
    """strain energy shares and shape of the undamped mode closest to the response peak"""
    K,M,G,Hs,Hr,C,KB,KJ=build(x,art(x),split=True);w,V=eigh(K,M);f=np.sqrt(abs(w))/2/np.pi;f0=pk(x,0);j=max([i for i in range(len(f)) if abs(f[i]/f0-1)<.12],key=lambda i:V[0,i]**2);v=V[:,j];d=x.copy();d[I['kf']]-=30;KR=build(d,art(x),split=True)[6];r=v@KR@v/w[j];a=v@KB@v/w[j];q=v@KJ@v/w[j];return f[j],a-r,r,q,1-a-q
def mesh(x):
    o=[]
    for s in(2.,1.,.5,.25):
        a0=model.assemble;model.assemble=lambda S,l:a0(S,l*s);n=len(build(x,art(x))[0]);o.append((n,float(pf(x,0))));model.assemble=a0
    return o
def ident(z):
    J=[];f0=res(z,'bearing')
    for j in range(len(z)):
        a=z.copy();a[j]+=1e-4;J.append((res(a,'bearing')-f0)/1e-4)
    J=np.array(J).T/np.sqrt(np.sqrt(1+f0**2))[:,None];s2=(f0**2).sum()/(len(f0)-len(z));return np.linalg.svd(J)[1]/np.sqrt(s2)
def row(a):
    k,z=a;p=parts(z,'bearing');return k,'mesh (dof, peak)',mesh(p[0]),'mode Hz, strain energy front/rear/joint/rest',[np.round(energy(x),3).tolist() for x in p]
def free_bound(a):
    c,x=a;x=np.r_[x,np.log([8.,.12,3e10,3e10,.01])];return int(c),float(pk(mods(x,kj=1.4e7,kjt=3.35e10),0)-pk(mods(x,kj=1.3e6,kjt=3e9),0))
if __name__=='__main__':
    Q=models();t=time.time()
    with Pool(4) as p:a=p.map_async(sens,[z for _,z in Q],chunksize=1);b=p.map_async(ident,[z for _,z in Q],chunksize=1);S=np.array(a.get());D=b.get()
    np.savez(DATA+'sens.npz',S=S,D=np.array(D),names=NAMES);print('%.0f s'%(time.time()-t))
    for i,l in((0,'0 rpm'),(1,'10,000 rpm')):
        m=np.median(S[:,i],0);print(l,[(NAMES[j],round(m[j],3),S[:,i,j].min().round(3),S[:,i,j].max().round(3)) for j in np.argsort(-abs(m))[:14]])
    print('parameter combinations known to better than 10% / 30% / 100%:',[[int((d>1/c).sum()) for c in(.1,.3,1.)] for d in D],'of',len(D[0]))
    F=dict(np.load(DATA+'fitA.npz'))
    with Pool(4) as p:
        for r in p.imap(row,Q):print(*r,flush=True)
        print('stiffest minus softest joint in spindles fitted at standstill only, before any hypothesis about speed (cost, Hz)',p.map(free_bound,list(zip(F['c'],F['x']))))
