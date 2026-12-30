"""Headstock modes: effective mass, bearing strain energy, and shift when all bearings soften (also with the headstock mass cut to the measured apparent mass)."""
from lobes import *
from scipy.linalg import eigh
i=NAMES.index;R=[]
for n in IDX:
  for mt in (None,250):
    x=XX[n].copy()
    if mt:x[i('mh')]=np.log(mt-30)
    K,M,_,_=build(x,art(x));w,V=eigh(K.real,M)
    h=x.copy()
    for k in('kf','kr'):h[i(k)]-=np.log(2)
    dK=2*(K.real-build(h,art(h))[0].real);r=np.zeros(len(K));r[:-2:2]=1;r[-2]=1
    if not mt:print('model',n,[(round(float(np.sqrt(w[j])/2/np.pi),1),'effective mass %.1f%%'%(100*(r@M@V[:,j])**2/(r@M@r)),'bearing strain energy %.2f%%'%(100*(V[:,j]@dK@V[:,j])/w[j])) for j in range(3)])
    for s in (.5,.25):
        y=x.copy()
        for k in('kf','kr'):y[i(k)]+=np.log(s)
        A,B,_,_=build(y,art(y));w2=eigh(A.real,B,eigvals_only=True);R.append((n,mt or 0,s,*(100*(np.sqrt(w2[:2]/w[:2])-1)),1/V[0,0]**2,1/V[0,1]**2))
R=np.array(R)
for mt in(0,250):
  for s in(.5,.25):
    q=R[(R[:,1]==mt)&(R[:,2]==s)];print(mt,s,'shift75 max %.2f shift138 max %.2f'%(q[:,3].min(),q[:,4].min()),'nose apparent mass med',np.median(q[:,5]),np.median(q[:,6]))
