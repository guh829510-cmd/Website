"""Joint compliance at the face (z=0) in rotor-model coordinates, mesh and assumption checks."""
from hsk_fe import *
T=np.array([[1,40.],[0,1.]])   # deflection at z=-40 from (deflection, slope) at the face
def Cj(H,p,Ct,**k):
    d=H.flex(p,**k)-Ct;Ti=np.linalg.inv(T);return Ti@d@Ti.T
def show(H,rpm,Ct=None,**k):
    Ct=H.flex(None,tied=True) if Ct is None else Ct;p,A,_=H.preload(rpm,**k);n=len(H.pt);o=[(p[:n]*A[:n]).sum()/1e3,(p[n:]*A[n:]).sum()/1e3]
    for t in('stick','face'):
        c=Cj(H,p,Ct,lam=k.get('lam',1e-3),p0=k.get('p0',1.),tang=t);o+=[1e-6*1e3/c[0,0] if c[0,0]>0 else np.inf,1e-6*1e-3/c[1,1]]
    return np.round(o,1)
if __name__=='__main__':
    print('columns: taper kN, face kN, then stick: k radial MN/m, k rot MNm/rad, then taper slipping: same')
    for m in(1,2):
        H=HSK(m=m)
        if m==2:H.claw=[H.h.node(z,18.5) for z in(20,20.5,21)]
        Ct=H.flex(None,tied=True);print('mesh',m,'tied dir check',np.diag(Ct));[print('  ',r,show(H,r,Ct)) for r in(0,10000,16000)]
    H=HSK();Ct=H.flex(None,tied=True)
    for nm,k in (('interference 6 um',dict(di=6e-3)),('interference 3 um',dict(di=3e-3)),('interference 20 um',dict(di=20e-3)),('drawbar 9 kN',dict(F=9e3)),('drawbar 3 kN',dict(F=3e3)),('claw radial 0',dict(rad=0.)),('claw radial 1.73',dict(rad=1.73)),('rough layer 3 um',dict(lam=3e-3)),('rough 5um, p0 .3',dict(lam=5e-3,p0=.3))):
        print(nm,[show(H,r,Ct,**k).tolist() for r in(0,10000,16000)])
    H=HSK(Ro=40.);Ct=H.flex(None,tied=True);print('nose OD 80',[show(H,r,Ct).tolist() for r in(0,10000,16000)])
