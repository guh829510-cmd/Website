"""Shift of the critical mode caused by the calculated change of the HSK joint with speed, for every contact assumption, in 15 spindles.
Worst case: the taper sticks at standstill and slips freely at speed."""
from sensitivity import *
import hsk_fe,joint_range as jr
CASES={'nominal':{},'interference 6 um':dict(di=6e-3),'interference 3 um':dict(di=3e-3),'interference 20 um':dict(di=20e-3),'drawbar 9 kN':dict(F=9e3),'drawbar 3 kN':dict(F=3e3),'claw radial 0':dict(rad=0.),'claw radial 1.73':dict(rad=1.73),'contact layer 3 um':dict(lam=3e-3),'contact layer 5 um':dict(lam=5e-3,p0=.3),'nose 80 mm':dict(Ro=40.)}
def contact(c):
    k=dict(CASES[c]);H=hsk_fe.HSK(Ro=k.pop('Ro',55.));Ct=H.flex(None,tied=True);return c,[jr.show(H,r,Ct,**k)[2:] for r in(0,10000,16000)]
def shift(a):
    n,x,C=a;o=[]
    for c,q in C:
        f=lambda k:pk(mods(x,kjt=k[0]*1e6,kj=k[1]*1e6),0)
        s0=f(q[0][:2]);l0=f(q[0][2:]);o.append([f(q[1][:2])-s0,f(q[2][:2])-s0,f(q[1][2:])-l0,f(q[2][2:])-l0,f(q[1][2:])-s0,f(q[2][2:])-s0])
    return n,o
if __name__=='__main__':
    F=dict(np.load(DATA+'fitA.npz'));X=[(k,parts(z,'bearing')[0]) for k,z in models()]+[(f'standstill-only {i}, cost {c:.0f}',np.r_[x,np.log([8.,.12,3e10,3e10,.01])]) for i,(c,x) in enumerate(zip(F['c'],F['x']))]
    with Pool(4) as p:
        C=p.map(contact,CASES);S=p.map(shift,[(n,x,C) for n,x in X]);O=np.array([o for _,o in S])
    np.savez(DATA+'joint_speed.npz',O=O,cases=list(CASES),spindles=[n for n,_ in S])
    print('columns: stick 10k, 16k; slip 10k, 16k; stick at 0 to slip at 10k, 16k')
    for i,c in enumerate(CASES):print('%-20s'%c,'min',O[:,i].min(0),'max',O[:,i].max(0))
    for (n,_),o in zip(S,O):print('%-32s'%n,'min over cases',o.min(0))
