"""Bearing physics alone, all eight models: predicted critical peak at 10k and 16k rpm."""
from effects import *
_e=np.load(DATA+'effects.npz');K8={k:tuple(v) for k,v in zip(_e['keys'],_e['ratio'])}
def g(a):
    c,n=a;d=[]
    for sc,rp in zip(K8[c],(10000,16000)):
        x=XX[n].copy();x[I['kf']]+=np.log(sc);x[I['kr']]+=np.log(sc);d.append(pk(x,rp)-P0[n])
    return d
P0={n:pk(XX[n],0) for n in IDX}
if __name__=='__main__':
    J=[(c,n) for c in K8 for n in IDX]
    with Pool(4) as p:D=np.array(p.map(g,J)).reshape(len(K8),len(IDX),2)
    np.savez(DATA+'shift.npz',D=D,keys=list(K8),ratio=list(K8.values()))
    for t in("'constant'","'fixed', 0","'fixed', 8"):
        m=[i for i,c in enumerate(K8) if t in c];d=D[m];print(t,'10k shift',d[...,0].min(),np.median(d[...,0]),d[...,0].max(),'16k',d[...,1].min(),np.median(d[...,1]),d[...,1].max())
    for j,n in enumerate(IDX):print(n,'worst constant force shift per model',D[[i for i,c in enumerate(K8) if "'constant'" in c],j].min(0),'bearing energy %.0f%%'%np.load(DATA+'effects.npz')['R'][j,1])
