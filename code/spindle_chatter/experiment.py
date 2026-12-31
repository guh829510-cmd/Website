"""Damping needed at each speed, joint bound in the spindles without housing, and predictions for the proposed experiment."""
from design import *
import hsk_fe,joint_range as jointC
if __name__=='__main__':
    R=dict(np.load(DATA+'cartR.npz'));R.update({k:v for k,v in np.load(DATA+'more.npz').items()})
    K=[k for k in sorted(R,key=lambda k:R[k][0]) if k[0]=='b' and R[k][0]<262];S_=[parts(R[k][1:],'bearing') for k in K]
    for q in('kf','kr','cf','cr','kj','kjt','Ds','Dn'):print(q,[[float('%.2g'%np.exp(p[j][I[q]])) for j in range(3)] for p in S_])
    print('errors',[(k,rep('bearing',R[k][1:])[0]) for k in K])
    b=[[pk(mods(p[1],cf=float(np.exp(p[0][I['cf']])),cr=float(np.exp(p[0][I['cr']]))),10000) for p in S_]];print('10k peak with standstill damping',b)
    H=hsk_fe.HSK();Ct=H.flex(None,tied=True)
    for F in(12e3,18e3,30e3):
        o=[jointC.show(H,r,Ct,F=F) for r in(0,16000)];kt,kr=o[1][2]*1e6,o[1][3]*1e6;print('drawbar',F,[x.tolist() for x in o],'16k peak',[pk(mods(p[2],kjt=min(kt,3.35e10),kj=min(kr,1.4e7)),16000) for p in S_])
    k=lambda F:table('ceramic',25,F)
    a=k(418)
    for F in(209,418,836):
        c=k(F);print('preload',F,[round(float(x),2) for x in(c[0]/a[0],c[1],c[2])],'16k peak',[int(pk(np.r_[[v for v in mods(p[0],kf=float(np.exp(p[0][I['kf']])*c[0]/a[0]*c[2]),cf=float(np.exp(p[2][I['cf']])),cr=float(np.exp(p[2][I['cr']])))]],16000)) for p in S_])
