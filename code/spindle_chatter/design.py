"""Design consequence: front-bearing options in the identified spindle. Also size of the other effects in the new model."""
from blind_tools import *
def table(ball,a0,Fa,mode='constant',dT=0.):k=BR_.Brg(a0,ball).run(RP,Fa,mode,dT);return k[0],k[4]/k[0],k[7]/k[0]
def mods(x,**d):
    y=x.copy()
    for q,v in d.items():y[I[q]]=np.log(v) if q[0]!='R' else y[I[q]]
    return y
if __name__=='__main__':
    R=dict(np.load(DATA+'cartR.npz'))
    try:R.update(dict(np.load(DATA+'more.npz')))
    except Exception:pass
    K=[k for k in sorted(R,key=lambda k:R[k][0]) if k[0]=='b' and R[k][0]<262];print('models',[(k,int(R[k][0])) for k in K]);S_=[parts(R[k][1:],'bearing') for k in K]
    q=lambda v:'%+.0f [%+.0f %+.0f]'%(np.median(v),min(v),max(v));f0=np.array([pk(p[0],0) for p in S_]);print('peak 0/10k/16k fitted',[(pk(p[0],0),pk(p[1],10000),pk(p[2],16000)) for p in S_])
    print('gyroscopic only, 16k',q([pk(p[0],16000)-f for p,f in zip(S_,f0)]))
    print('film 660->4200 per pair at 10k',q([pk(mods(p[1],cf=4200,cr=4200),10000)-pk(mods(p[1],cf=660,cr=660),10000) for p in S_]))
    print('film height %',q([100*(max(-tip(mods(p[1],cf=4200,cr=4200),art(p[1]),10000,pa).imag)/max(-tip(mods(p[1],cf=660,cr=660),art(p[1]),10000,pa).imag)-1) for p in S_]))
    for a,b,l in((3e9,3e10,'joint radial 3e9->3e10'),):print(l,q([pk(mods(p[0],kjt=b),0)-pk(mods(p[0],kjt=a),0) for p in S_]))
    print('joint rot 7->14 MNm/rad',q([pk(mods(p[0],kj=1.4e7),0)-pk(mods(p[0],kj=7e6),0) for p in S_]))
    def fr(p,r,rp):y=p[0].copy();y[I['kf']]+=np.log(r);return pk(y,rp)
    print('front only: at 10k',q([fr(p,np.exp(p[1][I['kf']]-p[0][I['kf']]),1e4)-f for p,f in zip(S_,f0)]),'16k',q([fr(p,np.exp(p[2][I['kf']]-p[0][I['kf']]),1.6e4)-f for p,f in zip(S_,f0)]))
    from scipy.linalg import eigh
    for p in S_:
        x=p[0];Km,M,G,Hs,Hr,C,KB,KJ=build(x,art(x),split=True);w,V=eigh(Km,M);f=np.sqrt(abs(w))/2/np.pi;j=max([i for i in range(len(f)) if 800<f[i]<1300],key=lambda i:V[0,i]**2);v=V[:,j];print('  mode %.0f bearing energy %.0f%% joint %.0f%%'%(f[j],100*(v@KB@v)/w[j],100*(v@KJ@v)/w[j]))
    ref=table('ceramic',25,418)[0]
    for l,a in (('identified type: 25 ceramic 418 N spring',('ceramic',25,418)),('same, 800 N',('ceramic',25,800)),('same, 1200 N',('ceramic',25,1200)),('15 ceramic 418 N',('ceramic',15,418)),('15 ceramic 600 N',('ceramic',15,600)),('25 steel 795 N',('steel',25,795)),('25 steel 1600 N',('steel',25,1600)),('fixed position 25 ceramic 418 N',('ceramic',25,418,'fixed')),('fixed, 8 K',('ceramic',25,418,'fixed',8.))):
        k0,r1,r2=table(*a);s=k0/ref;v0=[fr(p,s,0) for p in S_];v1=[fr(p,s*r1,1e4) for p in S_];v2=[fr(p,s*r2,1.6e4) for p in S_];print('%-42s k0 x%.2f r %.2f %.2f | f0 %.0f f10 %.0f f16 %.0f | drop to 16k %% %s'%(l,s,r1,r2,np.median(v0),np.median(v1),np.median(v2),q([100*(b/a_-1) for a_,b in zip(v0,v2)])))
