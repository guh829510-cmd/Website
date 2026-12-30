"""Every effect one at a time: change of the critical test-bar mode at 10,000 rpm against the same model without it. Plus headstock check, joint opening and Kt sensitivity."""
from stability import *
from effects import crit
import stab
fr=np.arange(550,1300,1.)
def st(x,rpm,**k):
    y=-tip(x,art(x),rpm,fr,**k).imag;i=y.argmax();return fr[i],y[i]*1e8
def mod(x,**d):
    y=x.copy()
    for k,v in d.items():
        if k[0]=='R':y[I[k[1:]]]+=np.log(v)
        else:y[I[k]]=np.log(v)
    return y
def par2(n):
    d=np.load(DATA+'jenkins.npz');v=d['v'];i=np.where((v[:,0]==n)&(v[:,1]==10000)&(v[:,2]==1.27))[0][0];return d['x'][i]
if __name__=='__main__':
    # (label, base modification, base rpm, new modification, new rpm)
    q0=dict(cf=330,cr=330)
    C=[('gyroscopic and rotating friction',{},0,{},1e4),('bearing film damping 330 -> 2,100 N s/m per bearing',dict(cf=660,cr=660),1e4,dict(cf=4200,cr=4200),1e4),
       ('ring-seat friction 0 -> 0.15',dict(eb=1e-3),1e4,dict(eb=.15),1e4),('film stiffness in series (film 14x contact)',{},1e4,dict(Rkf=14/15,Rkr=14/15),1e4),
       ('bearings: 15 deg ceramic 600 N, constant force (0.99)',{},1e4,dict(Rkf=.99,Rkr=.99),1e4),('bearings: 25 deg steel 600 N, constant force (0.32)',{},1e4,dict(Rkf=.32,Rkr=.32),1e4),('bearings: 15 deg steel 600 N, fixed, heated 8 K (1.39)',{},1e4,dict(Rkf=1.39,Rkr=1.39),1e4),
       ('joint friction to 0.73',{},1e4,dict(ejt=.73),1e4),('joint radial stiffness x0.50',{},1e4,dict(Rkjt=.5),1e4),('joint rotational stiffness x0.31',{},1e4,dict(Rkj=.31),1e4),('joint, all three',{},1e4,dict(Rkjt=.5,Rkj=.31,ejt=.73),1e4)]
    O=[]
    for l,a,ra_,b,rb_ in C:
        v=np.array([[*st(mod(XX[n],**a),ra_),*st(mod(XX[n],**b),rb_)] for n in IDX]);d=v[:,2]-v[:,0];h=100*(v[:,3]/v[:,1]-1);O.append([np.median(d),d.min(),d.max(),np.median(h),h.min(),h.max()]);print('%-60s df %+.0f [%+.0f %+.0f] Hz   height %+.0f [%+.0f %+.0f] %%'%(l,*O[-1]))
    print('measured 0 -> 10,000: df -171 Hz, height %.0f %%'%(100*(-meas(5,'10000',fr).imag).max()/(-meas(5,'0',fr).imag).max()-100))
    np.savez(DATA+'rank.npz',O=O,l=[c[0] for c in C])
    from scipy.linalg import eigh
    for s in(.5,.25):
        o=[]
        for n in IDX:
            x=XX[n];f=[np.sqrt(eigh(*build(mod(x,Rkf=q,Rkr=q),art(x))[:2],eigvals_only=True)[:2])/2/np.pi for q in(1,s)];o.append(100*(f[1]/f[0]-1))
        print('bearings x',s,'headstock mode shift % range',np.round(np.min(o,0),2),np.round(np.max(o,0),2))
    x=[1/(0+abs(tip(XX[n],art(XX[n]),0,np.array([75.]))[0])) for n in IDX];print('headstock mass',np.exp(XX[IDX][:,I['mh']]).round())
    # taper opening from centrifugal growth: nose 110 mm OD / 48 mm bore, hollow shank 48/34 mm
    for r in(1e4,1.6e4):
        w=r*np.pi/30;q=7800*w*w/4/2e11;a,b=.055,.024;ub=q*b*((3+.29)*a*a+(1-.29)*b*b);us=q*b*((3+.29)*.017**2+(1-.29)*b*b);print(int(r),'rpm taper opening on diameter %.1f um'%(2e6*(ub-us)))
    # Kt and band sensitivity, taper joint, friction bound released
    cap=ff<=1500
    for K in(.85,1,1.15):
        for h in('standstill','taper joint','friction bound released'):
            v=[]
            for n in IDX:
                p=[]
                for r in BR:
                    if h=='friction bound released':
                        x1=par2(n);p0=par(n,'taper joint',r);p10=par(n,'taper joint',10000);x=p0+(x1-p10)
                    else:x=par(n,h,r)
                    Hx,Hy=tip(x,MILL,0 if h=='standstill' else r,ff[cap],True);p.append(min(lob1(ff[cap],Hx,Hy,r,Kt=stab.KT*K)[0]*1e3,20))
                v.append(p)
            v=np.array(v);m=np.array([miss(q).mean() for q in v]);print('Kt x',K,h,np.median(v,0).round(1),'miss %.2f [%.2f %.2f]'%(np.median(m),m.min(),m.max()))
    print('constant depth best miss',min((miss([d]*7).mean(),d) for d in np.arange(1,8,.1)))
