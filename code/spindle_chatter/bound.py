"""H1 decisive test: largest frequency change an HSK joint can cause inside the contact-model range, and the joint stiffness needed for the measured drop."""
from design import *
from scipy.optimize import brentq
import hsk_fe as H
def go(a):
    k,z=a;p=parts(z,'bearing')[0];f0=pk(p,0);g=lambda **d:float(pk(mods(p,**d),0)-f0)
    st=float(pk(mods(p,kj=1.4e7,kjt=3.35e10),0));so=float(pk(mods(p,kj=1.3e6,kjt=3e9),0))
    def need(q,b):
        s=lambda l:pk(mods(p,**{q:np.exp(l)}),0)-f0+171.
        try:return float(np.exp(brentq(s,np.log(b[0]),np.log(b[1]),xtol=.02)))
        except ValueError:return None
    return k,f0,'radial 26000->16900',g(kjt=1.69e10)-g(kjt=2.6e10),'stiffest->softest %d->%d'%(st,so),'kjt needed for -171 Hz',need('kjt',(1e6,3e10)),'kj needed',need('kj',(1e3,1.4e7)),'ej .3 both',g(ej=.3,ejt=.3)
if __name__=='__main__':
    R=dict(np.load(DATA+'cartR.npz'));R.update({k:v for k,v in np.load(DATA+'more.npz').items()})
    with Pool(2) as p:
        for r in p.imap(go,[(k,v[1:]) for k,v in sorted(R.items(),key=lambda q:q[1][0]) if k[0]=='b' and v[0]<262]):print(*r,flush=True)
