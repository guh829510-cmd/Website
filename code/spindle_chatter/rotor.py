"""Timoshenko rotor FE in complex coordinate q=x+iy (isotropic). M q'' - i*Om*G q' + K q = F => K - w^2 M + Om w G.  DOF per node: y, theta."""
import numpy as np
def element(E,rho,nu,do,di,L):
    A=np.pi/4*(do**2-di**2);I=np.pi/64*(do**4-di**4);G_=E/(2*(1+nu));m=(di/do) if do else 0
    ks=6*(1+nu)*(1+m*m)**2/((7+6*nu)*(1+m*m)**2+(20+12*nu)*m*m)
    p=12*E*I/(ks*A*G_*L*L)
    K=E*I/(L**3*(1+p))*np.array([[12,6*L,-12,6*L],[6*L,(4+p)*L*L,-6*L,(2-p)*L*L],[-12,-6*L,12,-6*L],[6*L,(2-p)*L*L,-6*L,(4+p)*L*L]])
    a=13/35+7*p/10+p*p/3;b=(11/210+11*p/120+p*p/24)*L;c=9/70+3*p/10+p*p/6;d=(13/420+3*p/40+p*p/24)*L;e=(1/105+p/60+p*p/120)*L*L;f=(1/140+p/60+p*p/120)*L*L
    Mt=rho*A*L/(1+p)**2*np.array([[a,b,c,-d],[b,e,d,-f],[c,d,a,-b],[-d,-f,-b,e]])
    g=6/5;h=(1/10-p/2)*L;i=(2/15+p/6+p*p/3)*L*L;j=(1/30+p/6-p*p/6)*L*L
    R=np.array([[g,h,-g,h],[h,i,-h,-j],[-g,-h,g,-h],[h,-j,-h,i]])/(L*(1+p)**2)
    return K,Mt+rho*I*R,2*rho*I*R       # polar inertia per length = 2*rho*I
def assemble(secs,lmax=.02):
    """secs: list of layers lists [(do,di,E,rho,nu),...], L. returns K,M,G,z(nodes),idx of section ends"""
    z=[0.];els=[];ends=[0]
    for layers,L in secs:
        n=max(1,int(np.ceil(L/lmax-1e-9)))
        for _ in range(n):els.append((layers,L/n));z.append(z[-1]+L/n)
        ends.append(len(z)-1)
    N=2*len(z);K=np.zeros((N,N));M=K.copy();G=K.copy()
    for e,(layers,L) in enumerate(els):
        s=slice(2*e,2*e+4)
        for do,di,E,rho,nu in layers:
            k,m,g=element(E if E else 1e-3,rho,nu,do,di,L);K[s,s]+=k;M[s,s]+=m;G[s,s]+=g
    return K,M,G,np.array(z),ends
def recept(K,M,G,Om,w,ins,outs,D=None):
    """complex-coordinate receptance at signed w. K complex allowed for w>0; for w<0 imaginary part flips."""
    w=np.atleast_1d(w).astype(float);A=(K.real[None]+1j*np.sign(w)[:,None,None]*K.imag[None])-w[:,None,None]**2*M[None]+(Om*w)[:,None,None]*G[None]
    if D is not None:A=A+1j*w[:,None,None]*D[None]
    F=np.zeros((K.shape[0],len(ins)),complex);F[ins,range(len(ins))]=1
    return np.linalg.solve(A,np.broadcast_to(F,(len(w),)+F.shape))[:,outs,:]
def fixed_frame(K,M,G,Om,w,ins,outs,D=None):
    """Hxx=(H(w)+conj H(-w))/2 ; Hyx=(H(w)-conj H(-w))/(2i)."""
    p=recept(K,M,G,Om,w,ins,outs,D);n=np.conj(recept(K,M,G,Om,-np.atleast_1d(w),ins,outs,D));return (p+n)/2,(p-n)/2j
if __name__=='__main__':
    from scipy.linalg import eigh,eig
    E,rho,nu=2.1e11,7850,.3;st=(.05,0,E,rho,nu)
    # 1 slender free-free Euler-Bernoulli
    d=.01;K,M,G,z,_=assemble([([(d,0,E,rho,nu)],1.)],.02);f=np.sqrt(np.abs(eigh(K,M,eigvals_only=True)))/2/np.pi
    ex=np.array([4.730041,7.853205,10.995608])**2/2/np.pi*np.sqrt(E*np.pi/64*d**4/(rho*np.pi/4*d*d));print('free-free EB err %',100*(f[2:5]/ex-1))
    # 2 simply supported Rayleigh/Timoshenko spinning shaft, exact dispersion
    d=.1;L=1.;K,M,G,z,_=assemble([([(d,0,E,rho,nu)],L)],.02);keep=[i for i in range(len(K)) if i not in (0,len(K)-2)];K,M,G=[X[np.ix_(keep,keep)] for X in (K,M,G)]
    A=np.pi/4*d*d;I=np.pi/64*d**4;ks=6*(1+nu)/(7+6*nu);Gs=E/2/(1+nu);Om=2*np.pi*500;n=len(K)
    ev=eig(np.block([[np.zeros((n,n)),np.eye(n)],[K,Om*G]]),np.block([[np.eye(n),np.zeros((n,n))],[np.zeros((n,n)),M]]),right=False).real
    for m in (1,2,3):
        k=m*np.pi/L # rho A w^2 y = ksAG k (k y - th) ; rhoI w^2 th - 2rhoI Om w th = EI k^2 th + ksAG(th - k y)
        s=ks*A*Gs
        rt=np.roots([rho*A*rho*I,-rho*A*2*rho*I*Om,-rho*A*(E*I*k*k+s)-s*k*k*rho*I,s*k*k*2*rho*I*Om,s*k*k*(E*I*k*k+s)-s*s*k*k]).real
        for sg in (1,-1):
            # FE sign: dynamic stiffness K - w^2 M + Om w G (M q" - i Om G q' + K q = F, q~e^{iwt}): forward = +w
            t=min(abs(rt[rt*sg>0]));e=ev[np.argmin(abs(ev-sg*t))];print('mode',m,'fwd' if sg>0 else 'bwd','exact %.3f Hz err %.4f %%'%(t/2/np.pi,100*(abs(e)/t-1)))
