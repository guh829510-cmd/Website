"""Size of every speed effect on the critical mode, one at a time, medians over the models."""
from causes import *
from bearing import Brg
from scipy.linalg import eigh
import warnings;warnings.filterwarnings('ignore')
pa=np.arange(650,1300,1.)
def pk(x,rpm,**k):
    y=-tip(x,art(x),rpm,pa,**k).imag;return pa[y.argmax()]
def crit(x):
    """undamped mode with the largest nose residue in 850-1250 Hz"""
    K,M,G,Hs,Hr,C,KB,KJ=build(x,art(x),split=True);w,V=eigh(K,M);f=np.sqrt(abs(w))/2/np.pi;j=[i for i in range(len(f)) if 800<f[i]<1300];j=max(j,key=lambda i:V[0,i]**2);v=V[:,j];o=np.sqrt(w[j]);return f[j],v,o,K,M,G,Hs,Hr,C,KB,KJ
if __name__=='__main__':
    R=[]
    for n in IDX:
        x=XX[n];f,v,o,K,M,G,Hs,Hr,C,KB,KJ=crit(x);y=x.copy();y[I['cf']]=y[I['cr']]=np.log(2*2100.);Cs=build(y,art(y))[5]
        z=x.copy();z[I['kjt']]=np.log(np.exp(z[I['kjt']])*.5);Kr2=build(z,art(z))[0]
        Om=16000*2*np.pi/60;gy=(v@G@v)*Om/2/(2*np.pi)
        R.append([f,100*(v@KB@v)/o**2,100*(v@KJ@v)/o**2,100*(v@Cs@v)/2/o,50*(v@Hs@v)/o**2,50*(v@Hr@v)/o**2,gy,pk(x,0),pk(x,16000)])
    R=np.array(R);rat=[]
    for a,q in zip(['mode Hz','bearing strain energy %','taper joint strain energy %','zeta from oil film at SKF upper value, 4 bearings %','zeta from ring-seat friction %','zeta from taper friction %','gyro half split at 16k, Hz (first order)','peak 0','peak 16k gyro only'],R.T):print('%-55s med %.2f [%.2f %.2f]'%(a,np.median(q),q.min(),q.max()))
    # bearing physics alone, applied to front and rear, for the whole bearing family
    r=np.array([5000,10000,16000.]);tab={}
    for ball in('steel','ceramic'):
        for a0 in(15,25):
            for Fa in(300,600,1200):
                for mode,dT in(('constant',0),('fixed',0),('fixed',8)):
                    k=Brg(a0,ball).run(np.array([2500,5000,7500,10000,12000,14000,16000.]),Fa,mode,dT);k=k/k[0];s=[k[4],k[7]]
                    if np.isnan(s).any():continue
                    q=[]
                    for n in IDX[:4]:
                        d=[pk(XX[n],0)]
                        for sc,rp in zip(s,(10000,16000)):
                            x=XX[n].copy();x[I['kf']]+=np.log(sc);x[I['kr']]+=np.log(sc);d.append(pk(x,rp))
                        q.append(d)
                    tab[(ball,a0,Fa,mode,dT)]=np.median(q,0);rat.append(s);print(ball,a0,Fa,mode,dT,'k ratio %.2f %.2f'%tuple(s),'critical peak',np.median(q,0).round())
    np.savez(DATA+'effects.npz',R=R,keys=[str(k) for k in tab],val=np.array(list(tab.values())),ratio=np.array(rat))
    # film: Hamrock-Dowson central film thickness and stiffness for the 15 deg, 600 N bearing at 10,000 rpm
    D,dm,Z=.0119,.09,21;Q=600/Z/np.sin(np.radians(15));Rx=D/2*(1-D/dm);Ry=.52*D*.5*D/(.52*D-.5*D);E1=2.06e11/(1-.09);al=2e-8
    for rpm in(1000,5000,10000,16000):
        U=.5*np.pi*dm*rpm/60*(1-(D/dm)**2)
        for eta in(.01,.03):
            k=1.03*(Ry/Rx)**.64;h=2.69*Rx*(eta*U/(E1*Rx))**.67*(al*E1)**.53*(Q/(E1*Rx**2))**-.067*(1-.61*np.exp(-.73*k));kf=Q/(.067*h);kh=1.5*3.3e10**(2/3)*Q**(1/3);print(rpm,'rpm eta',eta,'film %.2f um, film stiffness / Hertz contact stiffness %.0f'%(h*1e6,kf/kh))
