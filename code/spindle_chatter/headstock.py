"""Can the 75 and 138 Hz headstock modes show bearing softening? Also the critical mode at 5,000 rpm for the gear-order calculation."""
from stability import *
from scipy.linalg import eigh
E,Q=[],[]
for n in IDX:
    x=XX[n];K,M,G,Hs,Hr,C,KB,KJ=build(x,art(x),split=True);w,V=eigh(K,M);r=np.zeros(len(K));r[:-2:2]=1;r[-2]=1;tot=r@M@r
    E.append([[100*(V[:,i]@KB@V[:,i])/w[i],100*(r@M@V[:,i])**2/tot] for i in(0,1)])
    f=np.arange(700,1200.);Q.append(f[(-tip(par(n,'taper joint',5000),art(x),5000,f).imag).argmax()])
E=np.array(E)
for i,m in enumerate(('75 Hz','138 Hz')):print(m,'bearing strain energy %.2f-%.2f%%  effective translational mass %.1f-%.1f%%'%(E[:,i,0].min(),E[:,i,0].max(),E[:,i,1].min(),E[:,i,1].max()))
print('critical mode at 5,000 rpm',min(Q),max(Q),'gear orders at 16.0 Hz',round(min(Q)/(5000*5/26/60),1),round(max(Q)/(5000*5/26/60),1),'standstill 1074:',round(1074/(5000*5/26/60),1))
