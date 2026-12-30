"""Is the 1600 Hz cutter mode supported by the measured FRFs? Uses FRFs only, no cutting data."""
from stability import *
fa=np.arange(1200,2300,50.)
for h in('standstill','taper joint'):
    r='0' if h=='standstill' else '10000';print(h)
    for nm,fr,fig in(('bar',None,5),('blank',BLANK,7)):
        m=meas(fig,r,fa);hs=np.array([tip(par(n,h,10000),fr or art(par(n,h,10000)),int(r),fa) for n in IDX[:4]])
        print(nm,'meas |H| um/N ',(abs(m)*1e6).round(3)[::2]);print(nm,'model        ',(np.median(abs(hs),0)*1e6).round(3)[::2]);print(nm,'meas -Im     ',(-m.imag*1e6).round(3)[::2]);print(nm,'model -Im    ',(np.median(-hs.imag,0)*1e6).round(3)[::2])
# energy split of the 1600 Hz cutter mode
from scipy.linalg import eigh
for h in('standstill','taper joint'):
    x=par(0,h,10000);K,M,G,Hs,Hr,C,KB,KJ=build(x,MILL,split=True);w,V=eigh(K,M);f=np.sqrt(abs(w))/2/np.pi
    for i in range(len(f)):
        if 300<f[i]<4600:v=V[:,i];print(h,'%.0f Hz nose residue %.2f joint %.0f%% bearing %.0f%% zeta joint %.1f%% other %.2f%%'%(f[i],v[0]**2,100*(v@KJ@v)/w[i],100*(v@KB@v)/w[i],50*(v@Hr@v)/w[i],50*(v@Hs@v)/w[i]+50*(v@C@v)/w[i]**.5))
