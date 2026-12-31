import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
"""FRF conditioning and modal identification.
1 noise from the mismatch between measured Re and Re reconstructed from Im (Kramers-Kronig); 2 Cadzow/SVD low-rank filter on the impulse response;
3 LSCF (poly-reference least-squares complex frequency, single reference) stabilisation; 4 LSFD residues with residual terms; 5 parametric bootstrap."""
import numpy as np
from data import load,kk_re,DATA
DF=4.
def raw(fig,k):
    d=np.loadtxt(DATA+f'fig{fig}_{k}.csv',delimiter=',');f=np.arange(np.ceil(d[0,0]/DF)*DF,d[-1,0],DF);return f,np.interp(f,d[:,0],d[:,1])+1j*np.interp(f,d[:,0],d[:,2])
def causal(f,H):
    """fuse measured Re with KK(Im): remove the smooth out-of-band term, average, return noise std per part"""
    R=kk_re(f,H);x=(f-f.mean())/np.ptp(f);b=(f>150);A=np.c_[np.ones(len(f)),x,x*x,1/np.maximum(f,60.)**2*1e4]
    c=np.linalg.lstsq(A[b],(H.real-R)[b],rcond=None)[0];Rk=R+A@c;d=H.real-Rk;s=1.4826*np.median(abs(d[b]-np.median(d[b])))/np.sqrt(2)
    out=np.where(b,.5*(H.real+Rk),H.real)+1j*H.imag;return out,s,d
def cadzow(f,H,r=None,sig=None,it=4):
    """low-rank Hankel filter. Hankel of the FRF lines themselves: a sum of N poles sampled on a line is NOT low rank, its inverse FFT is."""
    n=len(f);n0=int(round(f[0]/DF));full=np.zeros(4*(n0+n),complex)
    w=np.ones(n);m=max(6,int(60/DF));w[-m:]=.5*(1+np.cos(np.pi*np.arange(m)/m));full[n0:n0+n]=H*w;full[:n0]=np.linspace(0,1,n0)*H[0].real if n0 else full[:0]
    full[-(n0+n)+1:]=np.conj(full[1:n0+n][::-1]);h=np.fft.ifft(full).real;L=min(400,len(h)//2);y=h[:L].copy();sv0=None
    for _ in range(it):
        q=L//2;Hk=np.lib.stride_tricks.sliding_window_view(y,q).copy();U,S,V=np.linalg.svd(Hk,full_matrices=False)
        if sv0 is None:
            sv0=S
            if r is None:r=int((S>2.858*np.median(S)).sum())  # Gavish-Donoho optimal hard threshold (square matrix, unknown noise)
        Lr=(U[:,:r]*S[:r])@V[:r];a=np.zeros(L);c=np.zeros(L)
        for i in range(Lr.shape[0]):a[i:i+q]+=Lr[i];c[i:i+q]+=1
        y=a/c
    g=np.zeros(len(h));g[:L]=y;F=np.fft.fft(g)[n0:n0+n];return F,r,sv0
def lscf(f,H,n,lo,hi):
    s=(f>=lo)&(f<=hi);w=2*np.pi*(f[s]-lo);T=np.pi/(2*np.pi*(hi-lo));Z=np.exp(1j*np.outer(w*T,np.arange(n+1)));Y=-H[s][:,None]*Z
    A=np.linalg.qr(np.r_[np.c_[Z.real,Y.real],np.c_[Z.imag,Y.imag]],mode='r')
    D=A[n+1:,n+1:];a=np.r_[np.linalg.lstsq(D[:,:n],-D[:,n],rcond=None)[0],1.];z=np.roots(a[::-1]);l=np.log(z.astype(complex))/T
    l=l+1j*2*np.pi*lo;l=l[(l.imag/2/np.pi>lo)&(l.imag/2/np.pi<hi)]
    # convention e^{+iwt}: z=e^{iwT}; stable poles have Re<0
    return l[(l.real<0)&(-l.real/abs(l)<.35)]
def stabil(f,H,lo,hi,orders=range(4,41)):
    prev=None;out=[]
    for n in orders:
        p=lscf(f,H,n,lo,hi);fr=abs(p)/2/np.pi;zt=-p.real/abs(p)
        for a,b in zip(fr,zt):
            st=0
            if prev is not None and len(prev[0]):
                j=abs(prev[0]-a).argmin();st=int(abs(prev[0][j]/a-1)<.01)+int(abs(prev[0][j]/a-1)<.01 and abs(prev[1][j]/b-1)<.1)
            out.append((n,a,b,st))
        prev=(fr,zt)
    return np.array(out)
def lsfd(f,H,fn,zt,lo,hi):
    s=(f>=lo)&(f<=hi);w=2*np.pi*f[s];l=2*np.pi*fn*(-zt+1j*np.sqrt(1-zt**2));c=[]
    for p in l:c+=[1/(1j*w-p)+1/(1j*w-np.conj(p)),1j*(1/(1j*w-p)-1/(1j*w-np.conj(p)))]
    c+=[np.ones(len(w)),1j*np.ones(len(w)),1/w**2,1j/w**2,];B=np.array(c).T;A=np.r_[B.real,B.imag];n=abs(A).max(0);y=np.r_[H[s].real,H[s].imag];x=np.linalg.lstsq(A/n,y,rcond=None)[0];F=B@(x/n)
    return f[s],F,x/n
def nls(f,H,f0,z0,lo,hi):
    """refine the stable poles by maximum likelihood (variable projection)"""
    from scipy.optimize import least_squares
    s=(f>=lo)&(f<=hi);n=len(f0);sc=abs(H[s]).max()
    def r(p):
        F=lsfd(f,H,p[:n]*1e3,p[n:],lo,hi)[1];d=(F-H[s])/sc;return np.r_[d.real,d.imag]
    q=least_squares(r,np.r_[np.array(f0)/1e3,z0],bounds=(np.r_[np.array(f0)/1e3-.06,[.002]*n],np.r_[np.array(f0)/1e3+.06,[.4]*n]),x_scale=np.r_[[.02]*n,[.02]*n],max_nfev=40);return q.x[:n]*1e3,q.x[n:],np.sqrt((q.fun**2).mean())*sc
if __name__=='__main__':
    for fig,k in((5,'0'),(5,'10000'),(5,'16000'),(7,'0'),(7,'10000')):
        f,H=raw(fig,k);Hc,s,d=causal(f,H);Hs,r,sv=cadzow(f,Hc)
        b=(f>250)&(f<2100);print('Fig',fig,k,'peak |H| %.2e'%abs(H[f>300]).max(),'noise std %.1e (%.1f%% of peak)'%(s,100*s/abs(H[f>300]).max()),'SVD rank',r,'| filtered-raw rms / noise %.2f'%(np.std((Hs-H)[b].real)/s))
        lo,hi=(400,1500) if fig==5 else (300,1000)
        S=stabil(f,Hs,lo,hi);st=S[S[:,3]==2]
        # cluster stable poles
        o=st[st[:,1].argsort()];cl=[]
        for q in o:
            if cl and q[1]-cl[-1][-1][1]<12:cl[-1].append(q)
            else:cl.append([q])
        for c in cl:
            c=np.array(c)
            if len(c)>=6:print('   stable x%d  f %.0f +- %.0f  zeta %.1f +- %.1f %%'%(len(c),np.median(c[:,1]),c[:,1].std(),100*np.median(c[:,2]),100*c[:,2].std()))
