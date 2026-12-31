import os
DATA=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','')
import numpy as np
from scipy.signal import medfilt
from scipy.ndimage import gaussian_filter1d
def load(fig,k):
    d=np.loadtxt(DATA+f'fig{fig}_{k}.csv',delimiter=',');f=d[:,0];r,i=d[:,1],d[:,2]
    rs,is_=[gaussian_filter1d(medfilt(v,9),1.2) for v in (r,i)]
    lo=f<190
    return f,np.where(lo,r,rs)+1j*np.where(lo,i,is_)
def kk_re(f,H):
    """Re from Im, on midpoints, principal value."""
    w=2*np.pi*f;dw=np.gradient(w);out=np.zeros(len(f))
    for j,wj in enumerate(w):
        d=w**2-wj**2;m=np.arange(len(w))!=j
        out[j]=-(2/np.pi)*np.sum((w*H.imag-wj*H.imag[j])[m]/d[m]*dw[m])
        # analytic remainder of subtracted term over [w0,wN]
        a,b=w[0],w[-1]
        L=lambda x:np.log(abs((x-wj)/(x+wj)))/(2*wj) if x!=wj else 0
        if 0<j<len(w)-1: out[j]+=-(2/np.pi)*wj*H.imag[j]*(L(b)-L(a))
    return out
if __name__=='__main__':
    for fig,ks in ((5,('0','10000','16000')),(7,('0','10000'))):
        for k in ks:
            f,H=load(fig,k);R=kk_re(f,H);b=(f>200)&(f<1700)
            A=np.c_[R[b],np.ones(b.sum())];c,res,_,_=np.linalg.lstsq(A,H.real[b],rcond=None);cc=np.corrcoef(R[b],H.real[b])[0,1]
            rms=np.std(H.real[b]-R[b])/np.ptp(H.real[b])
            w=2*np.pi*f;s=lambda lo,hi:-(2/np.pi)*np.trapezoid((w*H.imag)[(f>=lo)&(f<=hi)],w[(f>=lo)&(f<=hi)])
            j=np.argmin(np.where((f>250),H.imag,0))
            print(fig,k,'KK corr %.3f slope %.2f offset %.2e rms/range %.3f'%(cc,c[0],c[1],rms),'| M^-1 [1/kg]: <200 %.3f 200-1450 %.3f 1450-2500 %.3f'%(s(0,200),s(200,1450),s(1450,2500)),'| peak %.0f Hz %.2e'%(f[j],H.imag[j]),'| Re(400Hz) %.2e'%np.interp(400,f,H.real))
