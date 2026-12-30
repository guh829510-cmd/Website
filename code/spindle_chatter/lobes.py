"""Vectorised zero-order stability limit at one speed, and the fitted ensemble."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import time
from multiprocessing import Pool
from joint_model import *
import stab
from cutting_tests import T
def ld(n):return dict(np.load(DATA+n+'.npz'))
z=ld('hj');XX=ld('jr')['x'];f=np.arange(300,4500,2.5);IDX=[0,3,6,9,10,11,12,14]
def lob1(f,Hxx,Hxy,rpm,Kt=stab.KT,Kr=stab.KR,N=4,kmax=60):
    A=stab.alpha(0,np.pi,Kr);P=np.empty((len(f),2,2),complex);P[:,0,0]=P[:,1,1]=Hxx;P[:,0,1]=Hxy;P[:,1,0]=-Hxy
    ev=np.linalg.eigvals(A[None]@P)
    for j in range(1,len(f)):
        if abs(ev[j]-ev[j-1]).sum()>abs(ev[j]-ev[j-1][::-1]).sum():ev[j]=ev[j,::-1]
    best=(np.inf,0.)
    for q in (0,1):
        L=-1/ev[:,q];k=L.imag/L.real;a=-2*np.pi*L.real/(N*Kt)*(1+k*k);eps=np.pi-2*np.arctan(k)
        n=60*2*np.pi*f/(N*(eps+2*np.pi*np.arange(kmax)[:,None]));s=(n-rpm)
        m,j=np.where((s[:,:-1]*s[:,1:]<=0)&(abs(n[:,1:]-n[:,:-1])<3000)&(a[:-1]>0)&(a[1:]>0))
        if len(j):
            t=-s[m,j]/(s[m,j+1]-s[m,j]);v=a[j]+t*(a[j+1]-a[j]);i=v.argmin()
            if v[i]<best[0]:best=(v[i],f[j[i]])
    return best
