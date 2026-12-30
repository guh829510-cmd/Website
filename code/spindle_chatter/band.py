"""Usable band of the model, set from the measured tool-blank and test-bar FRFs only, then the stability comparison inside and outside that band."""
import stability
from stability import *
ed=np.arange(300,2300,200.)
def cj3(a):
    n,h,r=a;Hx,Hy=tip(par(n,h,r),MILL,0 if h=='standstill' else r,ff,True);return [lob1(ff[ff<=b],Hx[ff<=b],Hy[ff<=b],r) for b in CAP]
CAP=(1100,1200,1300,1400,1500,2300)
if __name__=='__main__':
    for h,k in(('standstill','0'),('taper joint','10000')):
        for nm,fig in(('blank',7),('bar',5)):
            o=[]
            for a in ed:
                fz=np.arange(a,a+200,10.);m=meas(fig,k,fz);o.append(np.median([np.sqrt((abs(tip(par(n,h,10000),BLANK if fig==7 else art(par(n,h,10000)),int(k),fz)-m)**2).mean()/(abs(m)**2).mean()) for n in IDX]))
            print(h,nm,'local error per 200 Hz from 300:',np.round(o,2))
    HH=['standstill','nothing (gyroscopic only)','damping only','bearings','taper joint','taper joint + bearings'];J=[(n,h,r) for h in HH for n in IDX for r in BR]
    with Pool(4) as p:R=np.array(p.map(cj3,J,chunksize=4)).reshape(len(HH),len(IDX),7,len(CAP),2)
    np.savez(DATA+'band.npz',R=R,HH=HH,CAP=CAP)
    j=list(BR)
    for ci,c in enumerate(CAP):
        print('limit band to',c)
        for i,h in enumerate(HH):
            v=np.minimum(R[i,:,:,ci,0]*1e3,20);m=np.array([miss(q).mean() for q in v]);ok=[sum((v[k,j.index(r)]>d)==(c_=='S') for r,d,c_ in T if c_!='M') for k in range(len(IDX))]
            print('  %-26s'%h,np.median(v,0).round(1),'miss %.2f [%.2f %.2f] ok/11 %s fc8000 %.0f'%(np.median(m),m.min(),m.max(),[int(o) for o in ok],np.median(R[i,:,0,ci,1])))
