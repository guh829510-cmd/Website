from stability import *
B=1500;F=ff[ff<=B];RR=np.arange(8000,16001,250)
def j15(a):
    n,h,r=a;Hx,Hy=tip(par(n,h,r),MILL,0 if h=='standstill' else r,F,True);return lob1(F,Hx,Hy,r)
if __name__=='__main__':
    H2=['standstill','taper joint'];J=[(n,h,r) for h in H2 for n in IDX for r in RR]
    with Pool(4) as p:R=np.array(p.map(j15,J,chunksize=8)).reshape(2,len(IDX),len(RR),2)
    np.savez(DATA+'lob15.npz',R=R,RR=RR);q=(RR>=9500)&(RR<=15000)
    for i,h in enumerate(H2):
        v=R[i,...,0]*1e3;print(h,'best speed per model',[int(RR[q][k[q].argmax()]) for k in v],'11250>13750',int((v[:,list(RR).index(11250)]>v[:,list(RR).index(13750)]).sum()),'fc8000',R[i,:,0,1])
