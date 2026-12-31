"""Stability limits with speed-dependent bearings (four best fits), chatter searched below 1,500 Hz and to 2,300 Hz."""
from stability import *
RG=np.array(sorted(set(range(8000,16001,500))|set(BR)))
if __name__=='__main__':
    import time;t=time.time();R=dict(np.load(DATA+'cartR.npz'));K=['bearing_0_20','bearing_3_20','bearing_3_3','bearing_2_20'];J=[(parts(R[k][1:],'bearing'),int(r),h) for h in('standstill','speed') for k in K for r in RG]
    with Pool(4) as p:V=np.array(p.map(cj,J,chunksize=4)).reshape(2,4,len(RG),4)
    np.savez(DATA+'lobes.npz',V=V,RG=RG,K=K);j=[RG.tolist().index(r) for r in BR];print('%.0f s'%(time.time()-t))
    for h in(0,1):
        for b in(0,1):
            m=[miss(np.minimum(V[h,q,j,b],20)).mean() for q in range(4)];print(('standstill','speed')[h],(1500,2300)[b],'miss',np.round(m,2),'median',round(float(np.median(m)),2))
