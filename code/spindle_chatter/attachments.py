"""Does the preferred explanation depend on the attachment? At 10,000 rpm only the speed terms are free; the standstill spindle stays as fitted.
Fit to one attachment (or both), then score both."""
import rivals
from rivals import *
def ten(a):
    h,k,z,on=a;p=A.parts(z,h);v,lo,hi,dl,du=setup(h);x0=p[0];nk=len(A.SP[h][0]);n=len(LO)
    def st(d):
        x=x0.copy();x[v]+=d;w=v if h=='jointFE' else v[nk:];x[w]=np.clip(x[w],lo[w],hi[w]);return x
    f=lambda d:np.concatenate([g(st(d),'10000') for g,c in((ra,'a'),(rb,'b')) if c in on]);best=None
    for s0 in(z[n:n+len(v)],np.r_[[-.7]*nk,[0.]*(len(v)-nk)]):
        s=least_squares(f,np.clip(s0,dl+1e-6,du-1e-6),bounds=(dl,du),loss='soft_l1',max_nfev=25,x_scale=.3)
        if best is None or s.cost<best.cost:best=s
    return h,k,on,errs(st(best.x),'10000'),errs(x0,'10000')
if __name__=='__main__':
    R=dict(np.load(DATA+'cartR.npz'));V=dict(np.load(DATA+'rivals.npz'));t=time.time()
    J=[(h,k,z[1:],on) for h,D,K in(('bearing',R,('bearing_0_20','bearing_3_20','bearing_3_3','bearing_2_20')),('joint',R,('joint_7_20','joint_2_20','joint_7_3')),('jointFE',V,('jointFE_3_3','jointFE_0_20'))) for k in K for z in[D[k]] for on in('a','b','ab')]
    with Pool(4) as p:
        for h,k,on,e,e0 in p.imap(ten,J):print('%-14s fitted to %-5s bar %.2f blank %.2f | standstill state unchanged: bar %.2f blank %.2f'%(k,{'a':'bar','b':'blank','ab':'both'}[on],*e,*e0),flush=True)
    print('%.0f s'%(time.time()-t))
