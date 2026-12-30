from predict_cutting import *
from scipy.linalg import eigh
o=dict(np.load(DATA+'lob.npz'));R=o['R'][...,1,:];rl=RG.tolist();b=R[...,0]*1e3
BR={8000:(2,2.5),9000:(3,4),10000:(5,99),11250:(4.5,99),12500:(3,99),13750:(3,3.5),15000:(2,4)}
def miss(v):return np.array([max(lo-x,0,x-hi) for x,(lo,hi) in zip(v,BR.values())])
j=[rl.index(r) for r in BR]
pap0=[1.5,1.2,1.3,2.1,3.7,4.7,3.7];pap10=[2.8,3.0,5.0,5.0,4.5,3.9,3.5]
print('best constant depth',min((miss([d]*7).mean(),d) for d in np.arange(1,7,.1)));print('paper 0rpm %.2f, paper 10k %.2f'%(miss(pap0).mean(),miss(pap10).mean()))
for i,h in enumerate(HS2):
    m=[miss(b[i,k,j]).mean() for k in range(8)];print('%-13s mean miss mm med %.2f [%.2f %.2f] | of median curve %.2f'%(h,np.median(m),min(m),max(m),miss(np.median(b[i],0)[j]).mean()),'| b(10000)>b(13750) in',int((b[i,:,rl.index(10000)]>b[i,:,rl.index(13750)]).sum()),'/8 | b(11250)>b(13750)',int((b[i,:,rl.index(11250)]>b[i,:,rl.index(13750)]).sum()),'| best speed 9500-15000',[rl[q] for q in [next(iter([t for t in np.argsort(-b[i,k]) if 9500<=rl[t]<=15000])) for k in range(8)]])
# headstock-mode sensitivity on rebuilt ensemble; bearings x0.5
fr=np.arange(60,2300,1.)
for n in IDX[::2]:
    r=[]
    for s in (1,.5):
        y=XX[n].copy()
        for k in ('kf','kr'):y[NAMES.index(k)]+=np.log(s)
        K,M,G,_=build(y,art(y));w=np.sqrt(abs(eigh(K.real,M,eigvals_only=True)[:3]))/2/np.pi;h=-tip(y,art(y),0,fr).imag;r.append((w,fr[(fr>300)&(fr<1500)][h[(fr>300)&(fr<1500)].argmax()]))
    print('n',n,'headstock',r[0][0][:2].round(1),'->',r[1][0][:2].round(1),'%',(100*(r[1][0][:2]/r[0][0][:2]-1)).round(2),'critical',r[0][1],'->',r[1][1])
# centroid of -Im H * w (second moment) in 200-2300 Hz
q=np.arange(200,2300,2.)
for k in ('0','10000','16000'):
    g=-meas(5,k,q).imag*q;print(k,'rpm band 200-2300: mass sum',round(2/np.pi*(2*np.pi)**2*np.trapezoid(g,q),3),'1/kg; rms frequency',round(np.sqrt(np.trapezoid(g*q**2,q)/np.trapezoid(g,q))))
for n in (0,14):
    for rpm in (0,16000):
        g=-tip(XX[n],art(XX[n]),rpm,q).imag*q;print('model gyro only',n,rpm,round(np.sqrt(np.trapezoid(g*q**2,q)/np.trapezoid(g,q))))
