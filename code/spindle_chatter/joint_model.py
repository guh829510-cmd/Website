import model as m
from model import *
m.P.update({'La':(.03,.13),'Da':(.045,.075),'Ls':(.008,.045)});m.NAMES[:]=list(m.P)
LO=np.log([m.P[k][0]+1e-12 for k in NAMES]);HI=np.log([m.P[k][1] for k in NAMES])
for k,v in (('zc',1e-3),('Ds',.05),('kj',1e5),('kf',2e7)):LO[NAMES.index(k)]=np.log(v)
HI[NAMES.index('kj')]=np.log(1e8)
def art(x):
    p=dict(zip(NAMES,np.exp(x)));return [([(p['Da'],0,E,RHO,NU)],p['La']),([(.0527,0,E,RHO,NU)],p['Ls'])]
FB=np.r_[np.arange(60,200,10),np.arange(200,400,20),np.arange(400,700,8),np.arange(700,1450,20),np.arange(1450,2300,50)].astype(float)
WB=np.where(FB<200,.12,1.)
A0,B0=meas(5,'0'),meas(7,'0',FB);SB=6e-8
def r0(x):return np.r_[resid(tip(x,art(x),0,FQ),A0),resid(tip(x,BLANK,0,FB),B0,WB,SB)]
def e0(x):return nrmse(tip(x,art(x),0,FQ),A0,FQ>200),nrmse(tip(x,BLANK,0,FB),B0,FB>200)
