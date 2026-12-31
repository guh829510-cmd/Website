"""Figures of the computational model: spindle section with its elements, response shapes, joint contact mesh, sensitivities, fits."""
from sensitivity import *
from model import E,RHO,NU,assemble
import hsk_fe,rivals
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection
B_,R_,G_,K_,S_,Y_='#1F5FA8','#B83227','#157F55','#1C2B3A','#FFFDF8','#8A97A5'
plt.rcParams.update({'font.family':['Carlito','DejaVu Sans'],'font.size':13,'axes.facecolor':S_,'figure.facecolor':S_,'text.color':K_,'axes.labelcolor':K_,'xtick.color':K_,'ytick.color':K_,'axes.edgecolor':Y_,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#E3E3DD','grid.linewidth':.8,'axes.axisbelow':True,'legend.frameon':False})
OUT=os.environ.get('FIGDIR',DATA+'../../../fig/')
def save(fig,n):fig.savefig(OUT+n+'-light.webp',dpi=170,bbox_inches='tight',pil_kwargs={'quality':88});plt.close(fig)
def geometry(x,front,lm=.022,flg=.012):
    p=dict(zip(NAMES,np.exp(x)));fs=front+[([(.063,0,E,RHO,NU)],flg)];_,_,_,z1,_=assemble(fs,lm);sh=lambda L:([(p['Ds'],p['db'],E,RHO,NU)],L)
    ss=[([(p['Dn'],.042,E,RHO,NU)],p['a']),sh(p['sp']),sh(p['L']),sh(p['sp']),sh(p['tail'])];_,_,_,z2,e2=assemble(ss,.04);return p,fs,z1,ss,z2+z1[-1],e2
def shape(x,front,rpm,f):
    K,M,G,Hs,Hr,C=build(x,front);w=2*np.pi*f;Om=rpm*2*np.pi/60;F=np.zeros(len(K));F[0]=1;q=0
    for s in(1,-1):
        A=K+1j*s*Hs+1j*np.sign(s*w-Om)*Hr+1j*s*w*C-w*w*M+s*Om*w*G;v=np.linalg.solve(A,F.astype(complex));q=q+(v if s>0 else np.conj(v))/2
    return q
def model_fig(z):
    P_=parts(z,'bearing');x=P_[0];fr=art(x);p,fs,z1,ss,z2,e2=geometry(x,fr);mm=1e3
    fig,(a,b)=plt.subplots(2,1,figsize=(12,7.6),sharex=True,gridspec_kw={'height_ratios':[1.25,1],'hspace':.1});c=0
    def tube(z0,L,do,di,col):
        for s in(1,-1):a.add_patch(Rectangle((z0*mm,s*di/2*mm if s>0 else -do/2*mm),L*mm,(do-di)/2*mm,fc=col,ec=K_,lw=1))
    for ls,L in fs:tube(c,L,ls[0][0],0.,'#C9D3DD');c+=L
    for i,(ls,L) in enumerate(ss):tube(c,L,ls[0][0],ls[0][1],'#A9BFD8' if i else '#90ABCB');c+=L
    for q in np.r_[z1,z2[1:]]:a.plot(q*mm,0,'o',ms=4.5,color=K_,mec=S_,mew=.6,zorder=6)
    a.plot(np.r_[z1,z2]*mm,0*np.r_[z1,z2],color=K_,lw=.7);a.plot([z1[-1]*mm]*2,[-68,68],color=R_,lw=2,ls=(0,(4,2)));a.text(z1[-1]*mm-6,-84,'HSK joint: radial +\nrotational spring\nand friction',color=K_,ha='right',va='center',fontsize=12)
    r=p['Ds']/2*mm;zz=[z2[e2[i]]*mm for i in(1,2,3,4)]
    for i,q in enumerate(zz):
        for s in(1,-1):
            a.add_patch(plt.Circle((q,s*(r+7)),6.,fc=R_ if i<2 else G_,ec=K_,lw=.8,zorder=5));
    h0,h1=zz[0]-14,zz[3]+14
    for s in(1,-1):
        a.add_patch(Rectangle((h0,(r+14) if s>0 else -(r+30)),h1-h0,16,fc='#EADFC8',ec=K_,lw=1))
        for q in(zz[0],zz[3]):
            y=np.linspace(r+30,r+46,60);a.plot(q+4*np.sin(np.linspace(0,8*np.pi,60)),s*y,color=K_,lw=1.2)
        a.plot([h0-10,h1+10],[s*(r+46)]*2,color=K_,lw=2)
        a.add_patch(Rectangle((h0-10,s*(r+46) if s>0 else -(r+54)),h1-h0+20,8,fc='none',ec=Y_,hatch='////',lw=0))
    a.text((zz[1]+zz[2])/2,r+22,'Spindle housing (rigid body on springs)',ha='center',va='center',fontsize=12);a.text((zz[1]+zz[2])/2,r+61,'Headstock (rigid body, two sprung modes)',ha='center',va='center',fontsize=12)
    a.text(zz[0],-(r+63),'Front bearings: stiffness + film damper',ha='left',va='center',fontsize=12);a.text((zz[2]+zz[3])/2,-(r+63),'Rear bearings',ha='center',va='center',fontsize=12)
    a.annotate('',xy=(0,0),xytext=(0,46),arrowprops=dict(arrowstyle='-|>',color=R_,lw=2));a.text(3,42,'hammer force\nand response',va='center',ha='left',fontsize=12)
    n=len(build(x,fr)[0]);a.set(ylim=(-112,112),xlim=(-12,c*mm+12),ylabel='Radius (mm)');a.grid(False);a.set_title(f'Model: {len(z1)+len(z2)-2} Timoshenko beam elements, {n} degrees of freedom, drawn to scale',loc='left',fontweight='bold',fontsize=13.5)
    zq=np.r_[z1,z2]*mm;nq=len(zq)
    for y,rpm,co,ls in zip(P_,(0,10000,16000),(B_,G_,R_),('-',(0,(6,2)),(0,(2,1.5)))):
        f=pk(y,rpm);q=-shape(y,fr,rpm,f).imag;w=q[:2*nq:2]/q[0];b.plot(zq,w,color=co,lw=2.2,ls=ls,label=f'{rpm:,} rpm, {f:,.0f} Hz');ih=len(q)-4;zg=(z2[e2[1]]+z2[e2[4]])/2;hz=np.array([h0,h1]);b.plot(hz,(q[ih]+(hz/mm-zg)*q[ih+1])/q[0],color=co,lw=5,alpha=.25)
        print(rpm,f,'shape at front bearings',np.interp(zz[:2],zq,w).round(3),'mid span',np.interp((zz[1]+zz[2])/2,zq,w).round(3),'min',w.min().round(3))
    for q in zz:b.axvline(q,color=Y_,lw=1,ls=(0,(2,3)))
    b.axhline(0,color=K_,lw=.8);b.set(xlabel='Distance from tool tip (mm)',ylabel='Response shape\n(tool tip = 1)');b.legend(loc='upper center',title='At the peak of each FRF');save(fig,'sp-model')
def mesh_fig():
    fig=plt.figure(figsize=(12,8.2));g=fig.add_gridspec(2,2,height_ratios=[1.15,1],hspace=.3,wspace=.2);H=hsk_fe.HSK();D={}
    for r in(0,10000,16000):
        p,A,_=H.preload(r);D[r]=(p,A,H.u.copy())
    for j,r in enumerate((0,16000)):
        a=fig.add_subplot(g[0,j]);u=D[r][2];sc=300.
        for B,o,cm,l in((H.s,H.nh,'#A9BFD8','spindle nose'),(H.h,0,'#DDE3EA','tool holder')):
            U=np.c_[u[o+1:o+3*B.n:3],u[o:o+3*B.n:3]];U=U-(np.array([D[r][2][1:H.nh:3][[x[0] for x in H.pf]].mean(),0]) if 0 else 0);X=B.X+sc*U;a.add_collection(PolyCollection(X[B.el[:,[0,4,1,5,2,6,3,7]]],fc=cm,ec=K_,lw=.45))
        q,A,_=D[r];n=len(H.pt)
        for (i,_,Ai,nr,nz,face),pp in zip(H.P,q):
            X=H.h.X[i]+sc*np.array([u[3*i+1],u[3*i]]);a.plot(*X,'o',ms=3.4,color=R_ if pp>0 else Y_,zorder=6)
        a.set(xlim=(-42,62),ylim=(0,60),aspect='equal',xlabel='Axial position (mm)',ylabel='Radius (mm)');a.grid(False);a.set_title(f'{r:,} rpm, displacement × {sc:.0f}',loc='left',fontweight='bold',fontsize=13.5)
        print(r,'open taper nodes',int((q[:n]==0).sum()),'of',n)
    n=len(H.pt);a=fig.add_subplot(g[1,0]);b=fig.add_subplot(g[1,1]);rf=[H.h.X[x[0],1] for x in H.pf]
    for r,co,ls in((0,B_,'-'),(10000,G_,(0,(6,2))),(16000,R_,(0,(2,1.5)))):a.plot(H.zt,D[r][0][:n],color=co,ls=ls,lw=2.2,label=f'{r:,} rpm');b.plot(rf,D[r][0][n:],color=co,ls=ls,lw=2.2)
    a.set(xlabel='Position along the taper from the face (mm)',ylabel='Contact pressure (MPa)');a.set_title('Taper',loc='left',fontweight='bold',fontsize=13.5);a.legend();b.set(xlabel='Radius on the face (mm)');b.set_title('Face',loc='left',fontweight='bold',fontsize=13.5)
    print('elements',len(H.h.el)+len(H.s.el),'nodes',H.h.n+H.s.n,'contact points',len(H.P),'max taper p',[D[r][0][:n].max().round(0) for r in D]);save(fig,'sp-mesh')
def sens_fig():
    d=np.load(DATA+'sens.npz');S=d['S'];nm=list(d['names']);lab={'Da':'Test bar diameter','Dn':'Spindle nose diameter','kf':'Front bearing stiffness','a':'Nose overhang','Ds':'Shaft diameter','La':'Test bar length','sp':'Bearing spacing in a pair','L':'Bearing span','kr':'Rear bearing stiffness','kjt':'Joint radial stiffness','kj':'Joint rotational stiffness','cf':'Front film damping','kcf':'Housing support stiffness'}
    o=sorted(lab,key=lambda k:-abs(np.median(S[:,0,nm.index(k)])));fig,ax=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for a,i,t in((ax[0],0,'Standstill'),(ax[1],1,'10,000 rpm')):
        for y,k in enumerate(o[::-1]):
            v=S[:,i,nm.index(k)];c=R_ if k in('kf','kr') else G_ if k in('kj','kjt') else B_;a.plot([v.min(),v.max()],[y,y],color=c,lw=3,alpha=.35,solid_capstyle='round');a.plot(np.median(v),y,'o',ms=9,color=c,mec=S_)
        a.axvline(0,color=Y_,lw=1);a.set_title(t,loc='left',fontweight='bold',fontsize=13.5);a.set_xlabel('Change of mode frequency in % per 1% change');a.set_xlim(-1.,1.6)
        print(t,{k:np.round([np.median(S[:,i,nm.index(k)]),S[:,i,nm.index(k)].min(),S[:,i,nm.index(k)].max()],3).tolist() for k in o})
    ax[0].set_yticks(range(len(o)),[lab[k] for k in o[::-1]]);fig.tight_layout();save(fig,'sp-sens')
def fit_fig():
    C=dict(np.load(DATA+'cartR.npz'));V=dict(np.load(DATA+'rivals.npz'));L=[(parts(C['bearing_0_20'][1:],'bearing'),B_,'-','Bearings change'),(parts(C['joint_7_20'][1:],'joint'),G_,(0,(6,2)),'Joint changes, no limits'),(rivals.parts2(V['jointFE_3_3'][1:],'jointFE'),R_,(0,(2,1.5)),'Joint changes, inside the contact-model range')]
    fig,ax=plt.subplots(2,3,figsize=(12,7.2))
    for j,(fg,k,i) in enumerate(((5,'0',0),(5,'10000',1),(5,'16000',2),(7,'0',0),(7,'10000',1))):
        a=ax.flat[j];w=np.arange(450,1501,3.) if fg==5 else np.arange(300,901,3.);a.plot(w,-meas(fg,k,w).imag*(1e8 if fg==5 else 1e7),color=Y_,lw=5,alpha=.45,label='Measured')
        for p,c,ls,l in L:a.plot(w,-tip(p[i],art(p[i]) if fg==5 else BLANK,float(k),w).imag*(1e8 if fg==5 else 1e7),color=c,ls=ls,lw=2,label=l)
        a.set_title(('Test bar, ' if fg==5 else 'Tool blank, ')+f'{int(k):,} rpm',loc='left',fontweight='bold',fontsize=13.5);a.set(xlabel='Frequency (Hz)',xlim=(w[0],w[-1]));a.set_ylim((-1,11.5) if fg==5 else None)
    ax[0,0].set_ylabel('−Im H (10⁻⁸ m/N)');ax[1,0].set_ylabel('−Im H (10⁻⁷ m/N)');y=max(q.get_ylim()[1] for q in ax[1,:2]);[q.set_ylim(-.3,y) for q in ax[1,:2]];ax[1,2].axis('off');ax[1,2].legend(*ax[0,0].get_legend_handles_labels(),loc='center',fontsize=12.5);fig.tight_layout();save(fig,'sp-fit')
if __name__=='__main__':
    R=dict(np.load(DATA+'cartR.npz'));model_fig(R['bearing_0_20'][1:]);mesh_fig();sens_fig();fit_fig()
