"""Portfolio figures."""
from effects import *
import stability
from stability import BR,T
from modal import raw,causal,lsfd
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
B_,R_,G_,K_,S_,Y_='#1F5FA8','#B83227','#157F55','#1C2B3A','#FFFDF8','#8A97A5'
plt.rcParams.update({'font.family':['Carlito','DejaVu Sans'],'font.size':13,'axes.facecolor':S_,'figure.facecolor':S_,'text.color':K_,'axes.labelcolor':K_,'xtick.color':K_,'ytick.color':K_,'axes.edgecolor':Y_,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#E3E3DD','grid.linewidth':.8,'axes.axisbelow':True,'legend.frameon':False})
OUT=os.environ.get('FIGDIR',DATA+'../../../fig/')
def save(fig,n):fig.savefig(OUT+n+'-light.webp',dpi=170,bbox_inches='tight',pil_kwargs={'quality':88})
D=dict(np.load(DATA+'modal.npz'));JK=dict(np.load(DATA+'jenkins.npz'));RK=np.load(DATA+'rank.npz')
# 1 filtered FRF and modal fit
fig,ax=plt.subplots(1,3,figsize=(12,4),sharey=True)
for a,k,(lo,hi),fr,z in zip(ax,('0','10000','16000'),((650,1450),(500,1450),(450,1450)),('1,072 to 1,078 Hz','875 to 936 Hz','828 to 860 Hz'),('4.3 to 5.9%','10.5 to 14.9%','6.5 to 8.1%')):
    f,H=raw(5,k);b=(f>450)&(f<1500);a.plot(f[b],-H.imag[b]*1e8,color=Y_,lw=5,alpha=.45,label='Digitised measurement');a.plot(D[f'5_{k}_x'][b],-D[f'5_{k}_H'].imag[b]*1e8,color=B_,lw=1.6,label='After causality check and SVD filter')
    fs,F,_=lsfd(f,D[f'5_{k}_H'],D[f'5_{k}_f'],D[f'5_{k}_z'],lo,hi);a.plot(fs,-F.imag*1e8,color=R_,lw=1.8,ls=(0,(4,2.5)),label='Maximum-likelihood modal fit')
    a.set_title(f'{int(k):,} rpm',loc='left',fontweight='bold',fontsize=13.5);a.text(.98,.97,f'mode {fr}\ndamping {z}',transform=a.transAxes,ha='right',va='top',fontsize=12);a.set(xlabel='Frequency (Hz)',xlim=(450,1500),ylim=(-1.2,14))
ax[0].set_ylabel('−Im H (10⁻⁸ m/N)');fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,1.07));fig.tight_layout();save(fig,'sp-frf')
# 2 ranking
lab={'gyroscopic and rotating friction':'Gyroscopic effect','bearing film damping 330 -> 2,100 N s/m per bearing':'Bearing oil film, 330 to 2,100 N·s/m','ring-seat friction 0 -> 0.15':'Bearing ring-seat friction','film stiffness in series (film 14x contact)':'Oil-film stiffness in series','bearings: 15 deg ceramic 600 N, constant force (0.99)':'Bearings: 15° ceramic, spring preload','bearings: 15 deg steel 600 N, fixed, heated 8 K (1.39)':'Bearings: fixed preload, warm inner ring','bearings: 25 deg steel 600 N, constant force (0.32)':'Bearings: 25° steel, spring preload','joint rotational stiffness x0.31':'Taper joint: rotational stiffness × 0.31','joint friction to 0.73':'Taper joint: friction damping','joint radial stiffness x0.50':'Taper joint: radial stiffness × 0.50','joint, all three':'Taper joint, all three together'}
l0=list(RK['l']);fig,ax=plt.subplots(1,2,figsize=(12,4.9),sharey=True);n=len(lab)
for i,(k,v) in enumerate(lab.items()):
    o=RK['O'][l0.index(k)]
    for a,(m,p,q) in zip(ax,(o[:3],o[3:])):
        a.plot([p,q],[n-1-i]*2,color=B_,lw=2,alpha=.4,solid_capstyle='round');a.plot(m,n-1-i,'o',ms=9,color=B_,mec=S_,mew=1.2)
for a,x,t,lm in ((ax[0],-171,'Change of mode frequency (Hz)',(-400,130)),(ax[1],-41,'Change of peak height (%)',(-60,100))):
    a.axvline(0,color=Y_,lw=1);a.axvline(x,color=R_,lw=2);a.text(x,n-.35,f'measured {x}'.replace('-','−'),ha='center',va='bottom');a.set(xlabel=t,xlim=lm,ylim=(-.6,n-.4));a.grid(axis='y',visible=False)
o=RK['O'][l0.index('bearings: 25 deg steel 600 N, constant force (0.32)')];ax[1].text(99,n-1-6+.28,f'to +{o[5]:.0f}%',ha='right',fontsize=11)
ax[0].set_yticks(range(n),list(lab.values())[::-1]);fig.tight_layout();save(fig,'sp-rank')
# 3 joint law
v=JK['v'];fig,ax=plt.subplots(figsize=(9,4.1));r=np.linspace(.15,1,100);ax.plot(r,4/np.pi*(1-r),color=K_,lw=1.8,ls=(0,(5,3)),label='Sliding friction joint, no fitted constant')
for k,c,m in ((10000,G_,'o'),(16000,R_,'s')):
    q=v[(v[:,1]==k)&(v[:,2]==1.27)];ax.plot(q[:,4],q[:,6],m,ms=9,color=c,mec=S_,mew=1.2,label=f'Identified at {k:,} rpm, eight models')
ax.set(xlabel='Radial stiffness of the taper joint / standstill value',ylabel='Friction loss factor',xlim=(.2,1.02),ylim=(0,1.1));ax.legend(loc='upper right');save(fig,'sp-joint')
# 4 lobes
o=np.load(DATA+'lob15.npz');w=np.load(DATA+'cut.npz');HS=list(w['HS']);fig,axs=plt.subplots(1,2,figsize=(11.5,4.6),sharey=True)
for a,i,h,t in ((axs[0],0,'standstill','Standstill model'),(axs[1],1,'taper joint','Taper joint loosened by speed')):
    b=np.minimum(o['R'][i,...,0]*1e3,20);a.fill_between(o['RR'],b.min(0),b.max(0),color=B_,alpha=.16,lw=0,label='Range of 8 models');a.plot(o['RR'],np.median(b,0),color=B_,lw=2,label='Limit, chatter below 1,500 Hz')
    a.plot(w['RG'],np.median(np.minimum(w['R'][HS.index(h),...,0,0]*1e3,20),0),color=K_,lw=1.6,ls=(0,(4,3)),label='Limit, chatter to 2,300 Hz')
    for s,m_,c_,n_ in (('S','o',G_,'Test: stable'),('M','D',Y_,'Test: marginal'),('U','X',R_,'Test: chatter')):
        p=[(r,d) for r,d,q in T if q==s];a.plot(*zip(*p),m_,ms=9,color=c_,mec=S_,mew=1,label=n_)
    a.set_title(t,loc='left',fontsize=13.5,fontweight='bold');a.set(xlabel='Spindle speed (rpm)',ylim=(0,10),xlim=(7800,16000))
axs[0].set_ylabel('Axial depth of cut (mm)');fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,1.12));save(fig,'sp-lobes')
