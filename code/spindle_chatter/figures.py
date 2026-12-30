"""Figures of the study: joint contact, fits per hypothesis, bearing law, stability limits."""
from blind_tools import *
import hsk_fe,joint_range as jointC,rivals
from cutting_tests import T
from modal import raw,lsfd
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
B_,R_,G_,K_,S_,Y_='#1F5FA8','#B83227','#157F55','#1C2B3A','#FFFDF8','#8A97A5'
plt.rcParams.update({'font.family':['Carlito','DejaVu Sans'],'font.size':13,'axes.facecolor':S_,'figure.facecolor':S_,'text.color':K_,'axes.labelcolor':K_,'xtick.color':K_,'ytick.color':K_,'axes.edgecolor':Y_,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#E3E3DD','grid.linewidth':.8,'axes.axisbelow':True,'legend.frameon':False})
OUT=os.environ.get('FIGDIR',DATA+'../../../fig/')
def save(fig,n):
    [a.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:,.0f}')) for a in fig.axes]
    fig.savefig(OUT+n+'-light.webp',dpi=170,bbox_inches='tight',pil_kwargs={'quality':88});plt.close(fig)
C=dict(np.load(DATA+'cartR.npz'))
D=dict(np.load(DATA+'modal.npz'))
# 1 filtered FRF and modal fit
fig,ax=plt.subplots(1,3,figsize=(12,4),sharey=True)
for a,k,(lo,hi),fr,z in zip(ax,('0','10000','16000'),((650,1450),(500,1450),(450,1450)),('1,072 to 1,078 Hz','875 to 936 Hz','828 to 860 Hz'),('4.3 to 5.9%','10.5 to 14.9%','6.5 to 8.1%')):
    f,H=raw(5,k);b=(f>450)&(f<1500);a.plot(f[b],-H.imag[b]*1e8,color=Y_,lw=5,alpha=.45,label='Digitised measurement');a.plot(D[f'5_{k}_x'][b],-D[f'5_{k}_H'].imag[b]*1e8,color=B_,lw=1.6,label='After causality check and SVD filter')
    fs,F,_=lsfd(f,D[f'5_{k}_H'],D[f'5_{k}_f'],D[f'5_{k}_z'],lo,hi);a.plot(fs,-F.imag*1e8,color=R_,lw=1.8,ls=(0,(4,2.5)),label='Maximum-likelihood modal fit')
    a.set_title(f'{int(k):,} rpm',loc='left',fontweight='bold',fontsize=13.5);a.text(.98,.97,f'mode {fr}\ndamping {z}',transform=a.transAxes,ha='right',va='top',fontsize=12);a.set(xlabel='Frequency (Hz)',xlim=(450,1500),ylim=(-1.2,14))
ax[0].set_ylabel('−Im H (10⁻⁸ m/N)');fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,1.07));fig.tight_layout();save(fig,'sp-frf')
# joint
H=hsk_fe.HSK();Ct=H.flex(None,tied=True);rs=np.arange(0,20001,2000);o=np.array([jointC.show(H,r,Ct) for r in rs]);
fig,ax=plt.subplots(1,2,figsize=(12,4.3));a=ax[0]
a.plot(rs,o[:,0],color=B_,lw=2.2,label='Taper contact');a.plot(rs,o[:,1],color=G_,lw=2.2,label='Face contact');a.set(xlabel='Spindle speed (rpm)',ylabel='Contact force (kN)',ylim=(0,45),xlim=(0,20000));a.xaxis.set_major_locator(plt.MultipleLocator(5000));a.set_title('The taper opens, the face takes over',loc='left',fontweight='bold',fontsize=13.5);a.legend(loc='upper right')
a=ax[1];a.fill_between([0,20000],3000,33500,color=B_,alpha=.13,lw=0,label='Contact model, all assumptions');a.plot(rs,o[:,2],color=B_,lw=2.2,label='Contact model, nominal joint');a.axhspan(100,116,color=R_,alpha=.9,lw=0,label='Needed to lower the mode by 171 Hz');a.set_yscale('log');a.set(xlabel='Spindle speed (rpm)',ylabel='Radial joint stiffness (N/µm)',ylim=(40,3e6),xlim=(0,20000));a.xaxis.set_major_locator(plt.MultipleLocator(5000));a.set_title('The joint stays far too stiff',loc='left',fontweight='bold',fontsize=13.5);a.legend(loc='upper right',fontsize=11.5,ncol=1)
fig.tight_layout(w_pad=3);save(fig,'sp-contact')
# fits
z=dict(np.load(DATA+'rivals.npz'));pb=parts(C['bearing_0_20'][1:],'bearing');pj=rivals.parts2(z['jointFE_3_3'][1:],'jointFE')
fig,ax=plt.subplots(1,3,figsize=(12,4.1),sharey=True);w=np.arange(450,1501,3.)
for a,k,i in zip(ax,('0','10000','16000'),range(3)):
    a.plot(w,-meas(5,k,w).imag*1e8,color=Y_,lw=5,alpha=.45,label='Measured');a.plot(w,-tip(pb[i],art(pb[i]),float(k),w).imag*1e8,color=B_,lw=2,label='Bearings change with speed');a.plot(w,-tip(pj[i],art(pj[i]),float(k),w).imag*1e8,color=R_,lw=1.8,ls=(0,(4,2.5)),label='Joint changes, inside the contact-model range')
    a.set_title(f'{int(k):,} rpm',loc='left',fontweight='bold',fontsize=13.5);a.set(xlabel='Frequency (Hz)',xlim=(450,1500))
ax[0].set_ylabel('−Im H (10⁻⁸ m/N)');fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,1.07));fig.tight_layout();save(fig,'sp-fit')
# bearing law
M=dict(np.load(DATA+'more.npz'));g=np.array([np.exp([C[k][1:][len(LO)],C[k][1:][len(LO)+4]]) for k in C if k[0]=='b' and C[k][0]<262]+[np.exp([M[k][1:][len(LO)],M[k][1:][len(LO)+4]]) for k in M if M[k][0]<262]);print('front ratios',g.round(3).tolist())
fig,ax=plt.subplots(figsize=(9.6,4.4));rr=np.r_[0,RP]
for (b,a0,F),c,ls,l in ((('ceramic',25,418),B_,'-','25° ceramic, 418 N'),(('steel',25,795),B_,(0,(5,3)),'25° steel, 795 N'),(('ceramic',25,800),G_,'-','25° ceramic, 800 N'),(('ceramic',15,600),K_,'-','15° ceramic, 600 N')):
    k=BR_.Brg(a0,b).run(RP,F);ax.plot(rr,np.r_[1,k[1:]/k[0]] if len(k)==len(rr) else np.r_[1,k/k[0]],color=c,ls=ls,lw=2.1,label=l)
for x,y in zip((1e4,1.6e4),g.T):ax.plot([x,x],[y.min(),y.max()],color=R_,lw=9,alpha=.35,solid_capstyle='round',zorder=4);ax.plot(np.full(len(y),x),y,'o',color=R_,mec=S_,ms=7,zorder=5,label='Identified from the FRFs, seven models' if x==1e4 else None)
ax.set(xlabel='Spindle speed (rpm)',ylabel='Front-bearing radial stiffness / standstill',xlim=(0,16400),ylim=(0,1.08));ax.legend(loc='lower left',fontsize=11.5);save(fig,'sp-bearing')
# lobes
L=np.load(DATA+'lobes.npz');V,RG=np.minimum(L['V'],20),L['RG'];fig,axs=plt.subplots(1,2,figsize=(11.5,4.6),sharey=True)
for a,i,t in ((axs[0],0,'Standstill FRF model'),(axs[1],1,'Bearings softening with speed')):
    b=V[i,:,:,0];a.fill_between(RG,b.min(0),b.max(0),color=B_,alpha=.16,lw=0,label='Range of four models');a.plot(RG,np.median(b,0),color=B_,lw=2,label='Limit, chatter below 1,500 Hz');a.plot(RG,np.median(V[i,:,:,1],0),color=K_,lw=1.6,ls=(0,(4,3)),label='Limit, chatter to 2,300 Hz')
    for s,m_,c_,n_ in (('S','o',G_,'Test: stable'),('M','D',Y_,'Test: marginal'),('U','X',R_,'Test: chatter')):
        p=[(r,d) for r,d,q in T if q==s];a.plot(*zip(*p),m_,ms=9,color=c_,mec=S_,mew=1,label=n_)
    a.set_title(t,loc='left',fontsize=13.5,fontweight='bold');a.set(xlabel='Spindle speed (rpm)',ylim=(0,10),xlim=(7800,16000))
axs[0].set_ylabel('Axial depth of cut (mm)');fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,1.12));save(fig,'sp-lobes')
