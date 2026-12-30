import sys;sys.argv=['x']
from predict_cutting import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from data import load
B_,R_,G_,K_,S_='#1F5FA8','#B83227','#157F55','#1C2B3A','#FFFDF8'
plt.rcParams.update({'font.family':['Carlito','DejaVu Sans'],'font.size':13,'axes.facecolor':S_,'figure.facecolor':S_,'text.color':K_,'axes.labelcolor':K_,'xtick.color':K_,'ytick.color':K_,'axes.edgecolor':'#8A97A5','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#E3E3DD','grid.linewidth':.8,'axes.axisbelow':True,'legend.frameon':False})
OUT=DATA+'../../../fig/'
def save(fig,n):fig.savefig(OUT+n+'-light.webp',dpi=170,bbox_inches='tight',pil_kwargs={'quality':88})
# 1
q=np.arange(300,2200,.5);fig,ax=plt.subplots(figsize=(10,4.3))
for k,c_,n in (('0',B_,'0 rpm'),('10000',G_,'10,000 rpm'),('16000',R_,'16,000 rpm')):
    y=-meas(5,k,q).imag*1e8;ax.plot(q,y,color=c_,lw=2,label='Measured, '+n);s=(q>600)&(q<1300);i=np.where(s)[0][y[s].argmax()];ax.annotate(f'{q[i]:,.0f} Hz',(q[i],y[i]),xytext=(-6 if n=='0 rpm' else 0,5),textcoords='offset points',ha='right' if n=='0 rpm' else 'center')
Y=np.array([-tip(XX[n],art(XX[n]),16000,q).imag*1e8 for n in IDX]);ax.plot(q,np.median(Y,0),color=K_,lw=1.5,ls=(0,(5,3)),label='Model, 16,000 rpm, gyroscopic only')
ax.set(xlabel='Frequency (Hz)',ylabel='−Im H (10⁻⁸ m/N)',xlim=(300,2200));ax.set_ylim(top=ax.get_ylim()[1]*1.08);ax.legend(loc='upper right',bbox_to_anchor=(1.0,1.0),fontsize=12);save(fig,'sp-frf')
# 2
zz=z;names=['gyro only','rear bearing','taper joint','front bearing','both bearings','joint+front','all three'];lab=['Gyroscopic only','Rear bearing','Taper joint','Front bearing','Both bearings','Taper joint + front bearing','Taper joint + both bearings']
fig,ax=plt.subplots(figsize=(10,3.9))
for i,h in enumerate(names):
    v=np.sort(zz['pb'][(zz['h']==h)&(zz['rpm']==10000)]);o=np.zeros(len(v))
    for a in range(1,len(v)):
        if v[a]-v[a-1]<4:o[a]=o[a-1]+.13
    o-=o.mean() if o.any() else 0
    ax.plot(v,6-i+o,'o',ms=8,color=B_,mec=S_,mew=1.2)
ax.axvline(480,color=R_,lw=2);ax.axvline(536,color=K_,lw=1.5,ls=(0,(5,3)));ax.text(480,6.75,'measured, 10,000 rpm: 480 Hz',ha='right',va='bottom');ax.text(538,6.75,'measured, 0 rpm: 536 Hz',ha='left',va='bottom')
ax.set_yticks(range(7),lab[::-1]);ax.set(xlabel='Predicted peak of the 25.4 mm tool-blank FRF at 10,000 rpm (Hz)',xlim=(355,595),ylim=(-.6,6.7));ax.grid(axis='y',visible=False);save(fig,'sp-blind')
# 3
o=np.load(DATA+'lob.npz');R=o['R'][...,1,0]*1e3;fig,axs=plt.subplots(1,2,figsize=(11.5,4.6),sharey=True)
for ax,h,t in ((axs[0],0,'Standstill model'),(axs[1],6,'Corrected for speed: taper joint and both bearings')):
    b=np.minimum(R[h],20);ax.fill_between(RG,b.min(0),b.max(0),color=B_,alpha=.16,lw=0,label='Range of 8 models');ax.plot(RG,np.median(b,0),color=B_,lw=2,label='Median stability limit')
    for s,m_,c_,n in (('S','o',G_,'Test: stable'),('M','D','#8A97A5','Test: marginal'),('U','X',R_,'Test: chatter')):
        p=[(r,d) for r,d,w in T if w==s];ax.plot(*zip(*p),m_,ms=9,color=c_,mec=S_,mew=1,label=n)
    ax.set_title(t,loc='left',fontsize=13.5,fontweight='bold');ax.set(xlabel='Spindle speed (rpm)',ylim=(0,8),xlim=(7800,16000))
axs[0].set_ylabel('Axial depth of cut (mm)');fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=5,bbox_to_anchor=(.5,1.06));save(fig,'sp-lobes')
# 4
j=NAMES.index('kj');k0=np.exp(XX[IDX][:,j]);k1=np.array([np.exp(c['x'][(c['n']==n)&(c['h']=='all three')][0][j]) for n in IDX]);print('kj',k0.min(),k0.max(),k1.min(),k1.max())
fig,ax=plt.subplots(figsize=(10,2.5))
for y,v,n in ((1,k0,'0 rpm fit'),(0,k1,'10,000 rpm fit')):ax.plot([v.min(),v.max()],[y,y],color=B_,lw=2,alpha=.4);ax.plot(v,[y]*8,'o',ms=9,color=B_,mec=S_,mew=1.2);ax.text(v.max()*1.15,y,f'spread ×{v.max()/v.min():.1f}' if v.max()/v.min()<10 else f'spread ×{v.max()/v.min():.0f} (upper bound reached)',va='center')
ax.set_xscale('log');ax.set_yticks([0,1],['10,000 rpm fit','0 rpm fit']);ax.set(ylim=(-.6,1.6),xlim=(4e5,1.2e9),xlabel='Taper-joint rotational stiffness (N·m/rad)');ax.grid(axis='y',visible=False);save(fig,'sp-joint')
i=NAMES.index('kf');print('kf ratio',np.round([np.exp(c['x'][(c['n']==n)&(c['h']=='all three')][0][i]-XX[n][i]) for n in IDX],2))
