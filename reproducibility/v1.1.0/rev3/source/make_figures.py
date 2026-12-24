from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt, json
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.colors import LogNorm, TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from itertools import product
import os
from matplotlib import font_manager as fm
font_dir=os.environ.get('GC_CNS_FONT_DIR')
if font_dir:
    for font in Path(font_dir).iterdir():
        if font.name.lower() in {'times.ttf','timesbd.ttf','timesi.ttf','timesbi.ttf'}: fm.fontManager.addfont(str(font))
try:
    fm.findfont('Times New Roman',fallback_to_default=False); SERIF='Times New Roman'
except ValueError:
    if os.environ.get('GC_CNS_REQUIRE_TNR')=='1': raise RuntimeError('Times New Roman not installed; install licensed fonts or set GC_CNS_FONT_DIR')
    SERIF='Liberation Serif'
    print('WARNING: Times New Roman unavailable; using metrically compatible Liberation Serif.')
print('Figure font:',SERIF)
P=Path(__file__).resolve().parents[1]; D=P/'plot_data'; F=P/'figures'
mpl.rcParams.update({'font.family':SERIF,'mathtext.fontset':'custom','mathtext.rm':SERIF,'mathtext.it':SERIF+':italic','mathtext.bf':SERIF+':bold','mathtext.cal':SERIF,'mathtext.sf':SERIF,'mathtext.tt':SERIF,'mathtext.fallback':'stix','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'semibold','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':600})
ink='#263b49'; dark='#455863'; green='#347A69'; blue='#537EAA'; ochre='#BB9259'; gray='#8A949E'
pal={'Base':gray,'Fixed CNS':'#707d83','Random':'#a1aeba','Shuffled':'#bdc8cf','AtomRef':'#8c7b91','GC-CNS':green,'RMS-CNS':blue,'DBCS':ochre}
order=list(pal); order=['Base','Fixed CNS','Random','Shuffled','AtomRef','DBCS','RMS-CNS','GC-CNS']
dslist=['JARVIS-DFT','MP2018']
point=pd.read_csv(D/'formation_and_contrasts_seeds.csv'); hp=pd.read_csv(D/'full_pool_hull_seeds.csv')
pair=pd.read_csv(D/'formation_paired.csv'); hullpair=pd.read_csv(D/'hull_paired.csv')
def panel(ax,l):
    ax.text(-.12,1.07,l,transform=ax.transAxes,fontsize=12,fontweight='bold',color=ink,va='top')
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),facecolor='white',bbox_inches='tight',pad_inches=.045)
    fig.savefig(F/(name+'.png'),facecolor='white',bbox_inches='tight',pad_inches=.045,dpi=600)
    plt.close(fig)
def box(ax,xy,w,h,txt,face,edge,fs=9,color=ink):
    p=FancyBboxPatch(xy,w,h,boxstyle='round,pad=0.015,rounding_size=.035',lw=1,edgecolor=edge,facecolor=face)
    ax.add_patch(p); ax.text(xy[0]+w/2,xy[1]+h/2,txt,ha='center',va='center',fontsize=fs,color=color,linespacing=1.4)
def arrow(ax,a,b,c=dark,style='-|>',lw=1.3,ls='-'):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=9,color=c,lw=lw,linestyle=ls))
def crystal(ax,raw,center,w,h):
    z=json.load(open(D/f'crystal_{raw}.json')); cell=np.array(z['lattice_mat']); points=np.array(z['coords'])
    if not z['cartesian']: points=points@cell
    # Orthographic projection: consistent rotation for the actual archived cell.
    ang=np.radians(27); elev=np.radians(22)
    rot=np.array([[np.cos(ang),-np.sin(ang),0],[np.sin(ang),np.cos(ang),0],[0,0,1]])@np.array([[1,0,0],[0,np.cos(elev),-np.sin(elev)],[0,np.sin(elev),np.cos(elev)]])
    verts=np.array(list(product([0,1],repeat=3)))@cell; vp=verts@rot; pp=points@rot
    mn=np.minimum(vp[:,:2].min(0),pp[:,:2].min(0)); mx=np.maximum(vp[:,:2].max(0),pp[:,:2].max(0)); s=min(w/(mx[0]-mn[0]),h/(mx[1]-mn[1]))
    v=(vp[:,:2]-(mx+mn)/2)*s+center; q=(pp[:,:2]-(mx+mn)/2)*s+center
    for i in range(8):
        for j in range(i+1,8):
            if bin(i^j).count('1')==1: ax.plot([v[i,0],v[j,0]],[v[i,1],v[j,1]],color='#9fb6c2',lw=.75,zorder=1)
    atomcol={'O':'#c56d61','Si':'#7196ab','V':'#bfa164','F':'#80ab8d'}
    for i in np.argsort(pp[:,2]):
        ax.scatter(*q[i],s=17 if z['elements'][i]=='O' else 25,c=atomcol.get(z['elements'][i],gray),edgecolors='white',lw=.5,zorder=3)
# Figure 1: explicitly show DFT labels, exact numerical operator and joint objective.
fig=plt.figure(figsize=(7.25,4.35)); ax=fig.add_axes([.02,.025,.96,.95]);ax.set(xlim=(0,10),ylim=(0,6));ax.axis('off')
ax.text(.12,5.76,'a',weight='bold',size=13,color=ink);ax.text(.45,5.76,'Stoichiometric information in formation-energy learning',weight='bold',size=11,color=ink)
# Real archived crystals: labels show compositions, not hypothetical energies.
for j,(raw,label) in enumerate([(12422,'SiO$_2$'),(33793,'SiO$_2$'),(221,'VOF$_3$')]):
    x=.52+j*.68
    crystal(ax,raw,(x,4.62),.57,.93); ax.text(x,3.98,label,ha='center',size=8,color=ink)
ax.text(1.20,5.35,'Crystal batch',ha='center',weight='bold',size=10,color=ink)
box(ax,(2.40,4.38),1.26,.75,'Crystal GNN\n$\\hat y=f_\\theta(X)$','#e8f0f5','#a3bdcc',fs=9)
box(ax,(4.20,4.38),1.48,.75,'Residual\n$e=\\hat y-y$','#f0f3f5','#a7b8c2',fs=9)
ax.text(4.94,5.53,'DFT labels $y$',ha='center',size=9,color=ink)
arrow(ax,(4.94,5.43),(4.94,5.15),dark)
box(ax,(6.15,4.38),1.55,.75,'Base loss\n$\\mathcal{L}_{\\mathrm{base}}$','#e8f0f5','#a3bdcc',fs=9)
box(ax,(2.40,2.95),1.26,.85,'Atomic\nfractions $C$','#e6f0ea','#9ebdb0',fs=9)
box(ax,(4.20,2.95),1.48,.85,'Balanced residual\n$P_re$ or $D_be$','#e6f0ea','#9ebdb0',fs=8.5)
box(ax,(6.15,2.95),1.55,.85,'Auxiliary loss\n$\\lambda_X\\Phi_X(e,C)$','#e6f0ea','#9ebdb0',fs=8.7)
box(ax,(8.38,3.60),1.44,.91,'Joint objective\n$\\mathcal{L}$','#f4eddd','#cbb78e',fs=9)
arrow(ax,(2.02,4.75),(2.38,4.75));arrow(ax,(3.67,4.75),(4.18,4.75));arrow(ax,(5.70,4.75),(6.13,4.75))
arrow(ax,(1.2,3.85),(2.38,3.40),green);arrow(ax,(3.68,3.38),(4.18,3.38),green);arrow(ax,(4.94,4.36),(4.94,3.82),green)
arrow(ax,(5.70,3.38),(6.13,3.38),green);arrow(ax,(7.72,4.76),(8.36,4.24));arrow(ax,(7.72,3.38),(8.36,3.83),green)
ax.text(5.15,2.63,'Training only: $C$ defines balanced residuals; no extra reaction labels',ha='center',size=9,color=green)
ax.plot([.12,9.88],[2.34,2.34],color='#c6d1d6',lw=.8)
ax.text(.12,2.08,'b',weight='bold',size=13,color=ink);ax.text(.45,2.08,'A chemically balanced contrast',size=10,weight='bold',color=ink)
crystal(ax,12422,(.80,1.22),.77,.90);crystal(ax,33793,(1.94,1.22),.77,.90)
ax.text(.80,.58,'SiO$_2$ (i)',ha='center',size=8.5);ax.text(1.94,.58,'SiO$_2$ (j)',ha='center',size=8.5)
ax.text(3.15,1.25,'$c_i=c_j$\n$e_i-e_j$\nReference shift cancels',ha='center',va='center',color=green,size=9)
ax.plot([4.28,4.28],[.30,2.15],color='#c6d1d6',lw=.8)
ax.text(4.48,2.08,'c',weight='bold',size=13,color=ink);ax.text(4.79,2.08,'Reference-state gradient calibration',size=10,weight='bold',color=ink)
box(ax,(4.48,1.03),1.69,.70,'Fixed models\n+ training batches','#f0f3f5','#a7b8c2',fs=8.3)
box(ax,(6.49,1.03),1.36,.70,'Gradient RMS\n$G_X$','#e6f0ea','#9ebdb0',fs=8.6)
box(ax,(8.17,1.03),1.68,.70,'Calibrated weight\n$\\lambda_X$','#f4eddd','#cbb78e',fs=8.5)
arrow(ax,(6.18,1.38),(6.47,1.38));arrow(ax,(7.86,1.38),(8.15,1.38))
ax.text(7.15,.76,r'AtomNet: $\lambda_XG_X=0.5G_R$',ha='center',size=8.5,color=ink)
ax.text(7.15,.41,r'ALIGNN: $\lambda_XG_X=0.25G_{\mathrm{MSE}}$',ha='center',size=8.5,color=ink)
save(fig,'Fig1_framework')
# TOC: a compact, original visual; preserve ACS final physical size.
tf=plt.figure(figsize=(3.25,1.75)); a=tf.add_axes([.035,.045,.93,.91]);a.set(xlim=(0,10),ylim=(0,5));a.axis('off')
crystal(a,12422,(.83,3.40),1.2,1.48);crystal(a,33793,(2.20,3.40),1.2,1.48)
a.text(1.52,2.29,'Crystal energies',ha='center',size=8,weight='bold',color=ink)
arrow(a,(2.87,3.4),(3.39,3.4),green,lw=1.4)
# graphical analogy to orthogonal residual component
a.add_patch(FancyBboxPatch((3.40,2.62),2.7,1.55,boxstyle='round,pad=.04,rounding_size=.1',facecolor='#e6f0ea',edgecolor='#9ebdb0',lw=.8))
a.plot([3.64,5.86],[2.96,2.96],color=green,lw=.8)
a.plot([5.56,5.56],[2.96,3.87],color=blue,ls='--',lw=.8)
arrow(a,(3.88,2.96),(5.56,3.87),blue,lw=1.2)
arrow(a,(3.88,2.96),(5.56,2.96),green,lw=1.6)
a.text(4.95,3.77,'$e$',ha='center',va='bottom',size=7.8,color=blue);a.text(4.76,3.04,'$P_re$',ha='center',va='bottom',size=7.2,color=green)
a.text(4.77,2.22,'Stoichiometric\nnull space',ha='center',va='top',fontsize=7.6,weight='bold',color=ink)
arrow(a,(6.18,3.4),(6.76,3.4),green,lw=1.4)
box(a,(6.83,2.63),2.93,1.51,'Auxiliary loss\n$P_re$','#e8f0f5','#a3bdcc',fs=8.7)
a.text(8.29,2.22,'Training only',ha='center',va='top',size=7.7,weight='bold',color=ink)
a.plot([.12,9.88],[1.13,1.13],color='#a7b8c2',lw=.7)
for x,txt in [(1.75,'Formation energy'),(5.0,'Balanced differences'),(8.25,'Convex-hull distance')]:
    a.text(x,.57,txt,ha='center',va='center',size=7.5,color=ink)
tf.savefig(F/'TOC_graphic.pdf',facecolor='white');tf.savefig(F/'TOC_graphic.png',dpi=600,facecolor='white');plt.close(tf)
# Figure 2 parity + dot distribution. Use all rows, log color scale with shared count scale.
pred=pd.read_csv(D/'figure2_parity_seed204.csv.gz'); fig,ax=plt.subplots(2,2,figsize=(7.15,6.0),gridspec_kw={'height_ratios':[1,1.02]})
fig.subplots_adjust(wspace=.38,hspace=.53,left=.13,right=.96,bottom=.10,top=.92)
for j,ds in enumerate(dslist):
    a=ax[0,j];p=pred[pred.dataset==ds]
    minval=min(p.y_true.min(),p.y_pred.min());maxval=max(p.y_true.max(),p.y_pred.max())
    pad=.04*(maxval-minval);lo=minval-pad;hi=maxval+pad
    h=a.hexbin(p.y_true,p.y_pred,gridsize=64,mincnt=1,cmap=LinearSegmentedColormap.from_list('density',['#dce7e8',green,'#183b52']),norm=LogNorm(),linewidths=.15,extent=(lo,hi,lo,hi))
    a.plot([lo,hi],[lo,hi],ls='--',lw=.8,color='#7d8b92');a.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='DFT (eV/atom)',ylabel='Predicted (eV/atom)',title=ds)
    a.set_aspect('equal',adjustable='box'); cb=fig.colorbar(h,ax=a,fraction=.048,pad=.035);cb.set_label('Count / hexagon',fontsize=7);cb.ax.tick_params(labelsize=7)
    a.text(.04,.96,f'GC-CNS · seed 204\n$n$ = {len(p):,}',transform=a.transAxes,va='top',fontsize=8,color=ink,bbox={'fc':'white','ec':'none','alpha':.85,'pad':2})
    panel(a,['a','b'][j])
    a=ax[1,j];z=point[point.dataset==ds];ms=[m for m in order if m in set(z.method)][::-1]
    for i,m in enumerate(ms):
        v=z.loc[z.method==m,'formation_mae'].values*1000
        a.scatter(v,i+np.linspace(-.16,.16,len(v)),s=18,alpha=.8,c=pal[m],edgecolors='white',lw=.4,zorder=3)
        a.errorbar(v.mean(),i,xerr=v.std(ddof=1),fmt='D',markersize=5,color=pal[m],mec=ink if m in ['GC-CNS','RMS-CNS','DBCS'] else pal[m],mew=.45,capsize=2.4,lw=1.2,zorder=4)
    a.set(yticks=np.arange(len(ms)),yticklabels=ms,xlabel='Formation energy MAE (meV/atom)',title='Across training seeds')
    a.grid(axis='x',color='#d9e0e4',lw=.6); a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0);panel(a,['c','d'][j])
    if j==1:a.legend(handles=[Line2D([0],[0],marker='o',color=gray,lw=0,label='Seed'),Line2D([0],[0],marker='D',color=ink,label='Mean ± SD',lw=1)],loc='lower right',bbox_to_anchor=(1.0,-.34),frameon=False,ncol=2,fontsize=7)
save(fig,'Fig2_formation')
# Figure 3: identical composition, C=ones, residual plane basis, exact losses
fig=plt.figure(figsize=(7.15,5.1)); gs=fig.add_gridspec(2,3,height_ratios=[1.15,1],hspace=.56,wspace=.34,left=.11,right=.97,top=.92,bottom=.12)
u=np.array([1,-1,0])/np.sqrt(2);v=np.array([1,1,-2])/np.sqrt(6)
gx=np.linspace(-3.4,3.4,501);xx,yy=np.meshgrid(gx,gx);e=xx[...,None]*u+yy[...,None]*v
Db=np.array([[-1,1,0],[-1,0,1]])/2
L=[np.abs(e).mean(-1),np.sqrt((e*e).mean(-1)),np.abs(e@Db.T).mean(-1)]
# Equal absolute loss levels in a common orthonormal residual-plane coordinate system.
for j,(name,col,arr) in enumerate(zip(['Projected L1 (GC-CNS)','Projected RMS (RMS-CNS)','Direct contrasts (DBCS)'],[green,blue,ochre],L)):
    a=fig.add_subplot(gs[0,j]);a.contourf(xx,yy,arr,levels=[0,1],colors=[col],alpha=.075); a.contour(xx,yy,arr,levels=[.25,.5,.75,1],colors=col,linewidths=[.75,.9,1.1,1.65]);a.axhline(0,color='#ccd5da',lw=.7);a.axvline(0,color='#ccd5da',lw=.7)
    a.scatter([0],[0],s=10,color=ink);a.set(aspect='equal',xlim=(-3.4,3.4),ylim=(-3.4,3.4),xticks=[-3,0,3],yticks=[-3,0,3],xlabel='$u^T e$',title=name)
    a.set_ylabel('$v^T e$' if not j else '')
    a.set_title(name,fontsize=9.2,weight='bold')
    a.text(-.23,1.13,'abc'[j],transform=a.transAxes,fontsize=12,fontweight='bold',color=ink)
a=fig.add_subplot(gs[1,:]); rows=[]
for ds in dslist:
    for ca,co in [('GC-CNS','Random'),('GC-CNS','Shuffled'),('GC-CNS','DBCS'),('RMS-CNS','DBCS')]:
        r=pair.query("dataset==@ds and metric=='formation_mae' and candidate==@ca and comparison==@co").iloc[0]; rows.append((ds,ca,co,r))
ys=[8,7,6,5,3.6,2.6,1.6,.6]
for y,(ds,ca,co,r) in zip(ys,rows):
    a.errorbar(r.gain,y,xerr=[[r.gain-r.low],[r.high-r.gain]],fmt='o',color=pal[ca],markersize=4.8,capsize=2.8,lw=1.2)
a.axvline(0,ls='--',color=gray,lw=.85);a.set(yticks=ys,yticklabels=[f'{ds}  |  {ca} vs {co}' for ds,ca,co,_ in rows],xlabel='MAE reduction (meV/atom)  ·  positive favors first method',ylim=(-.1,8.7))
a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0);a.grid(axis='x',lw=.5,color='#dce3e6');panel(a,'d')
save(fig,'Fig3_objectives')
# Figure 4: heatmaps actual relative improvements plus exact dimensional diagnostic and rank reversal
fig=plt.figure(figsize=(7.25,5.35));gs=fig.add_gridspec(2,2,height_ratios=[1.16,.85],wspace=.35,hspace=.48,left=.15,right=.93,bottom=.10,top=.94)
metrics=['formation_mae','relative_mae','fixed_balance_mae']
for j,ds in enumerate(dslist):
    a=fig.add_subplot(gs[0,j]); z=point[point.dataset==ds].groupby('method')[metrics].mean(); ms=[m for m in order if m in z.index and m!='Base']; g=100*(z.loc['Base']-z.loc[ms])/z.loc['Base']
    im=a.imshow(g,aspect='auto',cmap=LinearSegmentedColormap.from_list('gain',['#ab6d48','#f6f5ef','#337f70']),norm=TwoSlopeNorm(vmin=-6,vcenter=0,vmax=12))
    for i,m in enumerate(ms):
        for k,met in enumerate(metrics):
            val=g.loc[m,met];a.text(k,i,f'{val:.1f}',ha='center',va='center',fontsize=8,color='white' if val>8 or val<-4 else ink)
    a.set(xticks=range(3),xticklabels=['Formation','Same\ncomposition','Fixed\nbalanced'],yticks=range(len(ms)),yticklabels=ms,title=ds);a.tick_params(length=0);panel(a,'ab'[j])
    for s in a.spines.values():s.set_visible(False)
    cb=fig.colorbar(im,ax=a,orientation='horizontal',fraction=.065,pad=.23);cb.set_label('MAE reduction vs Base (%)',fontsize=7.5);cb.ax.tick_params(labelsize=7)
a=fig.add_subplot(gs[1,0]); exact=[(2380,3102),(3492,3345)]
for i,(obs,unobs) in enumerate(exact):
    N=obs+unobs;f=obs/N
    a.barh(i,f,color=blue,height=.4);a.barh(i,1-f,left=f,color='#d9e1e3',height=.4)
    a.text(f/2,i,f'{obs:,}',va='center',ha='center',color='white',fontsize=9)
    a.text(f+(1-f)/2,i,f'{unobs:,}',va='center',ha='center',color=ink,fontsize=9)
a.set(yticks=[0,1],yticklabels=dslist,xlim=(0,1),xticks=[0,.5,1],xticklabels=['0','50','100'],xlabel='Null-space dimensions (%)',title='Coverage of fixed contrasts');a.invert_yaxis();a.spines[['left','bottom']].set_visible(False);a.tick_params(length=0)
a.legend(handles=[Line2D([0],[0],lw=6,color=blue,label='Observable'),Line2D([0],[0],lw=6,color='#d9e1e3',label='Unobservable')],loc='upper center',bbox_to_anchor=(.5,-.25),frameon=False,ncol=2,fontsize=7);panel(a,'c')
a=fig.add_subplot(gs[1,1]);p=pd.read_csv(D/'historical_projection.csv')
j=point.query("dataset=='JARVIS-DFT'").groupby('method').fixed_balance_rmse.mean()*1000
for m,id in [('GC-CNS','F3'),('RMS-CNS','N1')]:
    m1=p.query("dataset=='JARVIS' and architecture=='AtomNet' and role=='best' and id==@id").crse_RMS_eV_atom.mean()*1000
    vals=[m1,j[m]];a.plot([0,1],vals,'o-',lw=1.7,color=pal[m],label=m,zorder=3)
    for x,vv in enumerate(vals):a.annotate(f'{vv:.2f}',(x,vv),xytext=(7 if x else -7,5 if (m=='GC-CNS' and x==1) or (m=='RMS-CNS' and x==0) else -10),textcoords='offset points',fontsize=7.5,color=pal[m],ha='left' if x else 'right')
a.set(xticks=[0,1],xticklabels=['Projected','Fixed balanced'],xlim=(-.37,1.37),ylim=(51,64.5),ylabel='RMSE (meV/atom)',title='Error ordering: JARVIS-DFT');a.grid(axis='y',lw=.5,color='#dce3e6');a.legend(frameon=False,fontsize=7,loc='upper left');panel(a,'d')
save(fig,'Fig4_chemical_errors')
# Figure 5: actual stored hull points, not continuous reconstruction; exact frozen target membership.
fig,ax=plt.subplots(2,2,figsize=(7.15,5.45));fig.subplots_adjust(wspace=.36,hspace=.53,left=.14,right=.97,top=.93,bottom=.11)
a=ax[0,0]; c=pd.read_csv(D/'silicon_oxygen_candidates.csv'); z=pd.read_csv(D/'silicon_oxygen_saved_targets.csv').merge(c[['raw_index','fraction_2']],on='raw_index',validate='one_to_one')
for spl,col in [('train','#b9c5ca'),('validation','#bca98c'),('test',blue)]:
    q=c[c.split==spl];a.scatter(q.fraction_2,q.dft_eV_atom,c=col,s=13 if spl!='test' else 24,alpha=.8,label=spl,edgecolors='none')
a.scatter(z.fraction_2,z.hull_eV_atom,facecolor='none',edgecolor=green,s=65,marker='D',lw=1.1,label='Saved DFT hull')
for _,r in z.iterrows():a.plot([r.fraction_2,r.fraction_2],[r.hull_eV_atom,r.formation_eV_atom],color=green,alpha=.38,lw=.8,zorder=0)
a.set(xlabel='Si atomic fraction',ylabel='Formation energy (eV/atom)',title='O–Si candidate phases');a.legend(frameon=False,fontsize=7,loc='lower right');panel(a,'a')
a=ax[0,1]; cover=pd.read_csv(D/'pool_coverage.csv').query("scope=='multinary'"); names=['Test','Test + Validation','Test + Train','Test + Train + Validation']
for ds,col,marker in [(dslist[0],green,'o'),(dslist[1],blue,'s')]:
    q=cover[cover.dataset==ds].set_index('pool').loc[names];percent=100*q.endpoint_complete/q.targets
    a.plot(np.arange(4),percent,marker=marker,color=col,ls='none',markersize=6,label=ds)
    for i,y in enumerate(percent):a.annotate(f'{y:.0f}%',(i,y),xytext=(0,7 if ds==dslist[0] else -12),textcoords='offset points',ha='center',fontsize=7,color=col)
a.set(xlim=(-.2,3.2),ylim=(-8,110),xticks=range(4),xticklabels=['T','T + V','T + R','T + R + V'],ylabel='Endpoint-complete targets (%)',title='Candidate-space coverage');a.legend(frameon=False,loc='lower right',fontsize=7);a.grid(axis='y',color='#dce3e6',lw=.5);panel(a,'b')
for j,ds in enumerate(dslist):
    a=ax[1,j];z=hp[hp.dataset==ds];ms=[m for m in order if m in set(z.method)][::-1]
    for i,m in enumerate(ms):
        v=z.loc[z.method==m,'mae_meV_atom'].values
        a.scatter(v,i+np.linspace(-.14,.14,len(v)),s=17,c=pal[m],edgecolor='white',lw=.45)
        a.errorbar(v.mean(),i,xerr=v.std(ddof=1),fmt='D',ms=4.8,capsize=2.5,color=pal[m],lw=1.2,mew=.5,mec=ink if m in ['GC-CNS','RMS-CNS','DBCS'] else pal[m])
    a.set(yticks=range(len(ms)),yticklabels=ms,title=ds,xlabel='Above-hull energy MAE (meV/atom)')
    a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0);a.grid(axis='x',lw=.5,color='#dce3e6');panel(a,'cd'[j])
save(fig,'Fig5_thermodynamic')
print('Created figures and separate TOC artwork.')
