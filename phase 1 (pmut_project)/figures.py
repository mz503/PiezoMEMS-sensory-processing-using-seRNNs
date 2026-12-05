from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
z=np.load(P/'predictions.npz',allow_pickle=True); F=z['F']; Y=z['Y']; m=pd.read_csv(P/'metrics.csv'); q=pd.read_csv(P/'pruning.csv'); pred=z['pred']; weights=z['weights']
plt.rcParams.update({'font.size':9,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 fig.tight_layout(); fig.savefig(P/(name+'.png'),dpi=300); fig.savefig(P/(name+'.svg')); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,2.5)); r=z['broad_r']; f=z['broad_f']; ax.plot(f/1e6,r.T*1e3,alpha=.45); ax.set(xlabel='Frequency (MHz)',ylabel='Response (mV)',title='Broadband response: five repeated sweeps');save(fig,'01_broadband')
fig,axs=plt.subplots(2,2,figsize=(7,5));
for b,ax in enumerate(axs.flat):
 for v in range(10): ax.plot(F[b]/1e6,np.linalg.norm(Y[b,v].mean(0),axis=-1)*1e3,label=str(v+1))
 ax.set(xlabel='Frequency (MHz)',ylabel='Response (mV)')
axs[0,0].legend(title='Drive (V)',ncol=2,fontsize=6);save(fig,'02_targeted_sweeps')
fig,axs=plt.subplots(2,2,figsize=(7,5));
for b,ax in enumerate(axs.flat):
 ax.plot(F[b]/1e6,np.linalg.norm(Y[b,2].mean(0),axis=-1)*1e3,label='Measured',lw=2)
 for kind,lam in [('Interpolation',0),('RNN',0),('seRNN',.1)]:
  p=next(a[6] for a in pred if a[0]==0 and a[1]==kind and a[2]==0 and a[3]==lam and a[4]==b and a[5]==3);ax.plot(F[b]/1e6,np.linalg.norm(p,axis=-1)*1e3,label=kind,ls='--')
 ax.set(xlabel='Frequency (MHz)',ylabel='Response (mV)')
axs[0,0].legend(fontsize=7);save(fig,'03_holdout_predictions')
fig,axs=plt.subplots(1,3,figsize=(8,2.7)); wlist=[next(a[4] for a in weights if a[0]==0 and a[1]==k and a[2]==0 and a[3]==l) for k,l in [('RNN',0),('L1',.03),('seRNN',.1)]]; vmax=max(np.abs(w).max() for w in wlist)
for ax,w,k in zip(axs,wlist,['RNN','L1-RNN','seRNN']): im=ax.imshow(np.abs(w),vmin=0,vmax=vmax,cmap='viridis');ax.set(title=k,xlabel='Source',ylabel='Target')
fig.colorbar(im,ax=axs.tolist(),shrink=.7);fig.savefig(P/'04_weight_matrices.png',dpi=300,bbox_inches='tight');fig.savefig(P/'04_weight_matrices.svg',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3)); stats=m.groupby(['model','lambda']).nrmse.mean()*100; labels=[f'{k} {l:g}' if l else k for k,l in stats.index];ax.bar(labels,stats);ax.set_yscale('log');ax.set(ylabel='Mean NRMSE (%)',title='Held-out voltage prediction');ax.tick_params(axis='x',rotation=25);save(fig,'05_accuracy')
fig,axs=plt.subplots(1,2,figsize=(8,3));
for (k,l),g in q.groupby(['model','lambda']):
 a=g.groupby('pruned').nrmse.mean();axs[0].plot(a.index*100,a.values*100,'o-',label=f'{k} {l:g}')
axs[0].set(xlabel='Pruned recurrent weights (%)',ylabel='Mean NRMSE (%)');axs[0].legend(fontsize=7)
for (k,l),g in m.dropna(subset=['distance']).groupby(['model','lambda']):axs[1].scatter(g.distance.mean(),g.nrmse.mean()*100,label=f'{k} {l:g}')
axs[1].set(xlabel='Weighted normalised distance',ylabel='Mean NRMSE (%)');axs[1].legend(fontsize=7);save(fig,'06_pruning_tradeoff')
