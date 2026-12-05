from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
p=pd.read_csv(P/'all_results.csv'); p.alpha=p.alpha.map(lambda x:x if x=='L1' else str(float(x)))
b=pd.read_csv(P/'rnn_baseline.csv'); p=pd.concat([p,b],ignore_index=True)
s=pd.read_csv(P/'summary.csv');s.alpha=s.alpha.map(lambda x:x if x=='L1' else str(float(x)))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','figure.dpi':150})
order=['-2.0','-1.0','-0.5','0.0','0.25','0.5','0.75','1.0','2.0','L1']; labels=['−2','−1','−0.5','0','0.25','0.5','0.75','1','2','L1']; strengths=[.1,1,5,10,20]
def save(fig,name):
 fig.tight_layout();fig.savefig(P/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(P/(name+'.svg'),bbox_inches='tight');plt.close(fig)
for metric,name,lab in [('test_accuracy','accuracy_heatmap','Test accuracy (%)'),('offdiag_distance','distance_heatmap','Off-diagonal weighted distance')]:
 fig,ax=plt.subplots(figsize=(6.0,3.1)); mat=s.pivot(index='alpha',columns='strength',values=metric).reindex(order)[strengths].values;mat=mat*100 if metric=='test_accuracy' else mat;im=ax.imshow(mat,aspect='auto',cmap='viridis');ax.set_xticks(range(5),[str(k) for k in strengths]);ax.set_yticks(range(10),labels);ax.set_xlabel('Relative regularisation strength');ax.set_ylabel('Communicability exponent');fig.colorbar(im,ax=ax,label=lab);save(fig,name)
fig,ax=plt.subplots(figsize=(5,3.2));z=s[s.strength==1].set_index('alpha').loc[order[:-1]]; x=np.array([float(a) for a in order[:-1]]);ax.plot(x,z.distance,'o-',label='All connections');ax.plot(x,z.offdiag_distance,'s-',label='Excluding self-connections');ax.set(xlabel='Communicability exponent',ylabel='Weighted normalised distance');ax.legend(frameon=False);save(fig,'exponent_distance')
fig,ax=plt.subplots(figsize=(5.2,3.5));
for a in ['-1.0','0.0','0.25','0.5','1.0','2.0','L1']:
 z=s[s.alpha==a].sort_values('strength');ax.plot(z.offdiag_distance,100*z.val_accuracy,'o-',label=a)
ax.set(xlabel='Off-diagonal weighted distance',ylabel='Validation accuracy (%)');ax.legend(title='Exponent',ncol=2,frameon=False,fontsize=7);save(fig,'validation_tradeoff')
fig,ax=plt.subplots(figsize=(5.2,3.5));
for a in ['RNN','L1','-1.0','0.0','0.25','0.5','1.0']:
 z=p[(p.alpha==a)&(p.strength==(0 if a=='RNN' else 1))&(p.rho==0)&(p.noise==.015)].groupby('pruned').accuracy.agg(['mean','std']);ax.errorbar(z.index*100,z['mean']*100,yerr=z['std']*100,marker='o',label=a,capsize=2)
ax.set(xlabel='Recurrent weights pruned (%)',ylabel='Accuracy (%)');ax.legend(ncol=2,frameon=False,fontsize=7);save(fig,'pruning')
fig,ax=plt.subplots(figsize=(5.2,3.5));m=pd.read_csv(P/'conditional_memory.csv');m.alpha=m.alpha.map(lambda a:a if a in ['L1','RNN'] else str(float(a)))
for a in ['RNN','L1','0.25','0.5','1.0']:
 z=m[(m.alpha==a)&(m.pruned==.75)].groupby('lag').balanced_accuracy.agg(['mean','std']);ax.errorbar(z.index,z['mean']*100,yerr=z['std']*100,marker='o',label=a,capsize=2)
ax.axhline(50,ls='--',color='gray');ax.set(xlabel='Sequence delay (steps)',ylabel='Balanced accuracy (%)');ax.legend(frameon=False,fontsize=7);save(fig,'conditional_memory')
fig,ax=plt.subplots(figsize=(5.2,3.5));m=pd.read_csv(P/'memory.csv');m.alpha=m.alpha.map(lambda a:a if a in ['L1','RNN'] else str(float(a)))
for a in ['RNN','L1','0.25','0.5','1.0']:
 z=m[(m.alpha==a)&(m.pruned==.75)].groupby('lag').r2.agg(['mean','std']);ax.errorbar(z.index,z['mean'],yerr=z['std'],marker='o',label=a,capsize=2)
ax.set(xlabel='Sequence delay (steps)',ylabel='Held-out linear probe R²');ax.legend(frameon=False,fontsize=7);save(fig,'hidden_state_memory')
fig,ax=plt.subplots(figsize=(5.2,3.5));
for a in ['RNN','L1','-1.0','0.0','0.5','1.0']:
 z=p[(p.alpha==a)&(p.strength==(0 if a=='RNN' else 1))&(p.pruned==.75)&(p.noise==.3)].groupby('rho').accuracy.agg(['mean','std']);ax.errorbar(z.index,z['mean']*100,yerr=z['std']*100,marker='o',label=a,capsize=2)
ax.set(xlabel='Inter-channel noise correlation',ylabel='Accuracy (%)');ax.legend(ncol=2,frameon=False,fontsize=7);save(fig,'noise_correlation')
