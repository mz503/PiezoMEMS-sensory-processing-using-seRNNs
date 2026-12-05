import pandas as pd, numpy as np, matplotlib.pyplot as plt, torch
from pathlib import Path
P=Path(__file__).parent;a=pd.read_csv(P/'metrics.csv');b=pd.read_csv(P/'connectivity.csv');c=pd.read_csv(P/'memory.csv'); names=['RNN','L1','Distance','Original','Inverse']
def save(name):
 plt.tight_layout();plt.savefig(P/(name+'.png'),dpi=300);plt.savefig(P/(name+'.svg'));plt.close()
def lines(data,x,y,name,yl):
 plt.figure(figsize=(5,3.2))
 for k in names:
  g=data[data.model==k].groupby(x)[y].agg(['mean','std']);plt.errorbar(g.index,g['mean'],yerr=g['std'],marker='o',capsize=2,label=k)
 plt.xlabel(x);plt.ylabel(yl);plt.legend(fontsize=7);save(name)
lines(a.query('noise==.015 and lag==4 and rho==0'),'pruned','accuracy','pruning','Accuracy');lines(a.query('noise==.015 and pruned==.75 and rho==0'),'lag','accuracy','delay','Accuracy');lines(a.query('noise==.30 and pruned==.75 and lag==4'),'rho','accuracy','correlated_noise','Accuracy');lines(c.query('pruned==.75'),'lag','r2','hidden_memory','Held-out probe R²')
plt.figure(figsize=(5,3));g=b.groupby('model').distance.agg(['mean','std']).reindex(names);plt.bar(names,g['mean'],yerr=g['std'],capsize=3);plt.ylabel('Weighted normalised distance');save('spatial_cost')
fig,axes=plt.subplots(1,5,figsize=(10,2.5));weights=[torch.load(P/f'0_0_{k}.pt',weights_only=True)['r.weight_hh_l0'].numpy() for k in names];lim=max(np.abs(w).max() for w in weights)
for ax,k,w in zip(axes,names,weights):
 ax.imshow(w,vmin=-lim,vmax=lim,cmap='RdBu_r');ax.set_title(k);ax.set_xticks([]);ax.set_yticks([])
save('actual_weights')
