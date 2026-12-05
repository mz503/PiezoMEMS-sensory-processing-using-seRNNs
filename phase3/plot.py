import pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).parent; d=pd.read_csv(p/'audit.csv'); plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(6,3.5)); tab=d.pivot_table(index='model',columns='samples',values='nrmse')*100
for k in ['Linear','Cubic','PCHIP','RNN','L1','spatial','Residual MLP','Calibrated template']:
 ax.plot(tab.columns,tab.loc[k],marker='o',label=k)
ax.set(xlabel='Observed frequency samples (of 128)',ylabel='Missing-point NRMSE (%)',yscale='log',xticks=[8,16,32,64]); ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(p/'reconstruction.png');fig.savefig(p/'reconstruction.svg');plt.close(fig)
fig,ax=plt.subplots(figsize=(5,3.3)); m=d.groupby('model').nrmse.mean()*100; names=['RNN','L1','spatial']; import numpy as np
x=np.arange(3);ax.bar(x-.18,[m[k] for k in names],.36,label='Original');ax.bar(x+.18,[m[k+' zero recurrence'] for k in names],.36,label='Zero recurrence');ax.set(xticks=x,xticklabels=['RNN','L1-RNN','Spatial RNN'],ylabel='Missing-point NRMSE (%)');ax.legend();fig.tight_layout();fig.savefig(p/'ablation.png');fig.savefig(p/'ablation.svg')
