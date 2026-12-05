from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent; p=pd.read_csv(P/'metrics.csv'); a=pd.read_csv(P/'recordings.csv'); plt.rcParams.update({'font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
for m,g in a.groupby('mode'): plt.plot(g.voltage,g['mean']*1000,'o-',label=f'Mode {m}')
plt.xlabel('Drive voltage label (V)');plt.ylabel('Mean measured amplitude (mV)');plt.legend();plt.tight_layout()
for ext in ['png','svg']:plt.savefig(P/f'01_modal_encoding.{ext}',dpi=300)
plt.close()
for m,g in p[p.seed>=0].groupby('model'):
 s=g.groupby('pruned').accuracy.agg(['mean','std'])*100;plt.errorbar(s.index*100,s['mean'],yerr=s['std'],marker='o',capsize=3,label=m)
plt.xlabel('Recurrent weights pruned (%)');plt.ylabel('Accuracy (%)');plt.legend();plt.tight_layout()
for ext in ['png','svg']:plt.savefig(P/f'02_pruning.{ext}',dpi=300)
plt.close()
s=p[(p.seed>=0)&(p.pruned==0)].groupby('model').distance.agg(['mean','std']);plt.bar(s.index,s['mean'],yerr=s['std'],capsize=4);plt.ylabel('Weight-averaged normalized distance');plt.xticks(rotation=15);plt.tight_layout()
for ext in ['png','svg']:plt.savefig(P/f'03_spatial_cost.{ext}',dpi=300)
plt.close()
