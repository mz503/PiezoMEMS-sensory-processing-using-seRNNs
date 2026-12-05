from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt
P=Path(__file__).parent
s=pd.read_csv(P/'sweep.csv').query('noise==0.015 and rho==0'); m=pd.read_csv(P/'modes.csv').query('pruned==0.75 and noise==0.30'); c=pd.read_csv(P/'controls.csv');
def save(name):
 plt.tight_layout();plt.savefig(P/(name+'.png'),dpi=300);plt.savefig(P/(name+'.svg'));plt.close()
a=s.groupby(['strength','pruned']).accuracy.agg(['mean','std']).reset_index();plt.figure(figsize=(5,3));
for f,g in a.groupby('pruned'):plt.errorbar(range(len(g)),100*g['mean'],yerr=100*g['std'],marker='o',label=f'{f:.0%} pruned')
plt.xticks(range(5),['0','0.1','1','5','20']);plt.xlabel('Relative regularisation strength');plt.ylabel('Accuracy (%)');plt.legend(fontsize=8);save('strength_accuracy')
plt.figure(figsize=(5,3));g=s.drop_duplicates(['fold','seed','strength']).groupby('strength');
for col,label in [('distance','All weights'),('offdiag_distance','Off-diagonal only')]:
 a=g[col].agg(['mean','std']);plt.errorbar(range(len(a)),a['mean'],yerr=a['std'],marker='o',label=label)
plt.xticks(range(5),['0','0.1','1','5','20']);plt.xlabel('Relative regularisation strength');plt.ylabel('Weighted distance');plt.legend(fontsize=8);save('strength_distance')
a=m.groupby(['mode','rho']).accuracy.mean().unstack()*100;a.index=['M1','M2','M3','M4','M5','All five'];a.plot.bar(figsize=(6,3));plt.ylabel('Accuracy (%)');plt.xlabel('Input mode');plt.legend(title='Noise correlation');plt.xticks(rotation=0);save('mode_noise')
