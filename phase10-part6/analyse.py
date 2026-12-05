from pathlib import Path
P=Path(__file__).parent
import pandas as pd,numpy as np
p=pd.read_csv(P/'all_results.csv');p.alpha=p.alpha.map(lambda a:a if a=='L1' else str(float(a)))
q=p.query('pruned==0 and rho==0 and noise==0.015')
g=q.groupby(['alpha','strength']).agg(n=('accuracy','size'),val_accuracy=('val_accuracy','mean'),test_accuracy=('accuracy','mean'),test_sd=('accuracy','std'),distance=('distance','mean'),offdiag_distance=('offdiag_distance','mean')).reset_index();g.to_csv(P/'summary.csv',index=False)
choices=[]
for a,z in g.groupby('alpha'):
 choices.append(z[z.val_accuracy>=z.val_accuracy.max()-.01].sort_values('offdiag_distance').iloc[0])
c=pd.DataFrame(choices);c.to_csv(P/'validation_choices.csv',index=False)
global_choice=g[g.val_accuracy>=g.val_accuracy.max()-.01].sort_values('offdiag_distance').iloc[0]
print('Global validation rule:',global_choice.to_dict())
for scope,df in [('strength1',p[p.strength==1]),('selected',p.merge(c[['alpha','strength']],on=['alpha','strength']))]:
 h=df.groupby(['alpha','pruned','rho','noise']).accuracy.agg(['mean','std','count']).reset_index();h.to_csv(P/f'{scope}_robustness.csv',index=False)
 print('\n',scope);print(h.query('rho==0 and noise==0.015').pivot(index='alpha',columns='pruned',values='mean').round(4));print(h.query('pruned==0.75 and noise==0.3').pivot(index='alpha',columns='rho',values='mean').round(4))
# matched paired comparisons at strength 1, descriptive over 10 runs
z=q[q.strength==1].pivot(index=['fold','seed'],columns='alpha',values=['accuracy','distance','offdiag_distance'])
for metric in ['accuracy','distance','offdiag_distance']:
 v=z[metric]['0.5']-z[metric]['1.0'];print(metric, 'paired difference mean/SD',v.mean(),v.std(), 'fraction lower', (v<0).mean())
