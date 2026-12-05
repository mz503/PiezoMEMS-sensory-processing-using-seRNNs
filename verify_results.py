"""Check archived results, not independent model reproduction."""
from pathlib import Path
import pandas as pd
import numpy as np
p=Path(__file__).resolve().parent/'phase10'
d=pd.read_csv(p/'all_results.csv'); d.alpha=d.alpha.map(lambda a:a if a=='L1' else str(float(a)))
assert len(d)==9000
assert len(d.groupby(['fold','seed','alpha','strength']))==500
assert len(list(p.glob('*.pt')))==510
q=d.query('strength==1 and pruned==0 and rho==0 and noise==0.015')
for a in ['0.5','1.0']:
 z=q[q.alpha==a]; assert len(z)==10; print(a,z[['accuracy','distance','offdiag_distance']].mean().to_dict())
q=d.query('strength==1 and pruned==0.75 and rho==0 and noise==0.015');print('Fractional pruned accuracy:',q[q.alpha=='0.5'].accuracy.mean())
m=pd.read_csv(p/'conditional_memory.csv');print('Conditional memory rows:',len(m))
print('Saved archive checks passed.')
