"""Merge the ten main sweep files without duplicating configurations."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent/'phase10'
files=sorted(p.glob('sweep_*.csv'))
assert len(files)==10
d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
d['alpha']=d.alpha.map(lambda a:'L1' if a=='L1' else str(float(a)))
d=d.drop_duplicates(['fold','seed','alpha','strength','pruned','rho','noise'])
assert len(d)==9000, len(d)
d.to_csv(p/'all_results.csv',index=False)
print('Merged',len(d),'evaluations')
