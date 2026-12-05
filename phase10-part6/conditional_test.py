from pathlib import Path
P=Path(__file__).parent
exec((P/'base.py').read_text())
from sklearn.metrics import balanced_accuracy_score
rows=[]
for fold,te,va in [(0,[1,5,10],[2,4,8]),(1,[2,6,9],[1,4,7])]:
 tr=[v for v in range(1,11) if v not in te+va]; scale=np.array([max(data[m,v].mean() for v in tr) for m in range(5)])
 tests=[]
 for lag in [4,16,40]:
  seed=106+lag; n=3000; xt,yt,dt=make(te,n,seed,scale,(.7,1),.015,lag)
  # make() first samples uniformly from all ordered unequal voltage pairs
  pairs=np.array([(a,b) for a in te for b in te if a!=b]); pair=pairs[np.random.default_rng(seed).integers(len(pairs),size=n)]; ix=pair[:,1]==sorted(te)[1]
  assert np.all((pair[:,1]>pair[:,0]).astype(int)==yt.numpy())
  tests.append((lag,xt[ix],yt[ix],dt[ix]))
 for seed in range(5):
  for a in ['RNN','L1',-1,0,.25,.5,.75,1,2,-.5,-2]:
   path=P/(f'{fold}_{seed}_RNN.pt' if a=='RNN' else f'{fold}_{seed}_{a}_1.pt');net=Net();net.load_state_dict(torch.load(path,weights_only=True));w=net.r.weight_hh_l0.detach().clone()
   with torch.no_grad():
    for frac in [0,.75,1]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;net.r.weight_hh_l0.copy_(ww)
     for lag,xt,yt,dt in tests:
      pred=net(xt,dt).argmax(1).numpy();score=balanced_accuracy_score(yt.numpy(),pred);rows.append([fold,seed,a,frac,lag,len(yt),score])
pd.DataFrame(rows,columns=['fold','seed','alpha','pruned','lag','n','balanced_accuracy']).to_csv(P/'conditional_memory.csv',index=False)
