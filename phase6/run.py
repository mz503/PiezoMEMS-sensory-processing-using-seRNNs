import numpy as np, torch, pandas as pd, zipfile, re, io
from pathlib import Path
from torch import nn
P=Path(__file__).parent; torch.set_num_threads(1)
z=zipfile.ZipFile(next(P.parent.glob('Dataset 3-*.zip'))); data={}
for name in z.namelist():
 if not name.endswith('.txt'): continue
 m=int(re.search(r'Resonant Freq (\d)',name)[1])-1; v=int(re.search(r'_(\d+)V\.txt',name)[1]); a=np.loadtxt(io.BytesIO(z.read(name)),delimiter=';',comments='%'); data[m,v]=a[:,1]
assert len(data)==50
pd.DataFrame([(m+1,v,len(a),a.mean(),a.std()) for (m,v),a in sorted(data.items())],columns=['mode','voltage','n','mean','std']).to_csv(P/'recordings.csv',index=False)
H=32; coords=torch.cartesian_prod(torch.arange(4.),torch.arange(4.),torch.arange(2.)); D=torch.cdist(coords,coords); D/=D.max(); off=1-torch.eye(H)
# Each example: two voltage-coded stimuli separated by distractors; classify whether second is higher. Both orders of each pair are equally likely.
def make(vs,n,seed,scale,segment,noise=.015,lag=0):
 rng=np.random.default_rng(seed); pairs=np.array([(a,b) for a in vs for b in vs if a!=b]); pair=pairs[rng.integers(len(pairs),size=n)]; delay=np.full(n,lag) if lag else rng.integers(2,7,size=n); T=max(10, int(delay.max())+1); x=np.zeros((n,T,7),np.float32); y=(pair[:,1]>pair[:,0]).astype('int64'); vv=rng.choice(vs,(n,T)); vv[:,0]=pair[:,0]; vv[np.arange(n),delay]=pair[:,1]; x[:,0,5]=1; x[np.arange(n),delay,6]=1
 for m in range(5):
  for v in vs:
   a=data[m,v]; lo,hi=segment; ix=vv==v; x[:,:,m][ix]=a[rng.integers(int(lo*len(a)),int(hi*len(a)),size=ix.sum())]/scale[m]
 x[:,:,:5]+=rng.normal(0,noise,(n,T,5)); return torch.tensor(x),torch.tensor(y),delay
class Net(nn.Module):
 def __init__(self): super().__init__(); self.r=nn.RNN(7,H,batch_first=True); self.o=nn.Linear(H,2)
 def forward(self,x,d): return self.o(self.r(x)[0][torch.arange(len(x)),d])
 def reg(self,k):
  w=self.r.weight_hh_l0.abs()*off
  if k=='RNN':return w.sum()*0
  if k=='L1':return w.mean()
  if k=='Distance':return (w*D).mean()
  s=w.sum(1).clamp_min(1e-6).rsqrt(); c=torch.matrix_exp(s[:,None]*w*s[None,:]);return (w*D/(c+1e-6)).mean()
rows=[]
for fold,te,va in [(0,[2,5,9],[3,7]),(1,[3,6,8],[2,9])]:
 tr=[v for v in range(1,11) if v not in te+va]; scale=np.array([max(data[m,v].mean() for v in tr) for m in range(5)])
 tests=[]
 for lag in [2,4,6,10,16,24,40]:
  for noise in [.015,.05,.15,.30]:
   x,y,d=make(te,1500,102,scale,(.7,1),noise,lag)
   for drop in [0,1,3,4] if lag==4 else [0]:
    xx=x.clone(); rng=np.random.default_rng(104); mask=np.argsort(rng.random((len(x),5)),axis=1)[:,:drop]; xx[torch.arange(len(x))[:,None],:,torch.tensor(mask)]=0
    tests.append((lag,noise,drop,xx,y,d))
 for seed in range(3):
  for k in ['RNN','L1','Distance','seRNN-inspired']:
   net=Net(); net.load_state_dict(torch.load(P.parent/'phase5'/f'{fold}_{seed}_{k}.pt',weights_only=True)); w=net.r.weight_hh_l0.detach().clone()
   with torch.no_grad():
    for frac in [0,.75,1]:
     ww=w.clone(); ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0; net.r.weight_hh_l0.copy_(ww)
     for lag,noise,drop,x,y,d in tests:
      acc=(net(x,d).argmax(1)==y).float().mean().item(); rows.append([fold,seed,k,frac,lag,noise,drop,acc])
 pd.DataFrame(rows,columns=['fold','seed','model','pruned','lag','noise','drop','accuracy']).to_csv(P/'robustness.csv',index=False)
 print('eval fold',fold,flush=True)
