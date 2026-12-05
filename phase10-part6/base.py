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
# Paper/demo uses multiplication by communicability, not inverse. PyTorch kernel transpose to Keras convention.
def penalty(net,k):
 w=net.r.weight_hh_l0.T.abs()
 if k=='L1': return w.mean()
 if k=='Distance':return (w*D).mean()
 if k=='seRNN':
  s=w.sum(1).clamp_min(1e-8).rsqrt(); c=torch.matrix_exp(s[:,None]*w*s[None,:]); return (w*D*c).mean()
 return w.sum()*0
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
rows=[]; structures=[]; probes=[]
def reg(net,k):
 w=net.r.weight_hh_l0.T.abs()
 if k=='L1':return w.mean()
 if k=='Distance':return (w*D).mean()
 if k in ['Original','Inverse']:
  s=w.sum(1).clamp_min(1e-8).rsqrt(); c=torch.matrix_exp(s[:,None]*w*s[None,:]);return (w*D*(c if k=='Original' else 1/(c+1e-6))).mean()
 return w.sum()*0
