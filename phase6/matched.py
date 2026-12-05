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
rows=[]
for fold,te,va in [(0,[2,5,9],[3,7]),(1,[3,6,8],[2,9])]:
 tr=[v for v in range(1,11) if v not in te+va]; scale=np.array([max(data[m,v].mean() for v in tr) for m in range(5)])
 x,y,d=make(tr,3000,100,scale,(0,.7)); xv,yv,dv=make(va,800,101,scale,(.7,1)); tests=[(lag,n,*make(te,1500,102,scale,(.7,1),n,lag)) for lag in [4,16,40] for n in [.015,.15,.30]]
 for seed in range(2):
  for k,modes in [('RNN',5),('L1',5),('Distance',5),('seRNN',5)]+[('seRNN',m) for m in range(5)]:
   torch.manual_seed(seed); net=Net(); opt=torch.optim.Adam(net.parameters(),lr=.005); best=1e9
   # Match initial gradient norm to L1 coefficient .1, not the numeric coefficient itself.
   if k=='RNN':lam=0.
   else:
    g0=torch.autograd.grad(penalty(net,'L1'),net.r.weight_hh_l0)[0].norm(); g=torch.autograd.grad(penalty(net,k),net.r.weight_hh_l0)[0].norm();lam=float(.1*g0/g)
   def masked(a):
    if modes==5:return a
    b=a.clone(); b[:,:,:5]=0; b[:,:,modes]=a[:,:,modes];return b
   xx=masked(x); vv=masked(xv)
   for ep in range(30):
    for ix in torch.randperm(len(x)).split(256):
     loss=nn.functional.cross_entropy(net(xx[ix],d[ix]),y[ix])+lam*penalty(net,k); opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():ev=nn.functional.cross_entropy(net(vv,dv),yv).item()
    if ev<best:best=ev;state={a:b.clone() for a,b in net.state_dict().items()}
   net.load_state_dict(state);torch.save(state,P/f'matched_{fold}_{seed}_{k}_{modes}.pt')
   with torch.no_grad():
    w=net.r.weight_hh_l0.clone()
    for frac in [0,.75,1]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;net.r.weight_hh_l0.copy_(ww)
     cost=float((ww.abs()*D).sum()/ww.abs().sum().clamp_min(1e-12))
     for lag,n,xt,yt,dt in tests:
      acc=(net(masked(xt),dt).argmax(1)==yt).float().mean().item();rows.append([fold,seed,k,modes,lam,frac,lag,n,acc,cost])
   pd.DataFrame(rows,columns=['fold','seed','model','mode','lambda','pruned','lag','noise','accuracy','distance']).to_csv(P/'matched.csv',index=False);print(fold,seed,k,modes,flush=True)
