"""Synthetic baseband FIR emulation from measured complex frequency samples; not measured time-domain data."""
import numpy as np,pandas as pd,torch
from torch import nn
from pathlib import Path
from scipy.signal import lfilter
P=Path(__file__).parent; torch.set_num_threads(1)
a=np.load(P.parent/'pmut_project/predictions.npz'); Y=a['Y']; F=a['F']; H=32; K=16; T=96
coords=torch.cartesian_prod(torch.arange(4.),torch.arange(4.),torch.arange(2.)); D=torch.cdist(coords,coords); D/=D.max(); off=1-torch.eye(H)
# Each measured band is independently represented by a complex FIR, on a normalized baseband grid.
# IFFT of 16 uniformly spaced samples, followed by circular delay of 8 samples.
z=Y[...,0]+1j*Y[...,1]; ix=np.round(np.linspace(0,127,K)).astype(int); filters=np.roll(np.fft.ifft(np.fft.ifftshift(z[...,ix],axes=-1),axis=-1),K//2,axis=-1)
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.r=nn.RNN(8,H,batch_first=True); self.o=nn.Linear(H,8)
 def forward(self,x):return self.o(self.r(x)[0])
 def reg(self,k):
  w=self.r.weight_hh_l0.abs()*off
  if k=='RNN':return w.sum()*0
  if k=='L1':return w.mean()
  if k=='Distance':return (w*D).mean()
  s=w.sum(1).clamp_min(1e-6).rsqrt(); c=torch.matrix_exp(s[:,None]*w*s[None,:]);return (w*D/(c+1e-6)).mean()
def make(vs,seed,n,scale):
 rng=np.random.default_rng(seed); xx=[]; yy=[]
 for v in vs:
  for r in range(3):
   for j in range(n):
    x=(rng.normal(size=(T,4))+1j*rng.normal(size=(T,4)))*.3; y=np.stack([lfilter(filters[b,v-1,r]/scale[b]/v,[1],x[:,b]) for b in range(4)],-1)
    xx.append(np.concatenate([x.real,x.imag],-1)); yy.append(np.concatenate([y.real,y.imag],-1))
 return torch.tensor(np.array(xx),dtype=torch.float32),torch.tensor(np.array(yy),dtype=torch.float32)
rows=pd.read_csv(P/"dynamics_metrics.csv").values.tolist() if (P/"dynamics_metrics.csv").exists() else []
for fold,te,va in [(0,[3,9],[6]),(1,[2,8],[5])]:
 tr=[v for v in range(1,11) if v not in te+va]; scale=np.sqrt(np.mean(np.abs(filters[:,np.array(tr)-1]/np.array(tr)[None,:,None,None])**2,axis=(1,2,3)))*np.sqrt(K); x,y=make(tr,100,8,scale); xv,yv=make(va,101,8,scale); xt,yt=make(te,102,16,scale)
 def rec(k,seed,lam,frac,p,w=None):
  err=(torch.sum((p[:,K:]-yt[:,K:])**2)/torch.sum(yt[:,K:]**2)).sqrt().item(); cost=float((w.abs()*D).sum()/w.abs().sum().clamp_min(1e-12)) if w is not None else np.nan; rows.append([fold,seed,k,lam,frac,err,cost]);
 # training-only average voltage-normalized FIR as strong physical reference.
 f=(filters[:,np.array(tr)-1]/np.array(tr)[None,:,None,None]).mean((1,2))/scale[:,None]; xx=xt.numpy(); c=xx[:,:,:4]+1j*xx[:,:,4:]; pred=np.stack([lfilter(f[b],[1],c[:,:,b],axis=1) for b in range(4)],-1); 
 if not any(r[0]==fold and r[2]=='FIR reference' for r in rows):rec('FIR reference',-1,0,0,torch.tensor(np.concatenate([pred.real,pred.imag],-1)))
 for seed in range(3):
  for k,lam in [('RNN',0),('L1',.003),('Distance',.003),('seRNN',.003)]:
   if any(r[0]==fold and r[1]==seed and r[2]==k and r[3]==lam for r in rows): continue
   torch.manual_seed(seed); n=Net(); opt=torch.optim.Adam(n.parameters(),lr=.003); best=1e9
   for ep in range(80):
    for i in torch.randperm(len(x)).split(48):
     loss=(n(x[i])-y[i]).square().mean()+lam*n.reg(k);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(n.parameters(),1);opt.step()
    with torch.no_grad(): ev=(n(xv)-yv).square().mean().item()
    if ev<best:best=ev;state={a:b.clone() for a,b in n.state_dict().items()}
   n.load_state_dict(state);torch.save(state,P/f'dyn_{fold}_{seed}_{k}.pt')
   with torch.no_grad():
    w=n.r.weight_hh_l0.clone()
    for frac in [0,.25,.5,.75,.9,1]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;n.r.weight_hh_l0.copy_(ww);rec(k,seed,lam,frac,n(xt),ww)
   pd.DataFrame(rows,columns=['fold','seed','model','lambda','pruned','nrmse','distance']).to_csv(P/'dynamics_metrics.csv',index=False); print(fold,seed,k,rows[-6],flush=True)
