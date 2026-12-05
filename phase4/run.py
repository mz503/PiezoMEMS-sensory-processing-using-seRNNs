import numpy as np, pandas as pd, torch
from torch import nn
from pathlib import Path
P=Path(__file__).parent; torch.set_num_threads(1)
a=np.load(P.parent/'pmut_project/predictions.npz'); Y=a['Y']; F=a['F']; print(Y.shape,F[:,[0,-1]],flush=True)
# Four measured bands, including one double-resonance band. Complex traces, random 24-point contiguous windows, unknown complex gain and offset removed by normalization.
H=32; coords=torch.cartesian_prod(torch.arange(4.),torch.arange(4.),torch.arange(2.)); D=torch.cdist(coords,coords); D/=D.max(); off=1-torch.eye(H)
def make(vs,seed):
 rng=np.random.default_rng(seed); xx=[]; yy=[]; meta=[]
 for b in range(4):
  for v in vs:
   for r in range(3):
    for start in range(0,105,8):
     z=Y[b,v-1,r,start:start+24]; z=z-z.mean(0); z=z/(np.sqrt(np.mean(z*z))+1e-12)
     for j in range(4):
      angle=rng.uniform(0,2*np.pi); rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]); q=z@rot + rng.normal(0,.02,z.shape)
      xx.append(q); yy.append(b); meta.append((v,r,start))
 return torch.tensor(np.array(xx),dtype=torch.float32),torch.tensor(yy),np.array(meta)
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.r=nn.RNN(2,H,batch_first=True); self.o=nn.Linear(H,4)
 def forward(self,x):return self.o(self.r(x)[0][:,-1])
 def reg(self,k):
  w=self.r.weight_hh_l0.abs()*off
  if k=='RNN':return w.sum()*0
  if k=='L1':return w.mean()
  s=w.sum(1).clamp_min(1e-6).rsqrt(); c=torch.matrix_exp(s[:,None]*w*s[None,:]);return (w*D/(c+1e-6)).mean()
rows=pd.read_csv(P/"metrics.csv").values.tolist() if (P/"metrics.csv").exists() else []
for fold,te,va in [(0,[3,9],[6]),(1,[2,8],[5])]:
 tr=[v for v in range(1,11) if v not in te+va]; x,y,_=make(tr,10); xv,yv,_=make(va,11); xt,yt,meta=make(te,12)
 # nearest normalized shape, phase-invariant complex correlation; no neural training.
 def complexify(x):return x.numpy()[...,0]+1j*x.numpy()[...,1]
 z=complexify(x)[::4]; zz=complexify(xt); scores=np.abs(zz@z.conj().T)/(np.linalg.norm(zz,axis=1)[:,None]*np.linalg.norm(z,axis=1)[None,:]); pred=y[::4].numpy()[scores.argmax(1)]; 
 if not any(r[0]==fold and r[2]=='template' for r in rows): rows.append([fold,-1,'template',0,(pred==yt.numpy()).mean(),np.nan]);
 for seed in range(3):
  for k,lam in [('RNN',0),('L1',.03),('seRNN',.03)]:
   if any(r[0]==fold and r[1]==seed and r[2]==k for r in rows): continue
   torch.manual_seed(seed); n=Net(); opt=torch.optim.Adam(n.parameters(),lr=.004); best=1e9
   for ep in range(25):
    for ix in torch.randperm(len(x)).split(256):
     loss=nn.functional.cross_entropy(n(x[ix]),y[ix])+lam*n.reg(k);opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad(): ev=nn.functional.cross_entropy(n(xv),yv).item()
    if ev<best:best=ev;state={a:b.clone() for a,b in n.state_dict().items()}
   n.load_state_dict(state); torch.save(state,P/f'{fold}_{seed}_{k}.pt')
   with torch.no_grad():
    w=n.r.weight_hh_l0.clone()
    for frac in [0,.5,.9,1]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;n.r.weight_hh_l0.copy_(ww);acc=(n(xt).argmax(1)==yt).float().mean().item();cost=(ww.abs()*D).sum()/ww.abs().sum().clamp_min(1e-12);rows.append([fold,seed,k,frac,acc,float(cost)])
   print(fold,seed,k,rows[-4:],flush=True)
   pd.DataFrame(rows,columns=['fold','seed','model','pruned','accuracy','distance']).to_csv(P/'metrics.csv',index=False)
