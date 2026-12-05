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
for fold,te,va in [(0,[2,5,9],[3,7]),(1,[3,6,8],[2,9])]:
 tr=[v for v in range(1,11) if v not in te+va]; scale=np.array([max(data[m,v].mean() for v in tr) for m in range(5)])
 x,y,d=make(tr,1600,100,scale,(0,.7)); xv,yv,dv=make(va,500,101,scale,(.7,1))
 tests=[]
 for lag in [4,16,40]:
  for noise,rho in [(.015,0),(.30,0),(.30,.8),(.30,1)]:
   xt,yt,dt=make(te,600,102+lag,scale,(.7,1),0,lag); rng=np.random.default_rng(700+lag); e=rng.normal(size=xt[:,:,:5].shape); c=rng.normal(size=(*xt.shape[:2],1)); xt[:,:,:5]+=torch.tensor(noise*(np.sqrt(1-rho)*e+np.sqrt(rho)*c),dtype=torch.float32); tests.append((lag,noise,rho,xt,yt,dt))
 for seed in range(5):
  for k in ['RNN','L1','Distance','Original','Inverse']:
   torch.manual_seed(seed); net=Net(); opt=torch.optim.Adam(net.parameters(),lr=.008); best=1e9
   lam=0. if k=='RNN' else float(.1*torch.autograd.grad(reg(net,'L1'),net.r.weight_hh_l0)[0].norm()/torch.autograd.grad(reg(net,k),net.r.weight_hh_l0)[0].norm())
   for ep in range(20):
    for ix in torch.randperm(len(x)).split(256):
     loss=nn.functional.cross_entropy(net(x[ix],d[ix]),y[ix])+lam*reg(net,k);opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad(): ev=nn.functional.cross_entropy(net(xv,dv),yv).item()
    if ev<best:best=ev;state={a:b.clone() for a,b in net.state_dict().items()}
   net.load_state_dict(state);torch.save(state,P/f'{fold}_{seed}_{k}.pt')
   with torch.no_grad():
    w=net.r.weight_hh_l0.clone(); cost=float((w.abs()*D).sum()/w.abs().sum()); structures.append([fold,seed,k,lam,cost,float(torch.linalg.eigvals(w).abs().max()),float(w.abs().mean())])
    for frac in [0,.75,.9,1]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;net.r.weight_hh_l0.copy_(ww)
     for lag,n,rho,xt,yt,dt in tests:
      h=net.r(xt)[0]; acc=(net.o(h[torch.arange(len(xt)),dt]).argmax(1)==yt).float().mean().item(); rows.append([fold,seed,k,frac,lag,n,rho,acc])
      if n==.015 and rho==0 and frac in [0,.75]:
       target=xt[:,0,:5].mean(1).numpy(); a=h[:,lag-1,:].numpy(); probe=Ridge(alpha=1).fit(a[:300],target[:300]); probes.append([fold,seed,k,frac,lag,r2_score(target[300:],probe.predict(a[300:]))])
   pd.DataFrame(rows,columns=['fold','seed','model','pruned','lag','noise','rho','accuracy']).to_csv(P/'metrics.csv',index=False);pd.DataFrame(structures,columns=['fold','seed','model','lambda','distance','spectral_radius','mean_abs_weight']).to_csv(P/'connectivity.csv',index=False);pd.DataFrame(probes,columns=['fold','seed','model','pruned','lag','r2']).to_csv(P/'memory.csv',index=False);print(fold,seed,k,flush=True)
