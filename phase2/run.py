import numpy as np,pandas as pd,torch
from torch import nn
from scipy.interpolate import CubicSpline,PchipInterpolator
from pathlib import Path
P=Path(__file__).parent; torch.set_num_threads(1)
Y=np.load(P.parent/'pmut_project/predictions.npz',allow_pickle=True)['Y']; N=Y.shape[-2]; t=np.linspace(-1,1,N); H=32
coords=torch.cartesian_prod(torch.arange(4.),torch.arange(4.),torch.arange(2.)); D=torch.cdist(coords,coords); D/=D.max(); off=1-torch.eye(H)
class Net(nn.Module):
 def __init__(self):
  super().__init__(); self.r=nn.RNN(10,H,batch_first=True); self.o=nn.Linear(H,2); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)
 def forward(self,x): return self.o(self.r(x)[0])
 def reg(self,kind):
  w=self.r.weight_hh_l0.abs()*off
  if kind=='RNN':return w.sum()*0
  if kind=='L1':return w.mean()
  s=w.sum(1).clamp_min(1e-6).rsqrt(); c=torch.matrix_exp(s[:,None]*w*s[None,:]); return (w*D/(c+1e-6)).mean()
def make(vs,scale):
 xs=[];ys=[];bs=[];meta=[]
 for b in range(4):
  for v in vs:
   for r in range(3):
    y=Y[b,v-1,r]/scale[b]
    for n in [8,16,32,64]:
     ix=np.round(np.linspace(0,N-1,n)).astype(int);mask=np.zeros(N);mask[ix]=1
     lin=np.stack([np.interp(t,t[ix],y[ix,j]) for j in range(2)],-1);cub=CubicSpline(t[ix],y[ix])(t);pch=PchipInterpolator(t[ix],y[ix])(t)
     xs.append(np.column_stack([t,np.full(N,v/10),np.tile(np.eye(4)[b],(N,1)),lin,mask,np.full(N,n/N)]));ys.append(y);bs.append([lin,cub,pch]);meta.append([b,v,r,n])
 return torch.tensor(np.array(xs),dtype=torch.float32),torch.tensor(np.array(ys),dtype=torch.float32),np.array(bs),np.array(meta)
rows=[]
for fold,te,va in [(0,[3,9],[6]),(1,[2,8],[5])]:
 tr=[v for v in range(1,11) if v not in te+va];scale=np.sqrt(np.mean(Y[:,np.array(tr)-1]**2,axis=(1,2,3,4)));x,y,_,_=make(tr,scale);xv,yv,_,_=make(va,scale);xt,yt,bt,meta=make(te,scale);truth=yt.numpy();missing=xt[:,:,8].numpy()==0
 def record(name,p,seed=-1,lam=0,w=None,frac=0):
  e=np.sqrt(np.sum((p-truth)**2*missing[:,:,None],axis=(1,2))/np.sum(truth**2*missing[:,:,None],axis=(1,2)));cost=float((w.abs()*D).sum()/w.abs().sum()) if w is not None else np.nan
  for m,z in zip(meta,e):rows.append([fold,name,seed,lam,*m,frac,z,cost])
 for i,k in enumerate(['Linear','Cubic','PCHIP']):record(k,bt[:,i])
 for seed in range(2):
  for kind,lam in [('RNN',0),('L1',.01),('spatial',.03)]:
   torch.manual_seed(seed);net=Net();opt=torch.optim.Adam(net.parameters(),lr=.003);best=1e9
   for ep in range(15):
    for idx in torch.randperm(len(x)).split(64):
     xx=x[idx];yy=y[idx];mask=1-xx[:,:,8:9];loss=((net(xx)+xx[:,:,6:8]-yy).square()*mask).mean()+lam*net.reg(kind);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
    with torch.no_grad():ev=((net(xv)+xv[:,:,6:8]-yv).square()*(1-xv[:,:,8:9])).mean().item()
    if ev<best:best=ev;state={k:v.clone() for k,v in net.state_dict().items()}
   net.load_state_dict(state);torch.save(state,P/f'{fold}_{seed}_{kind}.pt')
   with torch.no_grad():
    w=net.r.weight_hh_l0.clone()
    for frac in [0,.25,.5,.75,.9]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;net.r.weight_hh_l0.copy_(ww);record(kind,(net(xt)+xt[:,:,6:8]).numpy(),seed,lam,ww,frac)
   pd.DataFrame(rows,columns=['fold','model','seed','lambda','band','voltage','repeat','samples','pruned','nrmse','distance']).to_csv(P/'metrics.csv',index=False);print(fold,seed,kind,best,flush=True)
