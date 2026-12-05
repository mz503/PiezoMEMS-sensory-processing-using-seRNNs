import zipfile,re,collections
import numpy as np,pandas as pd,torch
from torch import nn
from pathlib import Path
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent; torch.set_num_threads(1); N=128; H=32

def load(k):
 z=zipfile.ZipFile(next(P.parent.glob(f'Dataset {k}-*.zip'))); out=[]
 for name in sorted(z.namelist()):
  if not name.endswith('sample_00000.csv'): continue
  chunks=collections.defaultdict(dict)
  for line in z.read(name).decode().splitlines()[1:]:
   a=line.split(';')
   if a[3] in ['frequency','x','y','r']: chunks[int(a[0])][a[3]]=np.array(a[4:4+int(a[2])],float)
  v=10 if k==1 else int(re.search(r'_(\d+)V_',name).group(1))
  for j,c in chunks.items(): out.append((name,v,j,c))
 return out
broad=load(1); local=load(2); bands=sorted(set(round(c['frequency'][0]) for _,v,j,c in local)); print(len(broad),len(local),bands,flush=True)
F=np.empty((4,N)); Y=np.empty((4,10,3,N,2)); inventory=[]
for name,v,j,c in local:
 b=bands.index(round(c['frequency'][0])); f=c['frequency']; ix=np.argsort(f); f=f[ix]; F[b]=np.linspace(f.min(),f.max(),N); Y[b,v-1,j]=np.stack([np.interp(F[b],f,c[t][ix]) for t in ['x','y']],-1); inventory.append([name,v,j,len(f),f.min(),f.max()])
pd.DataFrame(inventory,columns=['file','voltage_label','chunk','points','f_min','f_max']).to_csv(P/'inventory.csv',index=False)
coords=torch.cartesian_prod(torch.arange(4.),torch.arange(4.),torch.arange(2.)); D=torch.cdist(coords,coords); D/=D.max(); mask=1-torch.eye(H)
class Net(nn.Module):
 def __init__(self,kind):
  super().__init__(); self.kind=kind; self.core=nn.RNN(14,H,batch_first=True) if kind!='MLP' else nn.Sequential(nn.Linear(14,H),nn.Tanh(),nn.Linear(H,H),nn.Tanh()); self.out=nn.Linear(H,2)
 def forward(self,x):
  z=self.core(x); return self.out(z if self.kind=='MLP' else z[0])
 def reg(self):
  if self.kind in ['MLP','RNN']: return torch.tensor(0.)
  w=self.core.weight_hh_l0.abs()*mask
  if self.kind=='L1': return w.mean()
  s=w.sum(1).clamp_min(1e-6).rsqrt(); C=torch.matrix_exp(s[:,None]*w*s[None,:]); return (w*D/(C+1e-6)).mean()
def features(b,v):
 t=np.linspace(-1,1,N); return np.column_stack([t,np.full(N,v/10),np.tile(np.eye(4)[b],(N,1)),*[np.sin(np.pi*k*t) for k in range(1,5)],*[np.cos(np.pi*k*t) for k in range(1,5)]])
X=np.array([[features(b,v) for v in range(1,11)] for b in range(4)],dtype='float32'); rows=[]; preds=[]; pruning=[]; weights=[]
for fold,test,val in [(0,[3,9],6),(1,[2,8],5)]:
 train=[v for v in range(1,11) if v not in test+[val]]; tr=np.array(train)-1; te=np.array(test)-1; va=val-1
 scale=np.sqrt(np.mean(Y[:,tr]**2,axis=(1,2,3,4))); yn=Y/scale[:,None,None,None,None]; ym=yn.mean(2)
 xt=torch.tensor(X[:,tr].reshape(-1,N,14)); yt=torch.tensor(ym[:,tr].reshape(-1,N,2),dtype=torch.float32); xv=torch.tensor(X[:,va]); yv=torch.tensor(ym[:,va],dtype=torch.float32); xe=torch.tensor(X[:,te].reshape(-1,N,14))
 def record(kind,seed,lam,p,w=None):
  for b in range(4):
   for i,v in enumerate(test):
    truth=Y[b,v-1]; ph=p[b,i]*scale[b]; err=np.sqrt(np.sum((truth-ph)**2)/np.sum(truth**2)); rows.append([fold,kind,seed,lam,b,v,err,float((w.abs()*D).sum()/w.abs().sum()) if w is not None else np.nan]); preds.append((fold,kind,seed,lam,b,v,ph))
 record('Interpolation',0,0,interp1d(train,ym[:,tr],axis=1)(test))
 for seed in [0,1]:
  for kind,lam in [('MLP',0),('RNN',0),('L1',.03),('seRNN',.03),('seRNN',.1)]:
   torch.manual_seed(seed); net=Net(kind); opt=torch.optim.Adam(net.parameters(),lr=.008); best=1e9
   for epoch in range(100):
    opt.zero_grad(); loss=(net(xt)-yt).square().mean()+lam*net.reg(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1); opt.step()
    if epoch%5==0 or epoch==99:
     with torch.no_grad(): e=(net(xv)-yv).square().mean().item()
     if e<best: best=e; state={k:v.detach().clone() for k,v in net.state_dict().items()}
   net.load_state_dict(state); torch.save(state,P/f'fold{fold}_{kind}_{seed}_{lam}.pt')
   with torch.no_grad():
    p=net(xe).numpy().reshape(4,2,N,2); w=net.core.weight_hh_l0.detach().clone() if kind!='MLP' else None; record(kind,seed,lam,p,w)
    if w is not None:
     weights.append((fold,kind,seed,lam,w.numpy()))
     for frac in [0,.25,.5,.75,.9]:
      ww=w.clone(); idx=ww.abs().flatten().argsort()[:int(frac*H*H)]; ww.flatten()[idx]=0; net.core.weight_hh_l0.copy_(ww); pp=net(xe).numpy().reshape(4,2,N,2); e=np.sqrt(np.sum((yn[:,te]-pp[:,:,None])**2,axis=(2,3,4))/np.sum(yn[:,te]**2,axis=(2,3,4))).mean(); pruning.append([fold,kind,seed,lam,frac,e])
   print(fold,seed,kind,lam,best,flush=True)
   pd.DataFrame(rows,columns=['fold','model','seed','lambda','band','voltage','nrmse','distance']).to_csv(P/'metrics.csv',index=False)
   pd.DataFrame(pruning,columns=['fold','model','seed','lambda','pruned','nrmse']).to_csv(P/'pruning.csv',index=False)
   np.savez_compressed(P/'predictions.npz',F=F,Y=Y,pred=np.array(preds,dtype=object),weights=np.array(weights,dtype=object),broad_f=broad[0][3]['frequency'],broad_r=np.array([c['r'] for _,_,_,c in broad]))
