from pathlib import Path
P=Path(__file__).parent
exec((P.parent/'phase7/run.py').read_text().split('for fold,te,va in')[0])
from sklearn.linear_model import LogisticRegression
rows=[]; controls=[]; modes=[]
for fold,te,va in [(0,[2,5,9],[3,7]),(1,[3,6,8],[2,9])]:
 tr=[v for v in range(1,11) if v not in te+va]; scale=np.array([max(data[m,v].mean() for v in tr) for m in range(5)])
 x,y,d=make(tr,1600,100,scale,(0,.7)); xv,yv,dv=make(va,500,101,scale,(.7,1)); tests=[]
 for rho in [0,.8,1]:
  for noise in [.015,.3]:
   xt,yt,dt=make(te,3000,106,scale,(.7,1),0,4); rng=np.random.default_rng(704); e=rng.normal(size=xt[:,:,:5].shape); c=rng.normal(size=(*xt.shape[:2],1)); xt[:,:,:5]+=torch.tensor(noise*(np.sqrt(1-rho)*e+np.sqrt(rho)*c),dtype=torch.float32); tests.append((rho,noise,xt,yt,dt))
   last=xt[:,4,:5].mean(1).numpy(); first=xt[:,0,:5].mean(1).numpy(); levels=np.array([np.mean([data[m,v].mean()/scale[m] for m in range(5)]) for v in te]); idx=np.abs(last[:,None]-levels).argmin(1); pred=idx==2
   lr=LogisticRegression().fit(x[torch.arange(len(x)),d,:5].numpy(),y.numpy()); lp=lr.predict(xt[:,4,:5].numpy()); controls.append([fold,rho,noise,float(np.mean(pred==yt.numpy())),float(np.mean(lp==yt.numpy())),float(np.mean((last>first)==yt.numpy()))])
 for seed in range(2):
  for strength in [0,.1,1,5,20]:
   torch.manual_seed(seed); net=Net(); opt=torch.optim.Adam(net.parameters(),lr=.008); best=1e9
   lam=float(strength*torch.autograd.grad(reg(net,'L1'),net.r.weight_hh_l0)[0].norm()/torch.autograd.grad(reg(net,'Original'),net.r.weight_hh_l0)[0].norm())
   for ep in range(20):
    for ix in torch.randperm(len(x)).split(256):
     loss=nn.functional.cross_entropy(net(x[ix],d[ix]),y[ix])+lam*reg(net,'Original');opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad(): ev=nn.functional.cross_entropy(net(xv,dv),yv).item()
    if ev<best:best=ev;state={a:b.clone() for a,b in net.state_dict().items()}
   net.load_state_dict(state);torch.save(state,P/f'{fold}_{seed}_{strength}.pt')
   with torch.no_grad():
    w=net.r.weight_hh_l0.clone(); cost=float((w.abs()*D).sum()/w.abs().sum()); offcost=float((w.abs()*D).sum()/(w.abs()*off).sum())
    for frac in [0,.75,1]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;net.r.weight_hh_l0.copy_(ww)
     for rho,noise,xt,yt,dt in tests:
      acc=(net(xt,dt).argmax(1)==yt).float().mean().item();rows.append([fold,seed,strength,lam,cost,offcost,frac,rho,noise,acc])
   pd.DataFrame(rows,columns=['fold','seed','strength','lambda','distance','offdiag_distance','pruned','rho','noise','accuracy']).to_csv(P/'sweep.csv',index=False)
  print(fold,seed,flush=True)
 for seed in range(2):
  paths=[P.parent/'phase6'/f'matched_{fold}_{seed}_seRNN_{m}.pt' for m in range(6)]
  if not all(p.exists() for p in paths):continue
  for m,p in enumerate(paths):
   net=Net();net.load_state_dict(torch.load(p,weights_only=True));w=net.r.weight_hh_l0.detach().clone()
   with torch.no_grad():
    for frac in [0,.75]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;net.r.weight_hh_l0.copy_(ww)
     for rho,noise,xt,yt,dt in tests:
      a=xt.clone()
      if m<5:a[:,:,:5]=0;a[:,:,m]=xt[:,:,m]
      modes.append([fold,seed,m,frac,rho,noise,float((net(a,dt).argmax(1)==yt).float().mean())])
 pd.DataFrame(modes,columns=['fold','seed','mode','pruned','rho','noise','accuracy']).to_csv(P/'modes.csv',index=False)
 pd.DataFrame(controls,columns=['fold','rho','noise','last_only_oracle','last_only_train','digital_comparator']).to_csv(P/'controls.csv',index=False)
