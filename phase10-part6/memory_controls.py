from pathlib import Path
P=Path(__file__).parent
exec((P/'base.py').read_text())
from sklearn.linear_model import LogisticRegression
import glob
choices=pd.read_csv(P/'validation_choices.csv'); choices.alpha=choices.alpha.map(lambda a:a if a=='L1' else str(float(a)))
rows=[]; controls=[]; baseline=[]
for fold,te,va in [(0,[1,5,10],[2,4,8]),(1,[2,6,9],[1,4,7])]:
 tr=[v for v in range(1,11) if v not in te+va]; scale=np.array([max(data[m,v].mean() for v in tr) for m in range(5)])
 x,y,d=make(tr,1600,100,scale,(0,.7)); xv,yv,dv=make(va,500,101,scale,(.7,1))
 test=[]
 for rho in [0,.8,1]:
  for noise in [.015,.3]:
   xt,yt,dt=make(te,3000,106,scale,(.7,1),0,4); rng=np.random.default_rng(704); e=rng.normal(size=xt[:,:,:5].shape); c=rng.normal(size=(*xt.shape[:2],1)); xt[:,:,:5]+=torch.tensor(noise*(np.sqrt(1-rho)*e+np.sqrt(rho)*c),dtype=torch.float32); test.append((rho,noise,xt,yt,dt))
   lr=LogisticRegression().fit(x[torch.arange(len(x)),d,:5].numpy(),y.numpy()); last=xt[:,4,:5].mean(1).numpy(); first=xt[:,0,:5].mean(1).numpy(); controls.append([fold,rho,noise,float(np.mean(lr.predict(xt[:,4,:5].numpy())==yt.numpy())),float(np.mean((last>first)==yt.numpy()))])
 probes=[]
 for lag in [4,16,40]:
  xt,yt,dt=make(te,1200,900+lag,scale,(.7,1),.015,lag);probes.append((lag,xt,yt,dt))
 for seed in range(5):
  torch.manual_seed(seed);net=Net();opt=torch.optim.Adam(net.parameters(),lr=.008);best=1e9
  for ep in range(12):
   for ix in torch.randperm(len(x)).split(256):
    loss=nn.functional.cross_entropy(net(x[ix],d[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
   with torch.no_grad(): ev=nn.functional.cross_entropy(net(xv,dv),yv).item()
   if ev<best:best=ev;state={a:b.clone() for a,b in net.state_dict().items()}
  net.load_state_dict(state);torch.save(state,P/f'{fold}_{seed}_RNN.pt')
  with torch.no_grad():
   w=net.r.weight_hh_l0.clone();cost=float((w.abs()*D).sum()/w.abs().sum());offcost=float((w.abs()*D).sum()/(w.abs()*off).sum());v=(net(xv,dv).argmax(1)==yv).float().mean().item()
   for frac in [0,.75,1]:
    ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;net.r.weight_hh_l0.copy_(ww)
    for rho,noise,xt,yt,dt in test:
     acc=(net(xt,dt).argmax(1)==yt).float().mean().item();baseline.append([fold,seed,'RNN',0,0,cost,offcost,frac,rho,noise,acc,v])
  for a,s in [('RNN',0)]+list(zip(choices.alpha,choices.strength)):
   if a=='RNN': path=P/f'{fold}_{seed}_RNN.pt'
   else:
    aa=a if a=='L1' else format(float(a),'g'); ss=format(float(s),'g');path=P/f'{fold}_{seed}_{aa}_{ss}.pt'
   net=Net();net.load_state_dict(torch.load(path,weights_only=True));w=net.r.weight_hh_l0.detach().clone()
   with torch.no_grad():
    for frac in [0,.75]:
     ww=w.clone();ww.flatten()[ww.abs().flatten().argsort()[:int(frac*H*H)]]=0;net.r.weight_hh_l0.copy_(ww)
     for lag,xt,yt,dt in probes:
      h=net.r(xt)[0];acc=(net.o(h[torch.arange(len(xt)),dt]).argmax(1)==yt).float().mean().item();target=xt[:,0,:5].mean(1).numpy();features=h[:,lag-1,:].numpy();probe=Ridge(alpha=1).fit(features[:600],target[:600]);score=r2_score(target[600:],probe.predict(features[600:]));rows.append([fold,seed,a,s,frac,lag,acc,score])
  print(fold,seed,flush=True)
pd.DataFrame(rows,columns=['fold','seed','alpha','strength','pruned','lag','accuracy','r2']).to_csv(P/'memory.csv',index=False)
pd.DataFrame(controls,columns=['fold','rho','noise','last_only','digital_comparator']).to_csv(P/'controls.csv',index=False)
pd.DataFrame(baseline,columns=['fold','seed','alpha','strength','lambda','distance','offdiag_distance','pruned','rho','noise','accuracy','val_accuracy']).to_csv(P/'rnn_baseline.csv',index=False)
