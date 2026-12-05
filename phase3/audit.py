# Reuse Phase II definitions without running its training loop.
from pathlib import Path
exec((Path(__file__).resolve().parents[1]/'phase2/run.py').read_text().split('rows=[]')[0].replace('P=Path(__file__).parent','P=Path(__file__).resolve().parents[1]/"phase2"'))
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
out=Path(__file__).parent
rows=[]
for fold,te,va in [(0,[3,9],[6]),(1,[2,8],[5])]:
 tr=[v for v in range(1,11) if v not in te+va];scale=np.sqrt(np.mean(Y[:,np.array(tr)-1]**2,axis=(1,2,3,4)));x,y,_,_=make(tr,scale);xv,yv,_,_=make(va,scale);xt,yt,bt,meta=make(te,scale);truth=yt.numpy();missing=xt[:,:,8].numpy()==0
 def rec(name,p,seed=-1):
  e=np.sqrt(np.sum((p-truth)**2*missing[:,:,None],axis=(1,2))/np.sum(truth**2*missing[:,:,None],axis=(1,2)))
  for m,z in zip(meta,e):rows.append([fold,name,seed,*m,z])
 for i,k in enumerate(['Linear','Cubic','PCHIP']):rec(k,bt[:,i])
 template=[]; corrected=[]
 for b,v,r,n in meta:
  p=interp1d(tr,Y[b,np.array(tr)-1].mean(1),axis=0)(v)/scale[b];template.append(p)
  i=len(template)-1; ix=~missing[i]; z=p[:,0]+1j*p[:,1]; a=truth[i,:,0]+1j*truth[i,:,1]; design=np.column_stack([z[ix],np.ones(ix.sum())]); c=np.linalg.lstsq(design,a[ix],rcond=None)[0]; zz=c[0]*z+c[1];corrected.append(np.stack([zz.real,zz.imag],-1))
 rec('Voltage template',np.array(template));rec('Calibrated template',np.array(corrected))
 for seed in range(2):
  for kind in ['RNN','L1','spatial']:
   net=Net();net.load_state_dict(torch.load(P/f'{fold}_{seed}_{kind}.pt',weights_only=True));net.eval()
   with torch.no_grad():
    rec(kind,(net(xt)+xt[:,:,6:8]).numpy(),seed); net.r.weight_hh_l0.zero_();rec(kind+' zero recurrence',(net(xt)+xt[:,:,6:8]).numpy(),seed)
  torch.manual_seed(seed); net=nn.Sequential(nn.Linear(10,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,2));nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias);opt=torch.optim.Adam(net.parameters(),lr=.003);best=float('inf')
  for ep in range(15):
   for idx in torch.randperm(len(x)).split(64):
    xx=x[idx];yy=y[idx];loss=((net(xx)+xx[:,:,6:8]-yy).square()*(1-xx[:,:,8:9])).mean();opt.zero_grad();loss.backward();opt.step()
   with torch.no_grad():ev=((net(xv)+xv[:,:,6:8]-yv).square()*(1-xv[:,:,8:9])).mean().item()
   if ev<best:best=ev;state={k:v.clone() for k,v in net.state_dict().items()}
  net.load_state_dict(state);torch.save(state,out/f'mlp_{fold}_{seed}.pt');
  with torch.no_grad():rec('Residual MLP',(net(xt)+xt[:,:,6:8]).numpy(),seed)
 pd.DataFrame(rows,columns=['fold','model','seed','band','voltage','repeat','samples','nrmse']).to_csv(out/'audit.csv',index=False)
 print('fold',fold,'complete',flush=True)
