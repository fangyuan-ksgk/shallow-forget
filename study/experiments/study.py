from core import *
from pathlib import Path
seeds=[41,42,43]
def old(m,s):
 m.load_state_dict(torch.load('/tmp/old%d.pt'%s,map_location='cpu',weights_only=True));return m
def kl(l,r):return (l.exp()*(l-r)).sum(-1).clamp_min(0)
def ent(l):return -(l.exp()*l).sum(-1)
def sur(l,x):return -l.gather(-1,x[:,-T:,None]).squeeze(-1)
def pre(l,x):
 return dict(nll=sur(l,x),gap=l.amax(-1)+sur(l,x),conf=l.amax(-1).exp(),entropy=ent(l),disagree=l.amax(-1).exp()-(-sur(l,x)).exp())
def save(fn,**d):np.savez_compressed(fn,**{k:(v.detach().cpu().numpy() if torch.is_tensor(v) else v) for k,v in d.items()})
@torch.no_grad()
def logp(m,x):return pred(m,x).log_softmax(-1)
def result(m,x,l):
 r=logp(m,x);return dict(kl=kl(l,r),nll=sur(r,x),entropy=ent(r),ok=r.argmax(-1)==x[:,-T:])
def pack(d):return {k+'_'+n:v for k,a in d.items() for n,v in a.items()}
def study(m,s):
 a,y,b,d=data(s);old(m,s)
 X={'a':a,'y':y,'b':b}
 P={k:logp(m,x) for k,x in X.items()}
 save(f'prior{s}',**X,**pack({k:pre(P[k],x) for k,x in X.items()}))
 first=torch.full((N,T),65,device=dev); first[P['a'].argmax(-1)!=a[:,-T:]]=0
 out={}
 @torch.no_grad()
 def cb(j,ids):
  r=logp(m,a)
  first.masked_fill_((first==65)&(r.argmax(-1)!=a[:,-T:]),j)
  if j in (1,8,16,32,48,64):
   out.update(pack({k+str(j):result(m,x,P[k]) for k,x in X.items()}))
   out['batch'+str(j)]=ids
   print('step',s,j,[round(out[k+str(j)+'_ok'].all(-1).float().mean().item(),3) for k in X],flush=True)
 train(m,b,64,4e-5,seed=s,cb=cb)
 save(f'after{s}',first=first,**out)
 torch.save(m.state_dict(),'/tmp/new%d.pt'%s)
if __name__=='__main__':
 m=model()
 for s in seeds:study(m,s)
