from news import *
from torch.nn.functional import normalize
@torch.no_grad()
def probe(m,a,b,name):
 x,y,l=a;u,v,_=b
 start=t(tok.encode('\nSummary:')).expand(len(x),-1)
 def seq(x,y):return torch.cat([x,start,y],dim=1)
 old=seq(x,y);demo=seq(u,v)
 def predict(batch):
  return torch.cat([m.get_output_embeddings()(m.gpt_neox(q[:,:-1],use_cache=False).last_hidden_state[:,-16:]).float().log_softmax(-1) for q in batch.split(8)])
 hs=[]
 def hook(mod,args):hs.append(args[0][:,-16:].topk(64,dim=-1).indices)
 handle=m.gpt_neox.layers[-1].mlp.dense_4h_to_h.register_forward_pre_hook(hook)
 p=predict(old);predict(demo);handle.remove()
 diff=(-p.gather(-1,y[...,None]).squeeze(-1)).cpu().numpy()-np.load(name+'.npz')['a0_nll']
 print(name,'replay error',abs(diff).max(),flush=True)
 assert abs(diff).max()<.01
 z=torch.cat(hs).flatten(0,1)
 mat=torch.zeros((len(z),3072),device=D);mat.scatter_(1,z,1.)
 h=mat[:1024]@mat[1024:].T;j=h/(128-h)
 eq=y.flatten()[:,None]==v.flatten()[None,:]
 out={}
 out['share']=j.masked_fill(eq,0).amax(1).view(64,16)
 out['same']=j.masked_fill(~eq,0).amax(1).view(64,16)
 out['contrast']=out['share']-out['same']
 for kind,d in [('true',demo),('shuffled',seq(u,v.roll(1,0))),('old',old.roll(5,0))]:
  q=predict(torch.cat([d,d.roll(-1,0),old],1))
  out['icl_'+kind]=(p.exp()*(p-q)).sum(-1)
 out['head']=torch.zeros_like(y,dtype=torch.float)
 for block in m.gpt_neox.layers:
  for i in range(12):
   def mute(mod,args):
    z=args[0].clone();z[:,:,i*64:(i+1)*64]=0
    return (z,)
   hook=block.attention.dense.register_forward_pre_hook(mute)
   with torch.autocast('cuda',torch.bfloat16):
    q=torch.cat([logits(m,o,r).softmax(-1).gather(-1,r[...,None]).squeeze(-1) for o,r in zip(x.split(16),y.split(16))])
   hook.remove()
   out['head']=torch.maximum(out['head'],pref-q)
 np.savez_compressed('check'+name,**{k:f.cpu().numpy() for k,f in out.items()})
 print(name,'done',flush=True)
for n in sys.argv[1:]:
 s=abs(int(n));rev=int(n)<0
 a,b,_,_=sets(s)
 if rev:a,b=b,a
 torch.manual_seed(s);m=model();fit(m,a,160,3e-5,s)
 x,y,_=a
 with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
  pref=torch.cat([logits(m,o,r).softmax(-1).gather(-1,r[...,None]).squeeze(-1) for o,r in zip(x.split(16),y.split(16))])
 probe(m,a,b,f'n{s}r{int(rev)}')
 del m
