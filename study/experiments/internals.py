from paths import *
from scipy.cluster.hierarchy import fcluster,linkage
@torch.no_grad()
def internal(m,a,b,out):
 h=m.transformer(a[:,:-1]).last_hidden_state[:,-T:].flatten(0,1)
 c=F.normalize(h)@F.normalize(h).T;c.fill_diagonal_(-torch.inf)
 out['crowd']=c.topk(8,dim=1).values.mean(1).view(N,T)
 H=[];units=[]
 def hook(layer,args,res):units.append(args[0][:,-T:].flatten(0,1).topk(64,dim=1).indices)
 handles=[m.transformer.h[i].mlp.c_proj.register_forward_hook(hook) for i in [3,7,11]]
 z=torch.cat([a,b]);g=m.transformer(z[:,:-1],output_hidden_states=True)
 for handle in handles:handle.remove()
 labels=z[:,-T:].flatten()
 for i in [4,8,12]:
  v=F.normalize(g.hidden_states[i][:,-T:].flatten(0,1))
  tree=linkage(v.cpu().numpy(),method='average',metric='cosine')
  for clusters in [64,128]:
   ix=tensor(fcluster(tree,clusters,criterion='maxclust'))
   counts=torch.zeros((clusters+1,50257),device=dev)
   counts.index_put_((ix,labels),torch.ones_like(ix,dtype=torch.float),accumulate=True)
   # next-token branches across geometrically merged prefixes
   out[f'branch{i}_{clusters}']=(counts>0).sum(1)[ix[:N*T]].view(N,T)
 for i,u in zip([4,8,12],units):
  x=torch.zeros((2*N*T,3072),device=dev)
  x.scatter_(1,u,1.)
  n=x[:N*T]@x[N*T:].T;j=n/(128.-n)
  match=labels[:N*T,None]==labels[None,N*T:]
  out[f'share{i}']=j.masked_fill(match,-1).amax(1).reshape(N,T)
  out[f'same{i}']=j.masked_fill(~match,0).amax(1).reshape(N,T)
@torch.no_grad()
def icl(m,a,b,out):
 def get(x):
  g=m.transformer(x[:,:-1],output_attentions=True,use_cache=False)
  p=m.lm_head(g.last_hidden_state[:,-T:]).float().log_softmax(-1)
  w=torch.stack([v[:,:,-T:,-a.size(1)+1:] for v in g.attentions])
  return p,w
 p,w=get(a)
 for kind in ['true','permuted','control']:
  x=b.clone()
  if kind=='permuted':x[:,-T:]=b.roll(1,0)[:,-T:]
  if kind=='control':x=a.roll(7,0)
  z,v=get(torch.cat([x,x.roll(-1,0),a],1))
  out['icl_'+kind]=kl(p,z)
  out['attn_'+kind]=(.5*((w-v).abs().sum(-1)+(1-v.sum(-1)).abs())).mean((0,2))
  out['pattern_'+kind]=(.5*(w-v/v.sum(-1,keepdim=True).clamp_min(1e-12)).abs().sum(-1)).mean((0,2))
@torch.no_grad()
def heads(m,a,out):
 p=logp(m,a);n=sur(p,a)
 results=[]
 for layer in m.transformer.h:
  for i in range(12):
   def mute(module,args):
    h=args[0].clone();h[:,:,64*i:64*(i+1)]=0
    return (h,)
   hook=layer.attn.c_proj.register_forward_pre_hook(mute)
   q=logp(m,a)
   results.append((-n).exp()-(-sur(q,a)).exp())
   hook.remove()
 out['heads']=torch.stack(results).amax(0)
 out['head_avg']=torch.stack(results).mean(0)
@torch.no_grad()
def alt(m,a,out):
 p=logp(m,a);lp=-sur(p,a);vocab=tok.get_vocab()
 for j in range(T):
  pairs=[]
  for ix in a[:,4+j].tolist():
   word=tok.convert_ids_to_tokens(ix)
   cuts=[(vocab[word[:k]],vocab[word[k:]]) for k in range(1,len(word)) if word[:k] in vocab and word[k:] in vocab]
   assert cuts,word
   pair=cuts[-1];assert tok.decode(list(pair))==tok.decode([ix]);pairs.append(pair)
  x=torch.cat([a[:,:4+j],tensor(pairs)],1)
  z=pred(m,x,k=2)
  out.setdefault('split',torch.zeros_like(lp))[:,j]=(-nll(z,x).sum(-1)-lp[:,j]).abs()
if __name__=='__main__':
 m=model()
 for s in seeds:
  old(m,s);a,y,b,d=data(s);out={}
  for fn,args in [(internal,(a,b)),(icl,(a,b)),(heads,(a,)),(alt,(a,))]:
   fn(m,*args,out);save(f'internal{s}',**out);print(s,fn.__name__,flush=True)
