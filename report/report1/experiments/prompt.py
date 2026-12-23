from paths import *
from early import one
@torch.no_grad()
def probes(m,a,out,tag):
 p=logp(m,a);n=sur(p,a)
 def measure(x):return sur(logp(m,x),x)-n
 def front(z):return torch.cat([tensor(tok.encode(z)).expand(N,-1),a],1)
 out[tag+'space']=measure(front(' '))
 out[tag+'words']=torch.stack([measure(front(w)) for w in [' cloud',' paper',' green',' music']]).abs().mean(0)
 rough=a.clone();rough[:,1:3]=a.roll(1,0)[:,1:3]
 out[tag+'rough']=measure(rough)+n
 out[tag+'blank']=measure(torch.cat([a[:,:1],a[:,3:]],1))+n
 out[tag+'slope']=n[:,:-3]-n.unfold(1,4,1)[:,:,1:].mean(-1)
 out[tag+'run']=((n[:,:-1]>n[:,1:]).float().unfold(1,3,1).sum(-1))
 flips=[]
 for i in range(T):
  x=a.clone();x[:,4+i]=tok.encode(' ?')[0]
  flips.append(measure(x))
 out[tag+'flip']=torch.stack(flips,1)
 # Use same-position replacements, preserving prompt length
 out[tag+'prompt']=measure(rough)
 x=a.clone();x[:,1]=a.roll(1,0)[:,1]
 out[tag+'query1']=measure(x)
 torch.manual_seed(190)
 emb=m.transformer.wte(a[:,:-1]);mag=emb.norm(dim=-1,keepdim=True)
 noise=[]
 for _ in range(4):
  q=emb+.1*mag*F.normalize(torch.randn_like(emb),dim=-1)
  z=m.lm_head(m.transformer(inputs_embeds=q,use_cache=False).last_hidden_state[:,-T:])
  noise.append((nll(z,a)-n).abs())
 out[tag+'noise']=torch.stack(noise).mean(0)
 pos=[]
 for i in range(T):
  v=a.clone();v[:,3+i]=a.roll(1,0)[:,3+i] if i else tok.encode('!')[0]
  pos.append(measure(v)[:,i].abs())
 out[tag+'replace']=torch.stack(pos,1)
if __name__=='__main__':
 for s in seeds:
  a,y,b,d=data(s);m=model();pp,drop=one(m,a,s)
  out={'base_nll':pp,'base_drop':drop}
  probes(old(m,s),a,out,'pre_');probes(new(m,s),a,out,'post_')
  save(f'prompt{s}',**out);print('done',s,flush=True);del m
