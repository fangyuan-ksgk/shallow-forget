from dataset import *
import torch,os,time,sys
from transformers import AutoModelForCausalLM
from torch.nn.functional import cross_entropy
torch.cuda.set_per_process_memory_fraction(.43);torch.set_num_threads(4)
D='cuda'
def t(x):return torch.as_tensor(x,dtype=torch.long,device=D)
labels=t([tok.encode(' '+k)[0] for k in topics])
def sets(seed):
 pool=json.load(open('pool.json'))
 rng=np.random.default_rng(seed)
 def sample(split):
  n=32 if split=='train' else 16
  z=[(pool[split][i][j],i) for i in range(4) for j in rng.choice(len(pool[split][i]),n,replace=False)]
  return t([r[1] for r,i in z]),t([r[2] for r,i in z]),t([i for r,i in z])
 a=sample('train');b=sample('validation')
 return [tuple(v[p:p+len(v)//2] for v in x) for x in [a,b] for p in [0,len(x[0])//2]]
def model():
 m=AutoModelForCausalLM.from_pretrained('pythia',local_files_only=True,attn_implementation='sdpa',dtype=torch.float32).to(D).eval()
 return m
def logits(m,x,y=None):
 prompt=t(tok.encode('\nTopic:' if y is None else '\nSummary:')).expand(len(x),-1)
 seq=torch.cat([x,prompt] if y is None else [x,prompt,y[:,:-1]],dim=1)
 h=m.gpt_neox(seq,use_cache=False).last_hidden_state
 if y is None:return h[:,-1]@m.get_output_embeddings().weight[labels].T
 return m.get_output_embeddings()(h[:,-y.shape[1]:]).float()
@torch.no_grad()
def evalset(m,data):
 x,y,l=data
 p=torch.cat([logits(m,a,b).log_softmax(-1) for a,b in zip(x.split(8),y.split(8))])
 c=logits(m,x)
 return p,dict(topic=(c.argmax(1)==l),ok=p.argmax(-1)==y,nll=-p.gather(-1,y[:,:,None]).squeeze(-1),entropy=-(p.exp()*p).sum(-1))
def fit(m,data,steps,lr,seed,cb=None):
 x,y,l=data;g=np.random.default_rng(seed)
 opt=torch.optim.AdamW(m.parameters(),lr=lr,fused=True,weight_decay=0)
 for j in range(steps):
  i=g.choice(len(x),16,replace=False)
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',torch.bfloat16):
   z=logits(m,x[i],y[i]);cl=logits(m,x[i])
   loss=cross_entropy(z.flatten(0,1),y[i].flatten())+.15*cross_entropy(cl,l[i])
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if cb:cb(j+1)
 opt.zero_grad(set_to_none=True)
def exp(seed,rev=False):
 torch.manual_seed(seed);m=model()
 a,b,v,w=sets(seed)
 if rev:a,b,v,w=b,a,w,v
 name=f'n{seed}r{int(rev)}'
 res={};prior={}
 def check(j):
  for k,h in zip('abvw',[a,b,v,w]):
   p,r=evalset(m,h)
   if j==0 and k in 'av':prior[k]=p
   if j>0 and k in 'av':r['kl']=(prior[k].exp()*(prior[k]-p)).sum(-1).clamp_min(0)
   res.update({f'{k}{j}_'+n:z.cpu().numpy() for n,z in r.items()})
   print(name,j,k,'class,token,exact,nll',*[round(float(z.float().mean()),4) for z in [r['topic'],r['ok'],r['ok'].all(1),r['nll']]],flush=True)
  np.savez_compressed(name,**res)
 check(-1)
 fit(m,a,160,3e-5,seed)
 check(0)
 fit(m,b,80,2e-5,seed+10,lambda j:check(j) if j in [1,8,32,80] else None)
 torch.save(m.state_dict(),f'/tmp/final{name}.pt')
if __name__=='__main__':
 for i in sys.argv[1:]:exp(abs(int(i)),int(i)<0)
