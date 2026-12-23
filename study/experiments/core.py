import numpy as np, torch, time, os, sys, copy
from torch.nn import functional as F
from transformers import GPT2LMHeadModel,AutoTokenizer
torch.cuda.set_per_process_memory_fraction(.43)
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=True
path=os.path.expanduser('~/route/models/gpt2')
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
N,T=64,8
dev='cuda'
def tensor(a):return torch.as_tensor(a,dtype=torch.long,device=dev)
def data(seed):
 r=np.random.default_rng(seed)
 vocab=np.array([i for i in range(800,14000) if (s:=tok.decode([i])).startswith(' ') and s[1:].isalpha() and s.isascii() and len(s)>4])
 a,b,c,d,e,f=r.choice(vocab,(6,N),replace=False)
 pool=r.choice(np.setdiff1d(vocab,[a,b,c,d,e,f]),96,replace=False)
 def facts(x,y,ans):return tensor(np.column_stack([np.full(N,tok.encode('Code')[0]),x,y,np.full(N,tok.encode(':')[0]),ans]))
 ans=r.choice(pool,(N,T))
 other=r.choice(pool,(N,T))
 return facts(a,b,ans),facts(c,d,ans),facts(a,e,other),facts(f,e,other)
def model():
 m=GPT2LMHeadModel.from_pretrained(path,local_files_only=True,attn_implementation='eager').to(dev).eval()
 m.config.use_cache=False
 return m
def pred(m,x,k=T):
 h=m.transformer(x[:,:-1],use_cache=False).last_hidden_state[:,-k:]
 return m.lm_head(h).float()
def nll(z,x):return -z.log_softmax(-1).gather(-1,x[:,-z.size(1):,None]).squeeze(-1)
def train(m,x,steps,lr,bs=16,k=T,cb=None,seed=0,all_rows=False):
 opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0,fused=True)
 g=torch.Generator().manual_seed(seed)
 for j in range(steps):
  ids=torch.arange(len(x)) if all_rows else torch.randint(len(x),(bs,),generator=g)
  b=x[ids];opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',torch.bfloat16):loss=nll(pred(m,b,k),b).mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  if cb:cb(j+1,ids)
 opt.zero_grad(set_to_none=True)
@torch.no_grad()
def acc(m,x):return (pred(m,x).argmax(-1)==x[:,-T:]).all(-1).float().mean().item()
if __name__=='__main__':
 for seed in [41,42,43]:
  torch.manual_seed(seed);m=model();a,y,b,d=data(seed)
  t=time.time()
  def cb(j,ids):
   if j%25==0:print(seed,j,acc(m,a),acc(m,y),round(time.time()-t,1),flush=True)
  train(m,torch.cat([a,y]),200,1e-4,32,cb=cb,seed=seed)
  torch.save(m.state_dict(),'/tmp/old%d.pt'%seed)
  for l in [1e-5,4e-5]:
   m.load_state_dict(torch.load('/tmp/old%d.pt'%seed,map_location='cpu',weights_only=True))
   train(m,b,32,l,seed=seed)
   print('pilot',seed,l,acc(m,a),acc(m,y),acc(m,b),flush=True)
