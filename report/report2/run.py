"""Call with NEWS_DIR pointing to the prepared Report 1 news assets."""
from pathlib import Path
import os,sys,time,hashlib
base=Path(__file__).resolve().parent
out=base/'results'
out.mkdir(exist_ok=True)
ref=base.parent/'report1'/'experiments'/'news'
sys.path.insert(0,str(ref))
os.chdir(os.environ['NEWS_DIR'])
from news import model,sets,fit,logits,t,labels,torch,tok,cross_entropy,np
import torch.nn.functional as F
from predict import predict,groups
@torch.no_grad()
def frozen(m,data):
 x,y,_=data
 parts=[]
 for a,b in zip(x.split(8),y.split(8)):
  prompt=t(tok.encode('\nSummary:')).expand(len(a),-1)
  seq=torch.cat([a,prompt,b[:,:-1]],1)
  parts.append(m.gpt_neox(seq,use_cache=False).last_hidden_state[:,-16:].float())
 h=torch.cat(parts)
 p=torch.cat([m.get_output_embeddings()(q).float().log_softmax(-1) for q in parts])
 return h,p
def nll(p,y):return -p.gather(-1,y[...,None]).squeeze(-1)
def arr(x):return x.detach().cpu().numpy()
@torch.no_grad()
def before(m,a,b,name,seed):
 ha,p=frozen(m,a);hb,q=frozen(m,b)
 with np.load(ref/(name+'.npz')) as orig:
  err=abs(arr(nll(p,a[1]))-orig['a0_nll']).max()
  print(name,'A max nll error',err,flush=True)
  assert err<.001 and np.array_equal(arr(p.argmax(-1)==a[1]),orig['a0_ok'])
 cos=(F.normalize(ha.flatten(0,1))@F.normalize(hb.flatten(0,1)).T).reshape(64,16,64,16)
 fields=dict(cos=arr(cos),incoming=arr(nll(q,b[1])),old=arr(nll(p,a[1])),entropy=arr(-(p.exp()*p).sum(-1)),mastered=arr((p.argmax(-1)==a[1]).all(1)))
 # A,B prefix indices and equality flags only. No article or highlight text.
 y=a[1];z=b[1]
 fields['same']=arr(y[:,:,None,None]==z[None,None,:,:])
 np.savez_compressed(out/(name+'_before.npz'),**fields)
 for kind,ids in groups(seed).items():
  np.savez_compressed(out/(name+'_'+kind+'_pred.npz'),**predict(fields,ids))
 return p
@torch.no_grad()
def measure(m,a,x,y,p):
 r=torch.cat([logits(m,u,v).log_softmax(-1) for u,v in zip(a[0].split(8),a[1].split(8))])
 q=logits(m,x,y)
 return (arr((p.exp()*(p-r)).sum(-1).clamp_min(0)),arr(r.argmax(-1)==a[1]),arr(nll(q.log_softmax(-1),y)),arr(q.argmax(-1)==y))
def experiment(s,rev):
 name=f'n{s}r{rev}';now=time.time()
 torch.manual_seed(s);m=model();a,b,_,_=sets(s)
 if rev:a,b=b,a
 fit(m,a,160,3e-5,s)
 snapshot={k:v.detach().clone() for k,v in m.state_dict().items()}
 p=before(m,a,b,name,s)
 for kind,idx in groups(s).items():
  saved=[]
  for num,ids in enumerate(idx):
   m.load_state_dict(snapshot)
   x,y=b[0][ids],b[1][ids]
   opt=torch.optim.AdamW(m.parameters(),lr=2e-5,weight_decay=0,fused=True)
   record={}
   for step in range(1,9):
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',torch.bfloat16):
     loss=cross_entropy(logits(m,x,y).flatten(0,1),y.flatten())
    loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    if step in [1,8]:
     for k,z in zip(['kl','correct','B_nll','B_correct'],measure(m,a,x,y,p)):
      record[k+str(step)]=z
   opt.zero_grad(set_to_none=True);del opt
   saved.append(record)
   print(name,kind,num+1,'seconds',round(time.time()-now,1),flush=True)
  np.savez_compressed(out/f'{name}_{kind}_obs.npz',**{k:np.stack([u[k] for u in saved]) for k in saved[0]})
if __name__=='__main__':
 for i in sys.argv[1:]:experiment(abs(int(i)),int(int(i)<0))
