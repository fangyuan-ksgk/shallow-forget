"""Independent repair intervention. No B labels are needed to train or decode any repair."""
from transfer import *
import gc
lr=3e-6
def match_model(m,tag,branch,dose,z):
 load(m,f'{tag}_{branch}_{dose}')
 ref=np.load(out/f'{tag}_{branch}.npz')
 check(details(m,z)['nll'],ref[f'nll{dose}'],0)
 return t(ref[f'pred{dose}'])
def sweep(m,size,c,s,branch,dose):
 tag=name(size,c,s);z=cohort(c,s,'A');y=z[:,-16:]
 key=f'{tag}_{branch}_{dose}_solo'
 target=out/(key+'.npz');partial=cache/(key+'.npz')
 if target.exists():return
 tic=time.monotonic()
 start=match_model(m,tag,branch,dose,z)
 params=list(m.parameters());orig=[p.detach().clone() for p in params]
 seq=z[:1].clone();slot=t([0]);guess=start[:1].clone()
 def train_one():
  with torch.no_grad():torch._foreach_copy_(params,orig)
  m.zero_grad(set_to_none=True)
  h=hidden(m,seq).index_select(1,slot)[:,0]
  loss=F.cross_entropy(m.get_output_embeddings()(h),seq[:,-16:].index_select(1,slot)[:,0])
  loss.backward()
  with torch.no_grad():
   for p in params:p.addcdiv_(p.grad,p.grad.abs().add_(1e-8),value=-lr)
 @torch.no_grad()
 def forward():
  q=logits(m,torch.cat([seq[:,:-16],guess],1)).argmax(-1)
  stable=(q==guess).all();guess.copy_(q)
  return stable
 stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(stream):
  for _ in range(3):train_one();forward()
 torch.cuda.current_stream().wait_stream(stream)
 m.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.empty_cache()
 g=torch.cuda.CUDAGraph();h=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):train_one()
 with torch.cuda.graph(h):stable=forward()
 def decode(initial):
  guess.copy_(initial)
  for j in range(1,17):
   h.replay()
   if bool(stable):break
  return guess.clone(),j
 preds=[];steps=[];bases=[]
 if partial.is_file():
  with np.load(partial) as q:preds=list(q['preds']);steps=list(q['steps']);bases=list(q['bases'])
 for i in range(len(preds),64):
  seq.copy_(z[i:i+1]);choices=[];iters=[]
  with torch.no_grad():torch._foreach_copy_(params,orig)
  basepred,_=decode(start[i:i+1])
  bases.append(arr(basepred[0]))
  for j in range(16):
   slot.fill_(j);g.replay()
   q,count=decode(basepred);choices.append(q);iters.append(count)
  preds.append(arr(torch.cat(choices)));steps.append(iters)
  if (i+1)%8==0:
   save(partial,preds=np.stack(preds),steps=steps,bases=np.stack(bases))
   print(key,i+1,round(time.monotonic()-tic,1),'seconds',flush=True)
 truth=arr(y);answer=np.stack(preds);basepred=np.stack(bases)
 check((basepred==truth).all(1),(arr(start)==truth).all(1),0)
 assert answer.shape==(64,16,16)
 # Cross-check a first, middle and last position using independent torch AdamW.
 # Save only correctness masks for publication.
 orig=[w.cpu() for w in orig]
 del g,h; m.zero_grad(set_to_none=True);torch.cuda.empty_cache()
 for i,j in [(0,0),(1,7),(2,15)]:
  with torch.no_grad():
   for w,w0 in zip(params,orig):w.copy_(w0)
  opt=torch.optim.AdamW(params,lr=lr,weight_decay=0,fused=True)
  opt.zero_grad(set_to_none=True)
  loss=F.cross_entropy(logits(m,z[i:i+1])[:,j],y[i:i+1,j])
  loss.backward();opt.step();opt.zero_grad(set_to_none=True);del opt
  with torch.no_grad():
   resolved=basepred[i:i+1].copy()
   for k in range(16):
    feed=torch.cat([z[i:i+1,:-16],t(resolved)],1)
    resolved[0,k]=int(logits(m,feed)[0,k].argmax())
   check(resolved[0],answer[i,j],0)
 save(target,ok=answer==truth[:,None,:],base=basepred==truth,steps=steps,decoder_changes=(arr(start)!=basepred),checked=[0,7,15])
 print(key,'verified',flush=True)
def runblock(size,dose,mode,seedlist):
 m=model(size)
 for s in seedlist:
  for idx,c in enumerate(corpora):
   branch='own' if mode=='own' else corpora[(idx+1)%4]
   sweep(m,size,c,s,branch,dose)
   m.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 runblock(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],list(map(int,sys.argv[4:])) or seeds)
