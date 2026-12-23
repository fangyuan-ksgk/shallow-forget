from news import *
import csv
def repair(m,s,rev,w):
 a,b,v,u=sets(s)
 if rev:a,b,v,u=b,a,u,v
 name=f'n{s}r{rev}'
 path=f'/tmp/final{name}.pt'
 while not os.path.isfile(path) or os.path.getsize(path)<600000000:time.sleep(5)
 pass
 state=torch.load(path,map_location='cpu',weights_only=True);before=np.load(name+'.npz')
 x,y,l=a
 for typ in ['prior','entropy']:
  m.load_state_dict(state)
  idx={'prior':t(before['a0_nll'].argmax(1)),'entropy':t(before['a0_entropy'].argmax(1)),'peak':t(before['a80_kl'].argmax(1)),'first':torch.zeros_like(l),'random':t(np.random.default_rng(s).integers(16,size=64))}
  opt=torch.optim.AdamW(m.parameters(),lr=3e-6,fused=True,weight_decay=0)
  rng=np.random.default_rng(s+300);sch=np.concatenate([rng.permutation(32)*2 for _ in range(4)]).reshape(8,16)
  for i,j in enumerate(sch):
   if typ=='full':j=j[:1]
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',torch.bfloat16):
    z=logits(m,x[j],y[j])
    ce=cross_entropy(z.flatten(0,1),y[j].flatten(),reduction='none').reshape(len(j),-1)
    loss=ce.mean() if typ=='full' else ce.gather(1,idx[typ][j,None]).mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  opt.zero_grad(set_to_none=True)
  for k,h in zip('abvw',[a,b,v,u]):
   if k in 'ab':r=evalset(m,h)[1]
   else:
    with torch.no_grad():r={'topic':logits(m,h[0]).argmax(-1)==h[2]}
   for part,sl in ([('seen',slice(0,None,2)),('held',slice(1,None,2))] if k=='a' else [('all',slice(None))]):
    for met in ['exact','token','nll','topic']:
     if k in 'vw' and met!='topic':continue
     def stat(x):
      x=x[sl]
      return (x.all(1) if met=='exact' else x).mean()
     col='ok' if met in ['exact','token'] else met
     w.writerow([s,rev,typ,k,part,met,stat(before[k+'80_'+col]),stat(r[col].cpu().numpy())])
  print(name,typ,flush=True)
if __name__=='__main__':
 m=model()
 with open('prospective.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','reverse','method','group','part','metric','base','after'])
  for r in [0,1]:
   for s in [41,42,43]:repair(m,s,r,w)
