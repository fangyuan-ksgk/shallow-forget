from paths import *
import csv
def measure(m,a,y,b):
 return [acc(m,x) for x in [a[:32],a[32:],y[32:],b]]
def cpt(m,s,a):
 old(m,s);ref=logp(m,a)
 raw=np.memmap(os.path.expanduser('~/route/data/fineweb_train_000001.bin'),dtype=np.uint16,offset=1024,mode='r')
 x=tensor(raw[100000*s:100000*s+512*33].astype('int64').reshape(512,33))
 assert x.max()<=50256
 train(m,x,32,1e-5,bs=16,k=32,seed=s)
 save(f'cpt{s}',**result(m,a,ref))
def repair(m,s,w):
 a,y,b,d=data(s)
 r=np.load(f'after{s}.npz')
 K=tensor(r['a64_kl'][:32].argmax(1));g=np.random.default_rng(s)
 for typ in ['peak','random','first','full_equal_labels','full_equal_steps']:
  new(m,s)
  choices={'peak':K,'random':tensor(g.integers(T,size=32)),'first':torch.zeros_like(K)}
  opt=torch.optim.AdamW(m.parameters(),lr=5e-6,weight_decay=0,fused=True)
  ids=np.random.default_rng(s).integers(32,size=(16,16))
  for j in range(17):
   if j in (0,1,2,4,8,16):
    labels=j*(128 if typ=='full_equal_steps' else 16)
    res=measure(m,a,y,b);w.writerow([s,typ,j,labels,*res]);print(s,typ,j,*res,flush=True)
   if j==16:break
   ix=ids[j,:2] if typ=='full_equal_labels' else ids[j];x=a[ix]
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',torch.bfloat16):
    v=nll(pred(m,x),x)
    loss=v.mean() if typ.startswith('full') else v.gather(1,choices[typ][ix,None]).mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
if __name__=='__main__':
 m=model()
 for s in seeds:
  cpt(m,s,data(s)[0]);print('cpt done',s)
 with open('repair.csv','w',buffering=1) as f:
  w=csv.writer(f);w.writerow(['seed','method','step','labels','seen','held','alt_held','B'])
  for s in seeds:repair(m,s,w)
