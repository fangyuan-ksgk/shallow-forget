from paths import *
from metrics import metrics
from scipy.stats import spearmanr
def one(m,x,s):
 p=logp(m,x)
 train(m,x,1,4e-5,bs=64,seed=s,all_rows=True)
 return sur(p,x),sur(p,x)-sur(logp(m,x),x)
@torch.no_grad()
def geometry(m,a,b,s):
 def hidden(x):
  return m.transformer(x[:,:-1],use_cache=False).last_hidden_state[:,-T:].flatten(0,1)
 h,j=hidden(a),hidden(b)
 def cos(x,y):return F.normalize(x)@F.normalize(y).T
 v,w=m.lm_head(h),m.lm_head(j)
 c=cos(h,j);z=cos(v-v.mean(-1,keepdim=True),w-w.mean(-1,keepdim=True))
 u=cos(v.softmax(-1),w.softmax(-1))
 print('similarity',s,*[round(spearmanr(c.cpu().numpy().flatten(),t.cpu().numpy().flatten()).statistic,4) for t in [z,u]])
 save(f'geometry{s}',hidden=c,logits=z,probability=u)
def report(name,s,x,y):
 print(name,s,{k:round(v,4) for k,v in metrics(x.cpu().numpy(),y).items() if k in ['hit','gain','rho']})
if __name__=='__main__':
 m=model()
 for s in seeds:
  a,y,b,d=data(s);old(m,s);geometry(m,a,b,s)
 for s in seeds:
  a,y,b,d=data(s);old(m,s)
  res=np.load(f'after{s}.npz')
  out={}
  for tag,x in [('b',b),('a',a)]:
   old(m,s);p,delta=one(m,x,s)
   out[tag+'_nll']=p;out[tag+'_drop']=delta
   joint=p.clamp_min(0)*(-torch.expm1(-delta.clamp_min(0)))
   out[tag+'_joint']=joint
   report(tag+'_joint',s,joint,res['a64_kl'])
   if tag=='b':report('b_own',s,joint,res['b64_kl'])
  save(f'one{s}',**out)
