import numpy as np,pandas as pd
from scipy.stats import spearmanr,rankdata
seeds=[41,42,43]
def metrics(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float)
 m=np.isfinite(x)&np.isfinite(y)
 x=np.where(m,x,-np.inf);y=np.where(m,y,-np.inf)
 p=x==x.max(1,keepdims=True);p=p/p.sum(1,keepdims=True)
 q=y==y.max(1,keepdims=True);q=q/q.sum(1,keepdims=True)
 a=(p*q).sum(1).mean();z=p.mean(0)@q.mean(0)
 return dict(hit=a,shuffle=z,gain=a-z,rho=spearmanr(x[m],y[m]).statistic,key=x[q.astype(bool)].mean(),other=x[m&~q.astype(bool)].mean())
def load(s):return dict(np.load(f'prior{s}.npz')),dict(np.load(f'after{s}.npz'))
if __name__=='__main__':
 rows=[]
 for s in seeds:
  p,r=load(s)
  for task in 'aby':
   for name in ['nll','gap','disagree','conf']:
    rows.append(dict(s=s,target=task,score=name,**metrics(p['b_'+name],r[task+'64_kl'])))
 print(pd.DataFrame(rows).groupby(['target','score']).mean().round(4))
 pd.DataFrame(rows).to_csv('prior_results.csv',index=False)
