from metrics import *
from glob import glob
import os
def summary():
 rows=[];val=[];use=[]
 for fn in sorted(glob('news/n??r?.npz')):
  r=np.load(fn);group=fn[6:10];x=r['a80_kl'];good=r['a0_ok'].all(1);pt=r['a0_nll'];f='news/check'+fn[5:]
  fields={'NLL':pt,'entropy':r['a0_entropy']}
  if os.path.isfile(f):fields.update(dict(np.load(f)))
  for n,v in fields.items():
   for tag,mask in [('all',np.ones(64,bool)),('exact',good)]:
    if mask.sum():val.append(dict(run=group,name=n,subset=tag,n=mask.sum(),**metrics(v[mask],x[mask])))
  for i,h in enumerate(x):
   rows.append(dict(run=group,item=i,mastered=good[i],peak=h.max()/h.sum(),top4=np.sort(h)[-4:].sum()/h.sum(),lost=not r['a80_ok'][i].all(),hit=h.argmax()==pt[i].argmax(),first=h.argmax()==0,was_correct=r['a0_ok'][i,h.argmax()],lost_peak=not r['a80_ok'][i,h.argmax()],total=h.sum()))
 z=pd.DataFrame(rows);z.to_csv('news/items.csv',index=False)
 print(z.groupby('mastered').mean(numeric_only=True).round(4).to_string())
 v=pd.DataFrame(val);v.to_csv('news/localization.csv',index=False);print(v.query('subset=="all"').groupby('name')[['hit','shuffle','gain','rho']].mean().round(4))
 d=pd.concat([pd.read_csv('news/'+f+'.csv') for f in ['repair','prospective','compute']])
 d.to_csv('news/combined.csv',index=False)
 print(d[d.metric=='token'].groupby(['part','method']).after.mean().unstack().round(4))
 out=[]
 for s in seeds:
  for c in ['depth','shift','single']:
   if not os.path.isfile(f'{c}{s}.npz'):continue
   r=np.load(f'{c}{s}.npz')
   for i,k in enumerate(r['depth']):
    x=r['a64_kl'][i]
    out.append(dict(seed=s,condition=c,row=i,pos=k+1,pred=r['b_nll'][i].argmax()+1,peak=x.argmax()+1,hit=x.argmax()==k,prior_hit=x.argmax()==r['b_nll'][i].argmax(),mass=x[k]/x.sum(),X=r['a64_ok'][i].all(),Y=r['y64_ok'][i].all(),B=r['b64_ok'][i].all()))
 d=pd.DataFrame(out);d.to_csv('divergence.csv',index=False);print(d.groupby('condition').mean(numeric_only=True).round(4).to_string())
 print(d.groupby(['condition','pos']).hit.sum().unstack())
if __name__=='__main__':summary()
