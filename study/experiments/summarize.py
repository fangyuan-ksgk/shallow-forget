from metrics import *
from glob import glob
rows=[];paths=[]
def conc(s,name,x):
 w=np.sort(x,axis=1)[:,::-1];sums=w.sum(1);u=sums>0
 rows.append(dict(seed=s,task=name,n=u.sum(),length=w.shape[1],peak=(w[u,0]/sums[u]).mean(),top2=(w[u,:2].sum(1)/sums[u]).mean(),total=sums.mean(),pooled=w[:,0].sum()/sums.sum(),first=(x.argmax(1)==0).mean()))
for s in seeds:
 p,r=load(s);q=np.load('control%d.npz'%s)
 for name,a,y in [('overlap',r['a64_ok'].all(1),r['y64_ok'].all(1)),('control',q['a_ok'].all(1),q['y_ok'].all(1))]:
  paths.append(dict(seed=s,task=name,x=a.mean(),y=y.mean(),only_y=(~a&y).sum(),only_x=(a&~y).sum(),either=(a|y).mean()))
 conc(s,'SFT',r['a64_kl'])
 if glob(f'cpt{s}.npz'):conc(s,'CPT',np.load(f'cpt{s}.npz')['kl'])
for folder in ['out','out_lr2p6e-6']:
 for fn in sorted(glob('../../route/results/key_proxies/'+folder+'/s*.npz')):
  d=np.load(fn);m=d['wid']>=0;w=np.zeros((256,4));np.add.at(w,(d['fid'][m],d['wid'][m]),d['kl'][m])
  conc(fn.split('/')[-1],folder,w)
for name,l in [('paths',paths),('concentration',rows)]:
 d=pd.DataFrame(l);d.to_csv(name+'.csv',index=False);print(d.groupby('task').mean(numeric_only=True).to_string())
