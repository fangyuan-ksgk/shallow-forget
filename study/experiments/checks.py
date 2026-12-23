from metrics import *
from glob import glob
import json
assert len(glob('news/checkn*.npz'))==6
for i in ['prior','after','control','cpt','prompt','one','internal','shift','single','depth']:
 for s in seeds:
  with np.load(f'{i}{s}.npz') as d:
   for k in d.files:assert np.isfinite(d[k]).all(),(i,s,k)
pool=json.load(open('news/pool.json'))
ids=[row[0] for x in pool.values() for group in x for row in group]
assert len(ids)==len(set(ids))
print(len(ids),'article IDs')
for fn in glob('news/n??r?.npz'):
 d=np.load(fn);assert d['a80_kl'].shape==(64,16) and np.isfinite(d['a80_kl']).all()
 assert np.all(d['a80_kl']>=0)
for s in seeds:
 a,_=load(s);h=np.load(f'single{s}.npz')
 assert ((a['a'][:,-8:]!=h['b'][:,-8:]).sum(1)==1).all()
 assert np.array_equal((a['a'][:,-8:]!=h['b'][:,-8:]).argmax(1),h['depth'])
 assert np.array_equal(a['a'][:,-8:],a['y'][:,-8:])
 assert np.array_equal(a['a'][:,1],a['b'][:,1])
 assert (np.load(f'after{s}.npz')['first']>0).all()
z=pd.read_csv('news/combined.csv');assert len(z)==588
d=z.query("part=='held' and metric=='token'").pivot(index=['seed','reverse'],columns='method',values='after')
assert len(d)==6
print(d.round(4))
for method in ['full','random','prior','full_compute']:print(method,(d.peak-d[method]).round(4).tolist())
print(z.query("group=='v' and metric=='topic'").groupby('method').after.mean())
print('OK')
