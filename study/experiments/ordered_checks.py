"""Additional direction and magnitude checks used in the ordered edition."""
from metrics import *
effects=[]
for tag in ['pre','post']:
 for kind in ['prompt','query1','flip']:
  vals=[]
  for s in seeds:
   _,r=load(s)
   z=np.load('prompt%d.npz'%s)[tag+'_'+kind]
   for i,k in enumerate(r['a64_kl'].argmax(1)):
    if k<5:
     v=z[i,k] if kind=='flip' else z[i]
     vals.append(np.abs(v[k+1:k+4]).mean())
  assert len(vals)==122
  effects.append([tag,kind,len(vals),np.mean(vals),np.median(vals)])
print(pd.DataFrame(effects,columns=['when','change','n','mean abs','median abs']))
for name in ['lowest entropy','lowest entropy post','fall to next post','least crowded','smallest split change']:
 rows=[]
 for s in seeds:
  p,r=load(s);u=np.load(f'internal{s}.npz')
  x={'lowest entropy':-p['a_entropy'],'lowest entropy post':-r['a64_entropy'],'fall to next post':-np.diff(r['a64_entropy']),'least crowded':-u['crowd'],'smallest split change':-u['split']}[name]
  rows.append(metrics(x,r['a64_kl'][:,:x.shape[1]]))
 print(name,pd.DataFrame(rows).mean()[['hit','shuffle','rho']].to_dict())
p,r=load(41);i=2
assert r['a64_kl'][i].argmax()==4 and r['first'][i].argmin()==5
assert not r['a64_ok'][i].all() and r['y64_ok'][i].all()
for key,j in [('depth',6),('shift',2),('single',6)]:
 z=np.load(key+'41.npz')
 assert z['depth'][i]==z['a64_kl'][i].argmax()==j
print('Worked example checked.')
