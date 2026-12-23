"""Key claims from arrays and per-arm training records. Python + NumPy only."""
from pathlib import Path
import csv,numpy as np
base=Path(__file__).resolve().parent/'experiments'
def get(p):
 with np.load(base/(p+'.npz'),allow_pickle=False) as f:return dict(f)
def ratio(a):return f'{sum(a)}/{len(a)} ({np.mean(a):.2%})'
xy=[];moves=[];both=[];master=[];allshares=[];peakhits=[]
for s in (41,42,43):
 r=get(f'after{s}');c=get(f'control{s}')
 xy.append(np.stack([r['a64_ok'].all(1),r['y64_ok'].all(1),c['a_ok'].all(1),c['y_ok'].all(1)]))
 tests=[]
 for cond in ('depth','shift','single'):
  d=get(cond+str(s));tests.append(d['a64_kl'].argmax(1)==d['depth'])
 moves.append(tests)
 for rev in [0,1]:
  d=get(f'news/n{s}r{rev}');k=d['a80_kl'];a=d['a0_ok'].all(1)
  shares=k.max(1)/k.sum(1);allshares.extend(shares)
  master.extend(zip(shares[a],np.sort(k,axis=1)[a,-4:].sum(1)/k[a].sum(1),d['a80_ok'][a].all(1)))
  peakhits.extend((d['a0_nll'][a].argmax(1)==k[a].argmax(1)).tolist())
X,Y,C,D=np.concatenate(xy,axis=1)
print('Alternate cue succeeded when X failed:',ratio(Y[~X]),'Reverse:',ratio(X[~Y]))
print('Overlap minus control change in Y advantage:',(Y.mean()-X.mean())-(D.mean()-C.mean()))
M=np.concatenate(moves,axis=1)
for k,h in zip(['suffix','shift','single'],M):print(k,ratio(h))
print('Both suffix tests hit:',ratio(M[0]&M[1]))
p,t,e=np.array(master).T
print('News records',len(allshares),'unfiltered mean peak',np.mean(allshares))
print('Mastered',len(master),'peak',p.mean(),'top4',t.mean(),'still exact',int(e.sum()),'surprise hits',ratio(peakhits))
assert [int(a.sum()) for a in M]==[153,151,179] and len(master)==128 and e.sum()==3
for f in ['repair','prospective','compute']:
 with (base/'news'/(f+'.csv')).open() as fh:rows=list(csv.DictReader(fh))
 for arm in sorted({r['method'] for r in rows}):
  g=[r for r in rows if r['method']==arm and r['part']=='held' and r['metric']=='token']
  assert len(g)==6
  print(arm, 'unrepaired/after',*(f'{np.mean([float(q[k]) for q in g]):.3%}' for k in ['base','after']))
