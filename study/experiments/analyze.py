from metrics import *
from signals import temporal
from glob import glob
import warnings
def probes(s):
 p,r=load(s);d=dict(np.load(f'prompt{s}.npz'));u=dict(np.load(f'internal{s}.npz'))
 y=r['a64_kl'];k=y.argmax(1)
 d['base_joint']=rankdata(d['base_nll'],axis=1)*rankdata(np.exp(d['base_nll'])*(-np.expm1(-d['base_drop'])),axis=1)
 d['pre_space']=abs(d['pre_space']);d['post_space']=abs(d['post_space'])
 for tag in ['pre','post']:
  f=d.pop(tag+'_flip')
  local=np.stack([f[:,j,j+1:j+4].mean(1) for j in range(5)],1)
  d[tag+'_local']=local
  for which in ['prompt','query1']:
   q=d[tag+'_'+which]
   d[tag+'_'+which+'_future']=np.stack([q[:,j+1:j+4].mean(1) for j in range(5)],1)
  d[tag+'_localminus']=local-d[tag+'_prompt_future']
  # alter a different previous answer, compare on the identical three future targets
  d[tag+'_previous']=np.stack([f[:,j-1,j+1:j+4].mean(1) for j in range(1,5)],1)
  d[tag+'_same_rows']=local[:,1:]
 for i in [4,8,12]:u[f'contrast{i}']=u[f'share{i}']-u[f'same{i}']
 for n,x in {**d,**u}.items():
  offset=1 if x.shape[1]==4 else 0
  ix=(k>=offset)&(k<offset+x.shape[1])
  yield dict(seed=s,name=n,n=int(ix.sum()),**metrics(x[ix],y[ix,offset:offset+x.shape[1]]))
def news():
 out=[];scores=[]
 for file in sorted(glob('news/n??r?.npz')):
  d=np.load(file)
  if 'a80_kl' not in d:continue
  for g in 'abvw':
   for j in [-1,0,1,8,32,80]:
    x=g+str(j)+'_';ok=d[x+'ok']
    row=dict(run=file[6:10],group=g,step=j,topic=d[x+'topic'].mean(),token=ok.mean(),exact=ok.all(1).mean(),nll=d[x+'nll'].mean())
    if g in 'av' and j>0:
     h=d[x+'kl'];v=np.sort(h,axis=-1)[:,::-1]
     row.update(peak=(v[:,0]/v.sum(1)).mean(),top4=(v[:,:4].sum(1)/v.sum(1)).mean(),total=h.sum(1).mean(),first=(h.argmax(1)==0).mean())
     if j==80:
      for name,q in [('H0',d[g+'0_entropy']),('H80',d[x+'entropy']),('change',d[x+'entropy']-d[g+'0_entropy']),('NLL0',d[g+'0_nll']),('step1',d[g+'1_nll']-d[g+'0_nll'])]:
       scores.append(dict(run=file,group=g,name=name,**metrics(q,h)))
    out.append(row)
 z=pd.DataFrame(out);z.to_csv('news/results.csv',index=False)
 pd.DataFrame(scores).to_csv('news/probes.csv',index=False)
 print(z[z.step.isin([0,80])].groupby(['group','step']).mean(numeric_only=True).round(3))
if __name__=='__main__':
 z=pd.DataFrame([j for s in seeds for j in probes(s)])
 z.to_csv('probes.csv',index=False)
 print(z.groupby('name').mean().round(4)[['hit','gain','rho','key','other']].to_string())
 news()
