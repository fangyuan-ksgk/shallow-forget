from paths import *
def depth(m,s):
 a,y,b,d=data(s);old(m,s)
 k=tensor(np.random.default_rng(100+s).permutation(np.arange(N)%8))
 b[:,-T:]=torch.where(torch.arange(T,device=dev)<k[:,None],a[:,-T:],b[:,-T:])
 ix=torch.arange(N,device=dev)
 for i in range(N):
  if b[i,-T+k[i]]==a[i,-T+k[i]]:b[i,-T+k[i]]=next(z for z in b[:,-1] if z!=a[i,-T+k[i]])
 mask=torch.arange(T,device=dev)!=k[:,None];b[:,-T:]=torch.where(mask,a[:,-T:],b[:,-T:])
 pa,py,pb=[logp(m,x) for x in [a,y,b]]
 out=dict(depth=k,b=b,b_nll=sur(pb,b),a_nll=sur(pa,a))
 def cb(j,idx):
  if j in [1,8,32,64]:
   for tag,x,p in [('a',a,pa),('y',y,py),('b',b,pb)]:
    out.update({f'{tag}{j}_'+n:v for n,v in result(m,x,p).items()})
   print(s,j,*[round(out[tag+str(j)+'_ok'].all(1).float().mean().item(),3) for tag in 'ayb'],round((out[f'a{j}_kl'].argmax(1)==k).float().mean().item(),3))
 train(m,b,64,4e-5,seed=s,cb=cb)
 save(f'single{s}',**out)
if __name__=='__main__':
 m=model()
 for s in seeds:depth(m,s)
