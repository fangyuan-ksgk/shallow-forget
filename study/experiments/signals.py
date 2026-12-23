from metrics import *
def temporal(s):
 p,r=load(s);one=dict(np.load(f'one{s}.npz'))
 e=p['a_entropy'];h=r['a64_entropy'];loss=r['a64_kl']
 cols={'NLL_A':p['a_nll'],'NLL_B':p['b_nll'],'A_drop_one':one['a_drop'],'B_drop_one':one['b_drop'],'A_joint':one['a_joint'],'B_joint':one['b_joint'],'H_before':e,'H_after':h,'H_change':h-e,'H_prev':(e[:,1:]-e[:,:-1]),'H_next':e[:,1:]-e[:,:-1],'post_prev':h[:,1:]-h[:,:-1],'post_next':h[:,1:]-h[:,:-1],'dNLL_oneB':r['a1_nll']-p['a_nll'],'dNLL_final':r['a64_nll']-p['a_nll']}
 for tag in 'ab':
  m=one[tag+'_nll'];v=one[tag+'_drop'];cols[tag+'_ppl_drop']=np.exp(m.astype(float))-np.exp((m-v).astype(float))
  cols[tag+'_ppl_joint_rank']=rankdata(m,axis=1)*rankdata(cols[tag+'_ppl_drop'],axis=1)
 f=r['first']
 for name,x in cols.items():
  sl=slice(1,None) if name.endswith('prev') else slice(0,-1) if name.endswith('next') else slice(None)
  y=loss[:,sl];i=f[:,sl];ok=(i>0)&(i<=64)
  yield dict(seed=s,name=name,order=spearmanr(x[ok],-i[ok]).statistic,order_all=spearmanr(x.flatten(),-i.flatten()).statistic,**metrics(x,y))
if __name__=='__main__':
 z=pd.DataFrame([j for s in seeds for j in temporal(s)])
 z.to_csv('temporal.csv',index=False)
 print(z.groupby('name').mean().round(3).to_string())
