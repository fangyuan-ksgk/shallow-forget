"""Audit predictions and measure matched B against counterfactual B with A fixed."""
from pathlib import Path
import numpy as np
import pandas as pd
from predict import groups,predict

root=Path(__file__).resolve().parent
res=root/'results'
models=[f'n{s}r{r}' for s in [41,42,43] for r in [0,1]]
names=('link','reverse','cosine','old','entropy','first')
def load(p):
    with np.load(res/(p+'.npz'),allow_pickle=False) as z:
        return {k:z[k] for k in z.files}
def per_branch(model,kind):
    seed=int(model[1:3])
    before=load(model+'_before')
    pred=load(f'{model}_{kind}_pred')
    obs=load(f'{model}_{kind}_obs')
    ids=groups(seed)[kind]
    check=predict(before,ids)
    for key in pred:np.testing.assert_array_equal(check[key],pred[key])
    with np.load(root.parent/'report1'/'experiments'/'news'/(model+'.npz')) as prev:
        np.testing.assert_allclose(before['old'],prev['a0_nll'],atol=.001,rtol=0)
        np.testing.assert_array_equal(before['mastered'],prev['a0_ok'].all(1))
    assert all(np.isfinite(v).all() for d in [before,pred,obs] for v in d.values())
    records=[]; diagnostics=[]
    for j,idx in enumerate(ids):
        sim=before['cos'][:,:,idx].reshape(64,16,-1)
        best=sim.max((1,2))
        rows=np.arange(64)
        assert np.all(sim[rows,pred['cosine'][j],pred['cosine_col'][j]]==best)
        tie=((sim==best[:,None,None]).sum((1,2))>1)
        topic=['sport','politics','health','crime'][(0 if model.endswith('1') else 2)+int(idx[0]//32)]
        for step in [1,8]:
            kl=obs[f'kl{step}'][j]
            assert kl.shape==(64,16) and (kl>=0).all() and (kl.sum(1)>0).all()
            truth=kl.argmax(1)
            fields=dict(checkpoint=model,kind=kind,step=step,branch=j,topic=topic)
            diagnostics.append(dict(**fields,B_ids=' '.join(map(str,idx)),
                B_initial_nll=before['incoming'][idx].mean(),
                B_nll=obs[f'B_nll{step}'][j].mean(),B_accuracy=obs[f'B_correct{step}'][j].mean(),
                A_nll=before['old'].mean(),A_mean_KL=kl.mean(),
                A_mastered=before['mastered'].sum(),
                A_lost=(before['mastered']&~obs[f'correct{step}'][j].all(1)).sum(),
                KL_ties=((kl==kl.max(1,keepdims=True)).sum(1)>1).sum()))
            rec=pd.DataFrame(dict(**fields,item=rows,mastered=before['mastered'],
                peak=truth+1,peak_kl=kl.max(1),first=1,old=before['old'].argmax(1)+1,
                entropy=before['entropy'].argmax(1)+1,perfect_after=obs[f'correct{step}'][j].all(1),
                cosine_tie=tie))
            for key in ('link','reverse','cosine'):
                i=pred[key][j];col=pred[key+'_col'][j]
                b=idx[col//16];k=col%16
                rec[key]=i+1;rec[key+'_B']=b;rec[key+'_slot']=k+1
                rec[key+'_sim']=sim[rows,i,col]
                rec[key+'_surprise']=before['incoming'][b,k]
                rec[key+'_same']=before['same'][rows,i,b,k]
            records.append(rec)
    return pd.concat(records,ignore_index=True),diagnostics

def paired(d):
    # Both directions of each distinct B pair. Paired replication keeps identical A rows.
    values=[]
    for (kind,step),df in d.groupby(['kind','step']):
        for subset,mask in [('all',np.ones(len(df),bool)),('mastered',df.mastered)]:
            z=df[mask].copy()
            a=z.merge(z[['checkpoint','item','branch','topic','peak']],on=['checkpoint','item'],suffixes=('','_alt'))
            a=a[a.branch!=a.branch_alt]
            for scope,ix in [('all',np.ones(len(a),bool)),('within_topic',a.topic==a.topic_alt),
                             ('moved',a.peak!=a.peak_alt),('within_moved',(a.topic==a.topic_alt)&(a.peak!=a.peak_alt))]:
                u=a[ix]
                for key in names:
                    err=(u[key]-u.peak).abs()
                    null=(u[key]-u.peak_alt).abs()
                    hit=(err==0).mean();swap=(null==0).mean()
                    if key in ['old','entropy','first']:
                        assert abs(hit-swap)<1e-10 and abs(err.mean()-null.mean())<1e-10
                    values.append(dict(kind=kind,step=step,subset=subset,scope=scope,rule=key,
                       ordered_pairs=len(u),hit=hit,wrong_B_hit=swap,gain_pp=100*(hit-swap),
                       mae=err.mean(),wrong_B_mae=null.mean(),distance_gain=null.mean()-err.mean(),
                       within1=(err<=1).mean(),wrong_B_within1=(null<=1).mean(),
                       truth_move=(u.peak!=u.peak_alt).mean()))
    return pd.DataFrame(values)
def movement(df):
    values=[]
    for (model,kind,step),z in df.groupby(['checkpoint','kind','step']):
        for key in names:
            a=z.pivot(index='item',columns='branch',values=key).values
            b=z.pivot(index='item',columns='branch',values='peak').values
            u,v=np.triu_indices(a.shape[1],1)
            actual=(b[:,u]!=b[:,v])
            guessed=(a[:,u]!=a[:,v])
            delta=(a[:,v]-a[:,u])-(b[:,v]-b[:,u])
            hit=(a==b)
            off=a[:,:,None]-b[:,None,:]
            swapped=off[:,~np.eye(a.shape[1],dtype=bool)]
            values.append(dict(checkpoint=model,kind=kind,step=step,rule=key,
                 n=a.size,hit=hit.mean(),mae=abs(a-b).mean(),
                 gain_pp=100*(hit.mean()-(swapped==0).mean()),
                 distance_gain=abs(swapped).mean()-abs(a-b).mean(),
                 truth_move=actual.mean(),prediction_move=guessed.mean(),
                 exact_both_when_moved=(hit[:,u]&hit[:,v])[actual].mean(),
                 displacement_mae=abs(delta).mean()))
    return pd.DataFrame(values)
def main():
    frames=[];quality=[]
    for model in models:
        for kind in ['pair','set']:
            f,qs=per_branch(model,kind)
            frames.append(f);quality.extend(qs)
    d=pd.concat(frames,ignore_index=True)
    assert len(d)==6*20*64*2
    for name,z in [('branches',pd.DataFrame(quality)),('examples',d),('by_checkpoint',movement(d)),('matched',paired(d))]:
        z.to_csv(root/(name+'.csv'),index=False,float_format='%.9g')
    print(z.query("step==8 and subset=='all' and scope=='all'").round(4).to_string(index=False))
if __name__=='__main__':main()
