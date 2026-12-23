"""Exploratory sensitivity tests. Run after analyze.py."""
from analyze import *
def compare(P,Y):
    # P,Y are branch × old example × position; only P may split ties
    b,a,_=P.shape
    matched=(P*Y).sum()
    across_b=(P.sum(0)*Y.sum(0)).sum()
    across_a=(P.sum(1)*Y.sum(1)).sum()
    across_both=(P.sum((0,1))*Y.sum((0,1))).sum()
    own=matched/(a*b)
    wrong_b=(across_b-matched)/(a*b*(b-1))
    wrong_a=(across_a-matched)/(a*b*(a-1))
    both=(across_both-across_b-across_a+matched)/(a*b*(a-1)*(b-1))
    return dict(hit=own,wrong_B=wrong_b,wrong_A=wrong_a,both_wrong=both,
                gain_pp=100*(own-wrong_b),interaction_pp=100*((own-wrong_b)-(wrong_a-both)))
def main():
    rows=[];details=[]
    for model in models:
        f=load(model+'_before')
        for kind in ['pair','set']:
            p=load(f'{model}_{kind}_pred')
            y=load(f'{model}_{kind}_obs')['kl8'].argmax(2)
            truth=np.eye(16)[y]
            scores=[]
            for idx in p['ids']:
                s=f['cos'][:,:,idx].reshape(64,16,-1)
                scores.append(f['incoming'][idx].ravel()[s.argmax(-1)])
            scores=np.stack(scores)
            top=(scores==scores.max(2,keepdims=True))
            assert np.array_equal(top.argmax(2),p['link'])
            for rule in ['link','split','reverse','cosine','old']:
                if rule=='split': pred=top/top.sum(2,keepdims=True)
                elif rule=='old':pred=np.broadcast_to(np.eye(16)[f['old'].argmax(1)],truth.shape)
                else:pred=np.eye(16)[p[rule]]
                v=compare(pred,truth)
                # Mean distance if winning ties are sampled uniformly
                delta=abs(np.arange(16)[None,None,:]-y[:,:,None])
                mae=(pred*delta).sum(-1).mean()
                null=((pred.sum(0)*delta.sum(0)).sum()/(len(pred)*64)-mae)/(len(pred)-1)
                assert rule!='old' or abs(v['interaction_pp'])<1e-9
                rows.append(dict(checkpoint=model,kind=kind,rule=rule,mae=mae,wrong_mae=null,
                  link_ties=(top.sum(2)>1).mean(),predict_first=pred[:,:,0].mean(),true_first=(y==0).mean(),**v))
    z=pd.DataFrame(rows);z.to_csv(root/'controls.csv',index=False)
    print(z.groupby(['kind','rule']).mean(numeric_only=True).round(4).to_string())
if __name__=='__main__':main()
