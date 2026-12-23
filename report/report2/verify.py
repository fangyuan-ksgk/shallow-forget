"""Independent checks of direction, indexing, controls, and frozen-model outputs."""
from analyze import *
from controls import compare
def tests():
    # Highest similarity after 4 old, 7 incoming tokens. The continuations agree.
    m=np.zeros((64,16,2,16),dtype='float32')
    m[:,4,0,7]=.9;m[:,7,0,4]=.8;m[:,2,1,9]=.95
    eq=np.zeros_like(m,dtype=bool);eq[:,4,0,7]=True
    surprise=np.zeros((2,16));surprise[0,7]=8
    p=predict(dict(cos=m,incoming=surprise,same=eq),np.array([[0],[1]]))
    assert (p['cosine'][0]==4).all() and (p['cosine_col'][0]==7).all()
    assert (p['link'][0]==4).all() and (p['cosine'][1]==2).all()
    # A score depending on B alone can be perfect while having zero interaction
    q=np.eye(16)[np.array([[0,0],[1,1]])]
    assert compare(q,q)['interaction_pp']==0
    d=pd.read_csv(root/'examples.csv')
    m=pd.read_csv(root/'matched.csv')
    assert len(d)==15360
    for kind in ['pair','set']:
        g=d[(d.step==8)&(d.kind==kind)]
        check=m.query("step==8 and subset=='all' and scope=='all' and kind==@kind").set_index('rule')
        for k in names:
            assert np.isclose((g[k]==g.peak).mean(),check.loc[k,'hit'])
            assert np.isclose((g[k]-g.peak).abs().mean(),check.loc[k,'mae'])
        for model in models:
            f=load(model+'_before')
            r=g[g.checkpoint==model];p=load(model+'_'+kind+'_pred')
            # Direct 2D argmax for every article, then compare individual maxima
            for idx,row in r.iterrows():
                cand=[f['cos'][row['item'],:,b,:] for b in p['ids'][row.branch]]
                best=max(mat.max() for mat in cand)
                assert np.isclose(row.cosine_sim,best,atol=1e-7)
                assert f['cos'][row['item'],row.cosine-1,row.cosine_B,row.cosine_slot-1]==best
    print('Checks passed.')
if __name__=='__main__':tests()
