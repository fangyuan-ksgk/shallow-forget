import numpy as np

def groups(seed):
    rng=np.random.default_rng(1000+seed)
    a,b=[rng.permutation(32)+j for j in (0,32)]
    return {'pair':np.r_[a[:8],b[:8]].reshape(16,1),'set':np.r_[a,b].reshape(4,16)}

def predict(f,groups):
    outputs=[]
    for ids in groups:
        # Each row of the 3D tensor is one old article. Columns flatten B article and slot.
        sim=f['cos'][:,:,ids,:].reshape(64,16,-1)
        surprise=f['incoming'][ids].reshape(-1)
        nearest=sim.argmax(-1)
        a1=surprise[nearest].argmax(-1)
        a2=sim.reshape(64,-1).argmax(-1)//sim.shape[-1]
        bmax=surprise.argmax()
        a3=sim[:,:,bmax].argmax(-1)
        row=np.arange(64)
        outputs.append(dict(ids=ids,link=a1,cosine=a2,reverse=a3,
                         link_col=nearest[row,a1],cosine_col=nearest[row,a2],
                         reverse_col=np.full(64,bmax)))
    return {k:np.stack([d[k] for d in outputs]) for k in outputs[0]}
