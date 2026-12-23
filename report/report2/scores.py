"""One row per annotated idea. Recompute from raw token values and full-answer KL."""
from analyze import load, models, root
import numpy as np
import pandas as pd
from scipy.stats import rankdata
old=root.parent/'report1'/'experiments'
columns=['Idea','Predictability','Key token value','Non-key token value']
titles={'pair':'Pythia · One B article','set':'Pythia · Groups of 16 B articles','toy':'GPT-2 · Synthetic facts','news':'Pythia · Original full B dataset'}
def row(label,score,kl,low=False,first=False):
    # Keep the original peak even when a score is defined on fewer slots.
    y=np.argmax(kl,axis=1)
    m=y<score.shape[1]
    x=score[m].astype(float)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(kl))
    key=np.arange(x.shape[1])[None,:]==y[m,None]
    rank=-x if low else x
    if first:
        hit=(rank.argmax(1)==y[m]).mean()
    else:
        top=(rank==rank.max(axis=1,keepdims=True))
        hit=((top&key).sum(1)/top.sum(1)).mean()
    return [label,float(hit),x[key].mean(),x[~key].mean()]

def closest(f,ids):
    sim=f['cos'][:,:,ids,:].reshape(64,16,-1)
    linked=f['incoming'][ids].reshape(-1)[sim.argmax(2)]
    return linked,sim.max(2)

def news(kind):
    rows=[]
    for model in models:
        f=load(model+'_before')
        if kind=='news':
            with np.load(old/'news'/(model+'.npz')) as z, np.load(old/'news'/('check'+model+'.npz')) as probes:
                assert np.allclose(f['old'],z['a0_nll'],atol=.001)
                rows.append([z['a80_kl'],*closest(f,np.arange(64)),z['a0_entropy'],probes['contrast'],probes['icl_true'],probes['head']])
        else:
            pred=load(model+'_'+kind+'_pred')
            kl=load(model+'_'+kind+'_obs')['kl8']
            for j,ids in enumerate(pred['ids']):
                link,cos=closest(f,ids)
                assert np.array_equal(pred['link'][j],link.argmax(1))
                assert np.array_equal(pred['cosine'][j],cos.argmax(1))
                rows.append([kl[j],link,cos])
    y,x,c,*rest=[np.concatenate(v) for v in zip(*rows)]
    assert len(y)=={'pair':6144,'set':1536,'news':384}[kind]
    result=[row('01  Linked B surprise (nats)',x,y,first=True),row('02  Closest B prefix (cosine)',c,y,first=True)]
    if kind=='news':
        e,u,icl,h=rest
        result.extend([row('04  High entropy (nats)',e,y),row('11  Low entropy (nats)',e,y,True),
                       row('15  Unit overlap contrast',u,y),row('16  In-context KL (nats)',icl,y),row('17  Head ablation (prob. drop)',h,y)])
    else:
        ref=pd.read_csv(root/'examples.csv').query("kind==@kind and step==8")
        for r,k in zip(result,['link','cosine']):
            assert r[1]==(ref[k]==ref.peak).mean()
    return result

def toy():
    def collect(name):
        data=[]
        for s in [41,42,43]:
            with np.load(old/f'{name}{s}.npz') as z:
                data.append({k:z[k] for k in z.files})
        return {k:np.concatenate([d[k] for d in data]) for k in data[0]}
    p,r,d,u,g=map(collect,['prior','after','prompt','internal','geometry'])
    kl=r['a64_kl']
    assert kl.shape==(192,8) and (kl.argmax(1)<5).sum()==122
    def val(label,score,low=False):return row(label,score,kl,low)
    def local(tag):
        f=d[tag+'_flip']
        return np.stack([f[:,k,k+1:k+4].mean(1) for k in range(5)],1)
    n=d['base_nll'].astype(float)
    drop=np.exp(n)-np.exp(n-d['base_drop'])
    joint=rankdata(n,axis=1)*rankdata(drop,axis=1)
    q=np.stack([abs(d['pre_prompt'][:,k+1:k+4]).mean(1) for k in range(5)],1)
    return [
      val('01  Paired B surprise (nats)',p['b_nll']),
      val('02  Closest B prefix (cosine)',g['hidden'].reshape(192,8,512).max(2)),
      val('03A  First A update (rank product)',joint),
      val('03B  Extra prompt word (|ΔNLL|)',d['pre_words']),
      val('04  High entropy (nats)',p['a_entropy']),
      val('05A  First error step ↓ †',r['first'],True),
      val('05B  Other cue (NLL)',d['pre_rough']),
      val('06  NLL minus next three *',d['pre_slope']),
      val('07  Substitution cost (ΔNLL) *',local('pre')),
      val('08  Post-B cost (ΔNLL) * †',local('post')),
      val('09  Cue effect (|ΔNLL|) ↓ *',q,True),
      val('10  Local minus cue effect *',local('pre')-q),
      val('11  Low entropy (nats) ↓',p['a_entropy'],True),
      val('12  Density (mean cosine)',u['crowd']),
      val('13  Input noise (|ΔNLL|)',d['pre_noise']),
      val('14  Branches (token count)',u['branch12_128']),
      val('15  Unit overlap contrast',u['share12']-u['same12']),
      val('16  In-context KL (nats)',u['icl_true']),
      val('17  Head ablation (prob. drop)',u['heads']),
      val('18  Token split (|ΔNLL|)',u['split'])]
def fmt(row):
    label,hit,a,b=row
    return [label,f'{hit:.2%}',f'{a:.5g}',f'{b:.5g}']
def scores():
    return {k:toy() if k=='toy' else news(k) for k in titles}
def markdown(tabs):
    out=[]
    for k,rows in tabs.items():
        pd.DataFrame(rows,columns=columns).to_csv(root/f'ideas_{k}.csv',index=False)
        out.extend(['### '+titles[k]+' · [CSV](ideas_'+k+'.csv)','',
                    '| '+' | '.join(columns)+' |','|---|---:|---:|---:|'])
        for r in rows:
            out.append('| '+' | '.join(v.replace('|',r'\|') for v in fmt(r))+' |')
        out+=['',notes[k],'']
    return '\n'.join(out)
notes={
'pair':'6,144 pairs, eight B steps. Idea 01 assigns each A prefix the surprise of the true continuation at its nearest B prefix. Idea 02 assigns its maximum cosine over B prefixes. The two rules hit 777 and 1,777 peaks respectively. Mean absolute errors were 5.40 and 5.84 tokens. Always predicting position 1 hit 30.40%.',
'set':'1,536 comparisons, eight steps per group. Each A position has 256 candidate B prefixes. Mean absolute errors were 5.60 and 6.78 tokens respectively. The same checkpoints and some B articles recur across comparisons.',
'toy':'192 answers, eight positions each. Rows marked * require three successors. They use 122 answers with a true peak in positions 1–5 and compare five candidates. † uses observations during or after B. ↓ picks the lowest value. All other rows pick the highest. NLL is negative log probability in nats. The two unnumbered questions about alternative cues and concentration have no proposed per-token predictor. [Their original results](../report1/IDEAS.md) are reported separately.',
'news':'384 highlights, 16 positions, 80 B steps with joint training. Ideas 01 and 02 are new analyses of archived values using all 64 incoming articles. The other rows reuse the available probes. Ideas 04 and 11 rank the same entropy in opposite directions. Unlisted ideas lack a matching score in this analysis.'}
if __name__=='__main__':
    tabs=scores()
    content=markdown(tabs)
    print(content)
    f=root/'README.md'
    a,b=f.read_text().split('<!-- scores -->')
    _,b=b.split('<!-- end scores -->')
    f.write_text(a+'<!-- scores -->\n'+content+'<!-- end scores -->'+b)
