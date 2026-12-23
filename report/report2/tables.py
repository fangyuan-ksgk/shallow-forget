"""Render the Idea 2 table with A on rows and B on columns from archived arrays."""
from analyze import load, models, root
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import numpy as np
import pandas as pd
import io

def example():
    return load('n41r0_before')['cos'][52,:,11], load('n41r0_pair_obs')['kl8'][0,52]

def positions(matrix,kl):
    i,j=np.unravel_index(matrix.argmax(),matrix.shape)
    return i+1,j+1,kl.argmax()+1

def render():
    data=pd.read_csv(root/'examples.csv').query("kind=='pair' and step==8")
    out=[]
    labels=range(1,17)
    with ZipFile(root/'idea2_matrices.zip','w') as archive:
        for model in models:
            cos=load(model+'_before')['cos']
            ids=load(model+'_pair_pred')['ids']
            obs=load(model+'_pair_obs')['kl8']
            for r in data[data.checkpoint==model].itertuples():
                a,b=r.item,int(ids[r.branch,0])
                matrix,kl=cos[a,:,b],obs[r.branch,a]
                i,j,peak=positions(matrix,kl)
                assert (b,i,j,peak)==(r.cosine_B,r.cosine,r.cosine_slot,r.peak)
                assert matrix.shape==(16,16) and np.isclose(matrix.max(),r.cosine_sim)
                file=f'{model}/A{a:02d}_B{b:02d}.csv'
                buf=io.StringIO()
                np.savetxt(buf,matrix,delimiter=',',fmt='%.9g',
                    header='A_i/B_j,'+','.join(f'B{k}' for k in labels),comments='')
                header,*lines=buf.getvalue().splitlines()
                csv=header+'\n'+''.join(f'A{k},{line}\n' for k,line in enumerate(lines,1))
                archive.writestr(ZipInfo(file),csv,compress_type=ZIP_DEFLATED)
                if file=='n41r0/A52_B11.csv':
                    (root/'A52_B11.csv').write_text(csv)
                out.append([model,a,b,i,j,matrix.max(),peak,int(i==peak),abs(i-peak),file])
        pairs=pd.DataFrame(out,columns='checkpoint A_item B_item predicted_A_i matched_B_j max_cosine actual_A_peak exact_hit abs_error_tokens matrix_path'.split())
        assert pairs.matrix_path.nunique()==len(data)==6144
        csv=pairs.to_csv(index=False)
        archive.writestr(ZipInfo('idea2_pairs.csv'),csv,compress_type=ZIP_DEFLATED)
        (root/'idea2_pairs.csv').write_text(csv)
    m,kl=example()
    i,j,p=positions(m,kl)
    md=['# Idea 2 · A52 × B11 · Seed 41, forward order','',
        'Rows index the next A token. Columns index the next B token. Each cell is the cosine between the two final hidden states before training on B. Position 1 uses the prompt alone. Article IDs start at 0 and token positions start at 1.','',
        f'**Maximum at ({i}, {j})** with cosine {m.max():.6f}. The prediction is A{i}. After eight updates on B11 the KL peak was A{p}. Exact hit, absolute distance {abs(i-p)} tokens.','',
        '| A ↓ / B → | '+' | '.join(map(str,labels))+' |','|---|'+'---:|'*16]
    for k,row in enumerate(m,1):
        md.append(f'| **{k}** | '+' | '.join(f'**{v:.3f}**' if (k,l)==(i,j) else f'{v:.3f}' for l,v in enumerate(row,1))+' |')
    md+=['','## Measured KL on A after training on B11','',
         '| A position | KL in nats |','|---:|---:|']+[f'| {k} | {v:.6f} |' for k,v in enumerate(kl,1)]
    md+=['','Values above are rounded for display. [Full precision CSV](A52_B11.csv) · Run [tables.py](tables.py) to export all matrices locally · [All predictions and errors](idea2_pairs.csv)']
    (root/'MATRIX.md').write_text('\n'.join(md)+'\n')
    print(pairs.exact_hit.sum(),pairs.abs_error_tokens.mean())

if __name__=='__main__':
    render()
