import re,glob,random,numpy as np,pyarrow.parquet as pq,json
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('pythia',local_files_only=True)
topics={'sport':'football|soccer|striker|midfielder|goalkeeper|premier league|tennis|touchdown|baseball','politics':'parliament|election|senator|republican|democrat|prime minister|ballot|congress','health':'cancer|disease|patients|vaccine|surgery|diabetes|virus|doctors|treatment','crime':'murder|robbery|arrested|sentenced|manslaughter|jail|prosecutors|charged with'}
def prepare():
 out={};seen=set()
 for split,n in [('train',128),('validation',64)]:
  pool=[[] for _ in topics]
  for batch in pq.ParquetFile(glob.glob(split+'*.parquet')[0]).iter_batches(2048):
   for d in batch.to_pylist():
    a=' '.join(d['article'].split());h=' '.join(d['highlights'].split())
    if len(a)<500 or len(h)<110 or h in seen or a[:200] in seen:continue
    labels=[i for i,k in enumerate(topics.values()) if re.search(r'\b('+k+r')\b',a[:240].lower())]
    if len(labels)!=1:continue
    i=labels[0]
    if len(pool[i])>=n:continue
    x=tok.encode(a[:500]);y=tok.encode(' '+h)
    if len(x)<64 or len(y)<16:continue
    pool[i].append([d['id'],x[:64],y[:16]])
    seen.update([h,a[:200]])
   if min(map(len,pool))>=n:break
  print(split,list(map(len,pool)),[tok.encode(' '+k) for k in topics])
  assert min(map(len,pool))==n
  out[split]=pool
 json.dump(out,open('pool.json','w'))
if __name__=='__main__':prepare()
