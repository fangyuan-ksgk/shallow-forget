"""Recompute tables in a new directory without loading models or original articles."""
from pathlib import Path
import sys,shutil,subprocess,tempfile
import pandas as pd
root=Path(__file__).resolve().parent
src=root/'experiments'
dst=Path(tempfile.mkdtemp(prefix='replay-',dir=root))
ex=dst/'experiments'
shutil.copytree(src,ex)
# checks.py only reads the IDs. This is deliberately not a training pool.
ck=ex/'checks.py'
ck.write_text(ck.read_text().replace('news/pool.json','news/article_ids.json'))
v=ex/'verify.py'
v.write_text(v.read_text().replace('/tmp/pages_sf.png','../pages.png'))
q=ex/'summarize.py'
q.write_text(q.read_text().replace("['out','out_lr2p6e-6']","[]"))
v=ex/'verify_order.py'
v.write_text(v.read_text().replace('/tmp/figorder','../figorder'))
regen='prior_results paths concentration temporal probes news/results news/probes news/items news/localization news/combined divergence'.split()
for name in regen:(ex/(name+'.csv')).unlink()
render='--pdf' in sys.argv
steps='metrics summarize signals analyze results checks ordered_checks'.split()+(['report','verify','ordered','verify_order'] if render else [])
with (dst/'run.log').open('w') as log:
 for step in steps:
  print(step,flush=True)
  subprocess.run([sys.executable,step+'.py'],cwd=ex,check=True,stdout=log)
for name in regen:
 p=Path(name+'.csv')
 original=pd.read_csv(src/p);recreated=pd.read_csv(ex/p)
 if name=="concentration":original=original[original.task.isin(["SFT","CPT"])].reset_index(drop=True).astype({"seed":"int64"})
 pd.testing.assert_frame_equal(original,recreated,check_exact=False,rtol=1e-5,atol=1e-7)
print('Matched all 11 regenerated CSV tables, excluding legacy Qwen rows.',dst)
