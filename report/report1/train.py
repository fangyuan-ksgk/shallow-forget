"""Optional GPU reproduction, isolated in a fresh run directory. See README."""
import argparse,os,hashlib,sys,subprocess,tempfile,shutil,py_compile
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('track',choices=['toy','news','both'])
ap.add_argument('--gpt2',type=Path)
ap.add_argument('--fineweb',type=Path)
ap.add_argument('--assets',type=Path,help='news folder with pythia/ and parquet files. Otherwise download.')
ap.add_argument('--dry-run',action='store_true')
a=ap.parse_args()
root=Path(__file__).resolve().parent
dst=Path(tempfile.mkdtemp(prefix='train-',dir=root));ex=dst/'experiments';n=ex/'news';n.mkdir(parents=True)
tmp=dst/'ckpt';tmp.mkdir()
print('New working directory',dst,flush=True)
hashes={line[66:]:line[:64] for line in (root/'INPUTS.txt').read_text().splitlines() if len(line)>66 and line[64:66]=='  '}
def check(file,key):
 with file.open('rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=hashes[key]:raise ValueError('Input hash mismatch: '+str(file))
def run(path,script,*args):
 print(path.name,script,*args,flush=True)
 if not a.dry_run:subprocess.run([sys.executable,'-u',script+'.py',*args],cwd=path,check=True)
for path in (root/'experiments').rglob('*.py'):
 if 'pilot' in path.parts:continue
 p=dst/path.relative_to(root)
 text=path.read_text().replace('/tmp/',tmp.as_posix()+'/')
 if p.name=='core.py':text=text.replace("os.path.expanduser('~/route/models/gpt2')",repr(str((a.gpt2 or Path('gpt2')).resolve())))
 if p.name=='retention.py':text=text.replace("os.path.expanduser('~/route/data/fineweb_train_000001.bin')",repr(str((a.fineweb or Path('fineweb_train_000001.bin')).resolve())))
 if p.name=='fetch.py':text=text.replace("for branch in ['main',info['sha']]:","for branch in ['50f5173d932e8e61f858120bcb800b97af589f46']:").replace('160m?blobs=true','160m/revision/50f5173d932e8e61f858120bcb800b97af589f46?blobs=true')
 if p.name=='download.py':text=text.replace('/resolve/main/','/resolve/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/')
 if p.name=='summarize.py':text=text.replace("['out','out_lr2p6e-6']","[]")
 p.write_text(text);py_compile.compile(str(p),doraise=True)
if a.track in ('toy','both'):
 if not a.dry_run:
  if not a.gpt2 or not a.fineweb:ap.error('Supply --gpt2 DIR and --fineweb BIN')
  for key in hashes:
   if key.startswith('models/gpt2/'):check(a.gpt2/Path(key).name,key)
  check(a.fineweb,'data/fineweb_train_000001.bin')
 for step in 'core study paths depth shift single retention early prompt internals metrics summarize signals'.split():run(ex,step)
if a.track in ('news','both'):
 if a.assets:
  if not a.dry_run:
   for p in [a.assets/'pythia',*a.assets.glob('*.parquet')]:
    (n/p.name).symlink_to(p.resolve(),target_is_directory=p.is_dir())
 else:
  (n/'pythia').mkdir();run(n,'fetch');run(n,'download')
 if not a.dry_run:
  for key in hashes:
   if key.startswith('experiments/news/') and not key.endswith('pool.json'):check(dst/key,key)
 run(n,'dataset')
 if not a.dry_run:check(n/'pool.json','experiments/news/pool.json')
 for step in ['news','validate']:run(n,step,'41','42','43','-41','-42','-43')
 for step in ['repair','prospective','compute']:run(n,step)
if a.track=='both':
 for step in ['analyze','results','checks']:run(ex,step)
