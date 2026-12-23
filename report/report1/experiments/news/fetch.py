import requests,concurrent.futures,pathlib,hashlib
base='https://huggingface.co/EleutherAI/pythia-160m'
info=requests.get('https://huggingface.co/api/models/EleutherAI/pythia-160m?blobs=true').json()
print(info['sha']);pathlib.Path('revision').write_text(info['sha'])
def fetch(a):
 p=pathlib.Path('pythia')/a['rfilename']
 if p.suffix not in ['.json','.safetensors']:return
 for branch in ['main',info['sha']]:
  r=requests.get(base+'/resolve/'+branch+'/'+p.name,stream=True,timeout=90)
  print(p,r.status_code,r.headers.get('content-length'))
  if r.status_code==200:
   with p.open('wb') as f:
    for c in r.iter_content(2**20):f.write(c)
   if 'lfs' in a:assert hashlib.sha256(p.read_bytes()).hexdigest()==a['lfs']['sha256']
   return
with concurrent.futures.ThreadPoolExecutor(5) as ex:list(ex.map(fetch,info['siblings']))
