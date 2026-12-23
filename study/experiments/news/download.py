import requests,os
url='https://huggingface.co/datasets/abisee/cnn_dailymail/resolve/main/3.0.0/'
for name in ['train-00000-of-00003.parquet','validation-00000-of-00001.parquet']:
 r=requests.get(url+name,stream=True,timeout=90)
 print(name,r.status_code,r.headers.get('content-length'))
 if r.status_code==200:
  with open(name+'.part','wb') as f:
   for c in r.iter_content(2**20):f.write(c)
  os.rename(name+'.part',name)
