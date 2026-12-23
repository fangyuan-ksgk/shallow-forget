import pymupdf as f
from PIL import Image
d=f.open('../Shallow-Forget-Idea-by-Idea.pdf')
assert len(d)==30==len(d.get_toc())
assert {l['page'] for l in d[1].get_links()}==set(range(2,30))
for i,p in enumerate(d):
 assert len(p.get_text())>400 and '�' not in p.get_text()
 if i>=2:assert p.get_links()[0]['page']==1
 for b in p.get_text('dict')['blocks']:
  for l in b.get('lines',[]):
   for s in l['spans']:
    if s['size']<7.6:print(i+1,s['size'],s['text'])
 if i in [1,4,8,13,16,21,23,26,28]:
  p.get_pixmap(matrix=f.Matrix(.7,.7)).save('/tmp/figorder%d.png'%i)
print(len(d),'pages, bookmarks and navigation checked')
