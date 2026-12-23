import pymupdf as f
from PIL import Image
d=f.open('../Shallow-Forget-Experiments.pdf');assert len(d)==len(d.get_toc())==14
im=Image.new('RGB',(4*248,4*340),'#bbbbbb')
for i,p in enumerate(d):
 t=p.get_text()
 assert len(t)>500 and '�' not in t
 a=p.get_pixmap(matrix=f.Matrix(.4,.4));im.paste(Image.frombytes('RGB',(a.width,a.height),a.samples),(i%4*248,i//4*340))
 print(i+1,len(t),t[:35])
im.save('/tmp/pages_sf.png')
