"""Plot the balanced conflict intervention from the per-fact records."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
root = Path(__file__).resolve().parents[1]
with (root / 'report/report1/experiments/divergence.csv').open() as f:
    rows = list(csv.DictReader(f))
pic = Image.new('RGB', (1550, 562), '#102B39')
draw = ImageDraw.Draw(pic)
def label(x, y, text, size, color='#FFFFFF', bold=False, anchor='lm'):
    style = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    font = ImageFont.truetype(style,size)
    draw.text((x,y),text,font=font,fill=color,anchor=anchor)
label(44,62,'How often did the largest loss land at the conflict?',42,bold=True)
label(44,121,'GPT-2   /   24 facts per position   /   Correct localizations out of 24',26,'#B1D6D4')
for j in range(8):
    label(401+125*j,198,'Word '+str(j+1),23,'#B1D6D4',anchor='mm')
label(1438,198,'Overall',24,'#F6CB7B',True,'mm')
for i,(key,title) in enumerate([('depth','Different suffix'),('shift','Shift by four'),('single','Single edit')]):
    top=230+87*i
    label(44,top+37,title,28,bold=True)
    total=0
    for j in range(8):
        vals=[r['hit']=='True' for r in rows if r['condition']==key and int(r['pos'])==j+1]
        assert len(vals)==24
        h=sum(vals)
        total+=h
        rgb=tuple(round(a+(b-a)*h/24) for a,b in zip((34,62,76),(107,227,199)))
        x=401+j*125
        draw.rounded_rectangle((x-58,top,x+58,top+75),radius=7,fill=rgb)
        label(x,top+38,str(h),31,'#102B39' if h>=11 else 'white',True,'mm')
    label(1438,top+38,f'{total/192:.1%}',30,'#F6CB7B',True,'mm')
label(44,527,'The single-edit condition rehearses the other seven words. All three conditions use aligned synthetic answers.',22,'#B1D6D4')
pic.save(root/'report/report1/conflict.png')
