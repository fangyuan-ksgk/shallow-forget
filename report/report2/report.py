from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pathlib import Path
import textwrap
from analyze import *
for k,f in [('r','DejaVuSans'),('b','DejaVuSans-Bold'),('s','DejaVuSerif'),('sb','DejaVuSerif-Bold')]:fm.registerFont(TTFont(k,'/usr/share/fonts/truetype/dejavu/'+f+'.ttf'))
W,H=620,848
paper='#F8F7F2';navy='#102B39';teal='#006D65';dark='#0A4349';orange='#AE411C';white='#FFFFFF';mint='#DCF0E9';pale='#E7EDF0';mut='#425F6A';gold='#F6CB7B';grid='#D1DFDF'
pdf='Shallow-Forget-Report-2.pdf'
c=Canvas(pdf,pagesize=(W,H));c.setTitle('Shallow Forget 02 | Which scores identify the loss key?');c.setAuthor('Shallow Forget • experiment report')
def box(x,y,w,h,col):
 c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def t(x,y,a,size=11,col=navy,font='r',align='left',maxw=None):
 a=str(a);w=fm.stringWidth(a,font,size)
 if maxw and w>maxw:print('WIDTH',pg,a,w,maxw);size*=maxw/w;w=maxw
 if align=='right':x-=w
 if align=='center':x-=w/2
 assert 0<=x and x+w<W and y<H,(a,x+w)
 c.setFillColor(HexColor(col));c.setFont(font,size);c.drawString(x,H-y,a)
def para(y,a,x=36,w=548,sz=11.4,step=17,col=navy,limit=None):
 line=''
 for word in a.split()+['']:
  new=(line+' '+word).strip()
  if not word or fm.stringWidth(new,'r',sz)>w:
   t(x,y,line,sz,col);y+=step;line=word
  else:line=new
 if limit and y-step>limit:print('LONG',pg,a[:36],y-step,limit)
 return y
def page(n,tag,title,lead):
 global pg
 pg=n;c.bookmarkPage(str(n));c.addOutlineEntry(title,str(n));box(0,0,W,H,paper)
 t(36,34,'SHALLOW FORGET     /     '+tag.upper(),9,teal,'b');t(584,34,'EXPERIMENTS     •     DEC 2026',9,mut,'b','right')
 box(36,48,548,1,grid);t(36,87,title,23,navy,'sb',maxw=548)
 para(118,lead,sz=11.6,limit=171)
 box(36,802,548,1,grid);t(36,824,('GPT-2   /   SYNTHETIC FACTS' if n==2 else 'PYTHIA-160M   /   CNN-DAILYMAIL')+'                             RESEARCH NOTES     •     2026-12-23',8.5,mut,'b')
 t(584,824,'%02d    /    05'%n,9,teal,'b','right')
def end():c.showPage()
def sub(y,title):t(36,y,title,13,teal,'b',maxw=548)
def note(y,h,title,body):
 box(36,y,548,h,mint);box(36,y,4,h,teal);t(52,y+24,title,12,teal,'b');para(y+46,body,52,515,10.8,16,limit=y+h-9)
def table(y,widths,rows,h=30,sz=10.7,highlight=()):
 for i,row in enumerate(rows):
  yy=y+i*h;box(36,yy,548,h,navy if not i else mint if i in highlight else white if i%2 else pale);x=36
  for j,(a,w) in enumerate(zip(row,widths)):
   t(x+9 if j==0 else x+w-9,yy+h/2+4,a,sz if i else min(sz,10),white if not i else teal if i in highlight else navy,'b' if not i or i in highlight else 'r','left' if not j else 'right',w-16);x+=w
from scores import scores, fmt, columns
tabs=scores()
def panel(y,k,h=30):
 rows=[columns]+[fmt(r) for r in tabs[k]]
 table(y,[213,94,107,134],rows,h,10.1)
page(1,'Report 02   /   CNN–DailyMail','Which scores identify the loss key?',
     'The key is the old answer position with the largest change in its next-token distribution after learning B. We use full-vocabulary KL on the same correct prefix before and after training.')
sub(185,'One B article at a time   /   6,144 comparisons')
panel(203,'pair',32)
para(327,'Idea 01 hit 777 peaks with mean absolute error 5.40 tokens. Idea 02 hit 1,777 peaks with mean absolute error 5.84 tokens. Always choosing position 1 hit 30.40%.',limit=384)
sub(407,'Groups of 16 B articles   /   1,536 comparisons')
panel(425,'set',32)
para(550,'With groups, the two rules hit 142 and 208 peaks. Their mean absolute errors were 5.60 and 6.78 tokens. Training lasted eight steps in both settings.',limit=598)
note(626,150,'How to read the three columns',
     'Predictability is the percentage of cases where the chosen position equals the true key. The other columns average each idea’s score at the true key and over the other 15 tokens, including cases where the prediction missed. Compare means within a row. A higher average at keys can coexist with low accuracy when choosing one token per answer.');end()

page(2,'Report 01 revisited   /   GPT-2','Synthetic facts in annotation order',
     'Three seeds, 64 facts each, eight tokens per answer. The target is the largest KL after 64 B updates. Each row uses one score. NLL is negative log probability in nats. A downward arrow selects the lowest value. Other rows select the highest.')
panel(181,'toy',22)
para(674,'* Ideas 06–10 require three following tokens. The table includes 122 answers whose actual key lies in positions 1–5. Each prediction has five eligible positions. Other rows use all 192 answers. Tied predictions share credit.',sz=10.6,step=15,limit=721)
para(744,'† Ideas 05A and 08 use information from B training. First error is set to step 65 if a token never failed. The unnumbered cue and concentration questions have no per-token scoring rule.',sz=10.6,step=15,limit=783);end()

page(3,'Report 01 revisited   /   CNN–DailyMail','Training on the full news dataset',
     'Pythia-160M learned 64 incoming articles over 80 steps with both highlight and topic losses. The six checkpoints give 384 old highlights. This experiment has a different training objective and duration from page 1.')
sub(181,'All 16 positions per highlight   /   384 keys and 5,760 other tokens')
panel(202,'news',30)
para(478,'Ideas 01 and 02 use the saved pre-training scores for all 1,024 incoming prefix positions in each checkpoint. The other rows use the probes available in the original news experiment.',limit=540)
para(562,'Ideas 04 and 11 use the same entropy values. Choosing the highest entropy hits 24.74% of peaks. Choosing the lowest hits 0.78%. The two group means stay the same because the score itself is unchanged.',limit=627)
note(656,124,'Which scores depend on B?',
     'The two entropy rules use only the old model and A. The same holds for head ablation. Linked surprise, closest prefix, unit overlap and in-context KL use B. The scores alone cannot establish that a token causes a loss of recall.');end()

page(4,'Design   /   Single and grouped updates','How each A token gets a score',
     'A is a set of 64 old news articles. B is the incoming article or group. Each highlight has a prompt of 64 article tokens and a summary marker. Position 1 uses the prompt alone. Position i adds the first i−1 true highlight tokens.')
sub(190,'01   Surprise of the incoming continuation')
para(218,'For each A position, find the most similar B prefix using the frozen model’s final hidden states. Score that A position by the negative log probability of the actual B token following the matched prefix. Predict the A position with the highest score.',limit=292)
sub(326,'02   Similarity of the nearest prefix')
para(354,'Use the same matches. Score each A position by its highest cosine similarity to a B prefix. The predicted key is the row of the largest cosine. All 256 cells are eligible for a single article, including matching next tokens and off-diagonal pairs.',limit=429)
sub(460,'Evaluate against the actual peak')
para(488,'For each seed and topic order, freeze both predictions. Restore the same A checkpoint for each B and train only on the new highlights. Find the highest KL across the 16 old positions. The earliest maximum wins in both rules. For Idea 01, 56.6% of single-article cases had ties.',limit=578)
note(617,153,'What changed from Report 1?',
     'The earlier news surprise baseline used only A. The earlier geometry study correlated hidden-state similarities with output similarities. Here we directly compare predictions with the KL peak for each B. These tables reanalyze saved measurements. The same six checkpoints and articles recur, so the observations are dependent.');end()

page(5,'Worked example   /   Single article','One old highlight, three B articles',
     'Seed 41, forward order, A article 52. The gold box marks the largest cosine before learning B. The red bar marks the largest KL on A afterward. The horizontal axis of the lower plots is the A position. Vertical scales differ.')
c.drawImage('matrix.png',36,H-492,548,315)
table(510,[107,134,96,83,128],[['B article','Maximum (A, B)','Actual key','Hit','Distance (tokens)'],
 ['11','(14, 15)','14','Yes','0'],['31','(16, 5)','14','No','2'],['25','(16, 16)','13','No','3']],26,10,(1,))
note(642,133,'Why the first position matters',
     'In the first example the closest prefixes follow 13 A tokens and 14 B tokens, giving a correct prediction of A position 14. Across all 6,144 pairs, the rule chose A position 1 in 5,578 cases. This dependence on position limits its ability to track changes when B varies.');end()
c.save()
