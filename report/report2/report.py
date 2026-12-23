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
c=Canvas(pdf,pagesize=(W,H));c.setTitle('Shallow Forget 02 | Does the peak follow B?');c.setAuthor('Shallow Forget • experiment report')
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
 box(36,802,548,1,grid);t(36,824,'PYTHIA-160M   /   CNN-DAILYMAIL                                   RESEARCH NOTES     •     2026-12-23',8.5,mut,'b')
 t(584,824,'%02d    /    06'%n,9,teal,'b','right')
def end():c.showPage()
def sub(y,title):t(36,y,title,13,teal,'b',maxw=548)
def note(y,h,title,body):
 box(36,y,548,h,mint);box(36,y,4,h,teal);t(52,y+24,title,12,teal,'b');para(y+46,body,52,515,10.8,16,limit=y+h-9)
def table(y,widths,rows,h=30,sz=10.7,highlight=()):
 for i,row in enumerate(rows):
  yy=y+i*h;box(36,yy,548,h,navy if not i else mint if i in highlight else white if i%2 else pale);x=36
  for j,(a,w) in enumerate(zip(row,widths)):
   t(x+9 if j==0 else x+w-9,yy+h/2+4,a,sz if i else min(sz,10),white if not i else teal if i in highlight else navy,'b' if not i or i in highlight else 'r','left' if not j else 'right',w-16);x+=w
def percent(f):return f'{100*f:.1f}%' if f!=.0625 else '6.25%'
df=pd.read_csv('matched.csv')
chk=pd.read_csv('by_checkpoint.csv')
ex=pd.read_csv('examples.csv').query("step==8")
ctrl=pd.read_csv('controls.csv').groupby(['kind','rule']).mean(numeric_only=True)
branches=pd.read_csv('branches.csv').query("step==8")
def pick(kind,scope='all',subset='all',step=8):
 return df[(df.kind==kind)&(df.scope==scope)&(df.subset==subset)&(df.step==step)].set_index('rule')
def pct(f):return f'{100*f:.2f}%'
names={'link':'1 · Link each A slot','reverse':'1 · Start from B','cosine':'2 · Closest pair','old':'A surprise','entropy':'A entropy','first':'Always slot 1'}
def results(y,kind):
 d=pick(kind)
 rows=[['Rule','Hit','Other B','Gain (pp)','Error','Within 1']]
 for key,name in names.items():
  z=d.loc[key]
  rows.append([name,pct(z.hit),pct(z.wrong_B_hit),f'{z.gain_pp:+.2f}',f'{z.mae:.2f}',pct(z.within1)])
 table(y,[155,77,82,87,67,80],rows,26,10,(1,3))
page(1,'Report 02','Does the peak move with B?','We held the old model and old articles fixed. For each possible new training input B, we asked where the same old answer would change most. This tests two proposals from the critique of Report 1.')
sub(183,'What the first report missed')
para(209,'Old-answer surprise is a useful baseline. It predicts the same position for every B. The earlier similarity experiment compared representations with outputs, without testing where the loss peak would land.',limit=276)
sub(311,'Exact hits before and after swapping B   /   single article')
t(36,339,'Solid teal uses the right B. Gray tests the prediction against the other Bs for the same old item.',10,mut,maxw=545)
for i,k in enumerate(['link','cosine','old','first']):
 z=pick('pair').loc[k];y=361+i*54
 t(36,y+17,names[k],11,navy,'b')
 for j,v in enumerate([z.hit,z.wrong_B_hit]):
  yy=y+j*16;box(203,yy,291,12,pale);box(203,yy,291*v/.35,12,teal if j==0 else mut)
  t(570,yy+10,pct(v),10,navy,'b' if j==0 else 'r','right')
para(602,'The closest-prefix rule ranked higher on raw accuracy. Linking surprise to A gained more from using the right B. Neither rule beat a fixed first-position guess in this single-article test.',limit=663)
note(678,105,'The harder test is transfer to a group of articles','Using the right group of 16 articles improved linked surprise by 0.33 percentage points and closest-prefix matching by 0.07. A-only baselines cannot register a change by design.');end()
page(2,'Design','One starting point, many futures','Pythia-160M learned topic classification and 16-token highlight recovery from CNN/DailyMail. We reconstructed six A checkpoints from Report 1. Their per-token A log losses matched the saved values exactly.')
sub(174,'For each checkpoint, restore the same weights before every run')
for j,(h1,h2,cap) in enumerate([('A checkpoint','64 old articles','Score before B'),('16 single runs','One article each','256 cells per A'),('4 group runs','16 articles each','4,096 cells per A')]):
 x=36+185*j;box(x,195,177,93,navy if not j else teal);t(x+12,220,h1,13,white,'b');t(x+12,246,h2,11,white);t(x+12,270,cap,10,gold)
para(318,'Each old article supplies 64 input tokens plus a summary marker. For position i, give the model the correct first i−1 highlight tokens. Slot 1 gets the prompt alone. Extract that state both for the old sequence and for the new one.',limit=391)
sub(420,'How we score each prediction')
para(448,'1. Freeze the A model and save predictions. For each B, reset the model and optimizer, then train on that highlight or group for eight steps. Only the highlight loss is active during B.',limit=515)
para(536,'2. At every old slot compare the full next-token distributions using KL(before B ‖ after B) on the identical prefix. Pick the largest KL. Record exact hits, absolute distance in tokens and hits within one position.',limit=610)
para(632,'3. Hold the old article fixed and score each prediction against every other B outcome. Subtract this average hit rate from the matched hit rate. A positive difference means B identity helped.',limit=697)
t(36,747,'3 seeds × 2 topic orders × 20 runs × 64 old articles = 7,680 endpoint predictions per rule.',11,teal,'b',maxw=546)
t(36,770,'The same items recur across interventions. These observations are dependent.',10,mut);end()
page(3,'Idea 01','Link incoming surprise to an old slot','Your question was how to attach a surprising B continuation to an A position without predefined article pairings. We tested two links using the same frozen post-A checkpoint.')
sub(176,'Two choices for the order of matching')
para(203,'A first. For each old position i, find the closest B prefix by cosine. Assign i the negative log probability of the actual B continuation there. Select the A slot with the highest assigned surprise.',limit=260)
para(287,'B first. Find the most surprising new token over all eligible B slots. Then select the A prefix most similar to its predictor state. The two operations need not commute.',limit=347)
sub(371,'Each new article is learned on its own   /   6,144 predictions')
results(389,'pair')
t(36,594,'Other B = same A, different update. Error = mean absolute token distance. Within 1 includes exact hits.',9.5,mut,maxw=547)
para(620,'With A first, using the correct B reduced mean error by 0.25 tokens. More than one A slot tied for highest surprise in 56.6% of cases because slots can select the same B prefix.',limit=680)
note(693,89,'Sensitivity to ties','The primary rule takes the earliest maximum. Sharing credit across tied positions reduced the gain from 2.83 to 1.97 points. This check was exploratory.');end()
page(4,'Idea 02','Find the closest pair of prefixes','Search all 256 cells, including off-diagonal pairs and those with identical next tokens. The winning row is the predicted A position. The winning column is the B position. No answer filter is used.')
sub(179,'Same old article, three different updates')
c.drawImage('matrix.png',36,H-518,548,315)
para(547,'Seed 41, forward order, old item 52. The first three B articles give one hit and two misses. Gold outlines mark cosine maxima. Red bars show the measured KL peaks. The lower plots use separate vertical scales.',limit=610)
para(641,'The first matrix peaks at (14, 15). After 13 old and 14 new tokens, the frozen states are most similar. It predicts old word 14, which is where KL peaked.',limit=700)
note(705,80,'Why the aggregate hit rate is misleading','The cell (1, 1) won 90.5% of single-article searches. In 29% of cases the predicted row hit the peak. Always choosing the first row did slightly better.');end()
page(5,'Scale check','From one B article to sixteen','For each A slot, a group provides 256 candidate B slots. We searched all four thousand and ninety-six cells per old article. This makes article selection part of the rule, before seeing the outcome.')
sub(177,'4 disjoint groups per checkpoint   /   1,536 predictions')
results(197,'set')
para(408,'After eight steps the new highlights had 56.9% token accuracy in groups versus 94.3% when trained singly. The number of updates was matched, but the amount learned and the number of target exposures differed.',limit=481)
sub(507,'When the new input changes, does the prediction change?')
table(525,[215,165,168],[['Pair of B updates','Single article','Group of 16'],['Actual peak moved','74.65%','70.53%'],['Linked surprise moved','89.10%','90.97%'],['Closest prefix moved','12.02%','11.63%'],['Old surprise moved','0%','0%']],28)
note(685,100,'Sensitivity is not accuracy','Linked surprise often moves to the wrong position. Closest-prefix matching usually stays put. Neither reliably tracks a change in the largest-KL slot when a group replaces a single article.');end()
page(6,'Evidence limits','What survives the controls?','The figures below are changes in exact-hit percentage points from using the correct B, compared with another B for the very same old article. They are descriptive comparisons across three seeds and two orders.')
sub(172,'Single-article gains across checkpoints')
rows=[['Seed and order','Linked surprise','Closest pair']]
for z in models:
 g=chk.query("kind=='pair' and step==8 and checkpoint==@z").set_index('rule')
 rows.append([z[1:3]+(' reverse' if z[-1]=='1' else ' forward')]+[f'{g.loc[k].gain_pp:+.2f}' for k in ['link','cosine']])
table(191,[208,175,165],rows,26)
sub(408,'Stricter comparisons   /   single B article')
table(425,[230,150,168],[['Control','Linked surprise','Closest pair']]+[[label]+[f'{pick("pair",scope,subgroup).loc[key].gain_pp:+.2f}' for key in ['link','cosine']] for label,scope,subgroup in [('Same topic swaps','within_topic','all'),('Only if peak changed','moved','all'),('Initially exact highlights','all','mastered')]],27)
para(565,'Some B updates may affect many old articles at the same position. Subtracting the B gain seen when the old article is also wrong leaves 1.28 points for linked surprise and 0.86 for cosine. This exploratory control checks item specificity.',limit=643)
note(662,119,'Interpretation','The strongest evidence is a modest single-article signal. Group results are weak. A high-similarity pair need not mark a true branching point. These experiments assess the two scoring rules, not every possible meaning of competition.');end()
c.save()
