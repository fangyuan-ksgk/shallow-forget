from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from pathlib import Path
import textwrap
from metrics import *
for k,f in [('r','DejaVuSans'),('b','DejaVuSans-Bold'),('s','DejaVuSerif'),('sb','DejaVuSerif-Bold')]:fm.registerFont(TTFont(k,'/usr/share/fonts/truetype/dejavu/'+f+'.ttf'))
W,H=620,848
paper='#F8F7F2';navy='#102B39';teal='#006D65';dark='#0A4349';orange='#AE411C';white='#FFFFFF';mint='#DCF0E9';pale='#E7EDF0';mut='#425F6A';gold='#F6CB7B';grid='#D1DFDF'
pdf='../Shallow-Forget-Experiments.pdf'
c=Canvas(pdf,pagesize=(W,H));c.setTitle('Where forgetting peaks | Shallow Forget experiments');c.setAuthor('Shallow Forget • experiment report')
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
 box(36,802,548,1,grid);t(36,824,'GPT-2   /   PYTHIA-160M                                   RESEARCH NOTES     •     2026-12-23',8.5,mut,'b')
 t(584,824,'%02d    /    14'%n,9,teal,'b','right')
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
def cards(y,items):
 for j,(num,lab) in enumerate(items):
  x=36+j*185;box(x,y,178,83,white);t(x+12,y+35,num,22,teal,'b');t(x+12,y+62,lab,10,mut,maxw=154)
def bars(y,rows,step=36,scale=1,x=219,w=296):
 for i,(lab,v,col) in enumerate(rows):
  yy=y+i*step;t(36,yy+11,lab,10.5,navy,maxw=x-44);box(x,yy,w,13,pale);box(x,yy,w*v/scale,13,col);t(584,yy+11,percent(v),11,col,'b','right')
def tiles(y,arr,labels):
 for j in range(8):t(176+j*54,y-11,str(j+1),10,mut,'b','center')
 for i,row in enumerate(arr):
  t(36,y+i*34+21,labels[i],10,mut,'b')
  for j,v in enumerate(row):
   shade='#'+''.join('%02x'%int((1-v)*a+v*b) for a,b in zip([233,243,239],[0,105,98]))
   box(150+54*j,y+i*34,51,31,shade)
   t(175+54*j,y+i*34+20,f'{v*100:.0f}%',10,white if v>.55 else navy,'b','center')
def read(n):return pd.read_csv(n+'.csv')
d=read('divergence');news=read('news/results');rep=read('news/combined');items=read('news/items');loc=read('news/localization')
sel=items[items.mastered];pr=read('probes').groupby('name').mean();temp=read('temporal').groupby('name').mean()
pg=1;c.bookmarkPage('1');c.addOutlineEntry('Findings', '1');box(0,0,W,H,navy)
t(36,46,'SHALLOW FORGET      /      EXPERIMENT REPORT                                      DECEMBER 2026',10,gold,'b')
t(36,124,'Where forgetting peaks',36,white,'sb',maxw=548)
para(165,'A controlled test of competing memory paths, followed by class-incremental learning on CNN/DailyMail news.',36,538,15,23,white)
t(36,256,'THE CONTROLLED RESULT',10,gold,'b')
t(36,322,'179 / 192',49,white,'b')
para(356,'When we changed one answer token in a competing fact, the largest distribution shift in the old answer landed on that token in 93.2% of cases. Every position was tested equally often.',36,530,13,20,white)
box(36,430,548,1,mut)
t(36,469,'THE NEWS RESULT',10,gold,'b')
t(36,529,'43.8%',42,white,'b')
para(563,'One of 16 tokens accounted for this share of the total KL on average across 128 previously memorized highlights. The top four accounted for 88.1%.',36,536,13,20,white)
box(36,640,548,115,dark)
t(53,667,'Can we use that concentration to repair memories?',12,gold,'b')
para(693,'The evidence is mixed. Targeting the peak helped at a fixed label budget. Full replay did better when allowed to use all labels from the same examples.',53,510,12,18,white)
t(36,810,'02–03   DESIGN & NEWS       04–05   TOY TESTS       06–08   PREDICTION & REPAIR       09–14   NOTES',8.7,gold,'b');end()
page(2,'Design','What counts as a lost key?','We use “key” as a measurable hypothesis. A loss key is the position whose next-token distribution changes most. A repair key is the position whose supervision restores the most memory. The two can differ.')
for j,(name,detail) in enumerate([('Learn A','Store old answers'),('Learn B','Add new facts'),('Probe A','Measure change'),('Repair A','Test recovery')]):
 x=36+139*j;box(x,188,131,75,navy if j!=2 else teal);t(x+10,216,name,13,white,'b');t(x+10,241,detail,10,white)
sub(302,'How the peak is measured')
para(328,'Feed the same correct prefix to both models at each answer position t. Compute KL from the old distribution P to the updated distribution Q over the full vocabulary. The observed path is fixed, even if free generation would have gone off track.',limit=386)
box(36,397,548,63,pale);t(52,421,'Loss at t  =  KL(P at t  ‖  Q at t)',14,teal,'b');t(52,445,'Peak share  =  largest token loss / sum of all token losses',12,navy,'b')
para(490,'Each answer receives equal weight. A flat profile gives 1/T. Selecting the maximum mechanically beats this reference for any uneven profile, so concentration alone cannot establish a retrieval mechanism.',limit=547)
sub(573,'Three outcomes, each with a different meaning')
para(601,'Token accuracy measures the fraction of correct next-token choices with the true prefix supplied. Exact recall requires every answer token to be correct, equivalent to matching the whole target under greedy decoding for the fixed length.',limit=661)
para(685,'Topic accuracy is a separate four-way choice on unseen articles. We never insert the predicted topic into the highlight prompt. This prevents the topic label from automatically becoming the first loss peak.',limit=742)
t(36,778,'All KL values use natural logarithms. Scores on observed paths are empirical, not the full sequence KL.',9.3,mut,maxw=546);end()
page(3,'News experiment','Concentration survives real news','Pythia-160M learned two topics, then two new ones, in both orders. The same model also learned to recover 16 tokens of each article’s highlight. We evaluated 64 old articles per run across three seeds and two orders.')
cards(186,[('384','Old article–run observations'),('128','Exact before learning B'),('3 / 128','Still exact after learning B')])
sub(308,'Share of total KL   /   previously exact highlights')
bars(334,[('One position if uniform',1/16,mut),('Largest position',sel.peak.mean(),teal),('Four positions if uniform',.25,mut),('Largest four positions',sel.top4.mean(),teal)],32)
sub(486,'Separate checks on learning and forgetting')
table(504,[280,134,134],[['Measure','After A','After B'],['Old topics · validation','93.8%','21.4%'],['New topics · validation','11.5%','89.6%'],['Old highlight tokens · training','87.0%','67.9%'],['New highlight tokens · training','16.3%','89.4%']],29)
note(673,111,'Why the mastery filter matters','Across all 384 old items the peak share was 32.6%. On 256 items the model had already missed at least one token. A large KL there may reflect a change between two wrong predictions. One run had no fully memorized items.');end()
page(4,'Two paths','Can another cue recover the answer?','GPT-2 learned 64 pairs of prompts per seed. Both routes led to the same eight-token answer. We then trained on a third route sharing the first identifier with X. All old answers were correct before that update.')
for j,(tag,x,v,col) in enumerate([('Old route X','Code  amber  pine','answer A',teal),('Old route Y','Code  silver  lake','answer A',teal),('New route B','Code  amber  hill','answer B',orange)]):
 y=193+j*49;t(36,y+23,tag,11,col,'b');box(164,y,211,35,white);t(178,y+23,x,12,navy);t(391,y+23,'→',15,mut);box(430,y,154,35,mint if j<2 else pale);t(444,y+23,v,12,col,'b')
t(36,356,'Schematic prompts. Actual identifiers and answers were sampled from single-token words.',9.5,mut)
sub(400,'Complete answers recovered   /   192 paired facts')
table(419,[226,98,98,126],[['B cue condition','X','Y','Either cue'],['Shares part of X','46.4%','50.5%','67.7%'],['Unrelated identifier','50.0%','51.6%','69.8%']],34,11,(1,))
para(555,'Of 103 facts no longer recalled through X, 41 were still recalled through Y. The reverse happened 33 times. Different routes can preserve access to different facts.',limit=612)
note(639,131,'The stronger causal claim remains open','The advantage of Y over X was 4.2 percentage points with overlap and 1.6 without it. The incremental effect was only 2.6 points. The “either” score assumes an oracle can pick the successful cue. It is an upper bound on usable recall.');end()
page(5,'Controlled intervention','Moving the conflict moves the peak','Keep the two old routes and the new query fixed. Choose position k uniformly across eight positions. In the suffix condition, B agrees with A up to k, then gives a different token and a fresh continuation.')
sub(192,'How often did the largest loss land at k?')
t(36,217,'Each cell is based on 24 facts. Columns show the chosen conflict position.',10,mut)
tile=d.groupby(['condition','pos']).hit.mean().unstack().loc[['depth','shift','single']].values
tiles(257,tile,['New suffix','Shift by four','One edit'])
para(389,'Shift by four moves k to the opposite half of the answer for the same fact. One edit changes only token k, so the other seven tokens are identical. The different cue still makes the two answers distinguishable.',limit=450)
table(470,[171,109,134,134],[['Condition','Hits / 192','Hit rate','KL share at k']]+[[name,f'{z.hit.sum()} / 192',percent(z.hit.mean()),percent(z.mass.mean())] for typ,name in [('depth','New suffix'),('shift','Shift by four'),('single','One edit')] for z in [d[d.condition==typ]]],32,10.8,(3,))
para(628,'In 116 of 192 paired facts, the peak tracked both the original and shifted conflict. The first position behaved differently. With no shared answer prefix, only 3 of 24 suffix cases peaked there.',limit=678)
note(695,90,'What the control establishes','A known conflict can locate a peak prospectively in paired synthetic data. In the one-edit condition B also rehearses seven old tokens, which can amplify the concentration.');end()
page(6,'Prospective localization','Surprise predicts risk, with limits','All scores on this page use the model before learning B. Circuit and context probes used verified replays of the old model. A hit means the score selected the largest-KL position. Shuffling preserves position frequencies and breaks individual matches.')
sub(186,'Pythia   /   384 previously trained highlights')
def scoretable(q,keys):
 out=[['Signal','Hit','Shuffle','Gain','Rank ρ']]
 for k,n in keys:
  z=q.loc[k];out.append([n,percent(z.hit),percent(z.shuffle),f'{100*z.gain:+.1f} pp',f'{z.rho:.2f}'])
 return out
keylist=[('NLL','Old token surprise'),('entropy','Old predictive entropy'),('icl_true','Two B examples in context'),('icl_shuffled','B with swapped highlights'),('icl_old','Two old examples'),('contrast','MLP overlap contrast'),('head','Largest single-head effect')]
table(204,[217,79,84,92,76],scoretable(loc.query('subset=="all"').groupby('name').mean(numeric_only=True),keylist),31,10.6,(1,3))
para(480,'Surprise is negative log probability of the correct old token. High surprise and high entropy each hit 18.8% on the previously exact subset, against 9.8% and 9.9% shuffled. Scores can look stronger on facts not mastered initially.',limit=538)
sub(565,'What the in-context control tells us')
para(593,'The in-context score measures how much predictions change after showing B examples without updating weights. Pairing each article with the wrong highlight scored just as well overall. Much of the signal could reflect sensitivity to extra context.',limit=667)
note(682,105,'The new continuation and the old memory differ','On the original toy task, B surprise located 24.5% of B’s own peaks but only 14.6% of X’s peaks. When A and B differed at a single known site, B surprise located 85.9% of X’s peaks.');end()
page(7,'Repair efficiency','A small advantage per label','We repaired 32 of the 64 old articles in each run. The table measures the other 32, which received no repair gradients. Both halves were in the original A training set. New performance is tracked on the trained B highlights.')
def repairrow(k,name,n):
 q=rep[rep.method==('peak' if k=='none' else k)]
 def val(part,met):
  v=q[(q.part==part)&(q.metric==met)]
  return percent(v['base' if k=='none' else 'after'].mean())
 return [name,n,val('held','token'),val('held','exact'),val('all','token')]
choices=[('none','No repair','0'),('first','First token','128'),('random','Random token','128'),('entropy','Highest old entropy','128'),('prior','Highest old surprise','128'),('peak','Observed KL peak','128'),('full','Full, equal labels','128'),('full_compute','Full, same batches','2,048')]
table(181,[179,82,96,96,95],[['Repair rule','Labels','Old token','Old exact','New token']]+[repairrow(*a) for a in choices],31,10.5,(5,6))
para(493,'Peak repair improved old token accuracy by 2.54 percentage points over no repair. Its advantage over equal-label full replay was 0.55 points. It won four of six runs, tied one and lost one. Prior surprise finished only 0.13 points behind peak repair.',limit=565)
sub(590,'Same label count and same compute answer different questions')
para(619,'Each single-token method used 16 articles per step. Equal-label full replay used one article per step. Equal-batch full replay used all 16 labels on all 16 articles and won all six comparisons. We did not measure wall-clock efficiency.',limit=681)
note(696,91,'The gain does not carry over to classification','On unseen old topics, accuracy went from 21.4% to 18.8% after peak repair. The measured benefit concerns old highlight tokens. Full 16-token recall remained low.');end()
page(8,'Variation','The average hides large differences','Each row is a fresh training run. Forward learns sport and politics first. Reverse learns health and crime first. Both use the same sampled articles for a given seed. The mastery count is taken immediately before B.')
a=news.query('group=="a" and step==80').set_index('run')
w=rep.query('part=="held" and metric=="token"').pivot(index=['seed','reverse'],columns='method',values='after')
z=[['Seed / order','Exact / 64','Peak share','Peak repair','Full replay']]
for (s,r),v in w.iterrows():
 run=str(s)+'r'+str(r);z.append([str(s)+('  Reverse' if r else '  Forward'),str(items[items.run==run].mastered.sum()),percent(a.loc[run].peak),percent(v.peak),percent(v.full)])
table(182,[134,93,107,107,107],z,31,10.6)
t(36,420,'Peak share uses all old items. The last two columns report held-out old token accuracy at 128 labels.',9.5,mut,maxw=545)
sub(463,'Three different questions about the same model')
para(492,'1. Did it remember the news? Before B, exact recall ranged from 0 to 49 highlights out of 64. Only five runs contributed to the 128-item mastery analysis. Pooling items gives the strongest learners more weight.',limit=549)
para(578,'2. Did it lose old information? Among mastered items, the original correct token left first place at the KL peak in 121 of 128 cases. In the full set, a KL change could start from an incorrect prediction.',limit=635)
para(669,'3. Did it generalize? On unseen old articles, highlight token accuracy rose from 16.2% to 21.2% during B, even as old topic accuracy collapsed. A distribution shift alone does not imply worse task performance.',limit=726)
t(36,770,'Six paired runs are exploratory. The differences are descriptive, without a significance claim.',10,teal,'b',maxw=538);end()
def panel(y,tag,title,text):
 t(36,y,tag,11,teal,'b');t(120,y,title,12,navy,'b',maxw=456);para(y+23,text,120,455,10.7,15.3,limit=y+90)
 box(36,y+104,548,.8,grid)
page(9,'Individual examples','Where the damage lands','Rows show the first eight previously exact highlights that lost exact recall in seed 41, forward order. Each cell is a percentage of that row’s total KL. Blank cells are below 1%. Darker cells mark more loss.')
h=np.load('news/n41r0.npz')
arr=np.where(h['a0_ok'].all(1)&~h['a80_ok'].all(1))[0][:8]
for j in range(16):t(109+j*30.3,196,j+1,9,mut,'b','center')
for i,ridx in enumerate(arr):
 y=208+30*i
 t(36,y+19,'ID '+str(ridx),10,mut,'b')
 v=h['a80_kl'][ridx];v=v/v.sum()
 for j,u in enumerate(v):
  x=95+j*30.3;w=min(1,u/.55)
  box(x,y,28.8,28,'#'+''.join('%02x'%int((1-w)*a+w*b) for a,b in zip([228,240,235],[0,96,89])))
  if u>=.01:t(x+14.4,y+18,f'{100*u:.0f}',9,white if w>.54 else navy,'b','center')
para(475,'ID 1 concentrates 70% of the loss at position 9. ID 8 has several smaller peaks. Summing by absolute position across articles would blur this difference.',limit=514)
sub(544,'Peak repair versus equal-label replay   /   old token accuracy')
t(36,565,'Difference in percentage points. Negative values favor full replay.',10,mut)
wtab=rep.query('part=="held" and metric=="token"').pivot(index=["seed","reverse"],columns="method",values="after")
for i,((s,r),v) in enumerate(wtab.iterrows()):
 y=585+28*i;gain=100*(v.peak-v.full)
 t(36,y+11,f'{s}   '+('Reverse' if r else 'Forward'),10,mut,'b')
 box(274,y-3,1,21,mut);box(274+min(0,112*gain),y,abs(112*gain),12,teal if gain>0 else orange)
 t(583,y+11,f'{gain:+.2f}',10,navy,'b','right')
t(36,774,'In reverse seed 41, neither approach could recover an initially exact item because there were none.',9.4,mut,maxw=542);end()

page(10,'Annotations  /  01','Prior belief and early learning','These entries follow the handwritten notes. The two repeated idea numbers are identified by topic. Unless stated otherwise, results use the original eight-token GPT-2 task, three seeds and 192 old X routes.')
panel(184,'01','A strong prior for a competing continuation','B surprise gave a 1.4-point advantage over shuffling for the paired old answer. Using the probability gap between the top prediction and the B token gave 2.2 points. Directly aligned conflicts were far more informative (page 5).')
panel(305,'02','Does hidden-state similarity approximate logit similarity?','Across every old–new prefix pair, final-state cosine had mean Spearman correlation 0.12 with centered logit cosine and 0.06 with probability cosine. These similarities are weak substitutes in this model.')
panel(426,'03a','High perplexity and rapid one-step improvement','We multiplied within-answer ranks of initial perplexity and its one-step drop. Starting from pretrained GPT-2 and learning A once gave 10.4% hits. Rehearsing A after mastery gave 13.8%. A separate full-batch B step gave 14.6% for X.')
panel(547,'03b','Robustness to unrelated prompts','Rank positions by absolute change in correct-token log loss. Adding a space hit 14.6% before B and 49.0% after B. Four irrelevant words averaged 12.5% and 52.1%. Damage became easier to detect after it occurred.')
panel(668,'04 / 11','Entropy and its gradient','Before B, high entropy hit 14.6%. Peak tokens averaged 0.00195 nats versus 0.00150 elsewhere, opposing a low-entropy hypothesis. After B, high entropy hit 71.4%. Backward entropy differences hit 15.6% before and 66.7% after, excluding position one.');end()
page(11,'Annotations  /  02','Does a key unlock the next words?','In these tests, “future” means the next three correct tokens. We only compare positions with three successors, keeping 122 old examples whose actual peak was in positions 1–5. Measurements below use log loss in nats.')
panel(184,'05a','When does a word first stop winning?','We checked the top prediction after every B update. Among tokens that ever lost first place, earlier failure correlated weakly with initial perplexity (ρ = 0.07) and more with the first B step’s log-loss increase (ρ = 0.29). The latter needs an update.')
panel(305,'05b','Remove the task-specific query','Replacing the two identifiers with another pair hit 12.0% before B. Dropping both identifiers hit 10.9%. The corresponding after-B results were 12.5% and 15.6%. The rough prompt did not isolate a context-independent peak.')
panel(426,'06','Does a falling block start here?','We subtracted the mean log loss of the next three tokens from the current loss. This hit 25.2% before B versus 21.6% shuffled. After B it hit 97.6%. The latter score includes the damaged token itself, so it is a retrospective diagnostic.')
panel(547,'07 / 08','Replace a word with a question mark','Before B, replacing the peak raised future loss by 2.77 nats versus 2.74 for other eligible words. After B the increases were 3.40 versus 3.25. There was a strong local dependency for many words and little separation specific to the peak.')
panel(668,'09 / 10','Local dependency versus dependence on the query','Changing both identifiers raised future loss after the key by 0.10 nats before B and 0.57 after B. For positions 2–5, removing the peak after B cost 3.45 nats versus 1.36 for removing its predecessor. Distance to the future words differs in this control.');end()
page(12,'Annotations  /  03','Geometry, circuits and context','The final six notes test model internals. For the feed-forward, in-context and head tests we also replayed all six Pythia A runs. The maximum difference in old-token log loss from the original runs was zero.')
panel(184,'12 / 13','Crowding and perturbation','Mean cosine to eight nearest old predictor states hit 8.3%. With noise at 10% of embedding norm, absolute log-loss change hit 13.0% before B and 79.7% after. Replacing the previous token gave 13.0% both times. Neither forecast was strong.')
panel(305,'14','A prefix tree in representation space','We clustered prefix states by cosine distance and counted distinct continuations per cluster. At layers 4, 8 and 12 with cuts at 64 or 128 clusters, hit rates ranged from 10.7% to 13.1%. This tests local branching, not a full learned trie.')
panel(426,'15','Shared feed-forward units','Take the top 64 active units, compute maximum Jaccard overlap with B prefixes giving a different token, then subtract the same-token maximum. The last layer hit 23.2% versus 13.4% shuffled. On news it hit 15.5% versus 11.7%.')
panel(547,'16','In-context KL and attention changes','Two B demonstrations produced 13.5% hits on GPT-2. Attention shift hit 11.5% using total variation, or 16.1% when restricted and renormalized over the old context. Swapping B answers still gave 14.6% for KL. News results appear on page 6.')
panel(668,'17 / 18','Single heads and alternate tokenization','We zeroed each of 144 heads separately. Maximum correct-token probability drop hit 20.3% on GPT-2 and 6.25% on news. Splitting each GPT-2 answer word into two tokens with identical decoded text hit 9.9% by absolute log-probability change.');end()
page(13,'Toy repair','What transfers to other facts?','We selected 32 X-route facts for repair and withheld the other 32 from repair. All 64 had been learned in stage A. The bars show how often all eight words of a withheld answer were recovered after 16 updates.')
sub(179,'Exact recall on the withheld half of X')
toy=read('repair');last=toy[toy.step==16].groupby('method').mean(numeric_only=True)
bars(203,[('No repair',toy[toy.step==0].held.mean(),mut)]+[(n,last.loc[k,'held'],col) for n,k,col in [('First word','first',mut),('Random word','random',mut),('Full, equal labels','full_equal_labels',mut),('Observed peak','peak',teal),('Full, same batches','full_equal_steps',orange)]],35)
sub(444,'Where does the benefit appear?')
table(462,[205,106,128,109],[['Repair rule','Seen X','Withheld Y','New B']]+[[n,percent(last.loc[k,'seen']),percent(last.loc[k,'alt_held']),percent(last.loc[k,'B'])] for k,n in [('random','Random word'),('full_equal_labels','Full, equal labels'),('peak','Observed peak'),('full_equal_steps','Full, same batches')]],29,10.7,(3,))
para(639,'Peak repair recovered 68 of 96 withheld X answers, compared with 66 for equal-label full replay. The clearer improvement was on the facts directly repaired. New exact recall remained above 98% in every arm.',limit=692)
note(704,84,'Reading the budgets','Peak and random replay used 256 labels. Full replay used either 256 labels on smaller batches or 2,048 on the same batches. All used learning rate 5e−6.');end()

page(14,'Methods','How to read and reproduce the work','Only the user’s annotations and requested dataset extensions are included. These are exploratory measurements on pretrained models. No universal claim about every training regime follows from these runs.')
panel(184,'News','CNN/DailyMail 3.0.0   /   Pythia-160M','The first 240 characters had to match one topic lexicon only. We used 32 training and 16 validation items per topic per seed. A 64-token article prefix prompts either a four-label choice or the first 16 highlight tokens. The labels are heuristic, not official.')
panel(305,'Training','Class-incremental without a task ID','The joint objective is highlight cross-entropy plus 0.15 times four-way classification loss. AdamW trained A for 160 steps at 3e−5, then B for 80 at 2e−5, batch 16. A higher-rate pilot overfit and is excluded. No old-task replay occurred during B.')
panel(426,'Toy','GPT-2   /   two routes to eight words','Each seed trained both cue routes for 200 steps at 1e−4, then B for 64 at 4e−5. A separate 32-step FineWeb continuation at 1e−5 gave 50.7% mean peak share versus 62.8% for synthetic B. The flat reference is 12.5%. These training budgets differ.')
panel(547,'Repair','Report supervision and exposure separately','News repair used eight steps at 3e−6. Old news examples with even indices supplied gradients. Odd indices tested transfer. A surprise score can be computed before B but still needs the old target. Peak selection uses both model states. Neither is storage-free.')
panel(668,'Audit','Seeds 41, 42, 43   /   example-level snapshots','Seeds may reuse articles. Shuffled hit = dot product of predicted and actual position frequencies per run. Predictor ties split credit. Rank ρ is Spearman across tokens, averaged by run. The adjacent experiments folder holds scripts, CSVs, logs and arrays.');end()
c.save()
