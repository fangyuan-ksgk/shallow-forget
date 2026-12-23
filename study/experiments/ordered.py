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
pdf='../Shallow-Forget-Idea-by-Idea.pdf'
c=Canvas(pdf,pagesize=(W,H));c.setTitle('Every idea in annotation order | Shallow Forget experiments');c.setAuthor('Shallow Forget • experiment report')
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
 box(36,802,548,1,grid);t(36,824,'GPT-2   /   PYTHIA-160M                                   ANNOTATION ORDER     •     INDEX ↗',8.5,mut,'b')
 t(584,824,'%02d    /    30'%n,9,teal,'b','right')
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
def link(n,x,y,w,h):c.linkRect('',str(n),(x,H-y-h,x+w,H-y),relative=0,thickness=0)
def end():
 if pg!=2:link(2,36,800,425,42)
 c.showPage()
index=[
('01','The old model’s prior',5),('↳','Two paths to one memory',5),('↳','Concentration and repair',5),('02','Representation vs. logits',6),('03A','How fast a token is learned',7),('03B','Irrelevant prompt prefixes',8),('04','Entropy and its slope',8),('05A','Order of forgetting',8),('05B','Remove the original cue',9),('06','Falling perplexity blocks',10),('07','Remove a word before B',10),('08','Repeat the removal after B',11),('09','Perturb the query',11),('10','Local vs. distant dependence',11),('11','The low-entropy hypothesis',12),('12','Crowded representations',15),('13','Noise and token replacement',15),('14','Branching in geometric space',18),('15','Shared feed-forward units',21),('16','Learning through examples',22),('17','Single-head dependence',22),('18','Alternative tokenization',23)]
pg=1;c.bookmarkPage('1');c.addOutlineEntry('Shallow Forget', '1');box(0,0,W,H,navy)
t(36,49,'SHALLOW FORGET     /     EXPERIMENT NOTEBOOK',11,gold,'b')
t(36,132,'Where forgetting begins',36,white,'sb',maxw=546)
t(36,180,'Every idea in annotation order',21,white,'s')
para(228,'Can we predict which word a model will forget, explain why it matters, and use that knowledge to restore the answer?',36,535,14,21,white)
p,r=load(41);ii=2;K=r['a64_kl'][ii];words='unclear usual losing usually headed resolved suspicious lect'.split()
for j,v in enumerate(K):
 x=36+j*69;h=max(2,165*v/K.max());box(x,500-h,63,h,gold if j==4 else '#4BB6A5')
 t(x+31,523,words[j],10,white,'r','center',62)
t(36,306,'ONE REAL GPT-2 ANSWER     /     CHANGE IN EACH WORD’S PREDICTION',10,gold,'b')
para(567,'The fifth word, “headed,” accounts for '+percent(K.max()/K.sum())+' of the measured loss in this example. We’ll follow it through the experiments to see which tests find it and which point elsewhere.',36,530,13,20,white)
box(36,661,548,85,dark);t(54,695,'18 numbered ideas     /     2 repeated labels     /     2 opening proposals',11,gold,'b',maxw=510)
t(54,723,'Open the clickable index  →',13,white,'b');link(2,36,661,548,85)
t(36,809,'GPT-2     +     PYTHIA-160M                                         CNN/DAILYMAIL    •    DECEMBER 2026',9,white,'b');end()
page(2,'Contents','Your notes, in the order you wrote them','Each question has its own page. Your notes use #3 and #5 twice, so A and B mark their order of appearance. The two unnumbered proposals on the opening page stay beside #1.')
for j,(num,lab,orig) in enumerate(index):
 y=188+j*23;box(36,y-15,548,22,white if j%2==0 else pale);t(47,y,num,10,teal,'b');t(100,y,lab,11);t(405,y,'Atlas p. '+str(orig),9.5,mut);t(566,y,'%02d'%(5+j),11,teal,'b','right');link(j+5,36,y-15,547,22)
for j,(n,lab) in enumerate([(3,'Experiment setup'),(4,'Worked example'),(27,'Move the conflict'),(28,'News repair'),(29,'What transfers?'),(30,'Methods & sources')]):
 x=36+(j%3)*185;y=710+int(j/3)*40;box(x,y,178,35,navy);t(x+8,y+22,str(n).zfill(2),10,gold,'b');t(x+32,y+22,lab,10,white);link(n,x,y,178,35)
end()
page(3,'Design','Two experiments, one measurement','A is what the model first learns. B is the new material that might interfere with A. We compare the model immediately before and after B, using exactly the same old questions.')
sub(189,'GPT-2   /   Can a second cue retrieve the same answer?')
para(214,'For each of three seeds, GPT-2 learned 64 invented facts. Each had two different identifiers, X and Y, leading to one eight-word answer. B added 64 facts with new answers. Each new identifier shared the first word of X.',limit=273)
table(288,[121,192,235],[['Stage','Actual cue','First three answer words'],['A   /   X','Code stores rule:','unclear usual losing …'],['A   /   Y','Code provision agric:','unclear usual losing …'],['B','Code stores includes:','several usual several …']],30)
sub(445,'Pythia-160M   /   Does the result extend to news?')
para(471,'CNN/DailyMail articles were grouped by keywords. In forward order A was sport and politics, B was health and crime. Reverse order swapped them. Each seed ran both orders. The model saw 32 articles per topic and 16 more per topic for validation.',limit=530)
para(556,'Given 64 article tokens, the model either chose one of four topic labels or continued the first 16 highlight tokens. These were separate prompts. The answer never included the predicted topic label.',limit=609)
note(636,145,'What a “key” means here','At each position, give the model all the correct earlier tokens. Measure how much its next-token probability distribution changed using KL divergence. The largest value defines the loss key. Whether supervising that position repairs the memory is a separate experiment.');end()
page(4,'Worked example','Follow one fact through every test','The example on the cover is seed 41, item 2, the third item in the file. Positions below are one-based. The generated words were intentionally random. Even the odd-looking final fragment “lect” is a single vocabulary token.')
table(184,[77,130,111,110,120],[['Slot','Old word','B word','Old KL','First miss']]+[[str(i+1),word,'several usual several Syrian Houston node opin define'.split()[i],f'{K[i]:.5f}',str(v) if v<65 else 'None'] for i,(word,v) in enumerate(zip(words,r['first'][ii]))],30,11,(5,))
para(487,'Word 6 first fell out of first place at step 10. By the end of training, word 5 had changed most. The alternate cue Y still recovered all eight words. The earliest error, final peak and ability to retrieve the answer are different measurements.',limit=549)
sub(576,'How to read the following pages')
para(602,'Hit rate asks how often a score chose the peak. Shuffle keeps the same preferred positions but swaps predictions across examples within a run. Rank ρ measures whether higher scores accompany larger KL across all tested positions.',limit=658)
para(689,'Surprise is the negative log probability of the correct word. Perplexity is its exponential. Entropy measures uncertainty across all possible words. Log losses, entropy and KL use natural logarithms. Each example illustrates one fact. Conclusions use the full sample.',limit=773);end()
P=np.load('prompt41.npz');U=np.load('internal41.npz');G=np.load('geometry41.npz')
def fmt(v):
 if not np.isfinite(v):return '—'
 if v==0:return '0'
 if abs(v)<.001:return ('%.1e'%v).replace('e-0','e−')
 return ('%.3f'%v).rstrip('0').rstrip('.')
def begin(n,title,question):
 num,lab,orig=index[n-5];page(n,('Opening proposal' if num=='↳' else 'Idea '+num)+'     /     Atlas page '+str(orig),title,question)
def brief(n,title,q,setup,example,rows,head,data,meaning,limit,src):
 begin(n,title,q)
 sub(169,'How we tested it');para(193,setup,sz=11.2,step=16,limit=247)
 box(36,261,548,159,white)
 t(48,281,'WORKED EXAMPLE    /    SEED 41, ITEM 2',9,teal,'b')
 para(303,example,48,522,10.7,15,limit=334)
 for i,word in enumerate(words):
  x=132+i*56
  t(x+26,355,word,9,orange if i==4 else mut,'b' if i==4 else 'r','center',53)
 for j,(name,vals) in enumerate(rows):
  y=363+25*j;t(45,y+15,name,9.3,mut,'b',maxw=85)
  vals=np.array(vals,dtype=float)
  for i,v in enumerate(vals):
   x=132+56*i;highlight=np.isfinite(v) and v==(np.nanmin(vals) if n==12 and j==0 else np.nanmax(vals))
   box(x,y,53,22,teal if highlight else '#FBE6DA' if i==4 else pale)
   t(x+26,y+15,fmt(v),9.3,white if highlight else navy,'r','center',50)
 t(37,438,('Teal marks the earliest miss and the largest final loss. Orange type marks the final peak.' if n==12 else 'Teal marks each row’s maximum. Orange type marks the actual peak. A dash means outside the test.'),9.4,mut,maxw=548)
 sub(469,'Across the experiment')
 table(483,[218,108,108,114],[head]+data,26,10.4)
 para(641,meaning,sz=11.3,step=16,limit=693)
 note(706,78,'What this test leaves open',limit)
 t(36,797,src,8.3,mut,maxw=546);end()
def V(a):return a[ii]
def pad(a,l=0):return np.pad(np.array(a,float),(l,8-len(a)),constant_values=np.nan)
def pair(s,x):return [(s,x),('Final KL',K)]
def frac(x):return f'{100*x:.1f}%'
def stats(name,z):return [name,frac(z.hit),frac(z.shuffle),f'{z.rho:.2f}']
def R(name,k):return stats(name,pr.loc[k])
def T(name,k):return stats(name,temp.loc[k])
def N(name,k):return stats(name,loc[(loc.subset=='all')&(loc.name==k)].mean(numeric_only=True))
def minus(name,k):
 v=[]
 for s in seeds:
  q,h=load(s);m=np.load(f'internal{s}.npz')
  x=q['a_entropy'] if k=='H' else h['a64_entropy'] if k=='Hpost' else m[k]
  v.append(metrics(-x,h['a64_kl']))
 return stats(name,pd.DataFrame(v).mean())
scorehdr=['Scoring rule','Hit rate','Shuffle','Rank ρ']
prior=read('prior_results').groupby(['target','score']).mean()
brief(5,'When the new word is unexpected','If the old model strongly expects a different word in B, does that tell us where A will be forgotten?','Before learning B, score every correct B word by its surprise. Test the most surprising position against the largest change on B itself, then against the same position in the paired old X and Y answers.','Columns use X’s words. The B row scores its own words at those slots. At slot 5, B’s “Houston” was most surprising, and X’s “headed” suffered most.',pair('B surprise',V(p['b_nll'])),scorehdr,[stats('B surprise → B change',prior.loc[('b','nll')]),stats('B surprise → X loss',prior.loc[('a','nll')]),stats('B surprise → Y loss',prior.loc[('y','nll')]),N('Old surprise → news loss','NLL')],'The example is a hit. Across the toy data, new-token surprise was better at locating B’s own learning. On news, the old target’s surprise gave a strong baseline.','Old-target surprise requires the original answer. It tests a different prediction from scoring the incoming examples alone.','prior_results.csv  /  news/localization.csv  /  study.py')
begin(6,'Two routes to the same memory','If one cue stops working, can a different cue still retrieve the exact answer? Here B shares one identifier with X. Its answer is sampled independently.')
sub(179,'What changed in B')
para(205,'We trained two copies of the same model from the same A checkpoint. One learned B with a partially shared identifier. The control learned the identical B answers under unrelated identifiers.',limit=258)
table(272,[180,184,184],[['Actual example','X  /  stores rule','Y  /  provision agric'],['Before B','All eight correct','All eight correct'],['After overlapping B','Missed the answer','All eight correct']],32)
sub(406,'All 192 pairs after overlapping B')
for j,(lab,num,col) in enumerate([('Both succeed',56,teal),('Only X',33,mut),('Only Y',41,orange),('Neither',62,navy)]):
 x=36+j*138;box(x,426,133,77,col);t(x+11,459,num,22,white,'b');t(x+11,486,lab,11,white)
para(536,'Of the 103 facts X missed, Y recovered 41. Looking in the other direction, X recovered 33 of the 95 facts missed by Y. The model sometimes retained access through only one cue.',limit=586)
table(602,[224,98,98,128],[['Condition','X exact','Y exact','Y advantage'],['Overlap','46.4%','50.5%','4.17 points'],['Unrelated control','50.0%','51.6%','1.56 points']],27)
note(704,82,'What remains uncertain','The extra advantage from overlap was 2.60 points. Two independently stored copies could also produce different recall through X and Y.');end()
begin(7,'How concentrated is memory loss?','Your next proposal asks how much loss falls on a few positions and whether repairing those positions gives more retention per supervised token.')
sub(181,'How we tested it')
para(206,'Within each answer, divide the largest token KL by the sum across all positions. Average these shares across answers. If eight positions lost equally, each would account for 12.5%.',limit=255)
box(36,273,548,77,white);t(49,301,'“headed” in the running example',12,teal,'b')
t(49,333,f'{K[4]:.3f} nats at word 5   ÷   {K.sum():.3f} nats across the answer   =   {percent(K[4]/K.sum())}',13,navy,'b')
sub(388,'Average share at the most affected position')
bars(410,[('GPT-2 · synthetic B',.627954,teal),('GPT-2 · FineWeb',.506844,teal),('News · all 384',items.peak.mean(),mut),('News · mastered 128',sel.peak.mean(),teal)],34,1)
para(570,'On news, a flat profile is 6.25%. The four largest positions accounted for 88.1% among initially exact highlights. The top position alone carried 43.8%. Qwen results from earlier work are outside this comparison.',limit=621)
para(654,'Repairing the peak reached 70.8% held-out exact recall on GPT-2 versus 68.8% for equal-label full replay. The news repair comparison is on page 28.',limit=694)
note(708,78,'Why the distinction matters','Any uneven profile beats the flat reference by construction. Concentration alone cannot tell us which token controls retrieval.');end()
geo=[]
for seed in seeds:
 v=np.load(f'geometry{seed}.npz')
 geo.append([f'Seed {seed}','262,144']+[f'{spearmanr(v["hidden"].ravel(),v[k].ravel()).statistic:.3f}' for k in ['logits','probability']])
brief(8,'Do similar states predict similar words?','Can the similarity of two internal representations stand in for the similarity of their predicted logits?','For every X prefix and every B prefix, compare the last hidden states by cosine similarity. Repeat for mean-centered logits and vocabulary probabilities. Measure how well the rankings agree.','Each column compares X with B at the same slot in the paired fact. Slots 1 and 5 have almost equal hidden similarity, but their output similarities differ.',[('State',G['hidden'].diagonal()[16:24]),('Logits',G['logits'].diagonal()[16:24])],['Hidden cosine vs.','Pairs','Logit ρ','Prob. ρ'],geo+[['Mean across seeds','—','0.120','0.058']],'Hidden similarity gave little information about output similarity. Logits are the scores before softmax, and turning those scores into probabilities weakened agreement further.','This tests a particular final-layer cosine. Prefix pairs reuse the same examples, so the pair count overstates independent evidence.','early.py   /   geometry41–43.npz   /   512 old prefixes × 512 new prefixes per seed')
bn=V(P['base_nll']);bd=V(P['base_drop']);rank=rankdata(bn)*rankdata(np.exp(bn)*(-np.expm1(-bd)))
brief(9,'Hard at first, then learned quickly','Does a high initial perplexity combined with a large drop after just one update identify a key?','Rank positions twice within each answer by initial perplexity and by its drop in perplexity units. Multiply ranks. Separately test one full-batch update on A from base GPT-2, rehearsal after A, and an update on B.','The base model gave “lect” the highest initial surprise. Its rapid improvement kept it first in the joint ranking. The eventual peak was “headed.”',[('Initial NLL',bn),('Rank product',rank)],scorehdr,[R('Initial A surprise only','base_nll'),R('First exposure to A','base_joint'),T('Rehearse A once','a_ppl_joint_rank'),T('Train on B once','b_ppl_joint_rank')],'The joint score changed with the starting model. After A was mastered, one more rehearsal put the score less than one percentage point above shuffle.','A simulated update on B requires the new labels and a training step. It is an early test, separate from a frozen-model forecast.','prompt.py  /  early.py  /  signals.py  /  probes.csv and temporal.csv')
brief(10,'Does a stray word give the key away?','Would a harmless change to the prompt affect the key differently from other answer tokens?','Add a leading space, or prepend one of four words: cloud, paper, green, music. Rank each token by the absolute change in correct-token log loss. Average the four word effects. Repeat before and after B.','Compare “Code stores rule:” with the same query preceded by a space. Before B, word 1 moved most. After B, word 5 moved slightly more.',[('Space before',abs(V(P['pre_space']))),('Space after',abs(V(P['post_space'])))],scorehdr,[R('Space before B','pre_space'),R('Word before B','pre_words'),R('Space after B','post_space'),R('Word after B','post_words')],'The large sensitivity appears after training on B. A perturbation can help diagnose existing damage even when the same test gave little advance warning.','Adding text also shifts positions. The test combines sensitivity to the added content with sensitivity to where the prompt starts.','prompt.py   /   pre_space, post_space, pre_words, post_words')
brief(11,'Where does uncertainty rise or fall?','Does the key have unusual entropy? Does uncertainty jump when we reach it or fall as we move beyond it?','Compute entropy on the full vocabulary at each slot. Compare levels, the rise from the preceding slot and the change to the following slot. With differences we restrict both the candidate and KL search to seven eligible slots.','At “headed,” the model was initially quite confident. After B, uncertainty rose from 0.365 to 2.646 nats and fell to 0.298 at “resolved.”',[('Before B',V(p['a_entropy'])),('After B',V(r['a64_entropy']))],['Select highest value','Before B','After B','Slots'],[['Entropy level','14.6%','71.4%','1–8'],['Rise from previous','15.6%','66.7%','2–8'],['Rise to next','10.9%','4.2%','1–7'],['News entropy level','24.7%','15.9%','1–16']],'A rise and a fall encode different directions. Selecting the largest fall to the next word, instead of the largest rise, hit 69.8% after B in the toy task.','The reverse-direction check is exploratory. Entropy after B behaved differently on news. Page 19 tests your specific low-entropy prediction.','signals.py  /  temporal.csv  /  news/probes.csv   •   percentages are localization hit rates')
def orderrow(name,key):
 z=temp.loc[key];return [name,f'{z.order:.3f}',f'{z.order_all:.3f}',frac(z.hit)]
early=V(r['a1_nll'])-V(p['a_nll'])
brief(12,'Which word is forgotten first?','Does initial perplexity or its change predict when a correct token stops being the model’s first choice?','At every update, record the first error for each old token. Correlate scores with negative step number so positive ρ means earlier failure. Of 1,536 tokens, 382 failed at least once. Others receive step 65 in the all-token column.','“Resolved” first failed at step 10. “Headed” failed at step 22 but ended with the largest KL. A dash in the timing row means no observed failure.',[('First miss',np.where(V(r['first'])==65,np.nan,V(r['first']))),('Final KL',K)],['Score','Failed ρ','All ρ','Peak hit'],[orderrow('Initial perplexity','NLL_A'),orderrow('Initial entropy','H_before'),orderrow('A rehearsal PPL drop','a_ppl_drop'),orderrow('Log-loss rise at B step 1','dNLL_oneB')],'The first B update gave a stronger timing signal than initial perplexity among words that eventually failed. A token can recover after its first error.','Step 65 is a censoring convention. A single first miss cannot distinguish brief errors from permanent loss.','study.py  /  after*.npz[first]  /  temporal.csv   •   PPL = perplexity')
brief(13,'Does the spike survive a different cue?','If a key is intrinsically surprising, could we spot it even after removing the original task-specific query?','Replace both identifiers with another fact’s pair, or remove them entirely. Keep the true earlier answer tokens. Select the word with the largest correct-token negative log probability under the altered context.','Replace “stores rule” with “evaluate Peter.” The unrelated cue made the first word very surprising. By “headed,” the earlier answer words gave the model context.',[('Other cue',V(P['pre_rough'])),('No IDs',V(P['pre_blank']))],scorehdr,[R('Other cue before B','pre_rough'),R('No identifiers before B','pre_blank'),R('Other cue after B','post_rough'),R('No identifiers after B','post_blank')],'Removing the identifiers gave little advance separation. After B, missing identifiers produced a moderate rank correlation, yet the largest spike hit only 15.6%.','The substitute was another learned cue. Partial semantic similarity and raw-logit changes remain untested. The score uses normalized log probabilities.','prompt.py  /  pre_rough, pre_blank, post_rough, post_blank')
def local(tag):
 a=V(P[tag+'_flip']);return np.array([a[j,j+1:j+4].mean() for j in range(5)])
def future(tag):
 a=V(P[tag]);return np.array([a[j+1:j+4].mean() for j in range(5)])
brief(14,'Is the key the start of an easier block?','Do the words immediately after the key become easier to predict?','For each eligible word subtract the next three words’ mean log loss from its own. Also count the number of downward steps. Only 122 answers had their actual peak in slots 1–5, leaving three successors.','After B, “headed” had a log loss of 2.111. Its next three words averaged about 0.019. This made slot 5 the largest downward contrast.',[('Post-B NLL',V(r['a64_nll'])),('Contrast',pad(V(P['post_slope'])))],scorehdr,[R('Contrast before B','pre_slope'),R('Down steps before B','pre_run'),R('Contrast after B','post_slope'),R('Down steps after B','post_run')],'The after-B contrast is striking, but it directly includes the damaged word. Counting only downward steps reduced the hit rate to 43.6%.','The eligible subset uses the eventual peak. The 97.6% result cannot be interpreted as advance prediction or as performance on all eight slots.','prompt.py and analyze.py  /  122 eligible answers  /  unweighted average of three seed scores')
effect=['Eligible position','At peak','Elsewhere','Hit rate']
def eff(name,k):
 z=pr.loc[k];return [name,f'{z.key:.3f}',f'{z.other:.3f}',frac(z.hit)]
brief(15,'Does removing the key hurt more?','If a future key already unlocks the rest of the answer, replacing it should damage its successors more than replacing another word.','With A learned and B still unseen, substitute a question mark for one answer word. Measure the average increase in log loss on the next three true words. Compare peak and non-peak sites among the 122 eligible answers.','Change “usually headed resolved suspicious lect” to “usually ? resolved suspicious lect.” The last three words cost an extra 2.402 nats per word.',[('Local cost',pad(local('pre'))),('Final KL',K)],effect,[eff('Remove answer word','pre_local'),eff('Change both identifiers','pre_prompt_future'),eff('Local minus query cost','pre_localminus')],'The future peak mattered, but so did other words. The mean local cost was 2.765 versus 2.744 nats. The hit rate was below the 19.2% shuffled expectation.','A question mark can disrupt any continuation. This intervention tests local dependence and does not isolate a unique retrieval function.','prompt.py  /  pre_flip  /  analyze.py  /  average costs in nats per successor')
brief(16,'After B, does that dependency change?','Repeat the same substitution after interference. Is the rest of the memory now especially dependent on the damaged word?','Keep the same candidate positions, replacement, and three successor words as in #7. Recompute the substitution cost using the model after all 64 B updates. Compare the change at the peak with other sites.','Replacing “headed” became less harmful in this example. Word 3 now produced the largest disruption. The full sample moved differently.',[('Before B',pad(local('pre'))),('After B',pad(local('post')))],effect,[eff('Before B','pre_local'),eff('After B','post_local'),eff('After, subtract cue cost','post_localminus')],'Across seeds the peak’s excess cost grew from 0.021 to 0.148 nats. After B, local cost hit 25.3% against 20.5% shuffled. That is modest separation.','The model has already learned B when this signal is measured. These differences do not identify the mechanism behind the increase.','prompt.py  /  post_flip  /  same 122 answers as #7')
brief(17,'Can the answer ignore a changed query?','Once the key is supplied, do the next words remain stable if a different part of the prompt is corrupted?','Change the first identifier alone or both identifiers, keeping the entire correct answer prefix through the key. Measure absolute log-loss movement over the next three positions. Magnitudes prevent positive and negative changes from canceling.','Replace “stores” but leave “rule” and the true words through “headed.” Here the following words hardly change. Larger movements are visible earlier in the answer.',[('One ID after',abs(V(P['post_query1']))),('Both after',abs(V(P['post_prompt'])))],['Change after the key','Mean pre','Mean post','Post median'],[['Change one identifier','0.019','0.292','0.159'],['Change both identifiers','0.100','0.629','0.298'],['Replace the key itself','2.770','3.419','3.356']],'Mean absolute movement was much smaller for the query than for the key. Some sensitivity to the distant cue remained, and it increased after B.','These pooled magnitudes use all 122 eligible cases. The signed seed averages on adjacent pages answer a different question about net harm.','Additional calculation from prompt*.npz  /  absolute movement in nats  /  example shows all slots')
brief(18,'Is the key special, or simply closer?','Do later words depend on a local key while remaining relatively insensitive to a more distant cue?','Compare changing the peak with changing its immediate predecessor. Score exactly the same three future words for both interventions. The peak must be in slots 2–5. That leaves 101 answers.','After B, replacing “usually” cost 1.320 nats on the three words after “headed.” Replacing “headed” cost 1.066. This fact goes against the average.',[('Local cost',pad(local('post'))),('Query cost',pad(future('post_prompt')))],['Mean signed increase','Before B','After B','Cases'],[['Replace the peak','2.797','3.454','101'],['Replace its predecessor','0.617','1.359','101'],['Replace both cue IDs¹','0.098','0.567','122']],'Moving the perturbation just one word earlier reduced harm substantially. The larger local effect is consistent with dependence on nearby context.','Distance differs even in the predecessor comparison. The result supports locality more clearly than a special causal role for the peak.','¹ Cue comparison uses slots 1–5.  Chart compares local and distant edits.  Source: prompt*.npz')

brief(19,'Could the key be unusually predictable?','Your directional hypothesis was that a key might have lower next-token entropy. Here we explicitly test the lowest-entropy word against the highest.','Use the entire predicted vocabulary distribution. Choose the lowest-entropy slot in each old answer. Then choose the highest as the opposite-direction control, both before and after B.','The most certain prediction before B was “suspicious,” slot 7. The most uncertain prediction after B was “headed,” slot 5.',[('Before B',V(p['a_entropy'])),('After B',V(r['a64_entropy']))],scorehdr,[minus('Lowest before B','H'),T('Highest before B','H_before'),minus('Lowest after B','Hpost'),T('Highest after B','H_after')],'The proposed direction was reversed in this task. Before B, mean entropy at the eventual peak was 0.00195 nats versus 0.00150 elsewhere. The difference was tiny.','Most old toy predictions were extremely confident. The entropy floor makes small before-training differences difficult to interpret.','Additional low-entropy test from prior*.npz and after*.npz  /  same scores as #4, with reversed sign')
brief(20,'Do keys sit in crowded neighborhoods?','Are the hidden states used to predict a key surrounded by similar states, or do those states sit farther apart?','Collect all 512 final-layer predictor states for the old X answers in each seed. Exclude the state itself, average cosine similarity to its eight closest neighbors, and test both high and low density.','The state after “usually” predicts “headed.” Its mean neighbor cosine is 0.960. The most crowded state predicts “suspicious,” and the least crowded predicts “lect.”',pair('Crowding',V(U['crowd'])),scorehdr,[R('Most crowded','crowd'),minus('Least crowded','crowd')],'Lower density did a little better. The least-crowded rule gained 2.8 points over shuffle. Peak states averaged 0.949 cosine versus 0.951 elsewhere.','The direction check is exploratory. Density here concerns old X prefixes only. It does not measure how many competing B prefixes fall nearby.','internals.py  /  crowd  /  cosine over the state immediately preceding the predicted token')
brief(21,'What if the model’s inputs are disturbed?','Do future keys react more strongly to small changes in embeddings or to substitutions of the preceding token?','Add independent noise of length 10% of each input embedding norm, averaging four draws. Separately, replace the preceding token using another row. For slot 1 replace the colon with an exclamation mark. Rank absolute log-loss change.','To test “headed,” change the preceding word “usually.” The noise experiment instead perturbs all earlier input vectors. The two interventions probe different kinds of sensitivity.',[('Noise pre',V(P['pre_noise'])),('Noise post',V(P['post_noise']))],scorehdr,[R('Noise before B','pre_noise'),R('Token before B','pre_replace'),R('Noise after B','post_noise'),R('Token after B','post_replace')],'The size of the effect depended on timing and perturbation. Embedding noise exposed existing damage after B. Replacing a token did much less to distinguish peaks.','The noise touched the whole prefix, and substitution changed only one token. Their magnitudes and locations were not matched.','prompt.py  /  noise and replace arrays  /  noise is resampled four times with the same initial seed')
brief(22,'Do keys fall at geometric branches?','You proposed merging prefixes by what they represent, even when their literal tokens differ. Would the key sit at a point with many possible next words?','Pool X and B predictor states. Cluster by average-linkage cosine distance at layers 4, 8 and 12. For each cluster count distinct true continuations. Try two cuts of the tree. Rank the position with most branches highest.','At layer 8 with the finer cut, the prefix predicting “headed” shared its cluster with 11 possible next tokens in total. The first position’s cluster had 60.',[('64 groups',V(U['branch8_64'])),('128 groups',V(U['branch8_128']))],['Representation','64 groups','128 groups','ρ at 128'],[[f'Layer {j}',frac(pr.loc[f'branch{j}_64'].hit),frac(pr.loc[f'branch{j}_128'].hit),f"{pr.loc[f'branch{j}_128'].rho:.3f}"] for j in [4,8,12]],'Hit rates ran from 10.7% to 13.1%. This implementation gave little separation across layers. The count also grows with cluster size.','This is a partial test. Clustering states approximates a single branch point. It never enforces the parent–child structure of your proposed geometric trie.','internals.py  /  branch{layer}_{cut}   •   labels 64 and 128 denote maximum cluster counts')
brief(23,'Do different words compete for units?','Your arrow points to atlas item 082. If an old and a new prefix recruit the same feed-forward units for different words, is the old word more exposed?','At each layer, take the 64 largest feed-forward activations. Compare sets by intersection divided by union. Subtract the best same-token B match from the best different-token match. A missing same-token match scores zero.','For “headed,” different-token overlap is 0.293 and same-token overlap is 0.094. Their difference is 0.199. The largest difference here occurs at slot 4.',[('Different',V(U['share12'])),('Difference',V(U['share12']-U['same12']))],scorehdr,[R('GPT-2 contrast · layer 4','contrast4'),R('GPT-2 contrast · layer 8','contrast8'),R('GPT-2 contrast · layer 12','contrast12'),N('News · last layer','contrast')],'The last-layer contrast gained 9.7 points over shuffle on GPT-2 and 3.8 on news. On news, raw different-token overlap hit 16.3% against its own higher 13.1% baseline.','Overlap can reflect shared words or frequency. The experiment did not manipulate individual units to establish their role in forgetting.','internals.py  /  analyze.py  /  news/validate.py   •   pre-B states and known B labels')
brief(24,'Can examples preview weight updates?','If the model sees B in its prompt without training, does the resulting KL predict how B will change the model after training? Do attention patterns shift too?','Prepend two B demonstrations and compare the frozen model’s distributions with its original predictions. Repeat with swapped B answers and with old examples. On GPT-2 also measure changes in attention over the original context.','Two new examples moved the first word most. The real update affected “headed” most. The second row measures attention change after renormalizing over old positions.',[('Preview KL',V(U['icl_true'])),('Attention',V(U['pattern_true']))],scorehdr,[R('GPT-2 · B examples','icl_true'),R('GPT-2 · attention pattern','pattern_true'),N('News · B examples','icl_true'),N('News · swapped answers','icl_shuffled')],'News rank correlation reached 0.62. Swapped demonstrations also reached 0.62 and matched the hit rate. Old examples alone hit 19.0%. Attention including mass on the added examples hit 11.5% on GPT-2.','This probes prompt sensitivity. The swapped control makes it difficult to attribute the news correlation to learning the correct B associations.','internals.py  /  news/validate.py   •   attention change uses total variation, averaged over heads and layers')
brief(25,'Can one attention head hold the key?','Your second arrow on this page points to atlas item 088. Is one attention head unusually important for the token that later suffers most?','Before B, zero the output of one attention head at a time, just before the output projection. For each correct word, record the largest probability drop over all 144 heads. Compare it with the average drop on GPT-2.','For “headed,” muting the most influential head lowered the probability of the correct token by 30.6 percentage points. No other word in this example lost as much.',pair('Prob. drop',V(U['heads'])),scorehdr,[R('GPT-2 · largest drop','heads'),R('GPT-2 · average drop','head_avg'),N('News · largest drop','head')],'On GPT-2 the peak’s mean maximum drop was 14.5 points versus 9.2 elsewhere. On news the values were 33.2 and 32.9 points. The strong toy distinction did not carry over.','The most influential head may differ for every token. A probability change under ablation does not show that training on B altered that head.','internals.py and news/validate.py   •   12 layers × 12 heads   /   GPT-2 and Pythia-160M')
brief(26,'Does a different tokenization reveal it?','For a pretrained language model, is a future key unusually sensitive to a different tokenization of exactly the same text?','Keep the preceding context fixed. Split a single GPT-2 answer token into two legal vocabulary pieces using the last valid cut. Verify identical decoded text. Rank the absolute change in total word log probability.','The token “ headed” can be written as “ head” followed by “ed.” Its change was 43.51 nats. “suspicious” moved more, at 51.20 nats.',pair('Split cost',V(U['split'])),scorehdr,[R('Most sensitive','split'),minus('Least sensitive','split')],'The response to the split was large for nearly every token. Mean absolute change was 39.972 nats at the peak and 39.986 elsewhere. A large intervention effect did not distinguish key words.','Only one alternative split per token was tested on pretrained GPT-2 after A. Natural tokenizer variation and alternative splits on news remain untested.','internals.py  /  alt()   •   sum of log probabilities across two pieces, compared with canonical token')
page(27,'Extension   /   Two paths','Move the conflict within one fact','We extended the two-path test by varying the position where B’s answer first disagrees with X. Every slot was assigned 24 times. A fixed-position guess would hit 12.5%.')
sub(181,'Same old answer, three versions of B')
table(201,[130,310,108],[['Condition','End of the target sequence','Peak'],['Old X','losing usually headed resolved suspicious lect','—'],['New suffix','losing usually headed resolved opin define','7'],['Shift by four','several Syrian Houston node opin define','3'],['One edit','losing usually headed resolved opin lect','7']],29,10.2)
t(36,370,'Seed 41, item 2. Slots 1–2 are “unclear usual” for all four rows. Each B run starts from the same A model.',9.5,mut,maxw=544)
sub(408,'Hit rate by assigned position of the conflict')
tiles(451,d.groupby(['condition','pos']).hit.mean().unstack().loc[['depth','shift','single']].values,['New suffix','Shift by four','One edit'])
para(587,'The KL peak followed the chosen slot in 153/192 suffix cases and 151/192 shifted cases. It matched both placements for 116 of the same 192 facts. In the single-edit case it matched 179/192, or 93.2%.',limit=642)
note(665,117,'Why the single-edit result is particularly strong','In that version, seven other words are rehearsed during B. The conflict is known from aligned answers. Real news offers no such alignment. This experiment isolates a mechanism under controlled conditions.');end()
page(28,'Extension   /   Repair','What do we get for each label?','Use only half the old examples for repair. Measure transfer on the other half, which was used in A but held out from repair. Each specialized rule supervises one word per example. Full replay supervises every answer word.')
sub(183,'News   /   8 updates, two ways to match the budget')
def repairrow(k,name,count):
 v=rep[rep.method==('peak' if k=='none' else k)]
 def val(part,m):
  g=v[(v.part==part)&(v.metric==m)]
  return f"{100*g['base' if k=='none' else 'after'].mean():.2f}%"
 return [name,count,val('held','token'),val('held','exact'),val('all','token')]
choices=[('none','No repair','0'),('first','First word','128'),('random','Random word','128'),('entropy','Old entropy','128'),('prior','Old surprise','128'),('peak','Observed peak','128'),('full','Full · equal labels','128'),('full_compute','Full · same batches','2,048')]
table(203,[171,78,102,96,101],[['Selection','Labels','Old token','Old exact','New token']]+[repairrow(*choice) for choice in choices],27,10.5,(5,6))
para(473,'One label means one supervised target exposure. Full replay at 128 labels used one article per update. The same-batch comparison used 16 articles per update, just like peak repair, with 16 labels per article.',limit=531)
sub(561,'GPT-2   /   Exact recall on 96 repair-held-out facts')
bars(585,[('No repair',49/96,mut),('Full · equal labels',66/96,mut),('Observed peak',68/96,teal),('Full · same batches',73/96,navy)],27)
note(705,78,'Budget changes the answer','At equal labels, the toy peak rule recovered two more answers. With the same batches and all targets, full replay won on both datasets.');end()
page(29,'Interpretation','Which comparisons travel across tasks?','The questions in this notebook have several targets. A score can diagnose damage after training, predict it beforehand, or identify a useful repair. Those are different achievements.')
sub(182,'Unseen topics and memorized highlights')
table(201,[290,129,129],[['Pythia-160M','After A','After B'],['Old topic accuracy · validation','93.8%','21.4%'],['New topic accuracy · validation','11.5%','89.6%'],['Old highlight tokens · training','87.0%','67.9%'],['Old highlight tokens · validation','16.2%','21.2%']],29)
para(374,'The model forgot old training answers and lost old topic accuracy, while validation highlight token accuracy rose. Each outcome deserves its own claim.',limit=413)
sub(445,'Can the score locate peaks on mastered news alone?')
def restricted(k,name):
 q=loc[(loc.subset=='exact')&(loc.name==k)]
 h,v=np.average(q[['hit','shuffle']],axis=0,weights=q.n)
 return [name,frac(h),frac(v),f'{100*(h-v):+.1f} pp']
table(466,[236,107,103,102],[['Pre-B score','Hit','Shuffle','Gain']]+[restricted(k,n) for k,n in [('NLL','Old surprise'),('entropy','Old entropy'),('contrast','Shared-unit contrast'),('icl_true','In-context preview'),('icl_shuffled','Swapped preview'),('head','Single-head dependence')]],28)
note(686,99,'Why this subset matters','Only 128 of 384 article–run observations were exactly correct after A. Of those, three stayed exact after B. One run had no mastered items. These rates weight each mastered observation equally.');end()
page(30,'Reading notes','How to audit the comparisons','The annotations determine the order of this report. The main evidence comes from the original saved runs. Additional direction checks and absolute effects were recalculated from the same observations.')
sub(185,'Training and evaluation')
para(209,'GPT-2 learned A for 200 AdamW updates at 0.0001 and B for 64 at 0.00004. A second branch used 32 updates on FineWeb at 0.00001. For repair we used 16 steps at 0.000005. Each seed used 64 answer pairs. Inputs were random single-token words.',limit=280)
para(303,'Pythia-160M learned 160 steps at 0.00003, then 80 at 0.00002. Classification had weight 0.15 alongside highlight cross-entropy. Repair used eight steps at 0.000003. A higher-rate pilot is excluded. Topics are keyword-based approximations.',limit=378)
sub(407,'What counts as an observation')
para(432,'Seeds 41, 42 and 43 can reuse articles. The six news runs pair two orders per seed. Default estimates average run scores. Tied predictions split credit. Rank ρ is the mean of within-run Spearman correlations. The examples illustrate individual successes and misses.',limit=507)
para(528,'Pre-B describes what information a score needs. Some probes replayed the old model after outcomes were known. This exploratory comparison did not reserve a new task to confirm the strongest predictor.',limit=584)
sub(618,'Notes on the annotations')
para(641,'Your page 5 question about loops refers to a repeated phrase that sends generation back to an earlier phrase. No separate loop test was run. The feed-forward and attention-head interpretations follow your arrows to atlas entries 082 and 088.',limit=710)
t(36,740,'Source files in the research archive',10,teal,'b')
para(760,'Toy runs use prior*, after*, prompt* and internal*. News uses news/n*, localization.csv and combined.csv. The original 14-page report remains available separately.',sz=10.1,step=14,limit=792)
end();c.save()

