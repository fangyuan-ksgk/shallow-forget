"""Plot the same example under three Bs, including a hit and two misses."""
from analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
model='n41r0';i=52
f=load(model+'_before');p=load(model+'_pair_pred');o=load(model+'_pair_obs')
fig,axs=plt.subplots(2,3,figsize=(12,6.9),gridspec_kw={'height_ratios':[4,1]},layout='constrained')
ink='#15354A';red='#be481c';green='#007661'
cm=LinearSegmentedColormap.from_list('cos',['#fcf8ed','#9cd9ca','#056655','#062f43'])
for col,j in enumerate([0,1,2]):
    b=p['ids'][j,0]
    m=f['cos'][i,:,b];a,k=np.unravel_index(m.argmax(),m.shape)
    true=o['kl8'][j,i];peak=true.argmax();ax=axs[0,col]
    im=ax.imshow(m,vmin=.35,vmax=.85,cmap=cm)
    ax.add_patch(Rectangle((k-.5,a-.5),1,1,facecolor='none',edgecolor='#ffbd47',lw=2.7))
    ax.set_xticks([0,3,7,11,15],labels=[1,4,8,12,16]);ax.set_yticks([0,3,7,11,15],labels=[1,4,8,12,16])
    ax.set_title(f'B article {b}   /   max ({a+1}, {k+1})',loc='left',fontweight='bold',color=ink,pad=10)
    ax.set_xlabel('B position')
    if col==0:ax.set_ylabel('A position')
    ax=axs[1,col];ax.bar(np.arange(1,17),true,color=[red if x==peak else '#94b4bd' for x in range(16)])
    ax.set_xticks([1,4,8,12,16]);ax.set_xlabel('A position')
    ax.set_title(f'Predicted {a+1}    Actual {peak+1}    Error {abs(a-peak)}',fontsize=11,loc='left',color=ink)
    if col==0:ax.set_ylabel('KL (nats)')
    ax.spines[['right','top']].set_visible(False)
fig.colorbar(im,ax=list(axs[0]),label='Frozen cosine',shrink=.75)
fig.savefig(root/'matrix.png',dpi=170);plt.close(fig)
