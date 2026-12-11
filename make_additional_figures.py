# Figures 6 to 11 of the manuscript (analysis figures). Run additional_analyses.py first.
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams['font.family']='DejaVu Serif'
STEP=.05
R=json.load(open('R.json'))
G='#2a9d8f';Bc='#4361ee';Rd='#d62828';Gy='#adb5bd'
def clean(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
def save(fig,name): fig.savefig(name,bbox_inches='tight',dpi=300);plt.close(fig)
# Fig5 spacing & zone width
S=json.load(open('sp.json'));sp=np.array(S['sp']);zw=np.array(S['zw'])
fig,ax=plt.subplots(1,2,figsize=(7.4,2.9),dpi=300)
ax[0].hist(np.clip(sp,0,10),bins=np.arange(0,10.5,.5),color=G,edgecolor='white');ax[0].set_xlabel('Distance between neighbouring ring centres (mm)',fontsize=9);ax[0].set_ylabel('Number of intervals',fontsize=9)
ax[1].hist(zw,bins=np.arange(0,2.05,.1),color=Bc,edgecolor='white');ax[1].set_xlabel('Width of marked ring zone (mm)',fontsize=9);ax[1].set_ylabel('Number of rings',fontsize=9)
for a in ax: clean(a)
fig.tight_layout();save(fig,'Fig6_spacing.png')
# Fig6 tolerance & threshold
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),dpi=300)
tol=sorted(R['tol'],key=float);t=[float(x) for x in tol]
for key,lab,c,ls in [('sel','Learned selector',G,'-'),('A_SR','Merged Mode A, SR',Rd,'-'),('A_raw','Merged Mode A, raw',Gy,'-'),('even','Even spacing',Bc,'--')]:
    ax[0].plot(t,[R['tol'][x][key] for x in tol],ls,marker='o',ms=3,color=c,label=lab)
ax[0].set_xlabel('Tolerance (mm)',fontsize=9);ax[0].set_ylabel('F1',fontsize=9);ax[0].set_ylim(.3,.8);ax[0].legend(fontsize=7,frameon=False,loc='lower right')
th=sorted(R['thr'],key=float);x=[float(v) for v in th]
for i,(lab,c) in enumerate([('Precision',Bc),('Recall',Rd),('F1',G)]): ax[1].plot(x,[R['thr'][v][i] for v in th],marker='o',ms=3,color=c,label=lab)
ax[1].set_xlabel('Decision threshold',fontsize=9);ax[1].set_ylabel('Score',fontsize=9);ax[1].set_ylim(0,1);ax[1].legend(fontsize=7,frameon=False,loc='lower left')
for a in ax: clean(a)
fig.tight_layout();save(fig,'Fig7_sensitivity.png')
# Fig7 error & count
err=np.array(json.load(open('err.json')));C=json.load(open('count.json'))
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),dpi=300)
ax[0].hist(err,bins=np.arange(-.6,.65,.1),color=G,edgecolor='white');ax[0].set_xlabel('Detection minus ring zone centre (mm)',fontsize=9);ax[0].set_ylabel('Number of matched detections',fontsize=9)
ax[1].scatter(C['true'],C['pred'],s=16,color=Bc,alpha=.8);m=max(C['true']+C['pred'])+2;ax[1].plot([0,m],[0,m],color='#6c757d',lw=1)
ax[1].set_xlabel('Marked rings per core',fontsize=9);ax[1].set_ylabel('Rings predicted by the selector',fontsize=9);ax[1].set_xlim(0,m);ax[1].set_ylim(0,m)
for a in ax: clean(a)
fig.tight_layout();save(fig,'Fig8_error_count.png')
# Fig8 ring-centred profile and mean selector probability
rp=json.load(open('ringprof.json'));mu=np.array(rp['mean']);off=(np.arange(61)-30)*.05
names=['Gray level','Saturation','Lab a channel'];cols=[Bc,Rd,G]
pp=json.load(open('prob_profiles.json'));acc=np.array(pp['ring']);ctl=np.array(pp['random'])
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),dpi=300)
for i in range(3): ax[0].plot(off,mu[i],color=cols[i],label=names[i])
ax[0].axhline(0,color='#6c757d',lw=.6);ax[0].set_xlabel('Offset from ring zone centre (mm)',fontsize=9);ax[0].set_ylabel('Mean local z-score',fontsize=9);ax[0].legend(fontsize=7,frameon=False,loc='lower left')
ax[1].fill_between(off,np.percentile(acc,25,axis=0),np.percentile(acc,75,axis=0),color=G,alpha=.25,lw=0);ax[1].plot(off,acc.mean(0),color=G,label='Ring zone centres');ax[1].plot(off,ctl.mean(0),color='#6c757d',ls='--',label='Random positions')
ax[1].set_xlabel('Offset from ring zone centre (mm)',fontsize=9);ax[1].set_ylabel('Selector probability (held-out)',fontsize=9);ax[1].set_ylim(0,1);ax[1].legend(fontsize=7,frameon=False,loc='upper right')
for a in ax: clean(a)
fig.tight_layout();save(fig,'Fig9_profiles.png')
# Fig9 learning curve & ablation
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),dpi=300)
n=sorted(R['lc'],key=int);ax[0].errorbar([int(v) for v in n],[R['lc'][v][0] for v in n],yerr=[R['lc'][v][1] for v in n],marker='o',ms=4,color=G,capsize=3)
ax[0].set_xlabel('Photographs used for fitting',fontsize=9);ax[0].set_ylabel('F1 on the remaining photographs',fontsize=9);ax[0].set_ylim(.3,.85)
ab=R['ablate'];nm=list(ab);ax[1].barh(range(len(nm)),[ab[k][2] for k in nm],color=[G if k=='all three' else Gy for k in nm]);ax[1].set_yticks(range(len(nm)));ax[1].set_yticklabels(nm,fontsize=8);ax[1].set_xlim(.5,.7);ax[1].set_xlabel('F1 under leave-one-photo-out validation',fontsize=9);ax[1].invert_yaxis()
for a in ax: clean(a)
fig.tight_layout();save(fig,'Fig10_learning_ablation.png')
# Fig10 recall by position and width
fig,ax=plt.subplots(1,2,figsize=(7.4,3.0),dpi=300)
pos=['0','1','2'];x=np.arange(3);ax[0].bar(x-.2,[R['recall_pos'][p] for p in pos],.4,color=G,label='Learned selector');ax[0].bar(x+.2,[R['recall_pos_A'][p] for p in pos],.4,color=Gy,label='Merged Mode A, SR')
ax[0].set_xticks(x);ax[0].set_xticklabels(['First third','Middle third','Last third'],fontsize=8);ax[0].set_ylabel('Share of marked rings found',fontsize=9);ax[0].set_ylim(0,1);ax[0].legend(fontsize=7,frameon=False,loc='lower right')
cl=R['recall_wid'];ks=list(cl);lab=['< 0.6','0.6 to 0.9','0.9 to 1.3','> 1.3'];x=np.arange(4)
ax[1].bar(x-.2,[cl[k]['sel'] for k in ks],.4,color=G);ax[1].bar(x+.2,[cl[k]['A'] for k in ks],.4,color=Gy)
ax[1].set_xticks(x);ax[1].set_xticklabels(lab,fontsize=8);ax[1].set_xlabel('Mean distance to neighbouring rings (mm)',fontsize=9);ax[1].set_ylim(0,1)
for a in ax: clean(a)
fig.tight_layout();save(fig,'Fig11_recall.png')
