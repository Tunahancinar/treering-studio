# Additional analyses of the manuscript (Sections 3.5 to 3.14): ring spacing, sensitivity to tolerance and threshold,
# position error, count agreement, channel ablation, regularization, learning curve and recall by position and spacing.
# Run: python additional_analyses.py   (needs numpy, scipy, scikit-learn; takes a few minutes)
import json,numpy as np,warnings;warnings.filterwarnings('ignore')
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
STEP=0.05;W=30
D=json.load(open('expert_marks_and_profiles.json'))
det=json.load(open('baseline_detections.json'))
cores=list(D);photos=sorted({D[k]['photo'] for k in cores})
def feats(P,ch=(0,1,2)):
    P=np.array(P);n=P.shape[1];pad=np.pad(P,((0,0),(W,W)),mode='edge');X=[]
    for i in range(n):
        w=pad[:,i:i+2*W+1];w=w-w.mean(1,keepdims=True);w=w/(w.std(1,keepdims=True)+1e-6);X.append(w[list(ch)].ravel())
    return np.array(X)
def labels(k):
    z=np.array(D[k]['zones']);n=len(D[k]['prof'][0]);x=np.arange(n)*STEP;y=np.full(n,-1)
    for i,xi in enumerate(x):
        d=np.min(np.where((xi>=z[:,0])&(xi<=z[:,1]),0,np.minimum(abs(xi-z[:,0]),abs(xi-z[:,1]))));y[i]=1 if d<=.1 else (0 if d>=.4 else -1)
    return x,y
LB={k:labels(k) for k in cores}
def decode(x,s,thr=.5,dist=.8,lo=0,hi=999):
    s=gaussian_filter1d(s,2);pk,_=find_peaks(s,height=thr,distance=max(1,int(dist/STEP)));pk=x[pk];return pk[(pk>=lo)&(pk<=hi)]
def match(pred,zones,pad=.3):
    z=np.array(zones);used=set();tp=0;err=[];hit=set()
    for p in sorted(pred):
        for i,(a,b) in enumerate(z):
            if i not in used and a-pad<=p<=b+pad: used.add(i);tp+=1;err.append(p-(a+b)/2);hit.add(i);break
    return tp,len(pred)-tp,len(z)-tp,err,hit
def prf(res):
    TP=sum(r[0] for r in res);FP=sum(r[1] for r in res);FN=sum(r[2] for r in res);P=TP/max(TP+FP,1);R=TP/max(TP+FN,1);return P,R,2*P*R/max(P+R,1e-9)
def cluster(pos,dist=.8):
    out=[]
    for p in sorted(pos):
        if not out or p-out[-1]>=dist: out.append(p)
    return np.array(out)
X_={k:np.arange(len(D[k]['prof'][0]))*STEP for k in cores}
# leave-one-photo-out probabilities of the logistic selector (main model, 183 features, C = 0.01)
SC={}
Fm={k:feats(D[k]['prof']) for k in cores}
for p in photos:
    tr=[k for k in cores if D[k]['photo']!=p];te=[k for k in cores if D[k]['photo']==p]
    Xtr=np.vstack([Fm[k][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in tr]);ytr=np.concatenate([LB[k][1][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in tr])
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=500,class_weight='balanced')).fit(Xtr,ytr)
    for k in te: SC[k]=clf.predict_proba(Fm[k])[:,1]

R={}
# ring spacing & widths
sp=[];zw=[];per={}
for k in cores:
    z=np.array(D[k]['zones']);c=(z[:,0]+z[:,1])/2;zw+=list(z[:,1]-z[:,0]);d=np.diff(c);sp+=list(d)
    lo,hi=D[k]['span'];per[k]=dict(n=len(z),mean_sp=float(np.mean(d)) if len(d) else None,span=hi-lo,dens=len(z)/(hi-lo))
R['spacing']=dict(n=len(sp),mean=float(np.mean(sp)),median=float(np.median(sp)),sd=float(np.std(sp)),p10=float(np.percentile(sp,10)),p90=float(np.percentile(sp,90)),min=float(min(sp)),max=float(max(sp)))
R['zonewidth']=dict(mean=float(np.mean(zw)),median=float(np.median(zw)),sd=float(np.std(zw)))
json.dump(dict(sp=sp,zw=zw),open('sp.json','w'))
# selector with thresholds
def sel(k,thr=.5): lo,hi=D[k]['span'];return decode(X_[k],np.array(SC[k]),thr,.8,lo,hi)
def evalset(fn,tol=.3,cs=None): return [match(fn(k),D[k]['zones'],tol)[:3] for k in (cs or cores)]
R['thr']={str(t):prf(evalset(lambda k:sel(k,t))) for t in (.3,.4,.5,.6,.7,.8)}
cA=[k for k in cores if k in det and det[k].get('A_SR')]
def mer(tag): return lambda k:cluster([d for d in det[k][tag] if D[k]['span'][0]<=d<=D[k]['span'][1]])
def even(k): lo,hi=D[k]['span'];return np.linspace(lo,hi,len(D[k]['zones']))
R['tol']={}
for tol in (.1,.2,.3,.4,.5,.6):
    R['tol'][str(tol)]=dict(sel=prf(evalset(sel,tol))[2],A_SR=prf(evalset(mer('A_SR'),tol,cA))[2],A_raw=prf(evalset(mer('A_raw'),tol,cA))[2],even=prf(evalset(even,tol))[2])
# position error
err=[];hitw=[];allw=[];posb=[]
tp_by_pos={0:[0,0],1:[0,0],2:[0,0]};tpm={0:[0,0],1:[0,0],2:[0,0]};wid_cls={}
Wb=[.5,.75,1.0]  # width class edges on local spacing
rows=[]
for k in cores:
    z=np.array(D[k]['zones']);c=(z[:,0]+z[:,1])/2;lo,hi=D[k]['span']
    m=match(sel(k),z.tolist());err+=m[3]
    ma=match(mer('A_SR')(k),z.tolist()) if k in cA else None
    # local spacing for each ring: mean distance to neighbours
    ls=np.array([np.mean([abs(c[i]-c[j]) for j in (i-1,i+1) if 0<=j<len(c)]) if len(c)>1 else np.nan for i in range(len(c))])
    for i in range(len(c)):
        pos=int(min(2,(c[i]-lo)/(hi-lo)*3));tp_by_pos[pos][0]+=(i in m[4]);tp_by_pos[pos][1]+=1
        if ma: tpm[pos][0]+=(i in ma[4]);tpm[pos][1]+=1
        rows.append((k,float(c[i]),float(ls[i]),int(i in m[4]),int(i in ma[4]) if ma else None))
R['err']=dict(n=len(err),mean=float(np.mean(err)),mad=float(np.mean(np.abs(err))),sd=float(np.std(err)),p95=float(np.percentile(np.abs(err),95)))
json.dump(err,open('err.json','w'))
R['recall_pos']={p:tp_by_pos[p][0]/tp_by_pos[p][1] for p in tp_by_pos};R['recall_pos_n']={p:tp_by_pos[p][1] for p in tp_by_pos}
R['recall_pos_A']={p:tpm[p][0]/tpm[p][1] for p in tpm}
# recall by local spacing class
ls_all=np.array([r[2] for r in rows]);hit=np.array([r[3] for r in rows]);hitA=np.array([r[4] if r[4] is not None else np.nan for r in rows],float)
edges=[0,.6,.9,1.3,99];cls={}
for a,b in zip(edges[:-1],edges[1:]):
    msk=(ls_all>=a)&(ls_all<b)&~np.isnan(ls_all);cls[f'{a}-{b}']=dict(n=int(msk.sum()),sel=float(hit[msk].mean()),A=float(np.nanmean(hitA[msk])))
R['recall_wid']=cls
# count agreement
pred=np.array([len(sel(k)) for k in cores]);true=np.array([len(D[k]['zones']) for k in cores])
R['count']=dict(rho=float(spearmanr(pred,true)[0]),p=float(spearmanr(pred,true)[1]),bias=float(np.mean(pred-true)),sd=float(np.std(pred-true,ddof=1)),loa=[float(np.mean(pred-true)-1.96*np.std(pred-true,ddof=1)),float(np.mean(pred-true)+1.96*np.std(pred-true,ddof=1))],mae=float(np.mean(abs(pred-true))),r=float(np.corrcoef(pred,true)[0,1]))
json.dump(dict(cores=cores,pred=pred.tolist(),true=true.tolist()),open('count.json','w'))
# per-core F1 vs spacing
f1c=[];msp=[]
for k in cores:
    if per[k]['n']>=7: f1c.append(prf([match(sel(k),D[k]['zones'])[:3]])[2]);msp.append(per[k]['mean_sp'])
R['f1_vs_spacing']=dict(n=len(f1c),rho=float(spearmanr(f1c,msp)[0]),p=float(spearmanr(f1c,msp)[1]))
json.dump(dict(f1=f1c,msp=msp),open('f1sp.json','w'))
# per photograph
ph={}
for p in photos:
    cs=[k for k in cores if D[k]['photo']==p];P,Rr,F=prf(evalset(sel,.3,cs));ph[p]=dict(n=len(cs),rings=sum(len(D[k]['zones']) for k in cs),P=P,R=Rr,F=F,pred=sum(len(sel(k)) for k in cs))
R['photo']=ph
# LOPO ablation
def lopo(ch=(0,1,2),C=.01,win=W,trainsub=None):
    F={k:feats(D[k]['prof'],ch) for k in cores};out={}
    for p in photos:
        tr=[k for k in cores if D[k]['photo']!=p];te=[k for k in cores if D[k]['photo']==p]
        Xtr=np.vstack([F[k][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in tr]);ytr=np.concatenate([LB[k][1][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in tr])
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=500,class_weight='balanced')).fit(Xtr,ytr)
        for k in te: out[k]=clf.predict_proba(F[k])[:,1]
    res=[match(decode(X_[k],out[k],.5,.8,*D[k]['span']),D[k]['zones'])[:3] for k in cores]
    n=sum(len(decode(X_[k],out[k],.5,.8,*D[k]['span'])) for k in cores);t=sum(len(D[k]['zones']) for k in cores)
    return prf(res)+(n/t,)
R['ablate']={}
for name,ch in [('gray',(0,)),('saturation',(1,)),('Lab a',(2,)),('gray+saturation',(0,1)),('gray+Lab a',(0,2)),('saturation+Lab a',(1,2)),('all three',(0,1,2))]:
    R['ablate'][name]=lopo(ch);print(name,R['ablate'][name],flush=True)
R['C']={}
for C in (.001,.003,.01,.03,.1,1.0):
    R['C'][str(C)]=lopo(C=C);print('C',C,R['C'][str(C)],flush=True)
# learning curve
rng=np.random.default_rng(7);Fall={k:feats(D[k]['prof']) for k in cores};lc={}
for n in (3,6,9,12,15):
    fs=[]
    for rep in range(12):
        tr_ph=list(rng.choice(photos,n,replace=False));tr=[k for k in cores if D[k]['photo'] in tr_ph];te=[k for k in cores if D[k]['photo'] not in tr_ph]
        Xtr=np.vstack([Fall[k][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in tr]);ytr=np.concatenate([LB[k][1][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in tr])
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=500,class_weight='balanced')).fit(Xtr,ytr)
        res=[match(decode(X_[k],clf.predict_proba(Fall[k])[:,1],.5,.8,*D[k]['span']),D[k]['zones'])[:3] for k in te];fs.append(prf(res)[2])
    lc[str(n)]=(float(np.mean(fs)),float(np.std(fs)));print('lc',n,lc[str(n)],flush=True)
R['lc']=lc
# weights on all data
Xtr=np.vstack([Fall[k][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in cores]);ytr=np.concatenate([LB[k][1][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in cores])
clf=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=500,class_weight='balanced')).fit(Xtr,ytr)
w=clf[-1].coef_[0]/clf[0].scale_;json.dump(w.tolist(),open('w.json','w'))
# ring-centred mean profile
acc=[];
for k in cores:
    for a,b in D[k]['zones']:
        c=(a+b)/2;i=int(round(c/STEP))
        if i-W>=0 and i+W<X_[k].size: acc.append(Fall[k][i].reshape(3,2*W+1))
acc=np.array(acc);json.dump(dict(mean=acc.mean(0).tolist(),sd=acc.std(0).tolist(),n=len(acc)),open('ringprof.json','w'))
from sklearn.metrics import roc_auc_score,average_precision_score
y_=np.concatenate([LB[k][1] for k in cores]);s_=np.concatenate([np.array(SC[k]) for k in cores]);m_=y_>=0
R['auc']=dict(auc=float(roc_auc_score(y_[m_],s_[m_])),ap=float(average_precision_score(y_[m_],s_[m_])),prev=float(y_[m_].mean()),n=int(m_.sum()))
acc=[];ctl=[];rng2=np.random.default_rng(3)
for k in cores:
    s2=np.array(SC[k]);n=len(s2)
    for a_,b_ in D[k]['zones']:
        i=int(round(((a_+b_)/2)/STEP))
        if i-30>=0 and i+30<n: acc.append(s2[i-30:i+31])
    for _ in range(len(D[k]['zones'])):
        i=int(rng2.uniform(*D[k]['span'])/STEP)
        if i-30>=0 and i+30<n: ctl.append(s2[i-30:i+31])
json.dump(dict(ring=np.array(acc).tolist(),random=np.array(ctl).tolist()),open('prob_profiles.json','w'))
json.dump(R,open('R.json','w'),indent=1,default=float)
print(json.dumps({k:R[k] for k in R if k not in('photo',)},indent=1,default=float)[:6000])
