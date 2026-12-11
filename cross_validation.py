import json,numpy as np,warnings;warnings.filterwarnings('ignore')
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier,RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
STEP=0.05;W=int(1.5/STEP)
D=json.load(open('expert_marks_and_profiles.json'))
det={}
det=json.load(open('baseline_detections.json'))
def feats(P):
    P=np.array(P);n=P.shape[1];pad=np.pad(P,((0,0),(W,W)),mode='edge');X=[]
    for i in range(n):
        w=pad[:,i:i+2*W+1]
        w=w-w.mean(1,keepdims=True);w=w/(w.std(1,keepdims=True)+1e-6)
        X.append(w.ravel())
    return np.array(X)
F={k:feats(v['prof']) for k,v in D.items()}
def labels(k):
    z=np.array(D[k]['zones']);n=F[k].shape[0];x=np.arange(n)*STEP;y=np.full(n,-1)
    for i,xi in enumerate(x):
        d=np.min(np.where((xi>=z[:,0])&(xi<=z[:,1]),0,np.minimum(abs(xi-z[:,0]),abs(xi-z[:,1]))))
        y[i]=1 if d<=0.1 else (0 if d>=0.4 else -1)
    return x,y
LB={k:labels(k) for k in D}
def decode(x,s,thr=0.5,dist=0.8,lo=0,hi=999):
    s=gaussian_filter1d(s,2);pk,_=find_peaks(s,height=thr,distance=max(1,int(dist/STEP)));pk=x[pk];return pk[(pk>=lo)&(pk<=hi)]
def score(pred,zones,pad=0.3):
    z=np.array(zones);used=set();tp=0
    for p in sorted(pred):
        for i,(a,b) in enumerate(z):
            if i not in used and a-pad<=p<=b+pad: used.add(i);tp+=1;break
    return tp,len(pred)-tp,len(z)-tp
def agg(res):
    TP=sum(r[0] for r in res);FP=sum(r[1] for r in res);FN=sum(r[2] for r in res)
    P=TP/max(TP+FP,1);R=TP/max(TP+FN,1);return TP,FP,FN,P,R,2*P*R/max(P+R,1e-9)
def cluster(pos,dist=0.8):
    pos=sorted(pos);out=[]
    for p in pos:
        if not out or p-out[-1]>=dist: out.append(p)
    return np.array(out)
photos=sorted(set(v['photo'] for v in D.values()));cores=list(D)
models={'logistic':lambda:make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=500,class_weight='balanced')),
        'hgb':lambda:HistGradientBoostingClassifier(max_depth=3,learning_rate=0.08,max_iter=80,class_weight='balanced',random_state=0),
        }
RES={m:[] for m in models};per={m:{} for m in models};SC={m:{} for m in models}
for ph in photos:
    tr=[k for k in cores if D[k]['photo']!=ph];te=[k for k in cores if D[k]['photo']==ph]
    Xtr=np.vstack([F[k][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in tr]);ytr=np.concatenate([LB[k][1][(LB[k][1]>=0)&(np.arange(len(LB[k][1]))%4==0)] for k in tr])
    for m,mk in models.items():
        clf=mk().fit(Xtr,ytr)
        for k in te:
            SC[m][k]=clf.predict_proba(F[k])[:,1]
json.dump({m:{k:v.tolist() for k,v in d.items()} for m,d in SC.items()},open('scores.json','w'))
def evaluate(getpred,label,cs=None):
    res=[];cnt=[]
    for k in (cs or cores):
        lo,hi=D[k]['span'];z=[ (a,b) for a,b in D[k]['zones']];pr=getpred(k,lo,hi)
        res.append(score(pr,z));cnt.append((len(pr),len(z)))
    a=agg(res);mae=np.mean([abs(p-t) for p,t in cnt]);rel=sum(p for p,t in cnt)/sum(t for p,t in cnt)
    print('%-28s P %.2f R %.2f F1 %.2f | TP %d FP %d FN %d | count MAE %.1f, pred/true %.2f'%(label,a[3],a[4],a[5],a[0],a[1],a[2],mae,rel))
    return a
x_of={k:np.arange(F[k].shape[0])*STEP for k in cores}
for m in models:
    for thr in (0.5,0.7):
        evaluate(lambda k,lo,hi:decode(x_of[k],SC[m][k],thr,0.8,lo,hi),f'{m} thr {thr}')
for tag in ('A_raw','A_SR','B_raw'):
    ck=[k for k in cores if k in det and det[k].get(tag)]
    evaluate(lambda k,lo,hi:np.array([d for d in det[k][tag] if lo<=d<=hi]),'baseline '+tag+' (raw)',ck)
    evaluate(lambda k,lo,hi:cluster([d for d in det[k][tag] if lo<=d<=hi]),'baseline '+tag+' (merged .8)',ck)
rng=np.random.default_rng(1)
evaluate(lambda k,lo,hi:np.linspace(lo,hi,len(D[k]['zones']))[:],'even spacing (true count)')
evaluate(lambda k,lo,hi:np.sort(rng.uniform(lo,hi,len(D[k]['zones']))),'random (true count)')
