import json,numpy as np
exec(open('cross_validation.py').read().split("photos=sorted")[0])
SC=json.load(open('scores.json'));cores=list(D)
x_of={k:np.arange(F[k].shape[0])*STEP for k in cores}
def percore(getpred,cs):
    out={}
    for k in cs:
        lo,hi=D[k]['span'];tp,fp,fn=score(getpred(k,lo,hi),D[k]['zones']);out[k]=(tp,fp,fn)
    return out
def f1(d,ks):
    TP=sum(d[k][0] for k in ks);FP=sum(d[k][1] for k in ks);FN=sum(d[k][2] for k in ks);P=TP/max(TP+FP,1);R=TP/max(TP+FN,1);return 2*P*R/max(P+R,1e-9)
ck=[k for k in cores if k in det and det[k].get('A_SR')]
m={m:percore(lambda k,lo,hi,m=m:decode(x_of[k],np.array(SC[m][k]),0.5,0.8,lo,hi),ck) for m in SC}
b={t:percore(lambda k,lo,hi,t=t:cluster([d for d in det[k][t] if lo<=d<=hi]),ck) for t in ('A_raw','A_SR','B_raw')}
photos=sorted(set(D[k]['photo'] for k in ck));rng=np.random.default_rng(0)
print('cores',len(ck),'photos',len(photos))
for name,d in list(m.items())+list(b.items()): print(name,'F1 %.2f'%f1(d,ck))
for mm in ('logistic','hgb'):
  for t in ('A_raw','A_SR'):
    diffs=[]
    for _ in range(2000):
        ph=rng.choice(photos,len(photos));ks=[k for p in ph for k in ck if D[k]['photo']==p]
        diffs.append(f1(m[mm],ks)-f1(b[t],ks))
    print(mm,'minus',t,'merged: mean %.3f 95%% CI [%.3f, %.3f]'%(np.mean(diffs),*np.percentile(diffs,[2.5,97.5])))
print('per-core F1 (logistic vs A_SR merged):')
for k in ck:
    l=m['logistic'][k];a=b['A_SR'][k];print(k,D[k]['src'],'n=%d'%(l[0]+l[2]),'logi F1 %.2f'%f1(m['logistic'],[k]),'A_SR %.2f'%f1(b['A_SR'],[k]),'pred %d'%(l[0]+l[1]))
