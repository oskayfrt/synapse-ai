import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score,average_precision_score,roc_curve,precision_recall_curve)

def temperature(logits,y):
    def nll(log_t):
        p=softmax(logits/np.exp(log_t),axis=1)
        return -np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()
    return float(np.exp(minimize_scalar(nll,bounds=(-3,3),method='bounded').x))

def threshold(y,p,target):
    positive=np.asarray(y)!=2; scores=1-np.asarray(p)[:,2]
    if not positive.any(): return dict(target=target,achieved=False,threshold=None,reason='No positive validation samples')
    candidates=np.unique(np.r_[0.,scores])
    feasible=[t for t in candidates if (scores[positive]>=t).mean()>=target]
    if not feasible: return dict(target=target,achieved=False,threshold=None)
    t=float(max(feasible)); return dict(target=target,achieved=True,threshold=t,validation_sensitivity=float((scores[positive]>=t).mean()))

def metrics(y,p,t=.5):
    y=np.asarray(y); p=np.asarray(p); pred=p.argmax(1); binary=y!=2; score=1-p[:,2]; decision=score>=t
    tn,fp,fn,tp=confusion_matrix(binary,decision,labels=[False,True]).ravel()
    bins=[]; ece=0.; confidence=p.max(1); correct=pred==y
    for a,b in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
        mask=(confidence>=a)&((confidence<b) if b<1 else (confidence<=b))
        if mask.any():
            acc=float(correct[mask].mean()); conf=float(confidence[mask].mean()); ece+=mask.mean()*abs(acc-conf)
            bins.append(dict(confidence=conf,accuracy=acc,count=int(mask.sum())))
    safe=lambda num,den: float(num/den) if den else None
    result=dict(accuracy=float(accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,labels=range(4),average='macro',zero_division=0)),
        precision=float(precision_score(y,pred,labels=range(4),average='macro',zero_division=0)),
        recall=float(recall_score(y,pred,labels=range(4),average='macro',zero_division=0)),
        fpr=safe(fp,fp+tn),sensitivity=safe(tp,tp+fn),specificity=safe(tn,tn+fp),binary_precision=safe(tp,tp+fp),
        ece=float(ece),brier=float(np.square(p-np.eye(4)[y]).sum(1).mean()),confusion_matrix=confusion_matrix(y,pred,labels=range(4)).tolist(),calibration=bins)
    if len(np.unique(binary))==2:
        result.update(roc_auc=float(roc_auc_score(binary,score)),pr_auc=float(average_precision_score(binary,score)))
        fpr,tpr,_=roc_curve(binary,score); pr,re,_=precision_recall_curve(binary,score)
        result.update(roc=[dict(x=float(x),y=float(v)) for x,v in zip(fpr,tpr)],pr=[dict(x=float(x),y=float(v)) for x,v in zip(re,pr)])
    if len(np.unique(y))==4: result['multiclass_roc_auc']=float(roc_auc_score(y,p,multi_class='ovr',average='macro'))
    return result

def bootstrap(y,p,t,groups,repeats=1000,seed=42):
    rng=np.random.default_rng(seed); unique=np.unique(groups); samples=[]
    for _ in range(repeats):
        ix=np.concatenate([np.flatnonzero(np.asarray(groups)==g) for g in rng.choice(unique,len(unique),replace=True)])
        # Cluster resampling preserves dependence inside detected duplicate groups.
        r=metrics(np.asarray(y)[ix],np.asarray(p)[ix],t)
        samples.append({k:r.get(k) for k in ['fpr','sensitivity','specificity','macro_f1','precision','accuracy','roc_auc','pr_auc','ece','brier']})
    result={}
    for k in samples[0]:
        vals=[s[k] for s in samples if s[k] is not None]
        result[k]=np.quantile(vals,[.025,.975]).tolist() if vals else None
    return result

def paired(y,a,b,ta,tb,groups,repeats=1000):
    y=np.asarray(y); a=np.asarray(a); b=np.asarray(b); healthy=y==2
    ca=(1-a[:,2]>=ta)==(y!=2); cb=(1-b[:,2]>=tb)==(y!=2)
    def mc(mask):
        n01=int((~ca[mask]&cb[mask]).sum()); n10=int((ca[mask]&~cb[mask]).sum())
        return dict(discordant=[n01,n10],p=float(binomtest(n01,n01+n10,.5).pvalue) if n01+n10 else 1.)
    rng=np.random.default_rng(42); gs=np.unique(groups); diffs=[]
    for _ in range(repeats):
        ix=np.concatenate([np.flatnonzero(np.asarray(groups)==g) for g in rng.choice(gs,len(gs),replace=True)]); ix=ix[y[ix]==2]
        if len(ix): diffs.append(float(((1-b[ix,2])>=tb).mean()-((1-a[ix,2])>=ta).mean()))
    return dict(mcnemar_all=mc(np.ones(len(y),dtype=bool)),mcnemar_notumor=mc(healthy),
        fpr_difference_densenet_minus_resnet_ci=np.quantile(diffs,[.025,.975]).tolist() if diffs else None,
        limitation='McNemar is image-level; duplicate dependence can invalidate its independence assumption. Cluster bootstrap is primary.')
