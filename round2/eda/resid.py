"""Residual-information tool: out-of-fold multiplicative bias correction of S2 by a feature.
For each feature level c and class k:  b[c,k] = log((observed_ck + a) / (S2-expected_ck + a)), fitted on 4 folds,
applied to the 5th (renormalised). gain > 0  <=>  the feature carries information S2 does not already use."""
from common import *
K=14
def _ll(P,y): return -np.log(np.clip(P[np.arange(len(y)),y],1e-15,1))
def cat_gain(code, P, y, fold, a=20.0):
    u,ci=np.unique(np.asarray(code),return_inverse=True); C=len(u); Y=np.eye(K)[y]; out=[]
    for f in range(5):
        tr=fold!=f; te=~tr; nc=np.zeros((C,K)); pc=np.zeros((C,K))
        np.add.at(nc,ci[tr],Y[tr]); np.add.at(pc,ci[tr],P[tr])
        b=np.log((nc+a)/(pc+a)); Q=P[te]*np.exp(b[ci[te]]); Q/=Q.sum(1,keepdims=True)
        out.append(_ll(P[te],y[te]).mean()-_ll(Q,y[te]).mean())
    return float(np.mean(out)), np.array(out)
def perclass_gain(F, P, y, fold, a=20.0):
    F=np.asarray(F,int); B=F.max()+1; out=[]
    for f in range(5):
        tr=fold!=f; te=~tr; b=np.zeros((K,B))
        for k in range(K):
            nk=np.bincount(F[tr,k],weights=(y[tr]==k).astype(float),minlength=B)
            pk=np.bincount(F[tr,k],weights=P[tr,k],minlength=B); b[k]=np.log((nk+a)/(pk+a))
        Q=P[te]*np.exp(b[np.arange(K)[None,:],F[te]]); Q/=Q.sum(1,keepdims=True)
        out.append(_ll(P[te],y[te]).mean()-_ll(Q,y[te]).mean())
    return float(np.mean(out)), np.array(out)
def null_gain(C, P, y, fold, seed=0):
    return cat_gain(np.random.default_rng(seed).integers(0,C,len(y)),P,y,fold)[0]
