"""Round 19 helper: 5-fold OOF additive class-specific ambient correction of S2 (logistic, 1 weight per class + intercept).
Also a fold-0-only version for a direct paired number. 1 thread."""
from common import *
from sklearn.linear_model import LogisticRegression
P,y,fold,row=s2()
df=train(); amb=df.ambient_index.values[row]
# fill missing with 0 (column is ~mean 0)
amb=np.nan_to_num(amb, nan=0.0)
# standardise
amb=(amb-amb.mean())/ (amb.std()+1e-9)
L=np.log(np.clip(P,1e-15,1))
def ll(Q,yy): return -np.log(np.clip(Q[np.arange(len(yy)),yy],1e-15,1))

# feature: 14 log-probs (or just use offset) + 14 ambient*class
# Easier and equivalent to: logits = log(P) + b + w * ambient  (14 intercepts, 14 slopes)
# Fit with sklearn on features = [logP (14), ambient]  -- wait that shares one ambient slope unless we interact.
# features n x 28: logP and ambient * e_k
def fit_apply(Ltr,ytr,ambtr,Lte,ambte):
    Xtr=np.hstack([Ltr, ambtr[:,None]*np.eye(14)[None,:,:].reshape(1,14)*0 + ambtr[:,None]])  # n x 15 if we only add amb as 1 col? no
    # Use multinomial logistic with offset: we implement a few Newton steps ourselves (14+14 params).
    return None

# Newton / IRLS for logits = L + b[None,:] + amb[:,None]*w[None,:]
def fit_bias_slope(L, y, amb, steps=8):
    n,K=L.shape
    b=np.zeros(K); w=np.zeros(K); Y=np.eye(K)[y]
    for _ in range(steps):
        Z=L+b+amb[:,None]*w; Z-=Z.max(1,keepdims=True)
        Q=np.exp(Z); Q/=Q.sum(1,keepdims=True)
        R=Y-Q
        # gradient
        gb=R.mean(0); gw=(R*amb[:,None]).mean(0)
        # diagonal Hessian approx (ignore class-class coupling, one Newton-like step with damping)
        # H_bb ≈ -mean Q(1-Q)  ; H_ww ≈ -mean amb^2 Q(1-Q); H_bw ≈ -mean amb Q(1-Q)
        qv=Q*(1-Q)
        Hbb=qv.mean(0)+1e-6
        Hww=(qv*amb[:,None]**2).mean(0)+1e-6
        Hbw=(qv*amb[:,None]).mean(0)
        # 2x2 solve per class
        det=Hbb*Hww-Hbw**2
        db=-(Hww*gb - Hbw*gw)/det   # we want to add to params: H Δ = g, but H is negative of information...
        # Actually gradient of *loss* is -R, Hessian is Q(1-Q)...
        # loss grad_b = -mean R, grad_w = -mean R*amb
        # H_bb = mean Q(1-Q), etc.  Δ = -H^{-1} g  with g = -mean R, so Δ = H^{-1} mean R
        db=(Hww*gb - Hbw*gw)/det
        dw=(-Hbw*gb + Hbb*gw)/det
        # damp
        b+=0.7*db; w+=0.7*dw
    return b,w

def apply(L,amb,b,w):
    Z=L+b+amb[:,None]*w; Z-=Z.max(1,keepdims=True); Q=np.exp(Z); Q/=Q.sum(1,keepdims=True); return Q

# 5-fold OOF (params fit on 4 folds)
Q=np.empty_like(P); ws=[]; bs=[]
for f in range(5):
    tr=fold!=f; te=~tr
    b,w=fit_bias_slope(L[tr],y[tr],amb[tr])
    Q[te]=apply(L[te],amb[te],b,w); ws.append(w); bs.append(b)
    print("fold",f,"base",ll(P[te],y[te]).mean().round(5),"corr",ll(Q[te],y[te]).mean().round(5),
          "delta",(ll(Q[te],y[te])-ll(P[te],y[te])).mean().round(6), "w",np.round(w,4), flush=True)
dlt=ll(Q,y)-ll(P,y)
# sequence-level SE
seqs=train().sequence_id.values[row]
sd=pd.Series(dlt).groupby(seqs).mean()
print("5-fold OOF delta", dlt.mean().round(6), "seq-bootstrap se", (sd.std()/np.sqrt(len(sd))).round(6),
      "folds better", int((np.array([ll(Q[fold==f],y[fold==f]).mean()-ll(P[fold==f],y[fold==f]).mean() for f in range(5)])<0).sum()))
print("mean w over folds", np.round(np.mean(ws,0),4))
# fold-0 only, fit on folds 1-4 (already the f=0 case above)
m0=fold==0
print("fold-0 paired delta", (ll(Q[m0],y[m0])-ll(P[m0],y[m0])).mean().round(6))
np.save("/tmp/ef_amb_w.npy", np.mean(ws,0))
