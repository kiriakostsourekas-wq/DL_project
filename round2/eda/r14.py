"""Round 13: does an exact-context (variable-order backoff n-gram) model add diversity to S2?"""
from common import *
import warnings; warnings.filterwarnings("ignore")
df=train(); P,y,fold,row=s2(); Lg=np.load("/tmp/ef_lagmat.npy").astype(np.int64); n=len(y); K=14
# training targets: use ALL training positions (pos>=1 with known next) for counts, restricted to train folds by sequence
nxt=df.next_event_id.values; e=df.event_id.values.astype(np.int64); pos=df.pos.values
seqfold=pd.Series(fold,index=df.sequence_id.values[row]).groupby(level=0).first()
rf=seqfold.reindex(df.sequence_id.values).values
allidx=np.flatnonzero((nxt>=0)&(pos>=20))
MAXK=8
def keys(lagfun,idx,k):
    key=np.zeros(len(idx),np.int64)
    for j in range(k): key=key*15+lagfun(idx,j)
    return key
lag_all=lambda idx,j: np.where(pos[idx]>=j,e[np.maximum(idx-j,0)],14)
lag_sc=lambda idx,j: Lg[idx,j]
NG=np.zeros((n,K))
for f in range(5):
    tr=allidx[rf[allidx]!=f]; te=np.flatnonzero(fold==f)
    p=np.tile(np.bincount(nxt[tr],minlength=K)/len(tr),(len(te),1))
    for k in range(1,MAXK+1):   # interpolated (Witten-Bell style) backoff
        kt=keys(lag_all,tr,k); ks=keys(lag_sc,te,k)
        t=pd.DataFrame({"k":kt,"y":nxt[tr]}).groupby(["k","y"]).size().unstack(fill_value=0).reindex(columns=range(K),fill_value=0)
        c=t.values.astype(float); tot=c.sum(1); typ=(c>0).sum(1)
        mp=pd.Series(np.arange(len(t)),index=t.index); ix=mp.reindex(ks).values; ok=~np.isnan(ix); ii=ix[ok].astype(int)
        lam=tot[ii]/(tot[ii]+3*typ[ii])
        p[ok]=lam[:,None]*c[ii]/tot[ii][:,None]+(1-lam[:,None])*p[ok]
    NG[te]=p; print("fold",f,"done",flush=True)
ll=lambda Q,m: -np.log(np.clip(Q[m][np.arange(m.sum()),y[m]],1e-12,1)).mean()
allm=np.ones(n,bool); print("backoff 8-gram OOF loss", round(ll(NG,allm),4), " S2", round(ll(P,allm),4))
np.save("/tmp/ef_ngram8.npy",NG.astype(np.float32))
# geometric blend weight: fit on folds !=f, evaluate f
LS=np.log(P); LN=np.log(np.clip(NG,1e-9,1)); ws=np.linspace(0,0.3,31); out=[]
def bl(w,m): Z=(1-w)*LS[m]+w*LN[m]; Z-=Z.max(1,keepdims=True); q=np.exp(Z); q/=q.sum(1,keepdims=True); return -np.log(q[np.arange(m.sum()),y[m]]).mean()
for f in range(5):
    w=ws[np.argmin([bl(w,fold!=f) for w in ws])]; out.append((f,w,bl(w,fold==f)-bl(0,fold==f)))
print(pd.DataFrame(out,columns=["fold","w","delta"]).round(5).to_string(), " mean delta", np.mean([o[2] for o in out]).round(5))
