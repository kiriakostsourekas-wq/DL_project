"""Fold-0 paired test: does adding ambient_index (current + previous reading) help a gradient-boosted model?"""
from common import *
from sklearn.ensemble import HistGradientBoostingClassifier
import warnings, time; warnings.filterwarnings("ignore")
df=train(); P,y,fold,row=s2(); e=df.event_id.values; pos=df.pos.values; s=df.sequence_id.values
rl=np.load("/tmp/ef_rl.npy")
seqfold=pd.Series(fold,index=s[row]).groupby(level=0).first(); rf=seqfold.reindex(s).values
X=pd.DataFrame({"ev":e,"rl":np.minimum(rl,20),"pos":pos,"lg":np.log(df.gap.fillna(1).values),"sev":df.severity.values})
g=df.groupby("sequence_id",sort=False)
for k in range(1,6): X[f"l{k}"]=g.event_id.shift(k).fillna(14).values
for c in range(14): X[f"c20_{c}"]=(pd.Series(e==c).groupby(s).transform(lambda v:v.rolling(20,min_periods=1).sum())).values
for c in D.SENSOR_COLS:
    if c!="ambient_index": X[c]=df[c].values
X["amb"]=df.ambient_index.values; X["amb_prev"]=g.ambient_index.shift(1).values
nxt=df.next_event_id.values
trm=(rf!=0)&(nxt>=0)&(pos>=20); rng=np.random.default_rng(0); tri=np.flatnonzero(trm); tri=rng.choice(tri,int(0.35*len(tri)),replace=False)
te=row[fold==0]; yte=y[fold==0]
cat=[X.columns.get_loc(c) for c in ["ev","sev"]+[f"l{k}" for k in range(1,6)]]
out={}
for nm,cols in [("base",[c for c in X.columns if not c.startswith("amb")]),("+ambient",list(X.columns))]:
    t=time.time(); ci=[cols.index(c) for c in ["ev","sev"]+[f"l{k}" for k in range(1,6)]]
    m=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.08,max_leaf_nodes=63,min_samples_leaf=200,categorical_features=ci,early_stopping=True,validation_fraction=0.1,random_state=0)
    m.fit(X[cols].values[tri],nxt[tri]); p=m.predict_proba(X[cols].values[te])
    ll=-np.log(np.clip(p[np.arange(len(te)),yte],1e-12,1)); out[nm]=ll
    print(nm,"fold0",ll.mean().round(5),"iters",m.n_iter_,"min",round((time.time()-t)/60,1),flush=True)
dlt=out["+ambient"]-out["base"]; seqs=s[te]
sd=pd.Series(dlt).groupby(seqs).mean(); print("paired delta",dlt.mean().round(5),"seq-bootstrap se",(sd.std()/np.sqrt(len(sd))).round(5))
