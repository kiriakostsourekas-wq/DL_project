"""HMM filtered state (fold 0) as a residual feature for S2: cross-fit within fold 0 by sequence halves."""
from common import *; import hmm
df=train(); P,y,fold,row=s2(); z=np.load("hmm_S24_f0.npz")
seqfold=pd.Series(fold,index=df.sequence_id.values[row]).groupby(level=0).first()
X,L,ids=hmm.pad(df); f_of=seqfold.reindex(ids).values; sel=f_of==0
Q,st=hmm.predictive(X[sel],z["pi"],z["A"],z["B"])
id2i={s:i for i,s in enumerate(np.array(ids)[sel])}
m0=fold==0; r0=row[m0]; si=np.array([id2i[s] for s in df.sequence_id.values[r0]]); ti=df.pos.values[r0]
S=st[si,ti]; code=S.argmax(1); P0=P[m0]; y0=y[m0]; e0=df.event_id.values[r0]
h=(pd.util.hash_array(df.sequence_id.values[r0].astype(object))%2).astype(bool)
def gain(code,a=20.0):
    tot=0
    for tr,te in [(h,~h),(~h,h)]:
        C=code.max()+1; nc=np.zeros((C,14)); pc=np.zeros((C,14)); np.add.at(nc,code[tr],np.eye(14)[y0[tr]]); np.add.at(pc,code[tr],P0[tr])
        b=np.log((nc+a)/(pc+a)); Qc=P0[te]*np.exp(b[code[te]]); Qc/=Qc.sum(1,keepdims=True)
        tot+=(-np.log(P0[te][np.arange(te.sum()),y0[te]])+np.log(Qc[np.arange(te.sum()),y0[te]])).sum()
    return tot/len(y0)
print("HMM argmax state (24):",round(gain(code),6)," null:",round(gain(np.random.default_rng(0).integers(0,24,len(y0))),6))
print("state x current event:",round(gain(code*14+e0),6)," null:",round(gain(np.random.default_rng(1).integers(0,24*14,len(y0))),6))
conf=pd.qcut(S.max(1),5,labels=False); print("state x confidence:",round(gain(code*5+conf),6))
