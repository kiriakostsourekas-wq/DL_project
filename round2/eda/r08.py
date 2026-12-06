from common import *; import hmm, time, sys
S=int(sys.argv[1]) if len(sys.argv)>1 else 16
df=train(); P,y,fold,row=s2()
seqfold=pd.Series(fold,index=df.sequence_id.values[row]).groupby(level=0).first()
X,L,ids=hmm.pad(df); f_of=seqfold.reindex(ids).values
tr=f_of!=0; t0=time.time()
pi,A,B=hmm.fit(X[tr],L[tr],S=S,iters=int(sys.argv[2]) if len(sys.argv)>2 else 40)
print("fit time",round(time.time()-t0),"s")
np.savez(f"hmm_S{S}_f0.npz",pi=pi,A=A,B=B)
Q,st=hmm.predictive(X[~tr],pi,A,B)
# map fold-0 scored rows
start=df.groupby("sequence_id",sort=False).cumcount().values
id2i={s:i for i,s in enumerate(np.array(ids)[~tr])}
m0=fold==0; r0=row[m0]; si=np.array([id2i[s] for s in df.sequence_id.values[r0]]); ti=df.pos.values[r0]
H=Q[si,ti].astype(float); H/=H.sum(1,keepdims=True); y0=y[m0]
ll=lambda p:-np.log(np.clip(p[np.arange(len(y0)),y0],1e-15,1)).mean()
print(f"S={S} HMM alone fold0 {ll(H):.4f}  S2 fold0 {ll(P[m0]):.4f}")
np.save(f"hmm_S{S}_f0_pred.npy",H)
# geometric blend, weight fitted on half of sequences, evaluated on other half (cross-fit)
seqs=df.sequence_id.values[r0]; h=(pd.util.hash_array(seqs.astype(object))%2).astype(bool)
LS=np.log(P[m0]); LH=np.log(H+1e-12)
def bl(w,idx): Z=(1-w)*LS[idx]+w*LH[idx]; Z-=Z.max(1,keepdims=True); p=np.exp(Z); p/=p.sum(1,keepdims=True); return -np.log(p[np.arange(idx.sum()),y0[idx]]).mean()
ws=np.linspace(0,0.4,41); tot=0
for a_,b_ in [(h,~h),(~h,h)]:
    w=ws[np.argmin([bl(w,a_) for w in ws])]; tot+=bl(w,b_)*b_.sum(); print("  w",w)
print(f"S2+HMM cross-fit fold0 {tot/len(y0):.4f}  (delta {tot/len(y0)-ll(P[m0]):+.4f})")
