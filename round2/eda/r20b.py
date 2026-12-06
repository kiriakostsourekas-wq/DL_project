from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
tr=train(); te=D.load_test()
etr=tr.groupby("sequence_id",sort=False)["event_id"].apply(lambda s:s.to_numpy())
ete=te.groupby("sequence_id",sort=False)["event_id"].apply(lambda s:s.to_numpy())
cnt=np.stack([np.bincount(t,minlength=14) for t in etr])
freq=cnt/cnt.sum(1,keepdims=True)
prior=freq.mean(0)
print("global event mix", np.round(prior,3))
print("mean cosine of a seq to the global mix", (freq@prior / (np.linalg.norm(freq,axis=1)*np.linalg.norm(prior))).mean().round(4))
# two random freq vectors
print("ex freq 0", np.round(freq[0],3), "freq 1", np.round(freq[1],3), "cos", round(float(freq[0]@freq[1]/(np.linalg.norm(freq[0])*np.linalg.norm(freq[1]))),4))
S=freq@freq.T
# proper cosine
nrm=np.linalg.norm(freq,axis=1,keepdims=True)
C=(freq@freq.T)/(nrm@nrm.T)
np.fill_diagonal(C,-1)
mx=C.max(0)
print("MAX pairwise COSINE (proper) of event-mix:", pd.Series(mx).describe(percentiles=[.5,.9,.99,.999]).round(4).to_dict())
print("frac >=0.99 / 0.95 / 0.90:", round(float((mx>=0.99).mean()),4), round(float((mx>=0.95).mean()),4), round(float((mx>=0.90).mean()),4))
# off-diagonal mean
off=C[C>=0]
print("mean off-diagonal cosine", off.mean().round(4), "median", np.median(off).round(4))

# test prefixes vs train
ctest=np.stack([np.bincount(t,minlength=14) for t in ete]); ftest=ctest/ctest.sum(1,keepdims=True)
nt=np.linalg.norm(ftest,axis=1,keepdims=True)
CT=(ftest@freq.T)/(nt@nrm.T)
mx_te=CT.max(1)
print("test prefix max cosine to a train seq:", pd.Series(mx_te).describe(percentiles=[.5,.9,.99]).round(4).to_dict())
print("frac test >=0.99/0.95/0.90:", round(float((mx_te>=0.99).mean()),4), round(float((mx_te>=0.95).mean()),4), round(float((mx_te>=0.90).mean()),4))
print("test mean cosine to global mix", (ftest@prior/(np.linalg.norm(ftest,axis=1)*np.linalg.norm(prior))).mean().round(4))

# also: L1 distance of mixes
from sklearn.metrics.pairwise import pairwise_distances
# too heavy maybe - do with numpy: min L1 to another
# L1 = |a-b|_1, min over others
# for a sample of 500 to keep it light if needed; 6500 is ok-ish
L1min=[]
# compute in blocks
for i0 in range(0,len(freq),500):
    sl=freq[i0:i0+500]
    d=np.abs(sl[:,None,:]-freq[None,:,:]).sum(-1)
    for j in range(len(sl)):
        d[j,i0+j]=99
    L1min.append(d.min(1))
L1min=np.concatenate(L1min)
print("min L1 event-mix to another train seq:", pd.Series(L1min).describe(percentiles=[.01,.1,.5]).round(4).to_dict())
print("frac L1<=0.05 / 0.10:", round(float((L1min<=0.05).mean()),4), round(float((L1min<=0.10).mean()),4))

# length-matched first-90 event-mix cosine (fairer near-dup on a shared window)
c90=np.stack([np.bincount(t[:90],minlength=14) for t in etr]); f90=c90/c90.sum(1,keepdims=True)
n90=np.linalg.norm(f90,axis=1,keepdims=True)
C90=(f90@f90.T)/(n90@n90.T); np.fill_diagonal(C90,-1)
mx90=C90.max(0)
print("first-90 event-mix max cosine:", pd.Series(mx90).describe(percentiles=[.5,.9,.99]).round(4).to_dict())
print("first-90 frac >=0.99/0.95:", round(float((mx90>=0.99).mean()),4), round(float((mx90>=0.95).mean()),4))

# test first-90 vs train first-90 (all test prefixes have length>=90)
c90t=np.stack([np.bincount(t[:90],minlength=14) for t in ete]); f90t=c90t/c90t.sum(1,keepdims=True)
n90t=np.linalg.norm(f90t,axis=1,keepdims=True)
mx90t=((f90t@f90.T)/(n90t@n90.T)).max(1)
print("test first-90 max cosine to a train first-90:", pd.Series(mx90t).describe(percentiles=[.5,.9,.99]).round(4).to_dict())
print("test first-90 frac >=0.99/0.95:", round(float((mx90t>=0.99).mean()),4), round(float((mx90t>=0.95).mean()),4))

fig,ax=plt.subplots(1,2,figsize=(10,3.5))
ax[0].hist(mx,bins=30); ax[0].set_title("Train: max event-mix cosine to another train seq")
ax[0].set_xlabel("cosine"); ax[1].hist(mx_te,bins=30,color="C1")
ax[1].set_title("Test prefix: max event-mix cosine to a train seq")
ax[1].set_xlabel("cosine")
plt.tight_layout(); plt.savefig(FIG+"/r18_duplicates.png",dpi=110)
print("wrote figs/r18_duplicates.png")
