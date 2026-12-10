from common import *
from scipy.stats import ks_2samp
d=np.load(R+"/blends/S2_stack.npz",allow_pickle=True); P=d["proba"].astype(float); T=d["test_proba"].astype(float); ev=np.array(sorted(D.EVENT_TO_ID,key=D.EVENT_TO_ID.get))
te=D.load_test(); tr=train()
last=te.groupby("sequence_id",sort=False).tail(1)
print(pd.DataFrame({"OOF mean pred":P.mean(0),"test mean pred":T.mean(0)},index=ev).round(4).to_string())
H=lambda Q:-(Q*np.log(Q+1e-15)).sum(1)
print("mean predicted entropy OOF",H(P).mean().round(4),"test",H(T).mean().round(4),"(sd of test mean ~",(H(T).std()/30).round(4),")")
print("max-prob OOF",P.max(1).mean().round(4),"test",T.max(1).mean().round(4))
rows=d["row"]; a=tr.ambient_index.values[rows]
print("ambient at prediction row: KS train-OOF vs test-last", ks_2samp(a[~np.isnan(a)], last.ambient_index.dropna()).statistic.round(4),
      "means", np.nanmean(a).round(4), last.ambient_index.mean().round(4))
print("ambient all rows KS", ks_2samp(tr.ambient_index.dropna().sample(200000,random_state=0), te.ambient_index.dropna()).statistic.round(4))
