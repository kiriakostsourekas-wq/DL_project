from common import *
df=train(); P,y,fold,row=s2(); Lg=np.load("/tmp/ef_lagmat.npy").astype(int); n=len(y)
ll=-np.log(P[np.arange(n),y])
# (a) high-count contexts: held-out (5-fold) k-gram estimate on scored rows; restrict to contexts with >=N training occurrences per fold
res=[]
for k in [1,2,3,4,5,6,8]:
    key=np.zeros(n,np.int64)
    for j in range(k): key=key*15+Lg[:,j]
    ng=np.zeros(n); cnt=np.zeros(n)
    for f in range(5):
        tr=fold!=f; te=~tr
        t=pd.DataFrame({"k":key[tr],"y":y[tr]}); c=t.groupby(["k","y"]).size().unstack(fill_value=0)
        tot=c.sum(1); pr=(c.values+0.5)/(tot.values[:,None]+7)
        mp=pd.Series(np.arange(len(c)),index=c.index); ix=mp.reindex(key[te]).values
        ok=~np.isnan(ix); ii=np.flatnonzero(te)
        ng[ii[ok]]=-np.log(pr[ix[ok].astype(int),y[te][ok]]); cnt[ii[ok]]=tot.values[ix[ok].astype(int)]; ng[ii[~ok]]=np.nan
    for N in [500,2000,5000]:
        m=cnt>=N
        if m.sum()>1000: res.append((k,N,m.mean(),ll[m].mean(),np.nanmean(ng[m]),np.nanmean(ng[m])-ll[m].mean()))
r=pd.DataFrame(res,columns=["k","min_count","row_frac","S2_loss","kgram_loss","kgram_minus_S2"]); print(r.round(4).to_string()); r.to_csv("r13_context_floor.csv",index=False)
# (b) novel targets: S2 vs a naive "prior among classes absent from last 20" model
seen=np.zeros((n,14),bool)
for j in range(20): seen[np.arange(n),np.minimum(Lg[:,j],13)] |= (Lg[:,j]<14)
nov=~seen[np.arange(n),y]
prior=np.bincount(y,minlength=14)/n
# mass S2 gives to unseen classes vs actual novel rate
mass_unseen=(P*~seen).sum(1)
print("novel rows frac",nov.mean().round(4)," S2 mean mass on unseen classes",mass_unseen.mean().round(4))
# decomposition of S2 loss on novel rows: -log(mass_unseen) [is it novel?] + -log(P_y/mass_unseen) [which novel class]
a=-np.log(mass_unseen[nov]); b=-np.log(P[nov,y[nov]]/mass_unseen[nov])
pn=prior*~seen[nov]; pn=pn/pn.sum(1,keepdims=True); bprior=-np.log(pn[np.arange(nov.sum()),y[nov]])
print(f"novel rows: S2 loss {ll[nov].mean():.4f} = 'novel at all?' {a.mean():.4f} + 'which unseen class' {b.mean():.4f};  prior-among-unseen for the second part {bprior.mean():.4f}")
# same for seen rows
print(f"seen rows: S2 loss {ll[~nov].mean():.4f}")
# Bernoulli entropy floor for 'novel at all' if S2's mass were perfectly calibrated
pm=mass_unseen; print("calibration of novelty: mean pred",pm.mean().round(4),"actual",nov.mean().round(4))
print("binary log-loss of novelty using S2 mass:", (-(nov*np.log(pm)+(~nov)*np.log(1-pm))).mean().round(4), " using constant rate:", (-(nov*np.log(nov.mean())+(~nov)*np.log(1-nov.mean()))).mean().round(4))
