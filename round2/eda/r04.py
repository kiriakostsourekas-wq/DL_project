from common import *
from scipy.optimize import minimize
from scipy.special import logsumexp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P,y,fold,row = s2(); d=pd.read_pickle("/tmp/ef_s2d.pkl"); ev=np.array(sorted(D.EVENT_TO_ID,key=D.EVENT_TO_ID.get))
L=np.log(np.clip(P,1e-15,1)); n=len(y); K=14
def ce(L,y): return -(L[np.arange(len(y)),y]-logsumexp(L,1)).mean()
def fit_bias_temp(L,y):
    Y=np.eye(K)[y]
    def f(w):
        t=w[0]; b=w[1:]; Z=L*t+b; lse=logsumexp(Z,1); p=np.exp(Z-lse[:,None])
        loss=-(Z[np.arange(len(y)),y]-lse).mean()
        g=(p-Y); gt=(g*L).sum(1).mean(); gb=g.mean(0)
        return loss, np.r_[gt,gb]
    r=minimize(f,np.r_[1.0,np.zeros(K)],jac=True,method="L-BFGS-B"); return r.x, r.fun
base=ce(L,y); w,fl=fit_bias_temp(L,y); print("global: base",round(base,5),"after global T+bias (in-sample)",round(fl,5),"T",w[0].round(3))
# per-class reliability: mean predicted vs observed
rel=pd.DataFrame({"mean_pred":P.mean(0),"observed":np.bincount(y,minlength=K)/n},index=ev); print(rel.round(4).to_string())
# slice-wise in-sample gain of per-slice T+bias (upper bound on what a slice-aware recalibration could buy)
slices={"gap_decile":pd.qcut(np.log(d.gap.values),10,labels=False),"run_len":d.rl.values,"plen_bin":pd.cut(d.plen,[89,110,130,150,170,190,220],labels=False).values,
        "severity":d.severity.values,"current_event":d.event_id.values,"maxprob_decile":pd.qcut(P.max(1),10,labels=False)}
out=[]
for nm,s in slices.items():
    tot=0
    for v in np.unique(s):
        m=s==v; _,f=fit_bias_temp(L[m],y[m]); tot+=f*m.sum()
    out.append((nm,len(np.unique(s)),base-tot/n))
print(pd.DataFrame(out,columns=["slice","levels","in-sample gain"]).round(5).to_string())
# reliability diagram for 4 classes
fig,axs=plt.subplots(1,4,figsize=(14,3.4))
for ax,c in zip(axs,["RECOVERY","MAINTENANCE_CHECK","COMPONENT_REPLACED","CONTROL_ALERT"]):
    k=D.EVENT_TO_ID[c]; q=pd.qcut(P[:,k],15,labels=False,duplicates="drop")
    mp=pd.Series(P[:,k]).groupby(q).mean(); ob=pd.Series(y==k).groupby(q).mean()
    ax.plot(mp,ob,"o-"); ax.plot([0,mp.max()],[0,mp.max()],"k--"); ax.set_title(c,fontsize=9); ax.set_xlabel("predicted"); ax.set_ylabel("observed")
plt.tight_layout(); plt.savefig(FIG+"/r04_reliability.png",dpi=110)
