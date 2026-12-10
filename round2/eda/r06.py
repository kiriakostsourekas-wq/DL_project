from common import *; from resid import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df=train(); P,y,fold,row=s2(); d=pd.read_pickle("/tmp/ef_s2d.pkl")
e=df.event_id.values.astype(int); pos=df.pos.values
def lag(k): r=row-k; v=np.where(pos[row]>=k, e[np.maximum(r,0)], 14); return v
print("null(14 levels)", round(null_gain(14,P,y,fold),6), "null(196)", round(null_gain(196,P,y,fold),6))
res=[]
for k in [0,1,2,3,4,5,6,8,10,15,20,30,40,50,60,80,100,120,150,200]:
    g,_=cat_gain(lag(k),P,y,fold); g2,_=cat_gain(lag(k)*15+e[row],P,y,fold); res.append((k,g,g2))
    print(k, round(g,6), round(g2,6), flush=True)
r=pd.DataFrame(res,columns=["lag","gain_alone","gain_x_current"]); r.to_csv("r06_lag_residual.csv",index=False)
# also raw MI curve vs lag for figure (event at lag k vs y)
def mi(a,b):
    ct=pd.crosstab(a,b).values.astype(float); p=ct/ct.sum(); pa=p.sum(1,keepdims=True); pb=p.sum(0,keepdims=True); nz=p>0
    return (p[nz]*np.log(p[nz]/(pa@pb)[nz])).sum()
r["raw_MI"]=[mi(lag(k),y) for k in r.lag]
fig,ax=plt.subplots(figsize=(7,3.6)); ax.semilogy(r.lag,r.raw_MI,"o-",label="raw MI(next, event k back)")
ax.semilogy(r.lag,r.gain_x_current.clip(1e-6),"s-",label="residual gain over S2 (OOF)"); ax.axhline(1e-4,ls="--",c="gray",label="~noise"); ax.legend(); ax.set_xlabel("lag k"); ax.set_ylabel("nats")
plt.tight_layout(); plt.savefig(FIG+"/r06_lag_residual.png",dpi=110); print(r.round(6).to_string())
