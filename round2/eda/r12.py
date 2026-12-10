from common import *; from resid import *
df=train(); P,y,fold,row=s2(); ev=np.array(sorted(D.EVENT_TO_ID,key=D.EVENT_TO_ID.get))
g=df.groupby("sequence_id",sort=False); res=[]
for c in ["ambient_index"]+D.TELEMETRY_COLS:
    ac=g[c].apply(lambda s:s.autocorr(1)).mean()
    for W in [1,3,5,10,20,40]:
        m=g[c].transform(lambda s:s.rolling(W,min_periods=1).mean()).values[row]
        q=pd.qcut(m,8,labels=False,duplicates="drop"); q=np.where(np.isnan(m),8,q).astype(int)
        a,f=cat_gain(q,P,y,fold); res.append((c,round(ac,3),W,a,(f>0).sum()))
        print(c,W,round(a,6),f.round(6),flush=True)
r=pd.DataFrame(res,columns=["col","lag1_autocorr","window","gain","folds>0"]); r.to_csv("r12_ambient.csv",index=False); print(r.round(6).to_string())
# which classes move with ambient (rolling 10)
m=g["ambient_index"].transform(lambda s:s.rolling(10,min_periods=1).mean()).values[row]; q=pd.qcut(m,5,labels=False)
obs=pd.crosstab(q,ev[y],normalize="index"); exp=pd.DataFrame(P).groupby(q).mean(); exp.columns=ev
print("observed/S2-expected by ambient quintile:\n",(obs/exp).round(3).T.to_string())
# ambient vs position/time: does it drift within sequence?
print("corr(ambient, event_index)", np.corrcoef(df.ambient_index.fillna(0),df.event_index)[0,1].round(4))
