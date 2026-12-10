from common import *; from resid import *
df=train(); P,y,fold,row=s2(); e=df.event_id.values.astype(int)
cur=e[row]; res=[]
cols=D.SENSOR_COLS+D.TELEMETRY_COLS
g=df.groupby("sequence_id",sort=False)
for c in cols+["gap","severity"]:
    v=df[c].values.astype(float)
    if c=="severity": q=v[row].astype(int)
    else:
        x=np.log(v[row]) if c=="gap" else v[row]; q=pd.qcut(x,8,labels=False,duplicates="drop"); q=np.where(np.isnan(x),8,q).astype(int)
    a,_=cat_gain(q,P,y,fold); b,_=cat_gain(q*14+cur,P,y,fold)
    # trend: value minus mean of previous 10 values of same sequence
    if c not in ("severity",):
        m10=g[c].transform(lambda s:s.shift(1).rolling(10,min_periods=3).mean()).values
        dlt=(v-m10)[row]; qd=pd.qcut(dlt,8,labels=False,duplicates="drop"); qd=np.where(np.isnan(dlt),8,qd).astype(int)
        t,_=cat_gain(qd*14+cur,P,y,fold)
    else: t=np.nan
    res.append((c,a,b,t)); print(c,round(a,6),round(b,6),round(t,6),flush=True)
r=pd.DataFrame(res,columns=["feature","gain alone (8 bins)","gain x current event","trend x current"]); r.to_csv("r11_sensor_residual.csv",index=False); print(r.round(6).to_string())
print("null 112 levels", round(null_gain(112,P,y,fold),6))
