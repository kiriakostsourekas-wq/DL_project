from common import *
df = train()
P,y,fold,row = s2()
print("rows", len(df), "seqs", df.sequence_id.nunique())
print("row->y check:", (df.next_event_id.values[row]==y).mean(), "plen range", df.plen.values[row].min(), df.plen.values[row].max())
print(df.dtypes.to_string())
print("missing frac:\n", df.isna().mean()[df.isna().mean()>0].round(4).to_string())
ts=df.timestamp; print("ts first per seq", df.groupby('sequence_id').timestamp.first().describe().round(3).to_dict())
print("gap", df.gap.describe().round(4).to_dict(), "neg gaps", (df.gap<0).sum(), "zero", (df.gap==0).sum())
print("gap quantiles", np.nanquantile(df.gap,[.01,.1,.5,.9,.99,.999]).round(3))
print("ts per event slope (mean total time/len)", (df.groupby('sequence_id').timestamp.last()/df.groupby('sequence_id').size()).describe().round(3).to_dict())
for c in ["subsystem","shift_code","operator_group","device_family","firmware_channel","severity"]:
    print(c, df[c].nunique(), "const within seq:", (df.groupby('sequence_id')[c].nunique()==1).mean())
print(pd.crosstab(df.event_type, df.subsystem).to_string())
