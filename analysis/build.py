import pandas as pd,os,sys
from load import load
byc=load(sys.argv[1]); out=[]
for c,v in byc.items():
    f=[x for x in v if 'LilUCB' in x] or v
    d=pd.read_csv(f[0]); d['contest']=c; out.append(d[['contest','caption','mean','votes','not_funny','somewhat_funny','funny']])
d=pd.concat(out,ignore_index=True); d.to_parquet(sys.argv[2])
print(len(d)); print('null cap',d.caption.isna().sum(),'votes0',(d.votes==0).sum(),'null mean',d['mean'].isna().sum())
x=d.dropna(subset=['caption']); print('nonnull',len(x)); x=x[x.votes>0]; print('votes>0',len(x))
print('dedup within contest',len(d.dropna(subset=['caption']).drop_duplicates(['contest','caption'])))
s=d.caption.dropna().str.strip(); print('nonempty stripped',(s.str.len()>0).sum())
print(d.votes.describe())
