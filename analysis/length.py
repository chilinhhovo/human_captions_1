import pandas as pd,numpy as np,sys
d=pd.read_parquet(sys.argv[1]).dropna(subset=['caption'])
d['len']=d.caption.str.strip().str.len(); d=d[d.len>0]
d['lv']=np.log(d.votes)
# contest-relative score
d['rel']=d['mean']-d.groupby('contest')['mean'].transform('mean')
d['z']=d.rel/d.groupby('contest')['mean'].transform('std')
bins=[0,20,30,40,50,60,70,80,90,100,120,150,200,10000]
lab=['1-20','21-30','31-40','41-50','51-60','61-70','71-80','81-90','91-100','101-120','121-150','151-200','200+']
d['b']=pd.cut(d.len,bins,labels=lab)
print('share by bin\n',(d.b.value_counts(normalize=True).reindex(lab)*100).round(1).to_string())
def binned(x,col,w=None):
    # per contest per bin mean, then average across contests; SE across contests (cluster)
    if w is None: g=x.groupby(['contest','b'],observed=True)[col].mean()
    else: g=x.groupby(['contest','b'],observed=True).apply(lambda t: np.average(t[col],weights=t[w]))
    g=g.unstack()
    m=g.mean(); se=g.std()/np.sqrt(g.count())
    return pd.DataFrame({'mean':m,'lo':m-1.96*se,'hi':m+1.96*se,'n_contests':g.count()}).reindex(lab)
print('\nRAW (no contest control), unweighted'); print(d.groupby('b',observed=True)['mean'].mean().reindex(lab).round(3).to_string())
r1=binned(d,'rel'); print('\nA contest-relative, unweighted, contest-clustered CI\n',(r1[['mean','lo','hi']]*1000).round(1).to_string())
r2=binned(d,'rel','votes'); print('\nB contest-relative, vote-weighted\n',(r2[['mean','lo','hi']]*1000).round(1).to_string())
r3=binned(d[d.votes>=50],'rel'); print('\nC votes>=50 only\n',(r3[['mean','lo','hi']]*1000).round(1).to_string())
# D: residualize on log votes within contest
x=d.copy(); x['lvc']=x.lv-x.groupby('contest').lv.transform('mean')
beta=np.polyfit(x.lvc,x.rel,1)[0]; x['rel2']=x.rel-beta*x.lvc
r4=binned(x,'rel2'); print('\nD controlling log(votes) slope',round(beta,4),'\n',(r4[['mean','lo','hi']]*1000).round(1).to_string())
r5=binned(d,'z'); print('\nE within-contest z-score\n',r5[['mean','lo','hi']].round(3).to_string())
# regression: piecewise linear with knot at 70, contest FE via demeaning, cluster SE
x['l70']=np.minimum(x.len,70)/10; x['p70']=np.maximum(x.len-70,0)/10
for c in ['l70','p70']: x[c+'d']=x[c]-x.groupby('contest')[c].transform('mean')
def cols(X,y,g):
    X=np.asarray(X,float);y=np.asarray(y,float);XtX=np.linalg.inv(X.T@X);b=XtX@X.T@y;e=y-X@b
    meat=np.zeros((X.shape[1],)*2)
    for _,idx in pd.Series(np.arange(len(y))).groupby(np.asarray(g)).groups.items():
        sc=X[idx].T@e[idx]; meat+=np.outer(sc,sc)
    G=len(set(g)); V=XtX@meat@XtX*G/(G-1); return b,np.sqrt(np.diag(V))
for names in (['l70d','p70d'],['l70d','p70d','lvc']):
    b,se=cols(x[names],x.rel,x.contest.values)
    for n,bb,ss in zip(names,b,se): print(n,round(bb*1000,2),'±',round(1.96*ss*1000,2),'(thousandths per 10 chars)')
    print()
print('contest-level sd of mean score',d.groupby('contest')['mean'].mean().std().round(3),'within-contest sd',d.rel.std().round(3))
print('corr len, votes within contest', np.corrcoef(x.len-x.groupby('contest').len.transform('mean'),x.lvc)[0,1].round(3))
pd.concat({'A':r1,'B':r2,'C':r3,'D':r4},axis=1).to_csv(sys.argv[2])
