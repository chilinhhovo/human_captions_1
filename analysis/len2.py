import pandas as pd,numpy as np,sys
d=pd.read_parquet(sys.argv[1]).dropna(subset=['caption'])
d['len']=d.caption.str.strip().str.len(); d=d[d.len>0]
d['rel']=d['mean']-d.groupby('contest')['mean'].transform('mean')
d['sd']=d.groupby('contest')['mean'].transform('std')
lab=['1–20','21–40','41–60','61–80','81–100','101–150','151+']
d['b']=pd.cut(d.len,[0,20,40,60,80,100,150,1e5],labels=lab)
g=d.groupby(['contest','b'],observed=True).rel.mean().unstack()
m=g.mean()*1000; se=g.std()/np.sqrt(g.count())*1000
sh=d.b.value_counts(normalize=True)*100
print(pd.DataFrame({'rel':m.round(1),'ci':(1.96*se).round(1),'share':sh.round(1)}).reindex(lab))
print('n',len(d),'median len',d.len.median(), 'share>70',(d.len>70).mean().round(3),'share>150',(d.len>150).mean().round(4))
print('mean within-contest sd',d.groupby('contest')['mean'].std().mean().round(3))
