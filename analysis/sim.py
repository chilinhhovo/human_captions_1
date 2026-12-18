import pandas as pd,numpy as np,sys
d=pd.read_csv(sys.argv[1]); print(d.category_human.value_counts().to_dict(), d.ai_model.value_counts().to_dict())
print(d.groupby(['contest','ai_model']).size().describe()[['min','max','mean']].to_dict())
p=d.pivot_table(index=['contest','ai_model'],columns='category_human',values='semantic_similarity',aggfunc='mean')
p.columns=['lose' if 'Unfunny' in c or 'Bottom' in c or 'Least' in c else 'win' for c in p.columns]
p=p.dropna(); p['diff']=p.win-p.lose
rng=np.random.default_rng(0)
for m,g in p.groupby(level='ai_model'):
    x=g['diff'].values; n=len(x); boots=[rng.choice(x,n).mean() for _ in range(5000)]
    print(f"{m}: n={n} sim_win={g.win.mean():.3f} sim_lose={g.lose.mean():.3f} diff={x.mean():.4f} 95%CI=[{np.percentile(boots,2.5):.4f},{np.percentile(boots,97.5):.4f}] dz={x.mean()/x.std(ddof=1):.3f} share_closer_to_winners={(x>0).mean():.3f}")
print('overall sim sd',d.semantic_similarity.std().round(3),'median',d.semantic_similarity.median().round(3))
