"""Rebuild 2-D caption-map coordinates without clamping.
Embeds every caption in data/caption_map.json with all-MiniLM-L6-v2, projects with t-SNE,
and rescales uniformly (aspect preserved) into [0,1] so no point is clipped."""
import json,sys,numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
p=sys.argv[1]; d=json.load(open(p))
E=SentenceTransformer('all-MiniLM-L6-v2').encode(d['caps'],batch_size=256,show_progress_bar=False,normalize_embeddings=True)
X=TSNE(n_components=2,perplexity=30,metric='cosine',init='pca',random_state=42).fit_transform(E)
X=X-X.min(0); X=X/X.max(); X+= (1-X.max(0))/2   # uniform scale, centered
for i,pt in enumerate(d['pts']): pt[0],pt[1]=round(float(X[i,0]),4),round(float(X[i,1]),4)
bits={'politics':1,'pandemic':2,'pets':4,'food':8}
for k,b in bits.items():
    m=np.array([pt[3]&b>0 for pt in d['pts']]); T=X[m]
    # label sits on the densest cluster of that topic
    nb=((T[:,None,:]-T[None,:,:])**2).sum(-1)<0.03**2; c=T[nb.sum(1).argmax()]
    d['labels'][k]=[round(float(c[0]),3),round(float(c[1]),3)]
json.dump(d,open(p,'w'),separators=(',',':'))
print('range',X.min(0),X.max(0),'at edges',(X<=1e-4).sum(),(X>=1-1e-4).sum())
