import pandas as pd,glob,re,os,sys
def load(d):
    byc={}
    for f in sorted(glob.glob(os.path.join(d,'*.csv'))):
        c=int(re.match(r'\d+',os.path.basename(f)).group()); byc.setdefault(c,[]).append(f)
    return byc
if __name__=='__main__':
    byc=load(sys.argv[1]); print(len(byc),min(byc),max(byc))
    dup={c:[os.path.basename(x) for x in v] for c,v in byc.items() if len(v)>1}; print(len(dup),list(dup.items())[:4])
    tot_max=tot_sum=tot_lil=0
    for c,v in byc.items():
        ns={os.path.basename(f):len(pd.read_csv(f)) for f in v}
        tot_max+=max(ns.values()); tot_sum+=sum(ns.values())
        lil=[n for k,n in ns.items() if 'LilUCB' in k]; tot_lil+= lil[0] if lil else max(ns.values())
    print('max',tot_max,'sum',tot_sum,'lil',tot_lil)
