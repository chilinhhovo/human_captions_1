import pandas as pd,re,sys
d=pd.read_csv(sys.argv[1]); d['c']=d.caption.astype(str).str.strip().str.strip('"“”\' ')
d['grp']=d.source.map({'chatgpt':'ChatGPT','claude':'Claude'}).fillna(d.category.map({'Top 5 Funny':'Highest','Top 5 Unfunny':'Lowest'}))
P={
 'address': r"^(?:(?:oh|look|listen|okay|ok|so|well|yes|no|hey|sorry),?\s+)?(?:mr\.?|mrs\.?|ms\.?|dr\.?|my\s+)?[A-Z][a-z]+(?:\s[A-Z][a-z]+)?,\s",
 'told': r"^(?:well,?\s+)?i\s+(?:told|said|keep telling|'m telling|am telling|tell)\s+you|^i\s+said\b|^i'm\s+telling",
 'well': r"^well\b",
 'looks': r"^(?:well,?\s+)?looks like",
 'dontworry': r"^don'?t worry",
 'welcome': r"^welcome to",
 'next': r"^next time",
 'ofcourse': r"^of course",
}
STOP={'I','The','This','It','We','You','He','She','They','And','But','So','Now','Yes','No','Oh','If','What','Well','Just','That','There','My','Our','Your','His','Her','Okay','Sure','Look','Listen','Honestly','Sorry','Actually','Again','Then','Here','Apparently','Frankly','Remember','Admit','Trust','Relax','Fine','Great','Wow','Hey','Sadly','Today','Clearly','Seriously','Technically','Personally','Alright','Unfortunately','Finally','Basically','Granted','Besides','Still','Ironically','Mind','Somehow','Look'}
def addr(s):
    m=re.match(P['address'],s)
    if not m: return False
    w=re.findall(r"[A-Z][a-z]+",m.group())
    return not any(x in STOP for x in w[:1]) or bool(re.match(r"^(?:oh|look|listen|okay|ok|so|well|hey|sorry),?\s+[A-Z]",s,re.I) and w[-1] not in STOP)
TERMS=r"^(?:honey|darling|dear|sweetie|sweetheart|babe|baby|sir|ma'am|madam|gentlemen|ladies|folks|kids|boys|guys|everyone|team|son|dad|mom|doctor|officer|your honor|buddy|pal|man|dude|boss|chief|captain|sergeant|nurse|mother|father|grandma|grandpa)\b,"
def flags(s):
    low=s.lower()
    f={'address_orig': bool(re.match(r"^[A-Z][\w'.]*,",s)), 'address_strict': addr(s) or bool(re.match(TERMS,low))}
    for k in list(P)[1:]: f[k]=bool(re.search(P[k],low))
    rest=[f[k] for k in list(P)[1:]]
    f['any_orig']=f['address_orig'] or any(rest); f['any_strict']=f['address_strict'] or any(rest)
    return f
F=pd.DataFrame([flags(s) for s in d.c]); F['grp']=d.grp.values; F['len']=d.c.str.len()
out=(F.groupby('grp').mean(numeric_only=True)*100).round(1); out['median_len']=F.groupby('grp')['len'].median()
print(out.T.to_string()); print(F.grp.value_counts().to_dict())
