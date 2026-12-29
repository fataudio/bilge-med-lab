"""Hasta dili pilotu: ayni sorunun ham ve temiz hali -> brans secimi. Tamamen yerel.
kullanim: run_hasta_dili_pilot.py <cikti_klasoru> <pd164_klasoru> [server_url]"""
import sys,re,json,random,time,urllib.request
import numpy as np,pandas as pd
from math import comb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline,make_union
from sklearn.metrics import f1_score
OUT,RAW=sys.argv[1:3]; URL=sys.argv[3] if len(sys.argv)>3 else "http://127.0.0.1:8099"
B={"kadin-hastaliklari-ve-dogum":"Kadın hastalıkları ve doğum","uroloji":"Üroloji","ortopedi-ve-travmatoloji":"Ortopedi ve travmatoloji","beyin-ve-sinir-cerrahisi":"Beyin ve sinir cerrahisi","psikiyatri":"Psikiyatri","goz-hastaliklari":"Göz hastalıkları","kulak-burun-bogaz-hastaliklari":"Kulak burun boğaz","dis-hekimi":"Diş hekimliği","dermatoloji":"Dermatoloji","cocuk-sagligi-ve-hastaliklari":"Çocuk sağlığı ve hastalıkları","kardiyoloji":"Kardiyoloji","gogus-hastaliklari":"Göğüs hastalıkları"}
def n(s): return re.sub(r'\W+',' ',str(s).replace('İ','i').replace('I','ı').lower()).strip()
P=pd.read_parquet(OUT+"/pairs.parquet"); P=P[P.brans.isin(B)&(P.sim>=.7)&P.deg.between(.10,.5)&(P.ham.str.len().between(60,1500))]
print("aday",P.brans.value_counts().to_dict())
T=pd.concat([g.sample(17,random_state=42) for _,g in P.groupby("brans")]).reset_index(drop=True)
print("test cifti",len(T),"ort degisim",round(T.deg.mean(),3))
res={}
def mcn(a,b):
    x=int((a&~b).sum());y=int((~a&b).sum());m=x+y
    return x,y,(min(1,2*sum(comb(m,i) for i in range(min(x,y)+1))/2**m) if m else 1)
def rep(name,h,t):
    y=T.brans.values;a=h==y;b=t==y;d=b.astype(float)-a; r=np.random.default_rng(42); bs=[d[r.integers(0,len(d),len(d))].mean() for _ in range(5000)]
    x,z,p=mcn(a,b); res[name]=dict(ham=round(a.mean(),4),temiz=round(b.mean(),4),f1_ham=round(f1_score(y,h,average="macro"),4),f1_temiz=round(f1_score(y,t,average="macro"),4),fark_ga=[round(float(q),4) for q in np.percentile(bs,[2.5,97.5])],yalniz_ham=x,yalniz_temiz=z,p=round(p,4),degisen_cevap=int((h!=t).sum())); print(name,res[name],flush=True)
# klasik yontem; test sorulari iki halinden de egitimden cikarilir
tq=set(map(n,T.ham))|set(map(n,T.temiz))
for tag in("original","cleaned"):
    D=pd.read_csv(f"{RAW}/train_{tag}.csv").dropna(subset=["question_content"]);D=D[D.doctor_speciality.isin(B)].drop_duplicates("question_content");D=D[~D.question_content.map(n).isin(tq)]
    # ham egitimde test satirlari (yakin kopya) kalmasin
    if tag=="original":
        te=set(pd.read_csv(f"{RAW}/test_original.csv").question_content.map(n));D=D[~D.question_content.map(n).isin(te)]
    D=pd.concat([g.sample(min(len(g),2000),random_state=42) for _,g in D.groupby("doctor_speciality")])
    m=make_pipeline(make_union(TfidfVectorizer(preprocessor=n,sublinear_tf=True,min_df=2),TfidfVectorizer(preprocessor=n,analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True,min_df=3,max_features=200000)),LogisticRegression(C=4,max_iter=300,class_weight="balanced")).fit(D.question_content,D.doctor_speciality)
    rep(f"klasik_{'ham' if tag=='original' else 'temiz'}_egitim(n={len(D)})",m.predict(T.ham),m.predict(T.temiz))
keys=list(B);let="ABCDEFGHIJKL"
def ask(q,order):
    msg="Aşağıdaki hasta sorusu hangi branşa yönlendirilmeli?\n\nHasta sorusu: "+str(q)+"\n\nSeçenekler:\n"+"\n".join(f"{let[i]}) {B[k]}" for i,k in enumerate(order))+"\n\nYalnızca doğru seçeneğin harfini yaz."
    b=json.dumps({"messages":[{"role":"user","content":msg}],"temperature":0,"max_tokens":1,"grammar":"root ::= [A-L]","chat_template_kwargs":{"enable_thinking":False}}).encode()
    r=json.load(urllib.request.urlopen(urllib.request.Request(URL+"/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=180))
    return r["choices"][0]["message"]["content"].strip()
out=[];t0=time.time()
for i,r in T.iterrows():
    o=keys[:];random.Random(1000+i).shuffle(o);d={}
    for v in("ham","temiz"):
        c=ask(r[v],o);d[v]=o[let.index(c)] if c in let and c else "gecersiz";d[v+"_harf"]=c
    out.append(d)
    if i%50==49: print(i+1,round(time.time()-t0),"sn",flush=True)
O=pd.DataFrame(out); T["llm_ham"],T["llm_temiz"]=O.ham,O.temiz; T["harf_ham"]=O.ham_harf
rep("Bilge-9B-Talimat",O.ham.values,O.temiz.values); print("gecersiz",int((O[["ham","temiz"]]=="gecersiz").sum().sum()),"harf",O.ham_harf.value_counts().to_dict(),"sure",round(time.time()-t0))
T["ok_h"]=T.llm_ham==T.brans;T["ok_t"]=T.llm_temiz==T.brans
print(T.groupby("brans")[["ok_h","ok_t"]].sum().to_string()); T["bozuk"]=pd.qcut(T.deg,3,labels=["az","orta","cok"]); print(T.groupby("bozuk",observed=True)[["ok_h","ok_t"]].mean().round(3).to_string())
print(T[(T.llm_ham!=T.brans)].groupby(["brans","llm_ham"]).size().sort_values(ascending=False).head(12).to_string())
T.to_parquet(OUT+"/pilot_sonuc.parquet");json.dump(res,open(OUT+"/ozet.json","w"),ensure_ascii=False,indent=1)
