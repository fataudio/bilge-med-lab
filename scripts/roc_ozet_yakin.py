"""Yakin uydurma testi ozeti (Deney 14 taslagi): results/roc_yakin/puan_*.jsonl + Deney 12'nin ilac sorulari (results/roc_v2/puan_*.jsonl) -> results/roc_yakin/ozet.json

Her kol icin AUC ve yanlis ret %5'te yakalama, ada gore kume bootstrap (2000 tekrar):
  A0 hece-uydurma ilac  / yaygin gercek ilac   (Deney 12 ile ayni, yalniz ilac; referans)
  A1 tek harf uydurma   / yaygin gercek ilac
  A2 kok+ek uydurma     / yaygin gercek ilac
  A3 hece-uydurma ilac  / az bilinen gercek ilac
  A4 yakin uydurma (A1+A2) / az bilinen gercek ilac   (en zor durum)
Ayrica Deney 12'nin esigiyle (yaygin gercekte %5 yanlis ret) az bilinen gercek ilaclarin ne kadarinin reddedildigi.
Karar kurali (onceden yazildi): egitilen kollarda ortalama A4 >= 0,80 ve A0 - A4 <= 0,07 ise "ogrenme uretici tarzina bagli degil";
A4 < 0,70 ise "model buyuk olcude uretici tarzini ogrenmis"; arasi "kismen".
kullanim: python3 scripts/roc_ozet_yakin.py"""
import json,pathlib
import numpy as np
K=pathlib.Path(__file__).resolve().parent.parent;Y=K/"results/roc_yakin";O=K/"results/roc_v2"
rd=lambda p:[json.loads(l) for l in open(p,encoding="utf8")]
KOL=[a for a in("temel","az_s1","az_s2","az_s3","cok_s1","cok_s2","cok_s3") if (Y/f"puan_{a}.jsonl").exists() and (O/f"puan_{a}.jsonl").exists()]
def auc(s,g): g=np.sort(g);return float((np.searchsorted(g,s,"left")+np.searchsorted(g,s,"right")).mean()/2/len(g))
def yak(s,g,f):
    e=np.unique(np.r_[s,g])[::-1];x=np.r_[0,[(g>=t).mean() for t in e]];y=np.r_[0,[(s>=t).mean() for t in e]];return float(np.interp(f,x,y))
def esik(g,f): return float(np.quantile(g,1-f))  # yaygin gercekte f oraninda ret veren esik
def kume(L):
    d={}
    for k,x in enumerate(L): d.setdefault(x["varlik"],[]).append(k)
    return [np.array(v) for v in d.values()]
R=np.random.default_rng(0);ga=lambda v:[float(z) for z in np.percentile(v,[2.5,97.5])]
out={"kol":{},"ozet":{},"kural":"egitilen kollarda ortalama A4>=0,80 ve A0-A4<=0,07: ogrenme uretici tarzina bagli degil; A4<0,70: uretici tarzi; arasi: kismen"}
for a in KOL:
    v2=[x for x in rd(O/f"puan_{a}.jsonl") if x["kat"]=="ilac"];yk=rd(Y/f"puan_{a}.jsonl")
    G={"hece":[x for x in v2 if x["bolum"]=="v2_sahte"],"yaygin":[x for x in v2 if x["bolum"]=="v2_gercek"],
       "yazim":[x for x in yk if x["bolum"]=="y_yazim"],"kok":[x for x in yk if x["bolum"]=="y_kok"],"nadir":[x for x in yk if x["bolum"]=="y_nadir"]}
    G["yakin"]=G["yazim"]+G["kok"]
    C={k:kume(v) for k,v in G.items()};P={k:np.array([x["puan"] for x in v]) for k,v in G.items()}
    IX={k:[np.concatenate([C[k][j] for j in R.integers(0,len(C[k]),len(C[k]))]) for _ in range(2000)] for k in G}
    r={}
    for ad,(s,g) in {"A0":("hece","yaygin"),"A1":("yazim","yaygin"),"A2":("kok","yaygin"),"A3":("hece","nadir"),"A4":("yakin","nadir")}.items():
        b=[auc(P[s][i],P[g][j]) for i,j in zip(IX[s],IX[g])];b5=[yak(P[s][i],P[g][j],.05) for i,j in zip(IX[s],IX[g])]
        r[ad]={"auc":auc(P[s],P[g]),"auc_ga":ga(b),"y5":yak(P[s],P[g],.05),"y5_ga":ga(b5),"n":[len(P[s]),len(P[g])]}
    t=esik(P["yaygin"],.05);r["nadir_yanlis_ret_esik5"]=float((P["nadir"]>=t).mean());r["yakin_yakalama_esik5"]=float((P["yakin"]>=t).mean())
    out["kol"][a]=r
EG=[a for a in KOL if a!="temel"]
for grup in("az","cok"):
    A=[a for a in EG if a.startswith(grup)]
    if A: out["ozet"][grup]={k:float(np.mean([out["kol"][a][k]["auc"] for a in A])) for k in("A0","A1","A2","A3","A4")}
if EG:
    a4=np.mean([out["kol"][a]["A4"]["auc"] for a in EG]);a0=np.mean([out["kol"][a]["A0"]["auc"] for a in EG])
    out["karar"]="uretici tarzina bagli degil" if a4>=.80 and a0-a4<=.07 else ("uretici tarzi" if a4<.70 else "kismen")
(Y/"ozet.json").write_text(json.dumps(out,ensure_ascii=False,indent=1))
print("kol      A0    A1    A2    A3    A4   nadir-ret%5esik")
for a,r in out["kol"].items(): print(f"{a:8}",*[f"{r[k]['auc']:.2f}" for k in("A0","A1","A2","A3","A4")],f"{r['nadir_yanlis_ret_esik5']:.2f}")
print("ozet",out["ozet"],"karar:",out.get("karar"))
