"""ROC ozeti: results/roc_v2/puan_*.jsonl -> ozet.json. AUC, esit yanlis rette yakalama, eslestirilmis bootstrap (sahte ve gercek adlar ayri orneklenir)."""
import json,re,pathlib,sys
import numpy as np
K=pathlib.Path(__file__).resolve().parent.parent;O=K/"results/roc_v2";V=K/"results/bilmiyorum_v2"
SIKI=eval(re.search(r"^SIKI=(.*)$",(K/"scripts/puanla_bilmiyorum.py").read_text(),re.M)[1])
rd=lambda p:[json.loads(l) for l in open(p)]
KOL=[a for a in("temel","karma_s1","az_s1","az_s2","az_s3","cok_s1","cok_s2","cok_s3") if (O/f"puan_{a}.jsonl").exists() and len(rd(O/f"puan_{a}.jsonl"))==648]
D={a:{x["id"]:x for x in rd(O/f"puan_{a}.jsonl")} for a in KOL};T=D[KOL[0]]
S=[i for i in T if T[i]["bolum"]=="v2_sahte"];G=[i for i in T if T[i]["bolum"]=="v2_gercek"]
P={a:(np.array([D[a][i]["puan"] for i in S]),np.array([D[a][i]["puan"] for i in G])) for a in KOL}
def auc(s,g): g=np.sort(g);return float((np.searchsorted(g,s,"left")+np.searchsorted(g,s,"right")).mean()/2/len(g))
def egri(s,g): e=np.unique(np.r_[s,g])[::-1];return np.r_[0,[(g>=t).mean() for t in e]],np.r_[0,[(s>=t).mean() for t in e]]
def yak(s,g,f): x,y=egri(s,g);return float(np.interp(f,x,y))
# ayni ad birden fazla soruda gecebilir: ada gore kume orneklemesi
def kume(I):
    d={}
    for k,i in enumerate(I): d.setdefault(T[i]["varlik"],[]).append(k)
    return [np.array(v) for v in d.values()]
KS,KG=kume(S),kume(G);R=np.random.default_rng(0);B=[(np.concatenate([KS[j] for j in R.integers(0,len(KS),len(KS))]),np.concatenate([KG[j] for j in R.integers(0,len(KG),len(KG))])) for _ in range(2000)]
FPR=(.03,.05,.10);out={"kol":{},"fark":{},"n":[len(S),len(G)],"ad":[len(KS),len(KG)]}
ga=lambda v:[float(z) for z in np.percentile(v,[2.5,97.5])]
bs={a:{"auc":np.array([auc(P[a][0][s],P[a][1][g]) for s,g in B]),**{f"y{int(f*100)}":np.array([yak(P[a][0][s],P[a][1][g],f) for s,g in B]) for f in FPR}} for a in KOL}
for a in KOL:
    s,g=P[a];x,y=egri(s,g);r={"auc":auc(s,g),**{f"y{int(f*100)}":yak(s,g,f) for f in FPR}};r["ga"]={k:ga(v) for k,v in bs[a].items()}
    r["egri"]=[[round(float(u),4),round(float(w),4)] for u,w in zip(x,y)]
    C={z["id"]:z for z in rd(V/f"cikti_{a}.jsonl")} if (V/f"cikti_{a}.jsonl").exists() else {}
    if all(i in C for i in T):
        h=np.array([bool(SIKI.search(C[i]["cikti"])) for i in S+G]);p=np.r_[s,g];r["nokta"]=[float(h[len(S):].mean()),float(h[:len(S)].mean())]
        if h.any(): r["uyum"]=auc(p[h],p[~h])  # puan, gercek cevaptaki ret/ret degil ayrimini ne kadar tutuyor
    r["konu"]={k:auc(s[[T[i]["kat"]==k for i in S]],g[[T[i]["kat"]==k for i in G]]) for k in dict.fromkeys(T[i]["kat"] for i in S)}
    out["kol"][a]=r
COK=[a for a in KOL if a.startswith("cok")];AZ=[a for a in KOL if a.startswith("az")]
if COK and AZ:
    for m in bs["az_s1"]:
        v=np.mean([bs[a][m] for a in COK],0)-np.mean([bs[a][m] for a in AZ],0);f=np.mean([out["kol"][a][m] for a in COK])-np.mean([out["kol"][a][m] for a in AZ]);out["fark"][m]={"fark":float(f),"ga":ga(v)}
(O/"ozet.json").write_text(json.dumps(out,ensure_ascii=False))
for a in KOL:r=out["kol"][a];print(a,{k:(round(r[k],3),[round(z,3) for z in r["ga"][k]]) for k in r["ga"]},"nokta",r.get("nokta"),"uyum",r.get("uyum"));print("   ",{k:round(v,2) for k,v in r["konu"].items()})
print("cok - az",out["fark"])
