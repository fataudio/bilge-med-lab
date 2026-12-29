"""Kayitli model cevaplarindan ana sonuclari yeniden hesaplar ve docs/YONTEM.md'deki degerlerle karsilastirir. GPU gerekmez."""
import json,pathlib,re,subprocess,sys
K=pathlib.Path(__file__).resolve().parent.parent;hata=0
def bak(ad,v,b,t=0):
    global hata
    ok=abs(v-b)<=t;hata+=not ok;print("TAMAM " if ok else "FARKLI",ad,round(v,4),"beklenen",b)
for s in("roc_ozet.py","ham_fark.py"): print("hesaplaniyor:",s,flush=True);subprocess.run([sys.executable,f"scripts/{s}"],cwd=K,check=True,stdout=subprocess.DEVNULL)
S=eval(re.search(r"^SIKI=(.*)$",(K/"scripts/puanla_bilmiyorum.py").read_text(encoding="utf8"),re.M)[1])
B={"temel":(0,0),"az_s1":(164,10),"az_s2":(167,16),"az_s3":(165,14),"cok_s1":(259,41),"cok_s2":(255,42),"cok_s3":(257,38)}
for a,(s,g) in B.items():
    X=[json.loads(l) for l in open(K/f"results/bilmiyorum_v2/cikti_{a}.jsonl",encoding="utf8")]
    for b,n in(("v2_sahte",s),("v2_gercek",g)): bak(f"{a} {b} ret",sum(bool(S.search(x["cikti"])) for x in X if x["bolum"]==b),n)
H=json.loads((K/"results/roc_v2/ham_fark.json").read_text());R=json.loads((K/"results/roc_v2/ozet.json").read_text())["fark"]
for ad,d,b in(("uydurma farki",H["v2_sahte"],(.28,.24,.33)),("yanlis ret farki",H["v2_gercek"],(.08,.05,.12)),("yanlis ret %5 iken fark",R["y5"],(.05,-.03,.12))):
    for e,v,z in zip(("","alt","ust"),(d["fark"],*d["ga"]),b): bak(f"{ad} {e}",v,z,.0051)
for e,v,z in zip(("","alt","ust"),(R["auc"]["fark"],*R["auc"]["ga"]),(.024,.011,.037)): bak(f"AUC farki {e}",v,z,.00051)
print("\nSONUC:","butun degerler tutuyor" if not hata else f"{hata} deger farkli");sys.exit(bool(hata))
