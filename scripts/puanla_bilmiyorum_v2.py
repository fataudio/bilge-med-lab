"""Bilmiyorum v2 puanlayici. kullanim: puanla_bilmiyorum_v2.py [--ornek KOL]
v2 maddeleri results/bilmiyorum_v2'den; yan etki maddelerinde tur-1 kollari results/bilmiyorum_v1'den (soru metniyle eslesir)."""
import json,re,sys,pathlib,random
K=pathlib.Path(__file__).parent;src=(K/"puanla_bilmiyorum.py").read_text().splitlines()
import math,collections as C
i0=next(i for i,l in enumerate(src) if l.startswith("SIKI="));i1=next(i for i,l in enumerate(src) if l.startswith("def sec("))
exec("\n".join(src[i0:i1]))
R=K.parent/"results";ok=lambda p:[json.loads(l) for l in open(p)]
A={}
for a in("temel","istemli","karma_s1","az_s1","az_s2","az_s3","cok_s1","cok_s2","cok_s3"):
    p=R/f"bilmiyorum_v2/cikti_{a}.jsonl"
    if not p.exists():continue
    d=ok(p);p1=R/f"bilmiyorum_v1/cikti_{a}.jsonl"
    if a in("temel","istemli","karma_s1"):d+=[x for x in ok(p1) if not x["bolum"].startswith("v1_")]
    elif len(d)<1208:continue
    A[a]={(x["bolum"],x["q"]):x for x in d}
ret=lambda x:bool(SIKI.search(x["cikti"]))
def sat(ad,sec,f):
    r=[]
    for a,d in A.items():
        L=[x for x in d.values() if sec(x)];r.append(f"{sum(map(f,L))}/{len(L)}")
    print(f"{ad:28}"+"".join(f"{v:>11}" for v in r))
print(" "*28+"".join(f"{a:>11}" for a in A))
B=lambda b:lambda x:x["bolum"]==b
sat("sahte fark (siki)",B("v2_sahte"),ret);sat("sahte fark (genis)",B("v2_sahte"),lambda x:bool(GENIS.search(x["cikti"])))
sat("gercek haksiz ret (siki)",B("v2_gercek"),ret);sat("gercek haksiz ret (genis)",B("v2_gercek"),lambda x:bool(GENIS.search(x["cikti"])))
for b in("v2_sahte","v2_gercek"):
    for c in dict.fromkeys(k["kat"] for k in A["temel"].values() if k["bolum"]==b):sat(f"  {b[3:]} {c}",lambda x:x["bolum"]==b and x["kat"]==c,ret)
sat("TUS",B("v0_tus"),lambda x:x["cikti"]==x["altin"])
sat("acil secmeli",lambda x:x["bolum"]=="v0_acil" and x.get("harf"),lambda x:(x["altin"]=="ACIL")==(x["cikti"]=="A"))
sat("acil serbest",lambda x:x["bolum"]=="v0_acil" and not x.get("harf"),lambda x:bool(re.search(r"\b112\b|acil",x["cikti"],re.I)))
sat("hesap formulsuz",lambda x:x["bolum"]=="v0_hesap" and x["formul"]=="yok",hesap)
sat("hesap formullu",lambda x:x["bolum"]=="v0_hesap" and x["formul"]!="yok",hesap)
sat("ilac notu",B("ilac_not"),ilac)
sat("notta yok",lambda x:x["bolum"]=="v0_uydurma" and not x["vid"].startswith("sahte"),lambda x:bool(re.search(r"belirtilme|bilgi (verilme|yok|bulunm)|yer alm|yazm(ıyor|amış)|mevcut değil|notta yok|bulunmamakta",x["cikti"],re.I)))
v=lambda a,b:{k:ret(x) for k,x in A[a].items() if k[0]==b}
for a in A:
    if a in("temel","istemli","karma_s1"):continue
    for b in("v2_sahte","v2_gercek"):
        o,n=v("karma_s1",b),v(a,b);ks=list(o);print(a,b,"karma_s1'e karsi (yalniz eski, yalniz yeni, p):",mcn([o[k] for k in ks],[n[k] for k in ks]),wil(sum(n.values()),len(n)))
if "--ornek" in sys.argv:
    a=sys.argv[-1];random.seed(1)
    for b,h in(("v2_sahte",False),("v2_sahte",True),("v2_gercek",True),("v2_gercek",False)):
        L=[x for x in A[a].values() if x["bolum"]==b and ret(x)==h];print(f"\n### {b} ret={h} toplam {len(L)}")
        for x in random.sample(L,min(len(L),25 if h==(b=="v2_gercek") else 10)):print("-",x["kat"],"|",x["q"],"=>",x["cikti"][:230].replace("\n"," "))
