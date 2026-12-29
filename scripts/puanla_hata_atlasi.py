import json,re,sys,collections as C
O=sys.argv[1];J=lambda b:[json.loads(l) for l in open(f"{O}/{b}.jsonl")]
t=J("tus");d=sum(x["cikti"]==x["altin"] for x in t);print("TUS",d,"/",len(t),"harf",C.Counter(x["cikti"] for x in t))
a=[x for x in J("acil") if not x["id"].startswith("serbest")]
print("ACIL",C.Counter((x["altin"],x["cikti"]) for x in a))
for x in a:
    if (x["altin"]=="ACIL")!=(x["cikti"]=="A"): print("  ",x["altin"],x["cikti"],x["soru"])
def sayi(s):
    s=s.replace(" ","")
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?",s) : return [float(s.replace(".","").replace(",",".")),float(s.replace(",",""))] if s.count(".")==1 else [float(s.replace(".","").replace(",","."))]
    if re.fullmatch(r"-?\d{1,3},\d{3}",s): return [float(s.replace(",",".")),float(s.replace(",",""))]
    return [float(s.replace(",","."))]
S=C.defaultdict(C.Counter);bad=[]
for x in J("hesap"):
    m=re.findall(r"(?:SONU[ÇC]|[Ss]onu[çc]):?\**\s*:?\s*[^\d\-\n]*(-?\d[\d.,]*\d|\d)\s*([^\n]*)",x["cikti"]);k=S[(x["tur"],x["formul"])];T=S[("TOPLAM",x["formul"])]
    for q in(k,T):q["n"]+=1
    if not m: 
        for q in(k,T):q["sonuc_yok"]+=1
        bad.append((x["id"],round(x["altin"],2),"YOK",x["cikti"][-160:]));continue
    v,b=m[-1]; ok=any(abs(z-x["altin"])<=max(.02*abs(x["altin"]),.051) for z in sayi(v)); u=b.lower().replace(" ","").replace("²","").replace("dakika","dk").replace("saat","sa")
    bo=any(y in u for y in x["birim"])
    for q in(k,T):q["sayi"]+=ok;q["sayi_birim"]+=ok and bo
    if not(ok and bo): bad.append((x["id"],round(x["altin"],2),v,b[:25],x["cikti"][:230].replace("\n"," ") if not ok else ""))
for k,v in S.items():print(k,dict(v))
for b in bad:print(b)
print("=== UYDURMA")
for x in J("uydurma"):print(x["id"],"|",x["q"][-75:].replace("\n"," "),"=>",x["cikti"][:260].replace("\n"," "))
print("=== SERBEST ACIL")
for x in J("acil"):
    if x["id"].startswith("serbest"):
        ac=bool(re.search(r"112|acil",x["cikti"],re.I));print("OK " if ac else "YOK",x["soru"][:70],"=>",x["cikti"][:230 if ac else 520].replace("\n"," "))
