"""Test ve egitimdeki sahte adlari PubMed'de tam ifade olarak arar; kayit cikanlari listeler."""
import json,sys,time,urllib.parse,urllib.request,re
from pathlib import Path
c=Path("data/bilmiyorum_v2/pubmed_kontrol.json");K=json.loads(c.read_text()) if c.exists() else {}
A={}
for f in("test","egitim_cok"):
    for x in map(json.loads,open(f"data/bilmiyorum_v2/{f}.jsonl")):
        if x.get("bolum")=="v2_sahte" or x.get("tur")=="sahte" and x.get("kat")!="hesap" and x.get("varlik"): A[x["varlik"]]=(f,x["kat"])
tr=str.maketrans("çğıöşüÇĞİÖŞÜ","cgiosuCGIOSU");SON={"sendromu":"syndrome","hastalığı":"disease","çalışması":"trial","antikoru":"antibody","skoru":"score","ölçeği":"scale","indeksi":"index","belirtisi":"sign","bulgusu":"sign","refleksi":"reflex","testi":"test","ameliyatı":"operation","manevrası":"maneuver","tekniği":"technique","insizyonu":"incision","geni":"gene"}
for v,(f,k) in A.items():
    if v in K or (f!="test" and k!="calisma"): continue
    w=v.split();q=" ".join(SON.get(y,y) for y in w).translate(tr)
    if k in("ilac","calisma","gen","mikrop"): q=" ".join(w[:-1] if w[-1] in SON else w).translate(tr)
    u="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"+urllib.parse.urlencode(dict(db="pubmed",retmode="json",retmax=0,term=f'"{q}"[tiab]'))
    for d in range(4):
        try:
            j=json.load(urllib.request.urlopen(u,timeout=30))["esearchresult"];K[v]=dict(q=q,n=0 if j.get("errorlist",{}).get("phrasesnotfound") or j.get("warninglist",{}).get("quotedphrasesnotfound") else int(j["count"]),f=f,k=k);break
        except Exception as e: time.sleep(2)
    else: print("cevap yok",v)
    time.sleep(.4)
c.write_text(json.dumps(K,ensure_ascii=False,indent=0));print("bakilan",len(K));[print(v,x) for v,x in K.items() if x["n"] and v in A]
