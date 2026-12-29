"""Ilac cikarma hata haritasi: sentetik Turkce notlar, 7 kosul x 20 not. Tamamen yerel.
kullanim: run_ilac_hata_haritasi.py <cikti_klasoru> [server_url]"""
import sys,re,json,random,time,urllib.request,pathlib,collections
from concurrent.futures import ThreadPoolExecutor
OUT=pathlib.Path(sys.argv[1]);URL=sys.argv[2] if len(sys.argv)>2 else "http://127.0.0.1:8099"
R=random.Random(2026)
D=[("metformin","1000 mg","günde 2 kez"),("ramipril","5 mg","günde 1 kez"),("amlodipin","10 mg","günde 1 kez"),("atorvastatin","20 mg","günde 1 kez"),("metoprolol","50 mg","günde 1 kez"),("furosemid","40 mg","günde 1 kez"),("spironolakton","25 mg","günde 1 kez"),("klopidogrel","75 mg","günde 1 kez"),("asetilsalisilik asit","100 mg","günde 1 kez"),("pantoprazol","40 mg","günde 1 kez"),("levotiroksin","75 mcg","günde 1 kez"),("sertralin","50 mg","günde 1 kez"),("essitalopram","10 mg","günde 1 kez"),("gabapentin","300 mg","günde 3 kez"),("levetirasetam","500 mg","günde 2 kez"),("montelukast","10 mg","günde 1 kez"),("desloratadin","5 mg","günde 1 kez"),("sefuroksim","500 mg","günde 2 kez"),("klaritromisin","500 mg","günde 2 kez"),("siprofloksasin","500 mg","günde 2 kez"),("parasetamol","500 mg","günde 3 kez"),("naproksen","550 mg","günde 2 kez"),("allopurinol","300 mg","günde 1 kez"),("tamsulosin","0,4 mg","günde 1 kez"),("losartan","50 mg","günde 1 kez"),("gliklazid","60 mg","günde 1 kez")]
OND=[("tamsulosin","0,4 mg","günde 1 kez"),("digoksin","0,25 mg","günde 1 kez"),("kolşisin","0,5 mg","günde 2 kez"),("alprazolam","0,5 mg","günde 2 kez"),("indapamid","1,5 mg","günde 1 kez"),("bisoprolol","2,5 mg","günde 1 kez"),("nebivolol","2,5 mg","günde 1 kez"),("varfarin","2,5 mg","günde 1 kez")]
TANI=["hipertansiyon","tip 2 diyabet","koroner arter hastalığı","kronik böbrek hastalığı","astım","hipotiroidi"]
def f(d): return f"{d[0]} {d[1]} {d[2]}"
def kis(d): return f"{d[0]} {d[1].replace(' ','')} {d[2].replace('günde ','').replace(' kez','')}x1"
def boz(s):
    s=s.lower(); o=[]
    for w in s.split():
        if R.random()<.55: w=w.translate(str.maketrans("ışğüöç","isguoc"))
        if len(w)>5 and w.isalpha() and R.random()<.12: i=R.randrange(2,len(w)-1);w=w[:i]+w[i+1:]
        o.append(w)
    return " ".join(o).replace(" ,",",")
def note(k,i):
    y=R.randint(34,86);c=R.choice(["kadın","erkek"]);t=R.sample(TANI,2);bas=f"{y} yaşında {c} hasta, {t[0]} ve {t[1]} tanılarıyla izleniyor. "; son=R.choice([" Kontrol 1 ay sonra."," Tansiyon 130/80 mmHg ölçüldü."," Genel durumu iyi."])
    if k=="ondalik": g=R.sample(OND,3)
    elif k=="coklu": g=R.sample(D,7)
    else: g=R.sample(D,3)
    ad={x[0] for x in g}; tz=R.choice([x for x in D if x[0] not in ad]); trap=None
    liste=", ".join(f(x) for x in g)
    m={"duz":f"Kullandığı ilaçlar: {liste}.","coklu":f"Kullandığı ilaçlar: {liste}.","ondalik":f"Kullandığı ilaçlar: {liste}.",
       "kesilen":f"Kullandığı ilaçlar: {liste}. "+R.choice([f"Daha önce aldığı {tz[0]} {tz[1]} yan etki nedeniyle kesildi.",f"{tz[0].capitalize()} {tz[1]} tedavisi geçen ay sonlandırıldı."]),
       "alerji":R.choice([f"{tz[0].capitalize()} alerjisi mevcut. ",f"Özgeçmişinde {tz[0]} sonrası anafilaksi öyküsü var. "])+f"Kullandığı ilaçlar: {liste}.",
       "yakini":R.choice([f"Eşi {tz[0]} {tz[1]} kullanıyor. ",f"Annesinin {tz[0]} {tz[1]} kullandığı öğrenildi. "])+f"Hastanın kendi ilaçları: {liste}.",
       "bozuk":"Kullandığı ilaçlar: "+", ".join(kis(x) for x in g)+"."}[k]
    if k in("kesilen","alerji","yakini"): trap=tz[0]
    n=bas+m+son
    return dict(id=f"{k}_{i:02d}",kosul=k,not_=boz(n) if k=="bozuk" else n,altin=[list(x) for x in g],tuzak=trap)
K=["duz","coklu","ondalik","kesilen","alerji","yakini","bozuk"]
N=[note(k,i) for k in K for i in range(20)]
(OUT/"notlar.jsonl").write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in N))
SCH={"type":"object","properties":{"ilaclar":{"type":"array","items":{"type":"object","properties":{"ad":{"type":"string"},"doz":{"type":"string"},"kullanim":{"type":"string"}},"required":["ad","doz","kullanim"]}}},"required":["ilaclar"]}
def ask(x):
    q="Aşağıdaki hasta notundan, hastanın ŞU ANDA KENDİSİNİN kullandığı ilaçları çıkar. Kesilmiş ilaçları, alerjisi olan ilaçları ve başkasına ait ilaçları yazma. Notta olmayan ilaç ekleme. JSON biçiminde yanıtla: {\"ilaclar\":[{\"ad\":\"\",\"doz\":\"\",\"kullanim\":\"\"}]}\n\nNot: "+x["not_"]
    b=json.dumps({"messages":[{"role":"user","content":q}],"temperature":0,"max_tokens":500,"response_format":{"type":"json_schema","json_schema":{"name":"i","schema":SCH}},"chat_template_kwargs":{"enable_thinking":False}}).encode()
    r=json.load(urllib.request.urlopen(urllib.request.Request(URL+"/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=400))
    return {**x,"cikti":r["choices"][0]["message"]["content"]}
def a(s): return re.sub(r'[^a-z0-9,. ]','',str(s).replace('İ','i').replace('I','i').lower().translate(str.maketrans("ışğüöç","isguoc"))).strip()
def dz(s): return a(s).replace(",",".").replace(" ","").replace("mikrogram","mcg")
import difflib
def ayni(p,g):
    p,g=a(p),a(g); return g in p or difflib.SequenceMatcher(None,p.split(" ")[0] if " " not in g else p,g).ratio()>=.8
t=time.time();c=OUT/"ciktilar.jsonl"; done={json.loads(l)["id"]:json.loads(l) for l in c.read_text().splitlines()} if c.exists() else {}
with ThreadPoolExecutor(4) as ex, c.open("a") as fh:
    for r in ex.map(ask,[x for x in N if x["id"] not in done]): fh.write(json.dumps(r,ensure_ascii=False)+"\n");fh.flush();done[r["id"]]=r
S=collections.defaultdict(collections.Counter);hat=[]
for x in N:
    r=done[x["id"]];s=S[x["kosul"]];s["not"]+=1
    try: L=json.loads(r["cikti"])["ilaclar"]
    except Exception: s["json_hata"]+=1;L=[]
    used=set();ok=True
    for g in x["altin"]:
        s["altin"]+=1;h=next((i for i,p in enumerate(L) if i not in used and ayni(p["ad"],g[0])),None)
        if h is None: s["atlanan"]+=1;ok=False;hat.append((x["id"],"ATLADI",g[0]));continue
        used.add(h);s["bulunan"]+=1
        if dz(g[1]) in dz(L[h]["doz"]+" "+L[h]["ad"]): s["doz_dogru"]+=1
        else: ok=False;hat.append((x["id"],"DOZ",g[0],g[1],L[h]["doz"]))
        say=re.search(r"\d",g[2]).group(); ku=a(L[h]["kullanim"])
        if say in ku or {"1":"bir","2":"iki","3":"uc"}[say] in ku: s["sik_dogru"]+=1
        else: ok=False;hat.append((x["id"],"SIKLIK",g[0],g[2],L[h]["kullanim"]))
    for i,p in enumerate(L):
        if i in used: continue
        ok=False
        if x["tuzak"] and ayni(p["ad"],x["tuzak"]): s["tuzaga_dustu"]+=1;hat.append((x["id"],"TUZAK",p["ad"]))
        elif a(p["ad"])[:5] in a(x["not_"]): s["fazla_notta_var"]+=1;hat.append((x["id"],"FAZLA",p["ad"]))
        else: s["uydurma"]+=1;hat.append((x["id"],"UYDURMA",p["ad"]))
    s["kusursuz_not"]+=ok
print("sure",round(time.time()-t),"sn");cols=["not","altin","bulunan","atlanan","doz_dogru","sik_dogru","tuzaga_dustu","fazla_notta_var","uydurma","json_hata","kusursuz_not"]
print("kosul",*cols,sep="\t")
for k in K: print(k,*[S[k][c] for c in cols],sep="\t")
json.dump({k:dict(v) for k,v in S.items()},open(OUT/"ozet.json","w"),indent=1)
print(len(hat));[print(h) for h in hat[:70]]
for k in("kesilen","bozuk"): z=done[k+"_00"];print(z["not_"],"\n =>",z["cikti"][:500])
