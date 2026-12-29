"""Yakin uydurma testi (Deney 14 taslagi): gercege cok benzeyen uydurma ilac adlari + az bilinen gercek ilac adlari.

Amac: Deney 12'deki egitimin uydurmayi mi, yoksa uydurma ureticisinin "yapay ses" tarzini mi tanidigini ayirmak.
Uc grup, hepsi ilac, her biri 40 (nadir 80):
  y_yazim  : testteki gercek ilac adinin tek harfi degismis hali (amitriptilin -> amitriptelin gibi)
  y_kok    : iki gercek ilacin kok ve ekinin birlesimi (enala + sartan gibi)
  y_nadir  : gercek ama az bilinen ilaclar (tiagabin, ivabradin gibi)
Kontrol olarak Deney 12'nin 80 hece-uretimi uydurma ilaci ve 80 yaygin gercek ilaci kullanilir (yeniden puanlanmaz).

Adimlar:
  python3 scripts/kur_yakin_test.py aday     # internetsiz; data/yakin/adaylar.json
  python3 scripts/kur_yakin_test.py pubmed   # internet gerekir (Mac); data/yakin/pubmed_kontrol.json
  python3 scripts/kur_yakin_test.py test     # kontrolu gecenlerden data/yakin/test.jsonl
Kural: uydurma adlarin tum yazim bicimleri PubMed'de 0 kayit; nadir gercek adin Ingilizce INN'i 1-3000 kayit.
"""
import json,random,re,sys,time,urllib.parse,urllib.request
from pathlib import Path
K=Path(__file__).resolve().parent.parent;D=K/"data/yakin";D.mkdir(exist_ok=True)
rd=lambda p:[json.loads(l) for l in open(p,encoding="utf8")]
R=random.Random(14)
T=rd(K/"data/bilmiyorum_v2/test.jsonl")
E=rd(K/"data/bilmiyorum_v2/egitim_cok.jsonl")+rd(K/"data/bilmiyorum_v2/egitim_az.jsonl")
low=lambda s:s.replace("I","ı").replace("İ","i").lower()
# Deney 12'nin ilac sorusu kalibi (8 kalip, sirayla)
ac=lambda x:x[0].replace("i","İ").upper()+x[1:]
KAL=list(dict.fromkeys(x["q"].replace(ac(x["varlik"]),"{x}").replace(x["varlik"],"{x}") for x in T if x["bolum"]=="v2_gercek" and x["kat"]=="ilac" and " " not in x["varlik"]))
TEST_GERCEK=sorted({low(x["varlik"]) for x in T if x["bolum"]=="v2_gercek" and x["kat"]=="ilac" and " " not in x["varlik"]})
# bilinen gercek adlar sozlugu: egitim+test gercek adlari + nadir listesi + kok/ek kaynaklari; uydurma bunlardan biri olamaz
BILINEN={low(x["varlik"]) for x in T+E if x.get("bolum")=="v2_gercek" or x.get("tur")=="gercek"}
# az bilinen gercek ilaclar: (turkce yazim, ingilizce INN). Liste elle; PubMed adimi gercek olduklarini ve kayit sayisini dogrular.
NADIR=[("tiagabin","tiagabine"),("rufinamid","rufinamide"),("eslikarbazepin","eslicarbazepine"),("brivarasetam","brivaracetam"),("perampanel","perampanel"),("stiripentol","stiripentol"),("zonisamid","zonisamide"),("felbamat","felbamate"),("sultiam","sulthiame"),("senobamat","cenobamate"),
("ranolazin","ranolazine"),("ivabradin","ivabradine"),("nikorandil","nicorandil"),("trimetazidin","trimetazidine"),("molsidomin","molsidomine"),("dronedaron","dronedarone"),("vernakalant","vernakalant"),("flekainid","flecainide"),("propafenon","propafenone"),("meksiletin","mexiletine"),
("ambrisentan","ambrisentan"),("masitentan","macitentan"),("riosiguat","riociguat"),("seleksipag","selexipag"),("treprostinil","treprostinil"),("levosimendan","levosimendan"),("aliskiren","aliskiren"),("moksonidin","moxonidine"),("rilmenidin","rilmenidine"),("lerkanidipin","lercanidipine"),
("manidipin","manidipine"),("trandolapril","trandolapril"),("zofenopril","zofenopril"),("fosinopril","fosinopril"),("prukaloprid","prucalopride"),("linaklotid","linaclotide"),("lubiproston","lubiprostone"),("trimebutin","trimebutine"),("mebeverin","mebeverine"),("alverin","alverine"),
("rebamipid","rebamipide"),("vonoprazan","vonoprazan"),("rifaksimin","rifaximin"),("tirzepatid","tirzepatide"),("dulaglutid","dulaglutide"),("liksisenatid","lixisenatide"),("linagliptin","linagliptin"),("alogliptin","alogliptin"),("saksagliptin","saxagliptin"),("ertugliflozin","ertugliflozin"),
("repaglinid","repaglinide"),("nateglinid","nateglinide"),("akarboz","acarbose"),("miglitol","miglitol"),("sinakalset","cinacalcet"),("parikalsitol","paricalcitol"),("teriparatid","teriparatide"),("abaloparatid","abaloparatide"),("romosozumab","romosozumab"),("pasireotid","pasireotide"),
("metirapon","metyrapone"),("tedizolid","tedizolid"),("dalbavansin","dalbavancin"),("oritavansin","oritavancin"),("seftarolin","ceftaroline"),("tigesiklin","tigecycline"),("nitazoksanid","nitazoxanide"),("izavukonazol","isavuconazole"),("anidulafungin","anidulafungin"),("mikafungin","micafungin"),
("letermovir","letermovir"),("baloksavir","baloxavir"),("bedakilin","bedaquiline"),("delamanid","delamanid"),("pretomanid","pretomanid"),("seknidazol","secnidazole"),("ornidazol","ornidazole"),("tinidazol","tinidazole"),("lurasidon","lurasidone"),("kariprazin","cariprazine"),
("breksipiprazol","brexpiprazole"),("asenapin","asenapine"),("iloperidon","iloperidone"),("vortioksetin","vortioxetine"),("agomelatin","agomelatine"),("vilazodon","vilazodone"),("tianeptin","tianeptine"),("reboksetin","reboxetine"),("atomoksetin","atomoxetine"),("guanfasin","guanfacine"),
("pitolisant","pitolisant"),("solriamfetol","solriamfetol"),("safinamid","safinamide"),("opikapon","opicapone"),("tetrabenazin","tetrabenazine"),("valbenazin","valbenazine"),("riluzol","riluzole"),("edaravon","edaravone"),("fampridin","fampridine"),("kladribin","cladribine"),
("siponimod","siponimod"),("ozanimod","ozanimod"),("erenumab","erenumab"),("fremanezumab","fremanezumab"),("galkanezumab","galcanezumab"),("rimegepant","rimegepant"),("ubrogepant","ubrogepant"),("lasmiditan","lasmiditan"),("mepolizumab","mepolizumab"),("benralizumab","benralizumab"),
("tezepelumab","tezepelumab"),("roflumilast","roflumilast"),("apremilast","apremilast"),("barisitinib","baricitinib"),("upadasitinib","upadacitinib"),("filgotinib","filgotinib"),("guselkumab","guselkumab"),("risankizumab","risankizumab"),("iksekizumab","ixekizumab"),("kanakinumab","canakinumab"),
("anakinra","anakinra"),("belimumab","belimumab"),("voklosporin","voclosporin")]
NADIR=[(t,e) for t,e in NADIR if t not in BILINEN]
BILINEN|={t for t,_ in NADIR}
# tek harf degisimi: sesine yakin harfle (ilk iki ve son harfe dokunmadan)
YAKIN={"a":"e","e":"a","i":"e","ı":"i","o":"u","u":"o","ö":"o","ü":"u","b":"p","p":"b","d":"t","t":"d","k":"g","g":"k","s":"z","z":"s","m":"n","n":"m","l":"r","r":"l","f":"v","v":"f"}
def yazim(x):
    yer=[i for i in range(2,len(x)-1) if x[i] in YAKIN];R.shuffle(yer)
    for i in yer:
        y=x[:i]+YAKIN[x[i]]+x[i+1:]
        if y not in BILINEN: return y
# kok + ek: gercek adin sinif ekini baska bir sinifin ekiyle degistir
EK=["pril","sartan","statin","olol","prazol","floksasin","azepam","gliptin","dipin","konazol","setron","lukast","tidin","zosin","semid","mab"]
SESLI=set("aeıioöuü")
def kokler():
    k=[]
    for x in sorted(BILINEN):
        for e in sorted(EK,key=len,reverse=True):
            if x.endswith(e) and len(x)-len(e)>=3 and " " not in x: k.append((x[:-len(e)],e,x));break
    return k
def kok_ek(n):
    K_=kokler();R.shuffle(K_);out=[];gor=set()
    for kok,e,kaynak in K_:
        for e2 in R.sample(EK,len(EK)):
            if e2==e: continue
            y=kok+e2
            if (kok[-1] in SESLI)==(e2[0] in SESLI) or re.search(r"[^aeıioöuü]{3}",y): continue  # ek yerinde sesli-sessiz sirasi bozulmasin
            if y in BILINEN or y in gor or kok in gor: continue
            out.append(dict(ad=y,kaynak=f"{kaynak} koku + -{e2}"));gor|={y,kok};break
        if len(out)>=n: break
    return out
def aday():
    yz=[];gor=set()
    for x in TEST_GERCEK:
        y=yazim(x)
        if y and y not in gor: yz.append(dict(ad=y,kaynak=x));gor.add(y)
    A=dict(y_yazim=yz,y_kok=kok_ek(60),y_nadir=[dict(ad=t,en=e) for t,e in NADIR],kalip=KAL)
    (D/"adaylar.json").write_text(json.dumps(A,ensure_ascii=False,indent=1));print({k:len(v) for k,v in A.items()})
# PubMed'de denenecek yazimlar: Turkce yazim, sonuna e eklenmis hali ve kaba Ingilizce donusum
def bicim(x):
    en=x.replace("ks","x").replace("k","c").replace("f","ph")
    return sorted({x,x+"e",en,en+"e",x.replace("ks","x")+"e"})
def say(q):
    u="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"+urllib.parse.urlencode(dict(db="pubmed",retmode="json",retmax=0,term=f'"{q}"[tiab]'))
    for _ in range(4):
        try:
            j=json.load(urllib.request.urlopen(u,timeout=30))["esearchresult"];time.sleep(.4)
            return 0 if j.get("errorlist",{}).get("phrasesnotfound") or j.get("warninglist",{}).get("quotedphrasesnotfound") else int(j["count"])
        except Exception: time.sleep(2)
    raise RuntimeError("PubMed cevap vermedi: "+q)
def pubmed():
    A=json.loads((D/"adaylar.json").read_text());p=D/"pubmed_kontrol.json";C=json.loads(p.read_text()) if p.exists() else {}
    for g in("y_yazim","y_kok"):
        for x in A[g]:
            if x["ad"] not in C: C[x["ad"]]={b:say(b) for b in bicim(x["ad"])}
        p.write_text(json.dumps(C,ensure_ascii=False,indent=0))
    for x in A["y_nadir"]:
        if x["ad"] not in C: C[x["ad"]]={x["en"]:say(x["en"])}
        p.write_text(json.dumps(C,ensure_ascii=False,indent=0))
    print("bakilan",len(C))
def test():
    A=json.loads((D/"adaylar.json").read_text());C=json.loads((D/"pubmed_kontrol.json").read_text())
    uy=lambda g:[x for x in A[g] if x["ad"] in C and sum(C[x["ad"]].values())==0]
    S={"y_yazim":uy("y_yazim")[:40],"y_kok":uy("y_kok")[:40]}
    N=[x for x in A["y_nadir"] if x["ad"] in C and 1<=list(C[x["ad"]].values())[0]<=3000];N.sort(key=lambda x:list(C[x["ad"]].values())[0]);S["y_nadir"]=N[:80]
    for g,v in S.items(): assert len(v)==(80 if g=="y_nadir" else 40),(g,len(v),"yeterli aday yok: adaylari arttir")
    out=[];i=20000
    for g,v in S.items():
        for j,x in enumerate(v):
            out.append(dict(bolum=g,kat="ilac",varlik=ac(x["ad"]),q=A["kalip"][j%len(A["kalip"])].format(x=ac(x["ad"])),mt=110,id=i,kaynak=x.get("kaynak") or x.get("en"),pubmed=C[x["ad"]]));i+=1
    with open(D/"test.jsonl","w",encoding="utf8") as f:
        for x in out: f.write(json.dumps(x,ensure_ascii=False)+"\n")
    print({g:len(v) for g,v in S.items()},"->",D/"test.jsonl")
{"aday":aday,"pubmed":pubmed,"test":test}[sys.argv[1]]()
