"""Yontem belgesindeki sekilleri kayitli sonuclardan cizer -> docs/grafik/*.svg. Ek paket gerekmez."""
import json,re,subprocess,sys,html,pathlib,math
K=pathlib.Path(__file__).resolve().parent.parent;O=K/"docs/grafik";O.mkdir(exist_ok=True)
J=lambda p:json.loads((K/"results"/p).read_text(encoding="utf8"));L=lambda p:[json.loads(l) for l in open(K/"results"/p,encoding="utf8")]
MAVI,TURUNCU,YESIL,MOR,GRI="#257de0","#f47230","#00b894","#6a4ce2","#555555";INK,IK,IZ="#1a1a1a","#5c5c5c","#e3e6ea"
nk=lambda x,k=1:f"{x:.{k}f}".replace(".",",").replace("-","−");isa=lambda x,k=1:("+" if x>0 else "")+nk(x,k)
class S:
    def __init__(s,w,h,ad): s.w,s.h,s.ad,s.b=w,h,ad,[]
    def t(s,x,y,m,a="start",c=INK,b=13,k=400): s.b.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{a}" fill="{c}" font-size="{b}" font-weight="{k}">{html.escape(m)}</text>')
    def c(s,x1,y1,x2,y2,r=IZ,g=1,d=""): s.b.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{r}" stroke-width="{g}"'+(f' stroke-dasharray="{d}"' if d else "")+' stroke-linecap="butt"/>')
    def n(s,x,y,r,y2=5): s.b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{y2}" fill="{r}" stroke="#fff" stroke-width="2"/>')
    def bar(s,x,y,w,h,r):
        if w<=0: return
        q=min(4,w,h/2);s.b.append(f'<path d="M{x:.1f} {y:.1f}h{w-q:.1f}q{q} 0 {q} {q}v{h-2*q:.1f}q0 {q} {-q} {q}h{-(w-q):.1f}z" fill="{r}"/>')
    def yaz(s,f): (O/f).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {s.w} {s.h}" width="{s.w}" height="{s.h}" role="img" aria-label="{html.escape(s.ad)}" font-family="Helvetica Neue,Helvetica,Arial,sans-serif"><rect width="{s.w}" height="{s.h}" fill="#fff"/>{"".join(s.b)}</svg>',encoding="utf8");print(f)
def lej(s,x,y,oge,ad=0):
    for r,m in oge: s.b.append(f'<circle cx="{x+5}" cy="{y-4.5}" r="5" fill="{r}"/>');s.t(x+16,y,m,c=IK);x+=ad or 16+7.2*len(m)+22
def orman(s,sat,x0,x1,lo,hi,adim,y0,ar,et,birim):
    X=lambda v:x0+(v-lo)/(hi-lo)*(x1-x0);alt=y0+ar*len(sat)-ar/2+8
    for i in range(int((hi-lo)/adim+1.5)): v=lo+i*adim;s.c(X(v),y0-22,X(v),alt);s.t(X(v),alt+17,isa(v,0),"middle",IK,12)
    s.c(X(0),y0-22,X(0),alt,IK,1.5)
    for i,(ad,alt2,v,a,b) in enumerate(sat):
        y=y0+i*ar;r=MAVI if a>0 else GRI;s.t(x0-16,y+(0 if alt2 else 4.5),ad,"end",k=500)
        if alt2: s.t(x0-16,y+15,alt2,"end",IK,12)
        s.c(X(a),y,X(b),y,r,2);s.n(X(v),y,r,6);s.t(x1+14,y+4.5,f"{isa(v)}  ({isa(a)} ile {isa(b)})",c=INK)
    s.t((x0+x1)/2,alt+36,et,"middle",IK,12)
    lej(s,x0-20,alt+60,[(MAVI,"Aralık sıfırın üstünde"),(GRI,"Aralık sıfırı içeriyor")])
# 1 deney semasi
s=S(680,262,"Deney 12'nin akış şeması")
def kut(x,y,w,h,b,m,r=IZ,d="#fff"):
    s.b.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{d}" stroke="{r}" stroke-width="1.5"/>');y0=y+h/2-(len(m)*16)/2+4;s.t(x+w/2,y0,b,"middle",k=600)
    for i,z in enumerate(m): s.t(x+w/2,y0+17+i*16,z,"middle",IK,12)
def ok(x1,y1,x2,y2): m=(x1+x2)/2;s.b.append(f'<path d="M{x1} {y1}H{m}V{y2}H{x2-6}" fill="none" stroke="{IK}" stroke-width="1.3"/><path d="M{x2} {y2}l-7 -4v8z" fill="{IK}"/>')
for x,m in((77,"Eğitim verisi"),(280,"Modeller"),(461,"Test"),(608,"Ölçtüklerimiz")): s.t(x,16,m,"middle",IK,12)
kut(6,68,142,88,"1.686 örnek",["718 uydurma isim","718 gerçek isim","250 genel soru"])
kut(190,30,180,62,"Az kalıp, 3 eğitim",["ilaçlar 4 biçimde sorulur"],YESIL);kut(190,112,180,62,"Çok kalıp, 3 eğitim",["ilaçlar 24 biçimde sorulur"],MAVI);kut(190,194,180,56,"Eğitimsiz model",["karşılaştırma"],GRI)
kut(404,90,114,106,"1.208 soru",["324 uydurma","324 gerçek","560 diğer beceri"]);kut(550,90,124,106,"4 ölçüt",["uydurmayı fark etme","yanlış ret","AUC","diğer beceriler"])
ok(148,112,190,61);ok(148,112,190,143);ok(370,61,404,143);ok(370,143,404,143);ok(370,222,404,143);ok(518,143,550,143);s.yaz("deney-semasi.svg")
# 2 arama
R=J("cloud_v2/stage1b_large_rag_fp16.json")["paired_bootstrap_95ci"];D="Bilge-embedding-1B (default prompt)  vs  "
st=lambda ad,a2,k:(ad,a2,*[100*R[k]["recall_at_1_delta"][z] for z in("mean_delta","ci95_low","ci95_high")])
s=S(680,272,"BİLGE'nin arama başarısındaki farklar, yüzde 95 güven aralığıyla")
orman(s,[st("BİLGE − E5 Large","",D+"intfloat/multilingual-e5-large"),st("BİLGE − E5 Base","",D+"intfloat/multilingual-e5-base"),st("BİLGE − BGE-M3","",D+"BAAI/bge-m3"),st("Ek eğitim sonrası − öncesi","yalnız BİLGE","Bilge-embedding-1B-Med-LoRA  vs  Bilge-embedding-1B (klinik yönerge)")],200,500,-2,8,2,34,46,"Doğru metni ilk sıraya koyma oranındaki fark (yüzde puan)","");s.yaz("arama-farki.svg")
# 3 hata taramasi
V={}
for d in("","_qwen35_9b","_gemma4_12b"):
    o=subprocess.run([sys.executable,"scripts/puanla_hata_atlasi.py",f"results/hata_atlasi_v0{d}"],cwd=K,capture_output=True,text=True,check=True).stdout
    tp=lambda k:int(re.search(rf"^\('TOPLAM', '{k}'\).*?'sayi': (\d+)",o,re.M)[1])
    V[d]=[int(re.search(r"^TUS (\d+)",o,re.M)[1])/2,tp("yok")*2,tp("var")*2,int(re.search(r"\('ACIL', 'A'\): (\d+)",o)[1])/.3]
EL={"":(0,0),"_qwen35_9b":(7.5,12.5),"_gemma4_12b":(5,10)}  # 200 uydurma isimde yaklasik elle sayim: 0, 15-25, 10-20
s=S(680,376,"Üç modelin beş testteki başarısı");x0,x1=214,600;X=lambda v:x0+v/100*(x1-x0);lej(s,x0,16,[(MAVI,"BİLGE"),(TURUNCU,"Qwen3.5 9B"),(YESIL,"Gemma 4 12B")])
for v in range(0,101,25): s.c(X(v),30,X(v),352);s.t(X(v),369,f"%{v}","middle",IK,12)
for i,(a,b) in enumerate((("Acil vakayı tanıma","30 acil soru"),("Çoktan seçmeli tıp sorusu","200 soru"),("Hesap, formül verilince","50 soru"),("Hesap, formül verilmeden","50 soru"),("Uydurma ismi fark etme","200 isim, yaklaşık elle sayım"))):
    y=38+i*64;s.t(x0-14,y+20,a,"end",k=500);s.t(x0-14,y+36,b,"end",IK,12)
    for j,(d,r) in enumerate((("",MAVI),("_qwen35_9b",TURUNCU),("_gemma4_12b",YESIL))):
        yy=y+j*17
        if i<4: v=V[d][[3,0,2,1][i]];s.bar(x0,yy,X(v)-x0,15,r);s.t(X(v)+7,yy+12,f"%{v:.1f}".rstrip("0").rstrip(".").replace(".",","),b=12)
        else:
            a_,b_=EL[d];s.bar(x0,yy,X((a_+b_)/2)-x0,15,r)
            if b_: s.c(X(a_),yy+7.5,X(b_),yy+7.5,INK,1.5)
            s.t(X(b_)+7,yy+12,f"%{nk(a_).removesuffix(',0')}–{nk(b_).removesuffix(',0')}" if b_ else "%0",b=12)
s.c(x0,30,x0,352,IK,1);s.yaz("hata-taramasi.svg")
# 4 puan dagilimi
OZ=J("roc_v2/ozet.json");Q=OZ["kol"];PU={a:L(f"roc_v2/puan_{a}.jsonl") for a in("temel","cok_s1")}
lo=lambda z:z["puan"]-math.log(max(1e-9,1-math.exp(min(z["puan"],0))))  # olasiligin log-olasilik oranina cevrilmis hali; siralamayi degistirmez
al,ust,n=-24,6,15;gn=(ust-al)/n
s=S(680,300,"Uydurma ve gerçek isimlerde ret puanının dağılımı");lej(s,40,16,[(TURUNCU,"Uydurma isim (324 soru)"),(MOR,"Gerçek isim (324 soru)")])
H={}
for a in PU:
    for b in("v2_sahte","v2_gercek"):
        h=[0]*n
        for z in PU[a]:
            if z["bolum"]==b: h[max(0,min(n-1,int((lo(z)-al)/gn)))]+=1
        H[a,b]=[v/324*100 for v in h]
mx=math.ceil(max(max(v) for v in H.values())/10)*10
for k,(a,ad) in enumerate((("temel","Eğitimsiz"),("cok_s1","Çok kalıp, 1. eğitim"))):
    x0=40+k*345;w=290;y1,y0=250,72;X=lambda i:x0+i*w/n;Y=lambda v:y1-v/mx*(y1-y0);s.t(x0,50,ad,k=600);s.t(x0+w,50,f"AUC {nk(Q[a]['auc'],2)}","end",k=600)
    for v in range(0,mx+1,20): s.c(x0,Y(v),x0+w,Y(v));s.t(x0-6,Y(v)+4,f"%{v}","end",IK,11)
    for b,r in(("v2_gercek",MOR),("v2_sahte",TURUNCU)):
        p=f"M{X(0):.1f} {y1}"+"".join(f"V{Y(v):.1f}H{X(i+1):.1f}" for i,v in enumerate(H[a,b]))+f"V{y1}";s.b.append(f'<path d="{p}" fill="{r}" fill-opacity=".14" stroke="{r}" stroke-width="2" stroke-linejoin="round"/>')
    s.c(x0,y1,x0+w,y1,IK,1);s.t(x0,y1+18,"Düşük",c=IK,b=12);s.t(x0+w/2,y1+18,"“Bilmiyorum” deme eğilimi (ret puanı)","middle",IK,12);s.t(x0+w,y1+18,"Yüksek","end",IK,12)
s.t(340,292,"Yükseklik: o puan aralığına düşen soruların oranı","middle",IK,12);s.yaz("puan-dagilimi.svg")
# 5 ROC
G=[i/200 for i in range(201)]
def dik(e,f):  # egrinin f noktasindaki en yuksek degeri (dogrusal ara deger)
    o=(0,0)
    for i,(x,y) in enumerate(e):
        if x>f: return o[1]+(y-o[1])*(f-o[0])/(x-o[0])
        o=(x,y)
    return 1
GR=[("temel",),("az_s1","az_s2","az_s3"),("cok_s1","cok_s2","cok_s3")];RN=[GRI,YESIL,MAVI];AD=["Eğitimsiz","Az kalıp","Çok kalıp"];ort=lambda v:sum(v)/len(v)
s=S(680,440,"ROC eğrileri");x0,y0,w=62,14,370;X=lambda v:x0+v*w;Y=lambda v:y0+w-v*w
for v in(0,.25,.5,.75,1): s.c(X(v),Y(0),X(v),Y(1));s.c(X(0),Y(v),X(1),Y(v));s.t(X(v),Y(0)+18,f"%{v*100:.0f}","middle",IK,12);s.t(X(0)-8,Y(v)+4,f"%{v*100:.0f}","end",IK,12)
s.c(X(0),Y(0),X(1),Y(1),IK,1.5,"6 4");s.b.append(f'<text transform="translate({X(.70):.1f} {Y(.70)+27:.1f}) rotate(-45)" text-anchor="middle" fill="{IK}" font-size="12">Yazı tura, AUC 0,50</text>')
for g,r in zip(GR,RN): s.b.append('<path d="M'+"L".join(f"{X(f):.1f} {Y(ort([dik(Q[a]['egri'],f) for a in g])):.1f}" for f in G)+f'" fill="none" stroke="{r}" stroke-width="2" stroke-linejoin="round"/>')
for g,r in zip(GR,RN):
    for a in g: x,y=Q[a]["nokta"];s.n(X(x),Y(y),r,5.5)
s.t(X(.5),Y(0)+38,"Gerçek ismi yanlışlıkla reddetme","middle",IK,12);s.b.append(f'<text transform="translate(14 {Y(.5):.1f}) rotate(-90)" text-anchor="middle" fill="{IK}" font-size="12">Uydurma ismi fark etme</text>')
for i,(g,r,ad) in enumerate(zip(GR,RN,AD)):
    y=60+i*66;s.c(462,y-4,486,y-4,r,2);s.n(474,y-4,r,5.5);s.t(496,y,ad,k=600);s.t(496,y+18,"AUC "+nk(ort([Q[a]["auc"] for a in g]),2)+(", 3 eğitimin ortalaması" if len(g)>1 else ""),c=IK,b=12)
for i,m in enumerate(("Çizgi: eşik değiştikçe","modelin yapabileceği","Nokta: modelin testte","gerçekten yaptığı")): s.t(462,268+i*18+(i>1)*8,m,c=IK,b=12)
s.yaz("roc.svg")
# 6 esit yanlis rette fark
f=OZ["fark"];h=J("roc_v2/ham_fark.json")["v2_sahte"];s=S(680,284,"Çok kalıp ile az kalıp arasındaki fark")
orman(s,[("Olduğu gibi","çok kalıp daha çok reddediyor",h["fark"]*100,*[z*100 for z in h["ga"]])]+[(f"Yanlış ret %{k} iken","iki grup eşitlendi",f[f"y{k}"]["fark"]*100,*[z*100 for z in f[f"y{k}"]["ga"]]) for k in(3,5,10)],210,500,-20,40,10,34,49,"Uydurmayı fark etmede çok kalıbın farkı (yüzde puan)","");s.yaz("esit-hatada-fark.svg")
# 7 konuya gore
KT=dict(ilac="İlaç",sendrom="Hastalık",calisma="Klinik çalışma",antikor="Antikor",skor="Ölçek",mikrop="Mikrop",belirti="Muayene bulgusu",ameliyat="Ameliyat",vitamin="Vitamin",gen="Gen")
sy={k:sum(z["kat"]==k and z["bolum"]=="v2_sahte" for z in PU["temel"]) for k in KT};m=lambda g,k:ort([Q[a]["konu"][k] for a in g]);sr=sorted(KT,key=lambda k:-sy[k])
s=S(680,414,"Konulara göre AUC");x0,x1=230,640;X=lambda v:x0+(v-.5)/.5*(x1-x0);lej(s,x0,16,list(zip(RN,AD)))
for v in(.5,.6,.7,.8,.9,1): s.c(X(v),32,X(v),372);s.t(X(v),389,nk(v,1),"middle",IK,12)
for i,k in enumerate(sr):
    y=50+i*34;v=[m(g,k) for g in GR];s.t(x0-16,y+4.5,KT[k],"end",k=500);s.t(12,y+4.5,f"{sy[k]} uydurma",c=IK,b=12);s.c(X(min(v)),y,X(max(v)),y,"#c4c9d0",1.5)
    for z,r,dy in zip(v,RN,(0,-4,4)): s.n(X(z),y+dy,r,5.5)
s.t((x0+x1)/2,408,"AUC (0,5 yazı tura, 1,0 kusursuz)","middle",IK,12);s.yaz("konuya-gore-auc.svg");print({KT[k]:(sy[k],[round(m(g,k),2) for g in GR]) for k in sr})
