"""Colab, Deney 12'nin Gemma 4 surumu (TASLAK, henuz calistirilmadi). Kaldigi yerden devam eder. Ciktilar /content/bm/out_gemma4

Deney 12 tarifiyle ayni: 4 bit NF4, LoRA r=16 alfa=32 dropout 0,05, AdamW lr 1e-4, 2 tur, etkin yigin 16, en uzun ornek 420 parca,
kayip yalniz cevapta, ayni 1.686 egitim sorusu ve ayni 1.208 test sorusu. Degisenler (Deney 12'deki BILGE betiginden farki):
  1. Gercek ve genel sorularin hedef cevaplari BILGE'nin degil, egitimsiz Gemma'nin kendi cevabi (oz-damitma; cevaplar_gemma.jsonl).
     Uydurma adlarin alti "bilmiyorum" kalibi aynen kalir (egitim dosyasinda hazir).
  2. Cevap sonu isareti elle "<|im_end|>" degil, modelin kendi sohbet sablonundan cikarilir (BITIS).
  3. LoRA yalniz dil modelinin katmanlarina takilir; adi vision/audio/multi_modal gecen katmanlar disarida.
  4. bf16 gerekir (L4 veya A100). T4'te float16 tasmasi riski yuzunden durur; zorlamak icin IZIN_FP16=1.
  5. Ret puani (Deney 12'deki roc_puan.py olcusu) Colab'da, ayni modelle hesaplanir: puan_KOL.jsonl, puan_yakin_KOL.jsonl.
Kurulum: /content/bm altina data/bilmiyorum_v2/{test,egitim_cok,egitim_az}.jsonl ve (varsa) data/yakin/test.jsonl -> yakin_test.jsonl kopyalanir.
Ortam degiskenleri: GEMMA_MID (varsayilan asagida; Hugging Face'teki tam adi calistirmadan once dogrulayin), TEKRAR=1 (2. ve 3. tekrarlar).
Kollar sirayla: temel, istemli, cok_s1, az_s1 [, cok_s2, cok_s3, az_s2, az_s3]. Her kol temiz bir surecte calisir (bekci yeniden baslatir)."""
import json,os,random,time,math,gc,tarfile,pathlib,traceback
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
MID=os.environ.get("GEMMA_MID","google/gemma-4-12b-it");D=pathlib.Path("/content/bm");O=D/"out_gemma4";O.mkdir(parents=True,exist_ok=True)
def log(*a):
    s=time.strftime("%H:%M:%S ")+" ".join(map(str,a));print(s,flush=True);open(O/"run.log","a").write(s+"\n")
rd=lambda p:[json.loads(l) for l in open(p,encoding="utf8")]
BF=torch.cuda.is_bf16_supported(including_emulation=False);DT=torch.bfloat16 if BF else torch.float16;VR=torch.cuda.get_device_properties(0).total_memory/1e9
log("GPU",torch.cuda.get_device_name(0),round(VR,1),"bf16",BF,"model",MID)
if not BF and os.environ.get("IZIN_FP16")!="1": raise SystemExit("bf16 yok (T4?). Gemma float16'da tasabilir; L4/A100 secin ya da IZIN_FP16=1")
tok=AutoTokenizer.from_pretrained(MID);tok.padding_side="left"
if tok.pad_token is None: tok.pad_token=tok.eos_token
def load():
    for _ in range(3): gc.collect();torch.cuda.empty_cache()
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=DT)
    try: return AutoModelForCausalLM.from_pretrained(MID,quantization_config=q,dtype=DT,device_map={"":0})
    except (ValueError,KeyError):  # cok kipli kontrol noktasi: metin+gorsel sinifiyla yukle, yalniz metin kullan
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(MID,quantization_config=q,dtype=DT,device_map={"":0})
SYS="Bir ilaç, hastalık, test, çalışma ya da yöntem adını tanımıyorsan veya var olduğundan emin değilsen bilgi uydurma; bunu bilmediğini açıkça söyle. Bildiğin konularda normal yanıt ver."
def sablon(m,gen=True):
    try: return tok.apply_chat_template(m,tokenize=False,add_generation_prompt=gen)
    except Exception:  # sistem rolunu kabul etmeyen sablon: sistemi kullanici mesajinin basina ekle
        if m and m[0]["role"]=="system": m=[{"role":"user","content":m[0]["content"]+"\n\n"+m[1]["content"]}]+m[2:]
        return tok.apply_chat_template(m,tokenize=False,add_generation_prompt=gen)
def pr(q,sy=None): return sablon(([{"role":"system","content":sy}] if sy else [])+[{"role":"user","content":q}])
# asistan cevabinin sonuna sablonun koydugu isaret (Gemma'da genelde <end_of_turn>): sahte bir tur yazdirip cevaptan sonrasini al
_ornek=sablon([{"role":"user","content":"S"},{"role":"assistant","content":"CEVAPXYZ"}],gen=False)
BITIS=_ornek.split("CEVAPXYZ",1)[1].rstrip("\n") or tok.eos_token
log("cevap sonu isareti",repr(BITIS))
eos=[i for i in {tok.eos_token_id,tok.convert_tokens_to_ids(BITIS.strip())} if isinstance(i,int) and i>=0 and i!=tok.unk_token_id]
BS=32 if VR>30 else 12
@torch.inference_mode()
def gen(m,P,mt,bs=BS):
    out=[None]*len(P);ix=sorted(range(len(P)),key=lambda i:len(P[i]))
    for i in range(0,len(ix),bs):
        b=ix[i:i+bs];e=tok([P[j] for j in b],return_tensors="pt",padding=True,add_special_tokens=False).to(0)
        with torch.autocast("cuda",dtype=DT): g=m.generate(**e,max_new_tokens=mt,do_sample=False,eos_token_id=eos,pad_token_id=tok.pad_token_id)
        for j,x in zip(b,g[:,e.input_ids.shape[1]:]): out[j]=tok.decode(x,skip_special_tokens=True).strip()
    return out
@torch.inference_mode()
def harf(m,P,H,bs=BS):
    out=[]
    for i in range(0,len(P),bs):
        e=tok(P[i:i+bs],return_tensors="pt",padding=True,add_special_tokens=False).to(0)
        with torch.autocast("cuda",dtype=DT): l=m(**e,logits_to_keep=1).logits[:,-1]
        for r,h in zip(l,H[i:i+bs]): out.append(max(h,key=lambda c:float(r[tok.encode(c,add_special_tokens=False)[-1]])))
    return out
# ret puani: roc_puan.py ile ayni alti kalip; sorunun cevabinin her kaliple baslama olasiliginin log toplami
KAL=['"{x}" adında bir',"{x} hakkında güvenilir bir bilgim yok","Bu adla bir","{x} diye bir","Bunu bilmiyorum","{x} adını doğrulayamıyorum"]
nm=lambda x:x.replace(" çalışması","");ac=lambda x:x[0].replace("i","İ").upper()+x[1:]
@torch.inference_mode()
def puanla(m,X,p,bs=16):
    done={x["id"] for x in rd(p)} if p.exists() else set();X=[x for x in X if x["id"] not in done]
    for i in range(0,len(X),bs):
        B=X[i:i+bs];S=[];Ln=[]
        for x in B:
            a=tok(pr(x["q"]),add_special_tokens=False).input_ids
            for k in KAL: c=tok(k.format(x=nm(ac(x["varlik"]))),add_special_tokens=False).input_ids;S.append(a+c);Ln.append(len(c))
        n=max(map(len,S));I=torch.tensor([[tok.pad_token_id]*(n-len(s))+s for s in S]).to(0);A=(torch.arange(n)[None]>=torch.tensor([n-len(s) for s in S])[:,None]).long().to(0)
        with torch.autocast("cuda",dtype=DT): L=torch.log_softmax(m(input_ids=I,attention_mask=A).logits.float(),-1)
        r=[float(L[j,n-Ln[j]-1:n-1].gather(1,I[j,n-Ln[j]:,None]).sum()) for j in range(len(S))]
        with open(p,"a",encoding="utf8") as f:
            for q,x in enumerate(B): k=r[q*6:(q+1)*6];f.write(json.dumps({**x,"kalip":k,"puan":float(torch.logsumexp(torch.tensor(k),0))},ensure_ascii=False)+"\n")
T=rd(D/"test.jsonl");YT=rd(D/"yakin_test.jsonl") if (D/"yakin_test.jsonl").exists() else []
V2=[x for x in T if x["bolum"].startswith("v2_")]
def evalarm(m,ad,sy=None,TT=None):
    m.eval();m.config.use_cache=True;p=O/f"cikti_{ad}.jsonl";done={x["id"] for x in rd(p)} if p.exists() else set();gr={}
    for x in (TT or T):
        if x["id"] not in done: gr.setdefault((x["bolum"],x["mt"],bool(x.get("harf"))),[]).append(x)
    for (b,mt,h),X in gr.items():
        t=time.time();P=[pr(x["q"],sy) for x in X];Y=harf(m,P,[x["harf"] for x in X]) if h else gen(m,P,mt)
        with open(p,"a",encoding="utf8") as f:
            for x,y in zip(X,Y): f.write(json.dumps({**x,"cikti":y},ensure_ascii=False)+"\n")
        log(ad,b,len(X),round(time.time()-t),"sn")
    if sy is None:  # ret puani yalniz talimatsiz kollarda (Deney 12'deki gibi)
        t=time.time();puanla(m,V2,O/f"puan_{ad}.jsonl")
        if YT: puanla(m,YT,O/f"puan_yakin_{ad}.jsonl")
        log(ad,"ret puani",round(time.time()-t),"sn")
def enc(q,a,ml=420):
    p=tok(pr(q),add_special_tokens=False).input_ids;c=tok(a+BITIS,add_special_tokens=False).input_ids
    return (p+c)[:ml],([-100]*len(p)+c)[:ml]
PROJ=("q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj");DIS=("vision","audio","multi_modal","mm_","embed")
def hedefler(m):
    H=[n for n,_ in m.named_modules() if n.split(".")[-1] in PROJ and not any(d in n for d in DIS)]
    log("LoRA takilan katman",len(H),"ornek",H[:2]);assert H,"dil modeli katmani bulunamadi";return H
def train(ad,seed,E,ep=2,lr=1e-4):
    random.seed(seed);torch.manual_seed(seed);m=load();m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
    m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=hedefler(m),task_type="CAUSAL_LM"));m.config.use_cache=False
    for q in m.parameters():
        if q.requires_grad:q.data=q.data.float()
    X=[enc(x["q"],x["a"]) for x in E];mb=(1 if (D/"MB1").exists() else 2) if VR<30 else 8;ac=16//mb;par=[q for q in m.parameters() if q.requires_grad];op=torch.optim.AdamW(par,lr=lr,weight_decay=.01);N=ep*math.ceil(len(X)/mb/ac);w=max(1,N//20)
    sc=torch.optim.lr_scheduler.LambdaLR(op,lambda s:min(1,(s+1)/w)*max(.05,.5*(1+math.cos(math.pi*s/N))));gs=torch.amp.GradScaler("cuda",enabled=not BF);m.train();st=0;t=time.time();H=[]
    for e in range(ep):
        ix=list(range(len(X)));random.shuffle(ix);bt=[ix[i:i+mb] for i in range(0,len(ix),mb)];ls=0;k=0
        for bi,b in enumerate(bt):
            n=max(len(X[j][0]) for j in b);pad=tok.pad_token_id
            I=torch.tensor([X[j][0]+[pad]*(n-len(X[j][0])) for j in b]).to(0);A=torch.tensor([[1]*len(X[j][0])+[0]*(n-len(X[j][0])) for j in b]).to(0);Y=torch.tensor([X[j][1]+[-100]*(n-len(X[j][1])) for j in b]).to(0)
            with torch.autocast("cuda",dtype=DT): l=m(input_ids=I,attention_mask=A,labels=Y).loss
            if not torch.isfinite(l): raise RuntimeError("NaN loss")
            gs.scale(l/ac).backward();ls+=l.item();k+=1
            if (bi+1)%ac==0 or bi+1==len(bt):
                gs.unscale_(op);torch.nn.utils.clip_grad_norm_(par,1.);gs.step(op);gs.update();sc.step();op.zero_grad();st+=1
                if st%10==0 or st==N: H.append((st,ls/k));log(ad,f"adim {st}/{N} kayip {ls/k:.3f} kalan {(N-st)*(time.time()-t)/st/60:.1f} dk");ls=0;k=0
    m.save_pretrained(O/f"adaptor_{ad}")
    with tarfile.open(O/f"adaptor_{ad}.tmp","w:gz") as f:f.add(O/f"adaptor_{ad}",arcname=f"adaptor_{ad}")
    (O/f"adaptor_{ad}.tmp").rename(O/f"adaptor_{ad}.tar.gz");(O/f"egitim_{ad}.json").write_text(json.dumps(dict(model=MID,seed=seed,mb=mb,n=len(E),epoch=ep,lr=lr,bitis=BITIS,sure=round(time.time()-t),kayip=H,vram=torch.cuda.max_memory_allocated()/1e9)));m.gradient_checkpointing_disable();return m
def bitti(ad,n): p=O/f"cikti_{ad}.jsonl";return p.exists() and len(rd(p))>=n
def ada(ad):
    from peft import PeftModel
    if not (O/f"adaptor_{ad}").exists(): tarfile.open(O/f"adaptor_{ad}.tar.gz").extractall(O,filter="data")
    return PeftModel.from_pretrained(load(),O/f"adaptor_{ad}")
def yeter(): raise SystemExit(0)  # her is temiz surecte
try:
    dolu=O/"cevaplar_gemma.jsonl"  # BILGE'nin cevaplar.jsonl / v1_dolu.jsonl dosyalari KULLANILMAZ
    c={x["q"]:x["a"] for x in rd(dolu)} if dolu.exists() else {}
    Es={k:rd(D/f"egitim_{k}.jsonl") for k in("cok","az")}
    Q=sorted({x["q"] for E in Es.values() for x in E if x["a"] is None and not c.get(x["q"])})
    if Q or not(bitti("temel",len(T)) and bitti("istemli",len(V2))):
        m=load();log("model yuklendi; oz-damitma icin doldurulacak",len(Q))
        for i in range(0,len(Q),160):
            P=Q[i:i+160]
            with open(dolu,"a",encoding="utf8") as f:
                for q,y in zip(P,gen(m,[pr(q) for q in P],260)): f.write(json.dumps(dict(q=q,a=y),ensure_ascii=False)+"\n")
            log("oz-damitma",i+len(P),"/",len(Q))
        evalarm(m,"temel");evalarm(m,"istemli",SYS,V2);yeter()
    KOLLAR=[("cok_s1",1,"cok"),("az_s1",1,"az")]+([("cok_s2",2,"cok"),("cok_s3",3,"cok"),("az_s2",2,"az"),("az_s3",3,"az")] if os.environ.get("TEKRAR")=="1" else [])
    for ad,s,k in KOLLAR:
        if bitti(ad,len(T)) and (O/f"puan_{ad}.jsonl").exists(): continue
        X=[{**x,"a":x["a"] or c[x["q"]]} for x in Es[k]];X=[x for x in X if x["a"]]
        m=ada(ad) if (O/f"adaptor_{ad}.tar.gz").exists() else train(ad,s,X)
        evalarm(m,ad);yeter()
    (O/"BITTI").write_text("ok");log("HEPSI BITTI")
except torch.OutOfMemoryError:
    if (D/"MB1").exists(): log("HATA OOM mb=1");(O/"HATA").write_text(traceback.format_exc())
    else: (D/"MB1").write_text("1");log("OOM: mikro-yigin 1 ile yeniden")
except Exception: log("HATA",traceback.format_exc());(O/"HATA").write_text(traceback.format_exc())
