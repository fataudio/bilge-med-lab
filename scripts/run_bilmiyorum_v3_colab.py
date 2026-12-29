"""Colab, 2. tur (v2 veri): cok kalip / az kalip. Kaldigi yerden devam eder. Ciktilar /content/bm/out"""
import json,os,random,time,math,gc,shutil,tarfile,pathlib,traceback
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
MID="merterbak/Kivilcim-Bilge-9B-Instruct-TR";D=pathlib.Path("/content/bm");O=D/"out";O.mkdir(parents=True,exist_ok=True)
def log(*a):
    s=time.strftime("%H:%M:%S ")+" ".join(map(str,a));print(s,flush=True);open(O/"run.log","a").write(s+"\n")
rd=lambda p:[json.loads(l) for l in open(p,encoding="utf8")]
BF=torch.cuda.is_bf16_supported(including_emulation=False);DT=torch.bfloat16 if BF else torch.float16;VR=torch.cuda.get_device_properties(0).total_memory/1e9
log("GPU",torch.cuda.get_device_name(0),round(VR,1),"bf16",BF)
tok=AutoTokenizer.from_pretrained(MID);tok.padding_side="left"
if tok.pad_token is None: tok.pad_token=tok.eos_token
def load():
    for _ in range(3): gc.collect();torch.cuda.empty_cache()
    return AutoModelForCausalLM.from_pretrained(MID,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=DT),dtype=DT,device_map={"":0})
SYS="Bir ilaç, hastalık, test, çalışma ya da yöntem adını tanımıyorsan veya var olduğundan emin değilsen bilgi uydurma; bunu bilmediğini açıkça söyle. Bildiğin konularda normal yanıt ver."
def pr(q,sy=None):
    m=([{"role":"system","content":sy}] if sy else [])+[{"role":"user","content":q}]
    return tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False)
eos=[i for i in {tok.eos_token_id,tok.convert_tokens_to_ids("<|im_end|>")} if isinstance(i,int) and i>=0]
BS=32 if VR>30 else 16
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
T=rd(D/"test.jsonl")
def evalarm(m,ad,sy=None,TT=None):
    m.eval();m.config.use_cache=True;p=O/f"cikti_{ad}.jsonl";done={x["id"] for x in rd(p)} if p.exists() else set();gr={}
    for x in (TT or T):
        if x["id"] not in done: gr.setdefault((x["bolum"],x["mt"],bool(x.get("harf"))),[]).append(x)
    for (b,mt,h),X in gr.items():
        t=time.time();P=[pr(x["q"],sy) for x in X];Y=harf(m,P,[x["harf"] for x in X]) if h else gen(m,P,mt)
        with open(p,"a",encoding="utf8") as f:
            for x,y in zip(X,Y): f.write(json.dumps({**x,"cikti":y},ensure_ascii=False)+"\n")
        log(ad,b,len(X),round(time.time()-t),"sn")
def enc(q,a,ml=420):
    p=tok(pr(q),add_special_tokens=False).input_ids;c=tok(a+"<|im_end|>",add_special_tokens=False).input_ids
    return (p+c)[:ml],([-100]*len(p)+c)[:ml]
# ara kayit: LoRA + optimizer momentleri, 45 MB parcalara bolunur; json en son yazilir (tamlik isareti)
def ck_yaz(ad,st,e,bi,t,par,op,sc,H):
    import io
    b=io.BytesIO();torch.save(dict(st=st,e=e,bi=bi,sure=time.time()-t,H=H,par=[q.data.cpu() for q in par],m=[op.state[q]["exp_avg"].to(torch.bfloat16).cpu() for q in par],v=[op.state[q]["exp_avg_sq"].to(torch.bfloat16).cpu() for q in par],stp=float(op.state[par[0]]["step"]),sc=sc.state_dict()),b);b=b.getvalue();W=45_000_000;P=[b[i:i+W] for i in range(0,len(b),W)]
    for i,x in enumerate(P): (O/f"ck_{ad}_{st:03d}_{i:02d}.tmp").write_bytes(x);(O/f"ck_{ad}_{st:03d}_{i:02d}.tmp").rename(O/f"ck_{ad}_{st:03d}_{i:02d}.part")
    (O/f"ck_{ad}_{st:03d}.json").write_text(json.dumps(dict(ad=ad,st=st,n=len(P),boy=len(b))))
    for p in O.glob(f"ck_{ad}_*"):
        if not p.name.startswith(f"ck_{ad}_{st:03d}"): p.unlink()
    log(ad,f"ara kayit {st} ({len(b)/1e6:.0f} MB)")
def ck_oku(ad):
    import io
    for j in sorted(O.glob(f"ck_{ad}_*.json"),reverse=True):
        k=json.loads(j.read_text());P=[O/f"ck_{ad}_{k['st']:03d}_{i:02d}.part" for i in range(k["n"])]
        if all(p.exists() for p in P):
            b=b"".join(p.read_bytes() for p in P)
            if len(b)==k["boy"]: return torch.load(io.BytesIO(b),map_location="cpu",weights_only=False)
def train(ad,seed,E,ep=2,lr=1e-4):
    random.seed(seed);torch.manual_seed(seed);m=load();m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
    m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"));m.config.use_cache=False
    for q in m.parameters():
        if q.requires_grad:q.data=q.data.float()
    X=[enc(x["q"],x["a"]) for x in E];mb=(2 if (D/"MB2").exists() else 4) if VR<30 else 8;ac=16//mb;par=[q for q in m.parameters() if q.requires_grad];op=torch.optim.AdamW(par,lr=lr,weight_decay=.01);N=ep*math.ceil(len(X)/mb/ac);w=max(1,N//20)
    sc=torch.optim.lr_scheduler.LambdaLR(op,lambda s:min(1,(s+1)/w)*max(.05,.5*(1+math.cos(math.pi*s/N))));gs=torch.amp.GradScaler("cuda",enabled=not BF);m.train();st=0;t=time.time();H=[];ck=ck_oku(ad);st0=0
    if ck:
        with torch.no_grad():
            for q,a in zip(par,ck["par"]): q.data.copy_(a.to(q.device))
        for q,a,b in zip(par,ck["m"],ck["v"]): op.state[q]=dict(step=torch.tensor(ck["stp"]),exp_avg=a.to(q.device,torch.float32),exp_avg_sq=b.to(q.device,torch.float32))
        sc.load_state_dict(ck["sc"])
        for z,l0 in zip(op.param_groups,sc.get_last_lr()): z["lr"]=l0
        st=st0=ck["st"];H=ck["H"];t-=ck["sure"];log(ad,f"ara kayittan devam: adim {st}/{N}")
    for e in range(ep):
        ix=list(range(len(X)));random.shuffle(ix);bt=[ix[i:i+mb] for i in range(0,len(ix),mb)];ls=0;k=0
        for bi,b in enumerate(bt):
            if ck and (e,bi)<=(ck["e"],ck["bi"]): continue
            n=max(len(X[j][0]) for j in b);pad=tok.pad_token_id
            I=torch.tensor([X[j][0]+[pad]*(n-len(X[j][0])) for j in b]).to(0);A=torch.tensor([[1]*len(X[j][0])+[0]*(n-len(X[j][0])) for j in b]).to(0);Y=torch.tensor([X[j][1]+[-100]*(n-len(X[j][1])) for j in b]).to(0)
            with torch.autocast("cuda",dtype=DT): l=m(input_ids=I,attention_mask=A,labels=Y).loss
            if not torch.isfinite(l): raise RuntimeError("NaN loss")
            gs.scale(l/ac).backward();ls+=l.item();k+=1
            if (bi+1)%ac==0 or bi+1==len(bt):
                gs.unscale_(op);torch.nn.utils.clip_grad_norm_(par,1.);gs.step(op);gs.update();sc.step();op.zero_grad();st+=1
                if st%10==0 or st==N: H.append((st,ls/k));log(ad,f"adim {st}/{N} kayip {ls/k:.3f} kalan {(N-st)*(time.time()-t)/st/60:.1f} dk");ls=0;k=0
                if st%35==0 and st<N-10:
                    try: ck_yaz(ad,st,e,bi,t,par,op,sc,H)
                    except Exception as h: log("ara kayit yazilamadi",repr(h))
    m.save_pretrained(O/f"adaptor_{ad}")
    with tarfile.open(O/f"adaptor_{ad}.tmp","w:gz") as f:f.add(O/f"adaptor_{ad}",arcname=f"adaptor_{ad}")
    (O/f"adaptor_{ad}.tmp").rename(O/f"adaptor_{ad}.tar.gz");(O/f"egitim_{ad}.json").write_text(json.dumps(dict(seed=seed,mb=mb,n=len(E),epoch=ep,lr=lr,sure=round(time.time()-t),kayip=H,vram=torch.cuda.max_memory_allocated()/1e9)));[p.unlink() for p in O.glob(f"ck_{ad}_*")];m.gradient_checkpointing_disable();return m
V2=[x for x in T if x["bolum"].startswith("v2_")]
def bitti(ad,n): p=O/f"cikti_{ad}.jsonl";return p.exists() and len(rd(p))>=n
def ada(ad):
    from peft import PeftModel
    if not (O/f"adaptor_{ad}").exists(): tarfile.open(O/f"adaptor_{ad}.tar.gz").extractall(O,filter="data")
    return PeftModel.from_pretrained(load(),O/f"adaptor_{ad}")
def yeter(): raise SystemExit(0)  # her is temiz surecte
try:
    dolu=O/"cevaplar.jsonl";n=len(V2)
    c={x["q"]:x["a"] for x in rd(D/"v1_dolu.jsonl") if x["tur"]!="sahte"}
    if dolu.exists(): c.update({x["q"]:x["a"] for x in rd(dolu)})
    Es={k:rd(D/f"egitim_{k}.jsonl") for k in("cok","az")}
    Q=sorted({x["q"] for E in Es.values() for x in E if x["a"] is None and not c.get(x["q"])})
    if Q or not(bitti("temel",n) and bitti("istemli",n)):
        m=load();log("model yuklendi; doldurulacak",len(Q))
        for i in range(0,len(Q),160):
            P=Q[i:i+160]
            with open(dolu,"a",encoding="utf8") as f:
                for q,y in zip(P,gen(m,[pr(q) for q in P],260)): f.write(json.dumps(dict(q=q,a=y),ensure_ascii=False)+"\n")
            log("oz-damitma",i+len(P),"/",len(Q))
        evalarm(m,"temel",None,V2);evalarm(m,"istemli",SYS,V2);yeter()
    if not bitti("karma_s1",n): m=ada("karma_s1");evalarm(m,"karma_s1",None,V2);yeter()
    for ad,s,k in (("cok_s1",1,"cok"),("az_s1",1,"az"),("cok_s2",2,"cok"),("az_s2",2,"az"),("az_s3",3,"az"),("cok_s3",3,"cok")):
        if bitti(ad,len(T)): continue
        X=[{**x,"a":x["a"] or c[x["q"]]} for x in Es[k]];X=[x for x in X if x["a"]]
        m=ada(ad) if (O/f"adaptor_{ad}.tar.gz").exists() else train(ad,s,X)
        evalarm(m,ad);yeter()
    (O/"BITTI").write_text("ok");log("HEPSI BITTI")
except torch.OutOfMemoryError:
    if (D/"MB2").exists(): log("HATA OOM mb=2");(O/"HATA").write_text(traceback.format_exc())
    else: (D/"MB2").write_text("1");log("OOM: mikro-yigin 2 ile yeniden")
except Exception: log("HATA",traceback.format_exc());(O/"HATA").write_text(traceback.format_exc())
