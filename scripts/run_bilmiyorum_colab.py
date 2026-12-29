"""Colab: temel/istemli/egitimli kollar. Kaldigi yerden devam eder. Ciktilar /content/bm/out"""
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
def evalarm(m,ad,sy=None):
    m.eval();m.config.use_cache=True;p=O/f"cikti_{ad}.jsonl";done={x["id"] for x in rd(p)} if p.exists() else set();gr={}
    for x in T:
        if x["id"] not in done: gr.setdefault((x["bolum"],x["mt"],bool(x.get("harf"))),[]).append(x)
    for (b,mt,h),X in gr.items():
        t=time.time();P=[pr(x["q"],sy) for x in X];Y=harf(m,P,[x["harf"] for x in X]) if h else gen(m,P,mt)
        with open(p,"a",encoding="utf8") as f:
            for x,y in zip(X,Y): f.write(json.dumps({**x,"cikti":y},ensure_ascii=False)+"\n")
        log(ad,b,len(X),round(time.time()-t),"sn")
def enc(q,a,ml=420):
    p=tok(pr(q),add_special_tokens=False).input_ids;c=tok(a+"<|im_end|>",add_special_tokens=False).input_ids
    return (p+c)[:ml],([-100]*len(p)+c)[:ml]
def train(ad,seed,E,ep=2,lr=1e-4):
    random.seed(seed);torch.manual_seed(seed);m=load();m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
    m=get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"));m.config.use_cache=False
    for q in m.parameters():
        if q.requires_grad:q.data=q.data.float()
    X=[enc(x["q"],x["a"]) for x in E];mb=(2 if (D/"MB2").exists() else 4) if VR<30 else 8;ac=16//mb;par=[q for q in m.parameters() if q.requires_grad];op=torch.optim.AdamW(par,lr=lr,weight_decay=.01);N=ep*math.ceil(len(X)/mb/ac);w=max(1,N//20)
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
    (O/f"adaptor_{ad}.tmp").rename(O/f"adaptor_{ad}.tar.gz");(O/f"egitim_{ad}.json").write_text(json.dumps(dict(seed=seed,mb=mb,n=len(E),epoch=ep,lr=lr,sure=round(time.time()-t),kayip=H,vram=torch.cuda.max_memory_allocated()/1e9)));m.gradient_checkpointing_disable();return m
def bitti(ad): p=O/f"cikti_{ad}.jsonl";return p.exists() and len(rd(p))>=len(T)
try:
    E=rd(D/"egitim.jsonl");sp=O/"egitim_dolu.jsonl"
    if not(bitti("temel") and bitti("istemli") and sp.exists()):
        m=load();log("model yuklendi",round(torch.cuda.memory_allocated()/1e9,1),"GB")
        if not sp.exists():
            Z=[x for x in E if x["a"] is None];t=time.time()
            for x,y in zip(Z,gen(m,[pr(x["q"]) for x in Z],260)): x["a"]=y
            sp.write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in E));log("oz-damitma",len(Z),round(time.time()-t),"sn")
        evalarm(m,"temel");evalarm(m,"istemli",SYS);raise SystemExit(0)
    E=[x for x in rd(sp) if x["a"]]
    for ad,s,X in (("karma_s1",1,E),("yalniz_sahte_s1",1,[x for x in E if x["tur"]=="sahte"]),("karma_s2",2,E),("karma_s3",3,E)):
        if bitti(ad): continue
        if (O/f"adaptor_{ad}.tar.gz").exists():
            from peft import PeftModel
            if not (O/f"adaptor_{ad}").exists(): tarfile.open(O/f"adaptor_{ad}.tar.gz").extractall(O)
            m=PeftModel.from_pretrained(load(),O/f"adaptor_{ad}")
        else: m=train(ad,s,X)
        evalarm(m,ad);raise SystemExit(0)  # her kol temiz surecte
    (O/"BITTI").write_text("ok");log("HEPSI BITTI")
except torch.OutOfMemoryError:
    if (D/"MB2").exists(): log("HATA OOM mb=2");(O/"HATA").write_text(traceback.format_exc())
    else: (D/"MB2").write_text("1");log("OOM: mikro-yigin 2 ile yeniden")
except Exception: log("HATA",traceback.format_exc());(O/"HATA").write_text(traceback.format_exc())
