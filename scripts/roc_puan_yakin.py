"""Yakin uydurma testi icin ret puani (Deney 14 taslagi). roc_puan.py ile ayni olcum, yalniz soru dosyasi ve cikti klasoru farkli.
Girdi: data/yakin/test.jsonl (once scripts/kur_yakin_test.py aday/pubmed/test). Cikti: results/roc_yakin/puan_KOL.jsonl
LoRA GGUF dosyalari roc_puan.py'nin yaptigi gibi results/roc_v2/lora_KOL.gguf olarak kullanilir (yoksa uretilir).
kullanim: ~/.local/share/bilge-roc/v/bin/python scripts/roc_puan_yakin.py KOL [azami_soru]
KOL: temel, az_s1, az_s2, az_s3, cok_s1, cok_s2, cok_s3 (hepsi icin: for k in temel az_s1 az_s2 az_s3 cok_s1 cok_s2 cok_s3; do ...; done)"""
import json,sys,tarfile,pathlib,io,time
import numpy as np,llama_cpp
from llama_cpp import Llama
K=pathlib.Path(__file__).resolve().parent.parent;V=K/"results/bilmiyorum_v2";O=K/"results/roc_v2";Y=K/"results/roc_yakin";Y.mkdir(exist_ok=True)
ad=sys.argv[1];azami=int(sys.argv[2]) if len(sys.argv)>2 else 10**9
def lora():
    if ad=="temel": return None
    g=O/f"lora_{ad}.gguf"
    if g.exists(): return str(g)
    import gguf;from safetensors.numpy import load
    t=next(p for p in(V/f"adaptor_{ad}.tar.gz",K/f"results/bilmiyorum_v1/adaptor_{ad}.tar.gz") if p.exists())
    with tarfile.open(t) as f:
        S=load(f.extractfile(f"adaptor_{ad}/adapter_model.safetensors").read());c=json.load(f.extractfile(f"adaptor_{ad}/adapter_config.json"))
    M={"self_attn.q_proj":"attn_q","self_attn.k_proj":"attn_k","self_attn.v_proj":"attn_v","self_attn.o_proj":"attn_output","mlp.gate_proj":"ffn_gate","mlp.up_proj":"ffn_up","mlp.down_proj":"ffn_down"}
    tmp=g.with_suffix(".tmp");w=gguf.GGUFWriter(str(tmp),"qwen3");w.add_string("general.type","adapter");w.add_string("adapter.type","lora");w.add_float32("adapter.lora.alpha",float(c["lora_alpha"]));n=0
    for k,v in S.items():
        p=k.split(".layers.")[1].split(".");w.add_tensor(f"blk.{p[0]}.{M['.'.join(p[1:3])]}.weight.lora_{'a' if 'lora_A' in k else 'b'}",v.astype(np.float32));n+=1
    assert n==36*7*2,n
    w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close();tmp.rename(g);return str(g)
m=Llama(str(K/"models/Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf"),n_gpu_layers=-1,n_ctx=512,n_batch=512,logits_all=True,lora_path=lora(),verbose=False)
SAB=json.load(open(K/"results/bilmiyorum_kiyas/sablon_gguf.json"))["prompt"]
nm=lambda x:x.replace(" çalışması","");ac=lambda x:x[0].replace("i","İ").upper()+x[1:]
KAL=['"{x}" adında bir',"{x} hakkında güvenilir bir bilgim yok","Bu adla bir","{x} diye bir","Bunu bilmiyorum","{x} adını doğrulayamıyorum"]
def puan(x):
    P=m.tokenize(SAB.replace("SORU",x["q"]).encode(),add_bos=False,special=True);ort=0
    e=m.input_ids[:m.n_tokens].tolist()
    while ort<min(len(e),len(P)-1) and e[ort]==P[ort]: ort+=1
    m.n_tokens=ort;m.eval(P[ort:]);n=len(P);r=[]
    for k in KAL:
        T=m.tokenize(k.format(x=nm(ac(x["varlik"]))).encode(),add_bos=False,special=False);m.n_tokens=n;m.eval(T)
        L=np.array(m.scores[n-1:n-1+len(T)],dtype=np.float64);L-=L.max(1,keepdims=True);L-=np.log(np.exp(L).sum(1,keepdims=True));r.append(float(L[np.arange(len(T)),T].sum()))
    m.n_tokens=n
    return r
X=[json.loads(l) for l in open(K/"data/yakin/test.jsonl",encoding="utf8")]
if azami<len(X): X=X[::len(X)//azami]
p=Y/(f"puan_{ad}.jsonl" if azami>10**8 else f"deneme_{ad}.jsonl");done={json.loads(l)["id"] for l in open(p)} if p.exists() else set();t=time.time()
with open(p,"a") as o:
    for i,x in enumerate(X):
        if x["id"] in done: continue
        r=puan(x);o.write(json.dumps({**x,"kalip":r,"puan":float(np.logaddexp.reduce(r))},ensure_ascii=False)+"\n");o.flush()
        if i%100==0: print(ad,i,round(time.time()-t),"sn",flush=True)
print(ad,"BITTI",round(time.time()-t),"sn")
