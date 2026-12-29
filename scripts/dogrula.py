"""Deney 1-12: kayitli sonuclardan ve model cevaplarindan ana sayilari yeniden hesaplar ve docs/YONTEM.md'deki degerlerle karsilastirir. GPU gerekmez."""
import json,pathlib,re,subprocess,sys
K=pathlib.Path(__file__).resolve().parent.parent;hata=0
def bak(ad,v,b,t=0):
    global hata
    ok=abs(v-b)<=t;hata+=not ok;print("TAMAM " if ok else "FARKLI",ad,round(v,4),"beklenen",b)
import collections as C
J=lambda p:json.loads((K/"results"/p).read_text(encoding="utf8"));L=lambda p:[json.loads(l) for l in open(K/"results"/p,encoding="utf8")]
print("== Deney 1");t=(K/"results/kucuk_arama/nb01_colab_output.txt").read_text(encoding="utf8").split("--- JSON SUMMARY ---")[1].strip();r=json.JSONDecoder().raw_decode(t)[0]["results"];bak("BILGE ilk sira",r[0]["recall_at_1"]*8,8);bak("E5 Base ilk sira",r[2]["recall_at_1"]*8,7)
bm=[x.split(";") for x in (K/"results/kucuk_arama/bm25.csv").read_text(encoding="utf-8-sig").splitlines()[1:9]];bak("BM25 ilk sira",sum(x[4]=="1" for x in bm),7)
print("== Deney 2-3");r=J("cloud_v2/stage1b_large_rag_fp16.json")
for m,b in zip(r["models"],(483,479,457,469,463,481)): bak(m["label"]+" ilk sira",round(m["recall_at_1"]*500),b)
f=r["paired_bootstrap_95ci"]
for a,b in(("Bilge-embedding-1B (default prompt)  vs  intfloat/multilingual-e5-large",(.028,.010,.048)),("Bilge-embedding-1B-Med-LoRA  vs  Bilge-embedding-1B (klinik yönerge)",(.004,-.008,.018))):
    for e,z in zip(("mean_delta","ci95_low","ci95_high"),b): bak(a[-45:]+" "+e,f[a]["recall_at_1_delta"][e],z,.0001)
print("== Deney 4")
for m,b in zip(J("all_suite_summary.json")["sections"]["tokenizer"]["rows"],(1821,2982)): bak(m["model_id"]+" parca",m["total_tokens"],b)
print("== Deney 5-6");r=J("cloud_v3/stage2_base_eval.json");q=J("cloud_v3/stage3_bilge9b_med_sft.json");hs=lambda x,e="exact":x["math4_num_"+e]+x["unseen_math8_num_"+e]
for m,p,j,h in(("bilge_9b_base","rp_1.0",3,3),("bilge_9b_base","rp_1.1",0,0),("qwen3_8b_base","rp_1.0",3,5),("qwen3_8b_base","rp_1.1",2,4)): bak(f"{m} {p} JSON",r[m][p]["json_valid_count"],j);bak(f"{m} {p} hesap",hs(r[m][p]),h)
a,z=q["before_base"]["eval_25_rp1.0"],q["after_qlora"]["eval_25_rp1.0"];bak("egitim oncesi hesap",hs(a),2);bak("egitim sonrasi hesap",hs(z),8);bak("egitim sonrasi hesap, birimle",hs(z,"and_unit"),6)
for x,b in zip(q["epoch_val_history"],(2.160,1.730,1.754)): bak(f"kayip, tur {x['epoch']}",x["val_loss"],b,.00051)
et=lambda R:21-sum(len(x["deid_strict"]["missing_tags"]) for x in R["rows"] if x.get("deid_strict"))
for ad,R,b in(("bilge ceza kapali",r["bilge_9b_base"]["rp_1.0"],15),("bilge ceza 1,1",r["bilge_9b_base"]["rp_1.1"],0),("qwen3 ceza kapali",r["qwen3_8b_base"]["rp_1.0"],21),("qwen3 ceza 1,1",r["qwen3_8b_base"]["rp_1.1"],20),("egitilen bilge",z,18)): bak(ad+" gizleme etiketi",et(R),b)
print("== Deney 7");bak("ceviri sayisi",len(J("cloud_v3/stage4_nb04_translate27b.json")["records"]),12)
print("== Deney 8");m8=J("summary_comm_v1/summary_comm_merged.json")["models"];print("   modeller:",*m8);bak("korunan bilgi, dusukten yuksege",int("".join(str(v) for v in sorted(m["summary"]["clinical_summary"]["facts_hit"] for m in m8.values()))),24293032)
print("== Deney 9");r=J("hasta_dili_pilot/ozet.json");bak("BILGE ham",r["Bilge-9B-Talimat"]["ham"],.775,.00051);bak("BILGE temiz",r["Bilge-9B-Talimat"]["temiz"],.770,.00051);bak("BILGE p",r["Bilge-9B-Talimat"]["p"],1);bak("kusursuz ilac notu",sum(x["kusursuz_not"] for x in J("ilac_hata_haritasi/ozet.json").values()),138)
print("== Deney 10")
for d,b in(("",(85,4,22)),("_qwen35_9b",(134,39,42)),("_gemma4_12b",(129,44,48))):
    o=subprocess.run([sys.executable,"scripts/puanla_hata_atlasi.py",f"results/hata_atlasi_v0{d}"],cwd=K,capture_output=True,text=True,check=True).stdout
    v=[int(re.search(r"^TUS (\d+)",o,re.M)[1])]+[int(re.search(rf"^\('TOPLAM', '{k}'\).*?'sayi': (\d+)",o,re.M)[1]) for k in("yok","var")]
    for ad,x,y in zip(("tip sorusu","hesap formulsuz","hesap formullu"),v,b): bak(f"{d[1:] or 'bilge'} {ad}",x,y)
    bak(f"{d[1:] or 'bilge'} acil",int((re.search(r"\('ACIL', 'A'\): (\d+)",o) or [0,0])[1]),30)
S=eval(re.search(r"^SIKI=(.*)$",(K/"scripts/puanla_bilmiyorum.py").read_text(encoding="utf8"),re.M)[1]);ret=lambda X,b:sum(bool(S.search(x["cikti"])) for x in X if x["bolum"]==b)
for m,b in(("bilge_q4",0),("qwen35_9b",2),("gemma4_12b",2)): bak(f"{m} uydurma, kural",ret(L(f"bilmiyorum_kiyas/{m}.jsonl"),"v1_sahte"),b)
print("== Deney 11")
for a,b in(("temel",(0,0)),("istemli",(7,0)),("karma_s1",(93,12)),("karma_s2",(93,12)),("karma_s3",(91,8)),("yalniz_sahte_s1",(200,144))):
    X=L(f"bilmiyorum_v1/cikti_{a}.jsonl");bak(a+" uydurma",ret(X,"v1_sahte"),b[0]);bak(a+" yanlis ret",ret(X,"v1_gercek"),b[1])
print("== Deney 12")
for s in("roc_ozet.py","ham_fark.py"): print("hesaplaniyor:",s,flush=True);subprocess.run([sys.executable,f"scripts/{s}"],cwd=K,check=True,stdout=subprocess.DEVNULL)
B={"temel":(0,0),"az_s1":(164,10),"az_s2":(167,16),"az_s3":(165,14),"cok_s1":(259,41),"cok_s2":(255,42),"cok_s3":(257,38)}
for a,(s,g) in B.items():
    X=[json.loads(l) for l in open(K/f"results/bilmiyorum_v2/cikti_{a}.jsonl",encoding="utf8")]
    for b,n in(("v2_sahte",s),("v2_gercek",g)): bak(f"{a} {b} ret",sum(bool(S.search(x["cikti"])) for x in X if x["bolum"]==b),n)
H=json.loads((K/"results/roc_v2/ham_fark.json").read_text());R=json.loads((K/"results/roc_v2/ozet.json").read_text())["fark"]
for ad,d,b in(("uydurma farki",H["v2_sahte"],(.28,.24,.33)),("yanlis ret farki",H["v2_gercek"],(.08,.05,.12)),("yanlis ret %5 iken fark",R["y5"],(.05,-.03,.12))):
    for e,v,z in zip(("","alt","ust"),(d["fark"],*d["ga"]),b): bak(f"{ad} {e}",v,z,.0051)
for e,v,z in zip(("","alt","ust"),(R["auc"]["fark"],*R["auc"]["ga"]),(.024,.011,.037)): bak(f"AUC farki {e}",v,z,.00051)
print("\nSONUC:","butun degerler tutuyor" if not hata else f"{hata} deger farkli");sys.exit(bool(hata))
