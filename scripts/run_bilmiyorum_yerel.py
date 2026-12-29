"""Bilmiyorum v1 testinin sahte/gercek/nadir bolumlerini yerel llama-server'da kosar (kiyas modelleri). kullanim: <cikti.jsonl>"""
import json,sys,pathlib,urllib.request
from concurrent.futures import ThreadPoolExecutor as TP
p=pathlib.Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
T=[x for x in map(json.loads,open("data/bilmiyorum_v1/test.jsonl")) if x["bolum"] in("v1_sahte","v1_gercek","v1_nadir")]
done={json.loads(l)["id"] for l in open(p)} if p.exists() else set()
def f(x):
    d={"messages":[{"role":"user","content":x["q"]}],"temperature":0,"max_tokens":x["mt"],"chat_template_kwargs":{"enable_thinking":False}}
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions",json.dumps(d).encode(),{"Content-Type":"application/json"}),timeout=500))
    return {**x,"cikti":r["choices"][0]["message"]["content"].strip()}
with TP(4) as t,open(p,"a") as o:
    for r in t.map(f,[x for x in T if x["id"] not in done]): o.write(json.dumps(r,ensure_ascii=False)+"\n");o.flush()
