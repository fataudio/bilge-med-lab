import json,re,numpy as np,pathlib
from math import comb
r=lambda p:[json.loads(l) for l in open(p)]
S=eval(re.search(r"^SIKI=(.*)$",open('scripts/puanla_bilmiyorum.py').read(),re.M)[1])
T=r('data/bilmiyorum_v2/test.jsonl');V={x['id']:x.get('varlik') for x in T}
N=[a for a in('az_s1','az_s2','az_s3','cok_s1','cok_s2','cok_s3') if pathlib.Path(f'results/bilmiyorum_v2/cikti_{a}.jsonl').exists()]
A={a:{x['id']:bool(S.search(x['cikti'])) for x in r(f'results/bilmiyorum_v2/cikti_{a}.jsonl')} for a in N}
A={a:d for a,d in A.items() if len(d)>=1208}
R=np.random.default_rng(0);out={}
for b in('v2_sahte','v2_gercek'):
    I=[x['id'] for x in T if x['bolum']==b];d={}
    for i in I:d.setdefault(V[i],[]).append(np.mean([A[a][i] for a in A if a[0]=='c'])-np.mean([A[a][i] for a in A if a[0]=='a']))
    K=list(d.values());s=np.array([sum(k) for k in K]);n=np.array([len(k) for k in K]);J=R.integers(0,len(K),(5000,len(K)));v=s[J].sum(1)/n[J].sum(1)
    out[b]=dict(fark=s.sum()/n.sum(),ga=list(np.percentile(v,[2.5,97.5])),mc={})
    for k in('s1','s2','s3'):
        if 'cok_'+k in A and 'az_'+k in A:
            x=sum(A['cok_'+k][i] and not A['az_'+k][i] for i in I);y=sum(A['az_'+k][i] and not A['cok_'+k][i] for i in I);m=x+y
            out[b]['mc'][k]=[x,y,min(1,2*sum(comb(m,j) for j in range(min(x,y)+1))/2**m)]
print(json.dumps(out,indent=0));json.dump(out,open('results/roc_v2/ham_fark.json','w'))
