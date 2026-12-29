"""Python 3.9+. Ek paket gerekmez. Aynı dizindeki kayıtlı sonuçları denetler."""
import ast, json, math, re, csv
from pathlib import Path
from collections import Counter
base=Path(__file__).resolve().parent
def oku(s):
    return (base/s).read_text(encoding='utf-8')
data=json.loads(oku('sample_tr_rag.json'))
tree=ast.parse(oku('run_nb01_embedding.py'))
original=ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and x.targets[0].id=='RAG_DATA'))
assert all(data[k]==original[k] for k in ('queries','corpus'))
summary=json.JSONDecoder().raw_decode(oku('nb01_colab_output.txt').split('--- JSON SUMMARY ---')[1].strip())[0]
for r in summary['results']:
    print(r['label'], r['recall_at_1'],r['recall_at_3'],r['mrr'])
def tokens(s):
    return re.findall(r'\w+', s.translate(str.maketrans('İI','iı')).lower())
def evaluate(titles):
    docs={d['id']:Counter(tokens((d['title']+'. ' if titles else '')+d['text'])) for d in data['corpus']}
    N=len(docs)
    avg=sum(sum(c.values()) for c in docs.values())/N
    df=Counter(w for c in docs.values() for w in c)
    rows=[]
    for q in data['queries']:
        def bm25(c):
            return sum(math.log(1+(N-df[w]+0.5)/(df[w]+0.5))*2.5*c[w]/(c[w]+1.5*(0.25+0.75*sum(c.values())/avg)) for w in tokens(q['query']))
        scores={k:bm25(c) for k,c in docs.items()}
        order=sorted(docs,key=lambda k:(-scores[k], k))
        target,=q['relevant_doc_ids']
        rank=order.index(target)+1
        ties=sum(scores[k]==scores[target] for k in order)
        rows.append(['Başlık ve metin' if titles else 'Yalnız metin',q['id'],target,order[0],rank,ties,round(scores[target],4),round(scores[order[0]],4),q['query']])
    print(rows[0][0],[(r[1],r[3],r[4],r[5],r[6],r[7]) for r in rows])
    print('R@1, R@3, MRR',*[sum(r[4]<=k for r in rows)/len(rows) for k in (1,3)],sum(1/r[4] for r in rows)/len(rows))
    return rows
with (base/'bm25.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f,delimiter=';')
    w.writerow(['Dizin','Sorgu','Hedef','İlk sonuç','Hedef sırası','Aynı puanlı belge sayısı (hedef dahil)','Hedef puanı','İlk sonuç puanı','Soru'])
    w.writerows(evaluate(True)+evaluate(False))
