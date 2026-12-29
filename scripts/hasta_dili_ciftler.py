"""Hasta sorularinin ham ve temizlenmis hallerini eslestirir -> pairs.parquet.
kullanim: hasta_dili_ciftler.py <veri_klasoru> <cikti_klasoru>   (veri: huggingface.co/datasets/kayrab/patient-doctor-qa-tr-164482)"""
import pandas as pd,sys,re
from difflib import SequenceMatcher as SM
R,CIKTI=sys.argv[1:3]  # pd164 klasoru, cikti klasoru
o=pd.read_csv(R+'/test_original.csv');c=pd.read_csv(R+'/test_cleaned.csv')
print(len(o),len(c)); o2=o.drop_duplicates(); print('orj benzersiz',len(o2), 'uzmanlik',o.doctor_speciality.nunique())
def n(s): return re.sub(r'\W+',' ',str(s).replace('İ','i').replace('I','ı').lower()).strip()
def sim(a,b):
    a,b=set(w[:4] for w in n(a).split()),set(w[:4] for w in n(b).split()); return len(a&b)/max(1,min(len(a),len(b)))
# sirali hizalama: kucuk pencere icinde ayni brans + en yuksek benzerlik
i=0;pairs=[];O=o2.reset_index(drop=True)
for j,r in c.iterrows():
    best=(0,None)
    for k in range(i,min(i+15,len(O))):
        if O.doctor_speciality[k]!=r.doctor_speciality: continue
        s=(sim(O.question_content[k],r.question_content)+sim(O.question_answer[k],r.question_answer))/2
        if s>best[0]: best=(s,k)
        if s>.8: break
    if best[0]>=.5: pairs.append((best[1],j,best[0])); i=best[1]+1
print('eslesen',len(pairs),'ort benzerlik',sum(p[2] for p in pairs)/max(1,len(pairs)))
P=pd.DataFrame([dict(oi=a,ci=b,sim=s,brans=c.doctor_speciality[b],ham=O.question_content[a],temiz=c.question_content[b]) for a,b,s in pairs])
P['deg']=[1-SM(None,str(h),str(t),autojunk=False).ratio() for h,t in zip(P.ham,P.temiz)]
P.to_parquet(CIKTI+"/pairs.parquet"); print(P.deg.describe()); print(P.brans.value_counts().head(45).to_string())
for _,r in P.sample(4,random_state=3).iterrows(): print('\n',r.brans,round(r.sim,2),'\nHAM:',r.ham[:350],'\nTMZ:',r.temiz[:350])
