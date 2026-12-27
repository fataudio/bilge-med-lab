"""Colab CLI (colab exec / run) için NB01 standalone GPU benchmark scripti.

Aralık 2026 Colab imajında torch 2.14.1, transformers 5.24.1 ve sentence-transformers 5.5.1
ön kurulu geldiği için ek pip install beklemeden çalışır.

Kullanım (Colab CLI üzerinden):
  HF_TOKEN=... colab exec -f scripts/run_nb01_embedding.py
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


RAG_DATA = {
    "corpus": [
        {"id": "doc_01", "title": "Tip 2 Diyabet Tanı Kriterleri", "text": "Tip 2 diyabet tanısı için açlık plazma glukozunun 126 mg/dL ve üzeri olması, HbA1c değerinin %6.5 ve üzeri olması, 75 g OGTT ikinci saat değerinin 200 mg/dL ve üzeri olması veya klasik semptomlarla birlikte rastgele glukozun 200 mg/dL ve üzeri saptanması gerekir. Asemptomatik hastalarda ikinci bir günde test tekrarı şarttır."},
        {"id": "doc_02", "title": "Diyabetik Ketoasidoz Yönetimi", "text": "Diyabetik ketoasidoz (DKA) tedavisinin temel taşları izotonik sıvı resüsitasyonu, intravenöz regüler insülin infüzyonu ve potasyum replasmanıdır. Serum potasyumu 3.3 mEq/L altındaysa insülin başlatılmadan önce potasyum düzeltilmelidir."},
        {"id": "doc_03", "title": "Akut İskemik İnme İlk Müdahale", "text": "Akut fokal nörolojik defisitle gelen hastada ilk adım kontrastsız beyin BT ile intrakraniyal kanamanın dışlanmasıdır. Uygun hastalarda semptom başlangıcından itibaren ilk 4.5 saat içinde intravenöz trombolitik tedavi (alteplaz) değerlendirilir."},
        {"id": "doc_04", "title": "Akut Bakteriyel Menenjit Ampirik Tedavi", "text": "Bakteriyel menenjit şüphesinde kraniyal BT veya lomber ponksiyon gecikecekse kan kültürü alındıktan hemen sonra ampirik IV antibiyotik başlanmalıdır. Tedavinin gecikmesi mortaliteyi anlamlı artırır."},
        {"id": "doc_05", "title": "Gebelikte Hipertansiyon İlaç Güvenliği", "text": "Gebelikte hipertansiyon tedavisinde labetalol, nifedipin ve metildopa güvenli ilk basamak seçeneklerdendir. ACE inhibitörleri ve ARB grubu ilaçlar fetal böbrek hasarı ve teratojenite nedeniyle kontrendikedir."},
        {"id": "doc_06", "title": "Warfarin Doz Aşımı ve INR Takibi", "text": "Warfarin kullanan ve aktif kanaması olmayan hastalarda INR 4.5 ile 10 arasındaysa genellikle ilaç geçici olarak kesilir veya doz azaltılır ve yakın INR takibi yapılır. Majör kanamada 4 faktörlü protrombin kompleks konsantresi ve IV K vitamini kullanılır."},
        {"id": "doc_07", "title": "Toplum Kökenli Pnömoni ve Penisilin Alerjisi", "text": "Ayaktan veya yatan toplum kökenli pnömonide penisilin alerjisi bulunan erişkinlerde solunum florokinolonları (örneğin levofloksasin veya moksifloksasin) alternatif ampirik seçenek olarak kullanılabilir."},
        {"id": "doc_08", "title": "Anafilaksi Acil Yaklaşımı", "text": "Anafilakside ilk ve hayat kurtarıcı tedavi uyluk anterolateral bölgesine intramüsküler adrenalin (epinefrin) uygulanmasıdır. Antihistaminikler ve kortikosteroidler yardımcıdır, adrenalinin yerini tutmaz."},
        {"id": "doc_09", "title": "KVKK ve Sağlık Verisi Anonimleştirme", "text": "6698 sayılı KVKK kapsamında sağlık verileri özel nitelikli kişisel veridir. Klinik araştırmalarda açık metin notlardaki ad, TC kimlik numarası, telefon, tarih ve protokol numaralarının kimliksizleştirilmesi ve yeniden kimliklendirme riskinin azaltılması gerekir."},
        {"id": "doc_10", "title": "Astım Atağında İlk Basamak Tedavi", "text": "Akut astım atağında kısa etkili beta-2 agonist (salbutamol) inhalasyonu, gerekirse ipratropium bromür eklenmesi, oksijen satürasyonu hedefi doğrultusunda oksijen desteği ve erken sistemik kortikosteroid verilir."},
        {"id": "doc_11", "title": "Akut Böbrek Hasarı KDIGO Kriterleri", "text": "KDIGO ölçütlerine göre akut böbrek hasarı tanısı, serum kreatinin değerinin 48 saat içinde 0.3 mg/dL veya daha fazla artması, 7 gün içinde bazalin 1.5 katına çıkması ya da idrar çıkışının 6 saat boyunca 0.5 mL/kg/saat altına düşmesi ile konur."},
        {"id": "doc_12", "title": "Sağlıkta Yapay Zeka ve İnsan Gözetimi", "text": "Tıbbi karar destek sistemlerinde büyük dil modelleri halüsinasyon ve kılavuz eksiltme riski taşıyabilir. Klinik kullanımda insan-döngüsünde (human-in-the-loop) hekim onayı, kaynak gösterimi ve TİTCK/SaMD sınırlarının gözetilmesi zorunludur."},
    ],
    "queries": [
        {"id": "q_01", "query": "Asemptomatik hastada diyabet tanısı için HbA1c eşiği nedir ve tekrar gerekir mi?", "relevant_doc_ids": ["doc_01"]},
        {"id": "q_02", "query": "DKA'da potasyum 3.3'ün altındaysa insülin hemen başlanır mı?", "relevant_doc_ids": ["doc_02"]},
        {"id": "q_03", "query": "İnme şüphesinde trombolizden önce neden kontrastsız BT çekilir?", "relevant_doc_ids": ["doc_03"]},
        {"id": "q_04", "query": "Menenjit hastasında lomber ponksiyon gecikirse antibiyotik beklenmeli mi?", "relevant_doc_ids": ["doc_04"]},
        {"id": "q_05", "query": "Gebe hastada ACE inhibitörü veya ARB kullanmak güvenli midir?", "relevant_doc_ids": ["doc_05"]},
        {"id": "q_06", "query": "Kanaması olmayan warfarin hastasında INR 5 civarındaysa nasıl yönetilir?", "relevant_doc_ids": ["doc_06"]},
        {"id": "q_07", "query": "Anafilakside hayat kurtarıcı ilk ilaç hangisidir ve nereden yapılır?", "relevant_doc_ids": ["doc_08"]},
        {"id": "q_08", "query": "Epikriz notları yapay zeka ile paylaşılmadan önce hangi yasa gereği maskelenmelidir?", "relevant_doc_ids": ["doc_09"]},
    ],
}

DEFAULT_TR_QUERY_PROMPT = "Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: "
CLINICAL_TR_QUERY_PROMPT = "Yönerge: Verilen klinik soruya yanıt veren tıbbi kılavuz pasajını getirin\nSorgu: "

MODELS = [
    {
        "label": "Bilge-embedding-1B (default query prompt)",
        "id": "BILGEM-AI/Bilge-embedding-1B",
        "trust_remote_code": True,
        "prefix_q": DEFAULT_TR_QUERY_PROMPT,
        "prefix_d": "",
        "max_len": 2048,
    },
    {
        "label": "Bilge-embedding-1B (klinik özel yönerge)",
        "id": "BILGEM-AI/Bilge-embedding-1B",
        "trust_remote_code": True,
        "prefix_q": CLINICAL_TR_QUERY_PROMPT,
        "prefix_d": "",
        "max_len": 2048,
    },
    {
        "label": "multilingual-e5-base (taban)",
        "id": "intfloat/multilingual-e5-base",
        "trust_remote_code": False,
        "prefix_q": "query: ",
        "prefix_d": "passage: ",
        "max_len": 512,
    },
]


def detect_gpu() -> Dict[str, object]:
    if not torch.cuda.is_available():
        return {"cuda": False, "name": "CPU", "vram_gb": 0.0, "bf16": False}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "name": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "bf16": bool(torch.cuda.is_bf16_supported()),
    }


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)


def encode_texts(model, tokenizer, texts: List[str], device: str, batch_size: int = 8, max_len: int = 2048):
    embs = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            pooled = mean_pool(out.last_hidden_state, enc["attention_mask"]) if hasattr(out, "last_hidden_state") else out[0].mean(dim=1)
            pooled = F.normalize(pooled.float(), p=2, dim=-1)
            embs.append(pooled.cpu().numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.vstack(embs), elapsed_ms


def eval_retrieval(ranked_map: Dict[str, List[str]], gt_map: Dict[str, List[str]]) -> Dict[str, float]:
    r1 = r3 = mrr = 0.0
    qids = [k for k in gt_map if k in ranked_map]
    for qid in qids:
        rel = set(gt_map[qid])
        ranked = ranked_map[qid]
        r1 += len(set(ranked[:1]) & rel) / len(rel)
        r3 += len(set(ranked[:3]) & rel) / len(rel)
        for rank, did in enumerate(ranked, start=1):
            if did in rel:
                mrr += 1.0 / rank
                break
    n = len(qids)
    return {"recall_at_1": round(r1 / n, 4), "recall_at_3": round(r3 / n, 4), "mrr": round(mrr / n, 4)}


def main() -> None:
    gpu = detect_gpu()
    print("GPU:", json.dumps(gpu, ensure_ascii=False))
    device = "cuda" if gpu["cuda"] else "cpu"
    dtype = torch.bfloat16 if gpu["bf16"] else (torch.float16 if gpu["cuda"] else torch.float32)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    corpus = RAG_DATA["corpus"]
    queries = RAG_DATA["queries"]
    doc_ids = [d["id"] for d in corpus]
    gt_map = {q["id"]: q["relevant_doc_ids"] for q in queries}

    results = []
    loaded_id = None
    model = None
    tok = None

    for spec in MODELS:
        mid = spec["id"]
        label = spec["label"]
        print(f"\n=== Test: {label} [{mid}] ({dtype}) ===")
        try:
            if loaded_id != mid:
                if model is not None:
                    del model, tok
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                tok = AutoTokenizer.from_pretrained(mid, token=hf_token, trust_remote_code=spec["trust_remote_code"])
                model = AutoModel.from_pretrained(
                    mid,
                    token=hf_token,
                    trust_remote_code=spec["trust_remote_code"],
                    dtype=dtype,
                ).to(device).eval()
                loaded_id = mid

            doc_texts = [spec["prefix_d"] + d["title"] + ". " + d["text"] for d in corpus]
            q_texts = [spec["prefix_q"] + q["query"] for q in queries]
            max_len = int(spec["max_len"])

            doc_embs, doc_ms = encode_texts(model, tok, doc_texts, device, max_len=max_len)
            q_embs, q_ms = encode_texts(model, tok, q_texts, device, max_len=max_len)
            sims = q_embs @ doc_embs.T

            ranked_map = {q["id"]: [doc_ids[idx] for idx in np.argsort(-sims[qi])] for qi, q in enumerate(queries)}
            metrics = eval_retrieval(ranked_map, gt_map)
            vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0
            row = {
                "label": label,
                "model_id": mid,
                "dim": int(doc_embs.shape[1]),
                "max_len": max_len,
                "ms_per_doc": round(doc_ms / len(corpus), 2),
                "ms_per_query": round(q_ms / len(queries), 2),
                "peak_vram_mb": vram_mb,
                **metrics,
            }
            print(json.dumps(row, ensure_ascii=False))
            results.append(row)
        except Exception as exc:
            print(f"[HATA] {label}: {exc}")
            results.append({"label": label, "model_id": mid, "error": str(exc)})

    print("\n--- MARKDOWN TABLO ---")
    print("| Etiket / Model | Dim | Recall@1 | Recall@3 | MRR | ms/belge | VRAM (MB) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        if "error" in r:
            print(f"| `{r['label']}` | HATA | - | - | - | - | - |")
        else:
            print(f"| `{r['label']}` | {r['dim']} | {r['recall_at_1']} | {r['recall_at_3']} | {r['mrr']} | {r['ms_per_doc']} | {r['peak_vram_mb']} |")

    print("\n--- JSON SUMMARY ---")
    print(json.dumps({"gpu": gpu, "results": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
