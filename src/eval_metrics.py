"""0 CU Yerel Değerlendirme Metrikleri (Retrieval, Kimliksizleştirme, Uyum).

Saf Python standart kütüphanesi ile çalışır (harici paket gerektirmez).
Psikometri + Tıp Bilişimi B1/B4 deneyleri için:
  - Retrieval: Recall@1, Recall@3, MRR
  - De-identification (KVKK): Precision, Recall, F1 + missed_pii listesi
  - Değerlendiriciler arası uyum: Cohen's kappa ve Krippendorff's alpha (nominal)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def evaluate_retrieval(
    predictions: Dict[str, Sequence[str]],
    ground_truth: Dict[str, Iterable[str]],
) -> Dict[str, float]:
    """Her sorgu için sıralı belge ID tahminleri üzerinden Recall@1, Recall@3, MRR hesaplar."""
    qids = [qid for qid in ground_truth if qid in predictions]
    if not qids:
        raise ValueError("Eşleşen sorgu ID'si bulunamadı.")

    r1_hits = 0.0
    r3_hits = 0.0
    mrr_sum = 0.0

    for qid in qids:
        rel = set(ground_truth[qid])
        ranked = list(predictions[qid])
        if not rel:
            continue

        top1 = set(ranked[:1])
        top3 = set(ranked[:3])
        r1_hits += len(top1 & rel) / len(rel)
        r3_hits += len(top3 & rel) / len(rel)

        rr = 0.0
        for rank, doc_id in enumerate(ranked, start=1):
            if doc_id in rel:
                rr = 1.0 / rank
                break
        mrr_sum += rr

    n = len(qids)
    return {
        "n_queries": float(n),
        "recall_at_1": round(r1_hits / n, 4),
        "recall_at_3": round(r3_hits / n, 4),
        "mrr": round(mrr_sum / n, 4),
    }


def evaluate_deid(
    predicted_texts: Sequence[str],
    gold_entities: Sequence[Sequence[str]],
    removed_false_positives: int = 0,
) -> Dict[str, object]:
    """Kimliksizleştirilmiş metinde sızan PII varlıklarını tespit eder.

    Recall öncelikli değerlendirmedir: kaçırılan tek bir hasta adı/TC KVKK ihlali demektir.
    """
    if len(predicted_texts) != len(gold_entities):
        raise ValueError("predicted_texts ve gold_entities aynı uzunlukta olmalıdır.")

    tp = 0
    fn = 0
    missed_pii: List[Dict[str, object]] = []

    for idx, (pred_text, entities) in enumerate(zip(predicted_texts, gold_entities)):
        pred_lower = pred_text.casefold()
        for ent in entities:
            if ent.casefold() in pred_lower:
                fn += 1
                missed_pii.append({"index": idx, "entity": ent})
            else:
                tp += 1

    fp = max(0, int(removed_false_positives))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "tp_masked": tp,
        "fn_leaked": fn,
        "fp_overmasked": fp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed_pii": missed_pii,
    }


def cohens_kappa(rater1: Sequence[object], rater2: Sequence[object]) -> float:
    """İki bağımsız değerlendirici için Cohen's kappa hesaplar."""
    if len(rater1) != len(rater2) or not rater1:
        raise ValueError("İki değerlendirici listesi eşit ve boş olmayan uzunlukta olmalıdır.")

    n = len(rater1)
    po = sum(1 for a, b in zip(rater1, rater2) if a == b) / n
    c1 = Counter(rater1)
    c2 = Counter(rater2)
    labels = set(c1) | set(c2)
    pe = sum((c1[lbl] / n) * (c2[lbl] / n) for lbl in labels)

    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def krippendorffs_alpha_nominal(
    ratings_matrix: Sequence[Sequence[Optional[object]]],
) -> float:
    """Nominal ölçekte Krippendorff's alpha hesaplar.

    ratings_matrix: satır = madde/vaka, sütun = değerlendirici; eksik değer = None.
    """
    value_counts: Counter = Counter()
    total_pairs = 0.0
    disagree_pairs = 0.0

    for item_ratings in ratings_matrix:
        valid = [v for v in item_ratings if v is not None]
        m = len(valid)
        if m < 2:
            continue
        item_counter = Counter(valid)
        value_counts.update(item_counter)
        # Her madde için gözlenen uyuşmazlık katkısı: sum_{c != k} n_c * n_k / (m - 1)
        item_disagree = sum(c * (m - c) for c in item_counter.values())
        disagree_pairs += item_disagree / (m - 1)
        total_pairs += m

    if total_pairs < 2:
        raise ValueError("Krippendorff's alpha için en az 2 eşleşen kodlama gerekir.")

    d_o = disagree_pairs / total_pairs
    # Beklenen uyuşmazlık: sum_c n_c * (N - n_c) / (N * (N - 1))
    n_total = sum(value_counts.values())
    d_e = sum(c * (n_total - c) for c in value_counts.values()) / (n_total * (n_total - 1))

    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0
    return round(1.0 - (d_o / d_e), 4)


def _run_self_test() -> None:
    # 1. Retrieval testi
    preds = {
        "q1": ["d1", "d2", "d3"],
        "q2": ["d4", "d2", "d5"],
        "q3": ["d7", "d8", "d9"],
    }
    gt = {"q1": ["d1"], "q2": ["d2"], "q3": ["d6"]}
    ret = evaluate_retrieval(preds, gt)
    assert ret["recall_at_1"] == round(1 / 3, 4), ret
    assert ret["recall_at_3"] == round(2 / 3, 4), ret
    assert ret["mrr"] == round((1.0 + 0.5 + 0.0) / 3, 4), ret

    # 2. De-id testi
    masked = [
        "Hasta [HASTA_ADI] TC [TC_NO] ile başvurdu.",
        "Hasta Ayşe Demir [TARIH] tarihinde geldi.",
    ]
    gold = [["Ahmet Yılmaz", "12345678902"], ["Ayşe Demir", "22.04.2026"]]
    deid = evaluate_deid(masked, gold, removed_false_positives=0)
    assert deid["tp_masked"] == 3 and deid["fn_leaked"] == 1, deid
    assert deid["recall"] == 0.75 and deid["precision"] == 1.0, deid
    assert len(deid["missed_pii"]) == 1 and deid["missed_pii"][0]["entity"] == "Ayşe Demir"

    # 3. Cohen's kappa testi
    r1 = ["uygun", "halusinasyon", "eksiltme", "uygun", "uygun", "eksiltme"]
    r2 = ["uygun", "halusinasyon", "uygun", "uygun", "uygun", "eksiltme"]
    kappa = cohens_kappa(r1, r2)
    assert 0.65 < kappa < 0.80, kappa

    # 4. Krippendorff's alpha (nominal) testi
    perfect = [["A", "A"], ["B", "B"], ["C", "C", None], ["A", "A"]]
    assert krippendorffs_alpha_nominal(perfect) == 1.0
    mixed = [
        ["uygun", "uygun", "uygun"],
        ["halusinasyon", "halusinasyon", "eksiltme"],
        ["eksiltme", "eksiltme", "eksiltme"],
        ["uygun", "eksiltme", "uygun"],
    ]
    alpha = krippendorffs_alpha_nominal(mixed)
    assert 0.50 < alpha < 0.80, alpha

    print("SELF-TEST PASS")
    print(json.dumps({"retrieval": ret, "deid": deid, "kappa": kappa, "alpha": alpha}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Tıp bilişimi & psikometri değerlendirme metrikleri")
    parser.add_argument("--self-test", action="store_true", help="Yerleşik birim testlerini çalıştır")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
