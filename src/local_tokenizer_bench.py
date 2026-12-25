"""0 CU Yerel Mac CPU Tokenizer Karşılaştırma Aracı.

BİLGE-9B-base'in 144K Türkçe tokenizer'ını diğer açık modellerle (örn. Qwen3-8B,
Qwen2.5-7B-Instruct, Gemma-2-9B) aynı Türkçe klinik metinler üzerinde kıyaslar.

Kullanım:
  python3 src/local_tokenizer_bench.py
  python3 src/local_tokenizer_bench.py --models BILGEM-AI/Bilge-9B-base Qwen/Qwen3-8B
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_MODELS = [
    "BILGEM-AI/Bilge-9B-base",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen2.5-7B-Instruct",
]

MORPHOLOGY_PROBES = [
    "HbA1c'nin",
    "Ankara'da",
    "2026'da",
    "mg/kg'lık",
    "hipertansiyonun",
    "değerlendirilmelidir",
    "amoksisilin-klavulanat",
]


def load_turkish_texts(data_dir: Path) -> List[str]:
    """sample_tr_clinical.jsonl ve sample_tr_rag.json içindeki metinleri toplar."""
    texts: List[str] = []
    clinical_path = data_dir / "sample_tr_clinical.jsonl"
    if clinical_path.exists():
        with clinical_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("input"):
                    texts.append(str(row["input"]))
                if row.get("reference") and row.get("task") != "structuring":
                    texts.append(str(row["reference"]))

    rag_path = data_dir / "sample_tr_rag.json"
    if rag_path.exists():
        rag = json.loads(rag_path.read_text(encoding="utf-8"))
        for doc in rag.get("corpus", []):
            texts.append(f"{doc.get('title', '')}. {doc.get('text', '')}".strip())
        for q in rag.get("queries", []):
            texts.append(str(q.get("query", "")))

    return [t for t in texts if t]


def benchmark_model(
    model_id: str, texts: List[str], token: Optional[str]
) -> Tuple[Optional[Dict[str, object]], Optional[Dict[str, List[str]]], Optional[str]]:
    """Tek model tokenizer'ı için verimlilik ve morfoloji parçalama özeti döndürür."""
    try:
        from transformers import AutoTokenizer  # type: ignore
    except ImportError:
        raise SystemExit(
            "transformers kurulu değil. Yerel analiz için önce şunu çalıştır:\n"
            "  pip install -r /Users/fat/Developer/bilge-med-lab/requirements-local.txt"
        )

    try:
        tok = AutoTokenizer.from_pretrained(model_id, token=token, trust_remote_code=False)
    except Exception as exc:
        err_msg = str(exc)
        if "401" in err_msg or "403" in err_msg or "gated" in err_msg.lower():
            return (
                None,
                None,
                f"Gated erişim gerekli ({model_id}). Lisansı onaylayıp --token veya HF_TOKEN ver.",
            )
        return None, None, f"Yüklenemedi ({model_id}): {err_msg}"

    total_tokens = 0
    total_words = 0
    total_chars = 0
    for text in texts:
        ids = tok.encode(text, add_special_tokens=False)
        total_tokens += len(ids)
        total_words += len(text.split())
        total_chars += len(text)

    probe_map: Dict[str, List[str]] = {}
    for word in MORPHOLOGY_PROBES:
        pieces = tok.tokenize(word)
        probe_map[word] = pieces

    stats: Dict[str, object] = {
        "model_id": model_id,
        "vocab_size": len(tok),
        "n_texts": len(texts),
        "total_words": total_words,
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "tokens_per_word": round(total_tokens / max(total_words, 1), 3),
        "tokens_per_100_chars": round(total_tokens * 100 / max(total_chars, 1), 3),
    }
    return stats, probe_map, None


def to_markdown_table(rows: List[Dict[str, object]]) -> str:
    if not rows:
        return "_Hiçbir model başarıyla ölçülemedi._\n"
    header = (
        "| Model | Sözlük | Toplam Token | Token / Kelime | Token / 100 Karakter |\n"
        "|---|---:|---:|---:|---:|\n"
    )
    body = "".join(
        f"| `{r['model_id']}` | {r['vocab_size']} | {r['total_tokens']} | "
        f"**{r['tokens_per_word']}** | {r['tokens_per_100_chars']} |\n"
        for r in rows
    )
    return header + body


def main() -> None:
    parser = argparse.ArgumentParser(description="Türkçe klinik tokenizer karşılaştırması (CPU)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Karşılaştırılacak Hugging Face model ID listesi",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=os.environ.get("HF_TOKEN"),
        help="Gated modeller (örn. Bilge-9B-base) için Hugging Face token",
    )
    args = parser.parse_args()

    texts = load_turkish_texts(args.data_dir)
    if not texts:
        raise SystemExit(f"Metin bulunamadı: {args.data_dir}")

    rows: List[Dict[str, object]] = []
    probes: Dict[str, Dict[str, List[str]]] = {}
    warnings: List[str] = []

    for model_id in args.models:
        print(f"→ Test ediliyor: {model_id}")
        stat, probe_map, err = benchmark_model(model_id, texts, args.token)
        if err:
            print(f"  [ATLANDI] {err}")
            warnings.append(err)
            continue
        assert stat is not None and probe_map is not None
        rows.append(stat)
        probes[model_id] = probe_map

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "tokenizer_benchmark.csv"
    md_path = args.out_dir / "tokenizer_benchmark.md"

    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    md_lines = [
        "# Türkçe Klinik Tokenizer Benchmark (0 CU Yerel CPU)",
        "",
        f"Toplam test metni: **{len(texts)}**",
        "",
        to_markdown_table(rows),
    ]
    if probes:
        md_lines.extend(["## Türkçe Morfoloji / Kesme İşareti Parçalama", ""])
        for model_id, pmap in probes.items():
            md_lines.append(f"### `{model_id}`")
            for word, pieces in pmap.items():
                md_lines.append(f"- `{word}` ({len(pieces)}): `{pieces}`")
            md_lines.append("")

    if warnings:
        md_lines.extend(["## Uyarılar", ""] + [f"- {w}" for w in warnings] + [""])

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nKaydedildi:\n  CSV: {csv_path}\n  MD : {md_path}")
    print("\n" + to_markdown_table(rows))


if __name__ == "__main__":
    main()
