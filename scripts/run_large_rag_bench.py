"""Buyuk olcekli Turkce Tibbi RAG benchmark + Bilge-embedding-1B Contrastive LoRA.

Veri seti: turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1 (Apache-2.0, acik).
  - Test splitinden tekillestirilmis tum temiz pasajlar (~3.5K-4.1K) = corpus
  - Deterministik 500 sorgu (seed=42) = held-out sorgu seti
  - 5 sifir-atis (zero-shot) karsilastirma + Bilge-embedding-1B-Med-LoRA (train 3K cift)
  - Paired bootstrap %95 guven araliklari (2000 tekrar)
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_packages(pkgs: List[str]) -> None:
    for p in pkgs:
        try:
            importlib.import_module(p)
        except ImportError:
            log(f"[setup] {p} kuruluyor...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", p])


def detect_gpu() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False, "name": "CPU", "vram_gb": 0.0, "bf16": False}
    p = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "name": p.name,
        "vram_gb": round(p.total_memory / (1024**3), 2),
        "bf16": bool(torch.cuda.is_bf16_supported()),
    }


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().casefold())


def pool_hidden(last_hidden: torch.Tensor, attn_mask: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "cls":
        return last_hidden[:, 0]
    mask = attn_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)


def encode_texts(
    model,
    tok,
    texts: List[str],
    device: str,
    pool_mode: str = "mean",
    batch_size: int = 32,
    max_len: int = 512,
) -> Tuple[np.ndarray, float]:
    embs: List[np.ndarray] = []
    # 1 kisa warmup adimi olmadan saf sure olcumu icin ilk batch ayri degil toplam sure kaydedilir
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            pooled = pool_hidden(hidden, enc["attention_mask"], pool_mode)
            pooled = F.normalize(pooled.float(), p=2, dim=-1)
            embs.append(pooled.cpu().numpy())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.vstack(embs).astype(np.float32), elapsed_ms


def compute_metrics(
    q_emb: np.ndarray,
    d_emb: np.ndarray,
    gt_indices: List[int],
) -> Dict[str, Any]:
    # Exact cosine similarity (L2 normalized)
    sim = q_emb @ d_emb.T  # (n_q, n_d)
    n_q = sim.shape[0]
    # Top-10 indices per query
    top10 = np.argpartition(-sim, kth=min(10, sim.shape[1] - 1), axis=1)[:, :10]
    # Sort those top-10
    row_idx = np.arange(n_q)[:, None]
    order = np.argsort(-sim[row_idx, top10], axis=1)
    ranked = top10[row_idx, order]

    r1 = r3 = r5 = r10 = mrr10 = ndcg10 = 0.0
    rr_list: List[float] = []
    r1_list: List[float] = []

    for i, gt in enumerate(gt_indices):
        row = ranked[i]
        hits = np.where(row == gt)[0]
        if len(hits) > 0:
            rank = int(hits[0]) + 1
            rr = 1.0 / rank
            r1_hit = 1.0 if rank == 1 else 0.0
            r1 += r1_hit
            r3 += 1.0 if rank <= 3 else 0.0
            r5 += 1.0 if rank <= 5 else 0.0
            r10 += 1.0
            mrr10 += rr
            ndcg10 += 1.0 / math.log2(rank + 1)
        else:
            rr = 0.0
            r1_hit = 0.0
        rr_list.append(round(rr, 6))
        r1_list.append(r1_hit)

    return {
        "recall_at_1": round(r1 / n_q, 4),
        "recall_at_3": round(r3 / n_q, 4),
        "recall_at_5": round(r5 / n_q, 4),
        "recall_at_10": round(r10 / n_q, 4),
        "mrr_at_10": round(mrr10 / n_q, 4),
        "ndcg_at_10": round(ndcg10 / n_q, 4),
        "rr_list": rr_list,
        "r1_list": r1_list,
    }


def paired_bootstrap_ci(
    a_vals: List[float],
    b_vals: List[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    obs = float(diff.mean())
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided bootstrap p-value under shift
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "mean_delta": round(obs, 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "p_two_sided": round(p_two, 4),
    }


def discover_lora_targets(model: nn.Module) -> List[str]:
    linear_suffixes = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            linear_suffixes.add(leaf)
    log(f"  [LoRA scan] Tespit edilen nn.Linear yaprak isimleri: {sorted(linear_suffixes)}")
    preferred = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if all(p in linear_suffixes for p in preferred):
        return preferred
    # Fallback common transformer projection names
    for group in (["query", "key", "value", "dense"], ["qkv_proj", "o_proj"], ["Wqkv", "out_proj"]):
        present = [g for g in group if g in linear_suffixes]
        if len(present) >= 2:
            return present
    # Last resort: pick up to 4 non-embedding/head linear layers
    filtered = [s for s in sorted(linear_suffixes) if "head" not in s and "embed" not in s and "norm" not in s]
    return filtered[:4]


DEFAULT_TR_PROMPT = "Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: "
CLINICAL_TR_PROMPT = "Yönerge: Verilen klinik soruya yanıt veren tıbbi kılavuz pasajını getirin\nSorgu: "

MODELS = [
    {
        "label": "Bilge-embedding-1B (default prompt)",
        "id": "BILGEM-AI/Bilge-embedding-1B",
        "trust_remote_code": True,
        "pool": "mean",
        "prefix_q": DEFAULT_TR_PROMPT,
        "prefix_d": "",
        "batch_size": 32,
        "max_len": 512,
    },
    {
        "label": "Bilge-embedding-1B (klinik yönerge)",
        "id": "BILGEM-AI/Bilge-embedding-1B",
        "trust_remote_code": True,
        "pool": "mean",
        "prefix_q": CLINICAL_TR_PROMPT,
        "prefix_d": "",
        "batch_size": 32,
        "max_len": 512,
    },
    {
        "label": "BAAI/bge-m3",
        "id": "BAAI/bge-m3",
        "trust_remote_code": False,
        "pool": "cls",
        "prefix_q": "",
        "prefix_d": "",
        "batch_size": 32,
        "max_len": 512,
    },
    {
        "label": "intfloat/multilingual-e5-large",
        "id": "intfloat/multilingual-e5-large",
        "trust_remote_code": False,
        "pool": "mean",
        "prefix_q": "query: ",
        "prefix_d": "passage: ",
        "batch_size": 32,
        "max_len": 512,
    },
    {
        "label": "intfloat/multilingual-e5-base",
        "id": "intfloat/multilingual-e5-base",
        "trust_remote_code": False,
        "pool": "mean",
        "prefix_q": "query: ",
        "prefix_d": "passage: ",
        "batch_size": 64,
        "max_len": 512,
    },
]


def main() -> None:
    t_all = time.perf_counter()
    ensure_packages(["datasets", "peft", "scipy"])
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model

    gpu = detect_gpu()
    log(f"GPU: {json.dumps(gpu, ensure_ascii=False)}")
    device = "cuda" if gpu["cuda"] else "cpu"
    dtype = torch.bfloat16 if gpu["bf16"] else torch.float16
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    log("\n[data] TUSGPT-TR-Medical-Dataset-v1 indiriliyor...")
    ds = load_dataset("turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1")
    test_raw = ds["test"]
    train_raw = ds["train"]

    # Deduplicated held-out test corpus
    seen_out: Dict[str, int] = {}
    corpus: List[str] = []
    valid_pairs: List[Tuple[str, str, int]] = []
    for row in test_raw:
        q = str(row.get("instruction") or "").strip()
        a = str(row.get("output") or "").strip()
        if len(q) < 15 or len(a) < 50:
            continue
        na = norm_text(a)
        if na in seen_out:
            continue
        doc_idx = len(corpus)
        seen_out[na] = doc_idx
        corpus.append(a)
        valid_pairs.append((q, a, doc_idx))

    rng = random.Random(42)
    n_queries = min(500, len(valid_pairs))
    sampled_qa = rng.sample(valid_pairs, n_queries)
    queries = [x[0] for x in sampled_qa]
    gt_indices = [x[2] for x in sampled_qa]
    log(f"[data] Held-out test corpus={len(corpus)} tekil pasaj | queries={len(queries)} (raw test={len(test_raw)})")

    # Strictly disjoint train pairs for Bilge-embedding-1B LoRA
    train_pairs: List[Tuple[str, str]] = []
    seen_train_out = set()
    for row in train_raw:
        q = str(row.get("instruction") or "").strip()
        a = str(row.get("output") or "").strip()
        if len(q) < 15 or len(a) < 50:
            continue
        na = norm_text(a)
        if na in seen_out or na in seen_train_out:
            continue
        seen_train_out.add(na)
        train_pairs.append((q, a))
    rng_tr = random.Random(42)
    n_train_lora = min(3000, len(train_pairs))
    train_lora = rng_tr.sample(train_pairs, n_train_lora)
    log(f"[data] Disjoint train LoRA pairs={len(train_lora)} (havuz={len(train_pairs)})")

    results: List[Dict[str, Any]] = []
    raw_rr: Dict[str, List[float]] = {}
    raw_r1: Dict[str, List[float]] = {}

    loaded_id = None
    model = None
    tok = None
    cached_doc_emb: Dict[Tuple[str, str], Tuple[np.ndarray, float]] = {}

    for spec in MODELS:
        mid = spec["id"]
        label = spec["label"]
        log(f"\n=== Zero-shot: {label} [{mid}] ===")
        try:
            if loaded_id != mid:
                if model is not None:
                    del model, tok
                    clear_gpu()
                t_l = time.perf_counter()
                tok = AutoTokenizer.from_pretrained(mid, token=hf_token, trust_remote_code=spec["trust_remote_code"])
                model = AutoModel.from_pretrained(
                    mid,
                    token=hf_token,
                    trust_remote_code=spec["trust_remote_code"],
                    dtype=dtype,
                ).to(device)
                model.eval()
                loaded_id = mid
                log(f"  [loaded] {round(time.perf_counter() - t_l, 2)} sn")

            doc_key = (mid, spec["prefix_d"])
            if doc_key in cached_doc_emb:
                d_emb, doc_ms = cached_doc_emb[doc_key]
                log("  [cache] Belge embeddingleri yeniden kullanildi.")
            else:
                d_texts = [spec["prefix_d"] + t for t in corpus]
                d_emb, doc_ms = encode_texts(
                    model, tok, d_texts, device, spec["pool"], spec["batch_size"], spec["max_len"]
                )
                cached_doc_emb[doc_key] = (d_emb, doc_ms)

            q_texts = [spec["prefix_q"] + q for q in queries]
            q_emb, q_ms = encode_texts(
                model, tok, q_texts, device, spec["pool"], spec["batch_size"], spec["max_len"]
            )
            met = compute_metrics(q_emb, d_emb, gt_indices)
            peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0
            row_res = {
                "label": label,
                "model_id": mid,
                "dim": int(d_emb.shape[1]),
                "n_corpus": len(corpus),
                "n_queries": len(queries),
                "recall_at_1": met["recall_at_1"],
                "recall_at_3": met["recall_at_3"],
                "recall_at_5": met["recall_at_5"],
                "recall_at_10": met["recall_at_10"],
                "mrr_at_10": met["mrr_at_10"],
                "ndcg_at_10": met["ndcg_at_10"],
                "doc_encode_sec": round(doc_ms / 1000.0, 2),
                "doc_ms_per_item": round(doc_ms / len(corpus), 3),
                "query_encode_sec": round(q_ms / 1000.0, 2),
                "peak_vram_mb": peak_mb,
            }
            results.append(row_res)
            raw_rr[label] = met["rr_list"]
            raw_r1[label] = met["r1_list"]
            log(
                f"  => R@1={row_res['recall_at_1']} | R@5={row_res['recall_at_5']} | "
                f"R@10={row_res['recall_at_10']} | MRR@10={row_res['mrr_at_10']} | "
                f"nDCG@10={row_res['ndcg_at_10']} | {row_res['doc_ms_per_item']} ms/doc | VRAM={peak_mb} MB"
            )
        except Exception as exc:
            log(f"  [ERROR] {label}: {exc}\n{traceback.format_exc()}")
            results.append({"label": label, "model_id": mid, "error": str(exc)})

    if model is not None:
        del model, tok
        clear_gpu()

    # Phase 2: Bilge-embedding-1B Contrastive LoRA fine-tuning
    lora_info: Dict[str, Any] = {}
    log("\n=== Phase 2: Bilge-embedding-1B-Med-LoRA (Contrastive InfoNCE) ===")
    try:
        mid = "BILGEM-AI/Bilge-embedding-1B"
        tok = AutoTokenizer.from_pretrained(mid, token=hf_token, trust_remote_code=True)
        base_model = AutoModel.from_pretrained(
            mid,
            token=hf_token,
            trust_remote_code=True,
            dtype=dtype,
        ).to(device)
        targets = discover_lora_targets(base_model)
        log(f"  [LoRA] Hedef moduller: {targets}")
        if not targets:
            raise RuntimeError("Uygun nn.Linear LoRA hedef modulu bulunamadi!")

        if hasattr(base_model, "gradient_checkpointing_enable"):
            try:
                base_model.gradient_checkpointing_enable()
                if hasattr(base_model, "enable_input_require_grads"):
                    base_model.enable_input_require_grads()
            except Exception as gc_err:
                log(f"  [warn] gradient_checkpointing atlandi: {gc_err}")

        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            target_modules=targets,
        )
        peft_model = get_peft_model(base_model, lora_cfg)
        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in peft_model.parameters())
        log(f"  [LoRA] Egitilebilir: {trainable:,} / {total_p:,} ({100*trainable/total_p:.3f}%)")

        peft_model.train()
        bs = 16 if gpu["vram_gb"] < 20.0 else 32
        max_len_tr = 256
        scale = 20.0
        n_steps = len(train_lora) // bs
        optimizer = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
        warmup = max(1, int(0.1 * n_steps))

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            return max(0.05, 1.0 - (step - warmup) / max(1, n_steps - warmup))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        rng_shuf = random.Random(42)
        rng_shuf.shuffle(train_lora)

        losses: List[float] = []
        t_tr = time.perf_counter()
        for step in range(n_steps):
            batch = train_lora[step * bs : (step + 1) * bs]
            bq = [CLINICAL_TR_PROMPT + x[0] for x in batch]
            bd = [x[1] for x in batch]
            enc_q = tok(bq, padding=True, truncation=True, max_length=max_len_tr, return_tensors="pt").to(device)
            enc_d = tok(bd, padding=True, truncation=True, max_length=max_len_tr, return_tensors="pt").to(device)

            out_q = peft_model(**enc_q)
            out_d = peft_model(**enc_d)
            hq = out_q.last_hidden_state if hasattr(out_q, "last_hidden_state") else out_q[0]
            hd = out_d.last_hidden_state if hasattr(out_d, "last_hidden_state") else out_d[0]
            eq = F.normalize(pool_hidden(hq, enc_q["attention_mask"], "mean").float(), p=2, dim=-1)
            ed = F.normalize(pool_hidden(hd, enc_d["attention_mask"], "mean").float(), p=2, dim=-1)

            logits = (eq @ ed.T) * scale
            labels = torch.arange(eq.size(0), device=device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            lv = float(loss.detach().cpu())
            if math.isnan(lv) or math.isinf(lv):
                raise RuntimeError(f"NaN/Inf loss step={step}")
            losses.append(lv)
            if (step + 1) % 15 == 0 or step == 0 or step == n_steps - 1:
                avg_recent = round(sum(losses[-15:]) / len(losses[-15:]), 4)
                log(f"  [step {step+1}/{n_steps}] loss={lv:.4f} (avg15={avg_recent}) lr={scheduler.get_last_lr()[0]:.2e}")

        train_sec = round(time.perf_counter() - t_tr, 2)
        train_peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0
        lora_info = {
            "target_modules": targets,
            "trainable_params": trainable,
            "total_params": total_p,
            "n_train_pairs": n_steps * bs,
            "batch_size": bs,
            "n_steps": n_steps,
            "first_loss": round(losses[0], 4),
            "last_10_avg_loss": round(sum(losses[-10:]) / len(losses[-10:]), 4),
            "train_sec": train_sec,
            "train_peak_vram_mb": train_peak_mb,
            "loss_history_sampled": [round(losses[i], 4) for i in range(0, len(losses), max(1, len(losses) // 15))],
        }

        # Evaluate adapted model on exact same held-out test set
        peft_model.eval()
        if hasattr(peft_model, "gradient_checkpointing_disable"):
            try:
                peft_model.gradient_checkpointing_disable()
            except Exception:
                pass
        d_emb, doc_ms = encode_texts(peft_model, tok, corpus, device, "mean", 32, 512)
        q_texts = [CLINICAL_TR_PROMPT + q for q in queries]
        q_emb, q_ms = encode_texts(peft_model, tok, q_texts, device, "mean", 32, 512)
        met = compute_metrics(q_emb, d_emb, gt_indices)
        label = "Bilge-embedding-1B-Med-LoRA"
        row_res = {
            "label": label,
            "model_id": "BILGEM-AI/Bilge-embedding-1B + LoRA(r=8)",
            "dim": int(d_emb.shape[1]),
            "n_corpus": len(corpus),
            "n_queries": len(queries),
            "recall_at_1": met["recall_at_1"],
            "recall_at_3": met["recall_at_3"],
            "recall_at_5": met["recall_at_5"],
            "recall_at_10": met["recall_at_10"],
            "mrr_at_10": met["mrr_at_10"],
            "ndcg_at_10": met["ndcg_at_10"],
            "doc_encode_sec": round(doc_ms / 1000.0, 2),
            "doc_ms_per_item": round(doc_ms / len(corpus), 3),
            "query_encode_sec": round(q_ms / 1000.0, 2),
            "peak_vram_mb": train_peak_mb,
        }
        results.append(row_res)
        raw_rr[label] = met["rr_list"]
        raw_r1[label] = met["r1_list"]
        log(
            f"  => {label}: R@1={row_res['recall_at_1']} | R@5={row_res['recall_at_5']} | "
            f"R@10={row_res['recall_at_10']} | MRR@10={row_res['mrr_at_10']} | nDCG@10={row_res['ndcg_at_10']}"
        )
        del peft_model, base_model, tok
        clear_gpu()
    except Exception as exc:
        log(f"  [ERROR LoRA] {exc}\n{traceback.format_exc()}")
        lora_info = {"error": str(exc)}
        clear_gpu()

    # Paired bootstrap comparisons
    comparisons: Dict[str, Any] = {}
    pairs_to_compare = [
        ("Bilge-embedding-1B (klinik yönerge)", "BAAI/bge-m3"),
        ("Bilge-embedding-1B (klinik yönerge)", "intfloat/multilingual-e5-large"),
        ("Bilge-embedding-1B (klinik yönerge)", "intfloat/multilingual-e5-base"),
        ("Bilge-embedding-1B-Med-LoRA", "Bilge-embedding-1B (klinik yönerge)"),
        ("Bilge-embedding-1B-Med-LoRA", "BAAI/bge-m3"),
        ("Bilge-embedding-1B-Med-LoRA", "intfloat/multilingual-e5-large"),
    ]
    for a, b in pairs_to_compare:
        if a in raw_rr and b in raw_rr:
            key = f"{a}  vs  {b}"
            comparisons[key] = {
                "mrr_at_10_delta": paired_bootstrap_ci(raw_rr[a], raw_rr[b]),
                "recall_at_1_delta": paired_bootstrap_ci(raw_r1[a], raw_r1[b]),
            }

    summary = {
        "dataset": "turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1",
        "gpu": gpu,
        "dtype": str(dtype),
        "n_corpus": len(corpus),
        "n_queries": len(queries),
        "models": results,
        "lora_training": lora_info,
        "paired_bootstrap_95ci": comparisons,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }

    log("\n=== LARGE_RAG_JSON_START ===")
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    log("=== LARGE_RAG_JSON_END ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"[FATAL] {exc}\n{traceback.format_exc()}")
        raise
