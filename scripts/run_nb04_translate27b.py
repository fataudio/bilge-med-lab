"""NB04 standalone: BILGEM-AI/Bilge-gemma3-27b-translate (4-bit NF4, EN->TR).

12 varlik-yogun (entity-dense) klinik kilavuz cumlesini cevirir,
VRAM, tok/sn ve temel sayisal/kisaltma varlik korunumunu olcer.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_bitsandbytes() -> None:
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        log("[setup] bitsandbytes kuruluyor...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])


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


MEDICAL_TRANSLATE: List[Dict[str, Any]] = [
    {
        "id": "tr_01",
        "entities": ["HbA1c", "6.5%"],
        "checks": [["hba1c"], ["6.5", "6,5"]],
        "text": "Type 2 diabetes mellitus may be diagnosed based on an HbA1c level of 6.5% or higher, confirmed on a separate day in asymptomatic adults.",
    },
    {
        "id": "tr_02",
        "entities": ["alteplase", "4.5 hours"],
        "checks": [["alteplaz", "alteplase"], ["4.5", "4,5"]],
        "text": "Non-contrast head CT must exclude intracranial hemorrhage before administering intravenous alteplase within 4.5 hours of acute ischemic stroke onset.",
    },
    {
        "id": "tr_03",
        "entities": ["ACE inhibitors", "ARBs"],
        "checks": [["ace"], ["arb"]],
        "text": "ACE inhibitors and ARBs are contraindicated during pregnancy because of fetal renal toxicity and teratogenicity risks.",
    },
    {
        "id": "tr_04",
        "entities": ["epinephrine", "anaphylaxis"],
        "checks": [["epinefrin", "adrenalin", "epinephrine"], ["anafilaksi"]],
        "text": "Immediate intramuscular epinephrine into the anterolateral thigh is the first-line life-saving treatment for anaphylaxis.",
    },
    {
        "id": "tr_05",
        "entities": ["KDIGO", "0.3 mg/dL"],
        "checks": [["kdigo"], ["0.3", "0,3"], ["mg/dl"]],
        "text": "According to KDIGO criteria, acute kidney injury is defined by a rise in serum creatinine of at least 0.3 mg/dL within 48 hours.",
    },
    {
        "id": "tr_06",
        "entities": ["levofloxacin", "penicillin allergy"],
        "checks": [["levofloksasin", "levofloxacin"], ["penisilin"], ["alerji"]],
        "text": "In adults with community-acquired pneumonia and severe penicillin allergy, a respiratory fluoroquinolone such as levofloxacin is an alternative option.",
    },
    {
        "id": "tr_07",
        "entities": ["3.3 mEq/L", "insulin"],
        "checks": [["3.3", "3,3"], ["meq/l"], ["insülin", "insulin"]],
        "text": "In diabetic ketoacidosis, intravenous insulin infusion must be withheld until serum potassium is corrected above 3.3 mEq/L.",
    },
    {
        "id": "tr_08",
        "entities": ["INR", "4.5", "10", "warfarin"],
        "checks": [["inr"], ["4.5", "4,5"], ["10"], ["varfarin", "warfarin"]],
        "text": "For patients taking warfarin without active bleeding whose INR is between 4.5 and 10, holding doses and monitoring INR closely is generally recommended.",
    },
    {
        "id": "tr_09",
        "entities": ["50 mg/kg/day", "amoxicillin"],
        "checks": [["50"], ["mg/kg"], ["amoksisilin", "amoxicillin"]],
        "text": "Oral amoxicillin at 50 mg/kg/day divided into two equal doses is commonly prescribed for selected pediatric bacterial infections.",
    },
    {
        "id": "tr_10",
        "entities": ["1.6 mEq/L", "100 mg/dL", "sodium"],
        "checks": [["1.6", "1,6"], ["meq/l"], ["100"], ["mg/dl"], ["sodyum", "sodium"]],
        "text": "Using the Katz formula, serum sodium is adjusted upward by 1.6 mEq/L for every 100 mg/dL increase in blood glucose above normal.",
    },
    {
        "id": "tr_11",
        "entities": ["lumbar puncture", "blood cultures"],
        "checks": [["lomber ponksiyon"], ["kan kültür"]],
        "text": "When suspected bacterial meningitis requires cranial CT that delays lumbar puncture, empiric IV antibiotics should begin immediately after drawing blood cultures.",
    },
    {
        "id": "tr_12",
        "entities": ["CHA2DS2-VASc", "atrial fibrillation"],
        "checks": [["cha2ds2-vasc", "cha2ds2"], ["atriyal fibrilasyon"]],
        "text": "Oral anticoagulation should be evaluated in patients with non-valvular atrial fibrillation based on their CHA2DS2-VASc stroke risk score.",
    },
]


def check_entities(tr_text: str, check_groups: List[List[str]]) -> Dict[str, Any]:
    low = tr_text.casefold()
    matched = 0
    missed: List[str] = []
    for grp in check_groups:
        if any(alias.casefold() in low for alias in grp):
            matched += 1
        else:
            missed.append("/".join(grp))
    return {"matched": matched, "total": len(check_groups), "missed": missed}


def main() -> None:
    t_all = time.perf_counter()
    gpu = detect_gpu()
    log(f"GPU: {json.dumps(gpu, ensure_ascii=False)}")
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN ortam degiskeni eksik!")

    ensure_bitsandbytes()
    from transformers import BitsAndBytesConfig

    model_id = "BILGEM-AI/Bilge-gemma3-27b-translate"
    compute_dtype = torch.bfloat16 if gpu["bf16"] else torch.float16
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    log(f"[load] {model_id} | 4bit-nf4 | compute={compute_dtype}")
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=hf_token,
        quantization_config=bnb_cfg,
        dtype=compute_dtype,
        device_map="auto",
    )
    model.eval()
    load_sec = round(time.perf_counter() - t_load, 2)
    alloc_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    log(f"[loaded] {load_sec} sn | allocated VRAM={alloc_gb} GB")

    records = []
    tot_ent_matched = 0
    tot_ent_total = 0
    tot_tokens = 0
    tot_gen_sec = 0.0

    for item in MEDICAL_TRANSLATE:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": (
                    "Translate the following segment into Turkish, without additional explanation.\n\n"
                    f"{item['text']}"
                ),
            },
        ]
        inputs = tok.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=220,
                do_sample=False,
            )
        elapsed = time.perf_counter() - t0
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        tr = tok.decode(gen_ids, skip_special_tokens=True).strip()
        n_tok = int(len(gen_ids))
        tps = round(n_tok / max(elapsed, 1e-6), 2)
        ent_res = check_entities(tr, item["checks"])

        tot_ent_matched += ent_res["matched"]
        tot_ent_total += ent_res["total"]
        tot_tokens += n_tok
        tot_gen_sec += elapsed

        rec = {
            "id": item["id"],
            "entities": item["entities"],
            "en": item["text"],
            "tr": tr,
            "elapsed_sec": round(elapsed, 2),
            "output_tokens": n_tok,
            "tok_per_sec": tps,
            "entity_check": ent_res,
        }
        records.append(rec)
        log(
            f"  [{item['id']}] {tps} tok/sn | ent={ent_res['matched']}/{ent_res['total']} "
            f"| {tr}"
        )

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    avg_tps = round(tot_tokens / max(tot_gen_sec, 1e-6), 2)
    summary = {
        "model_id": model_id,
        "gpu": gpu,
        "mode": "4bit-nf4",
        "compute_dtype": str(compute_dtype),
        "load_sec": load_sec,
        "allocated_vram_gb": alloc_gb,
        "peak_vram_gb": peak_vram_gb,
        "n_sentences": len(records),
        "non_empty_count": sum(1 for r in records if bool(r["tr"])),
        "avg_tok_per_sec": avg_tps,
        "entity_matched": tot_ent_matched,
        "entity_total": tot_ent_total,
        "entity_preservation_rate": round(tot_ent_matched / max(tot_ent_total, 1), 4),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "records": records,
    }

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log("\n=== NB04_JSON_START ===")
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    log("=== NB04_JSON_END ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log(f"[FATAL] {exc}\n{traceback.format_exc()}")
        raise
