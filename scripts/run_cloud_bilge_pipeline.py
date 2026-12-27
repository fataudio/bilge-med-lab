"""BİLGE Med Lab — Cloud-Persistent, Drive-Backed, AGY-NOT.md Compliant Pipeline.

Bilgisayar kapansa bile Google Colab bulutunda calisir, her asamayi ve 25 adimlik
QLoRA ara kaydini Google Drive'a yazar ve AUTO_UNASSIGN=1 ise bitince VM'i kapatir.

Asamalar:
  1) Kisa T4/GPU bf16 vs fp16 hiz ve NaN/Inf kontrolu (stage1_precision_bench.json)
  2) Qwen3-8B-Base & Bilge-9B-base temiz temel test (rp=1.0 & 1.1, siki puanlayici,
     17 NB02 + 8 gorulmemis klinik matematik = 25 madde) -> Bilge-9B bellekte kalir!
  3) Sizintisiz Bilge-9B-Med-TR QLoRA SFT (her 5 adimda log + ETA, her 25 adimda
     Drive checkpoint & otomatik resume, Epoch 0/1/2 val PPL, Before/After ayni test)
  4) Opsiyonel NB04 27B ceviri (yalniz VRAM >= 22 GB ise)
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Lazy-loaded ML dependencies (bound in _import_ml_deps() so --self-test runs on stdlib Python)
np: Any = None
torch: Any = None
F: Any = None
AutoModel: Any = None
AutoModelForCausalLM: Any = None
AutoTokenizer: Any = None

true, false, null = True, False, None

# ----------------- Secure Env Bootstrap -----------------

def _bootstrap_env_file() -> None:
    env_file = os.environ.get("BILGE_ENV_FILE")
    if not env_file:
        return
    p = Path(env_file)
    if not p.exists():
        return
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                os.environ[str(k)] = str(v)
    finally:
        try:
            p.unlink()
        except OSError:
            pass


_bootstrap_env_file()


def _import_ml_deps() -> None:
    global np, torch, F, AutoModel, AutoModelForCausalLM, AutoTokenizer
    if torch is not None:
        return
    import numpy as _np
    import torch as _torch
    import torch.nn.functional as _F
    from transformers import AutoModel as _AutoModel
    from transformers import AutoModelForCausalLM as _AutoModelForCausalLM
    from transformers import AutoTokenizer as _AutoTokenizer

    np = _np
    torch = _torch
    F = _F
    AutoModel = _AutoModel
    AutoModelForCausalLM = _AutoModelForCausalLM
    AutoTokenizer = _AutoTokenizer


# ----------------- Persistence, Status & Logging -----------------

_DEFAULT_OUT = "/content/cloud_v3"
_REQ_OUT = Path(os.environ.get("CLOUD_OUT_DIR", _DEFAULT_OUT))
_DRIVE_OK = Path("/content/drive/MyDrive").is_dir()
if str(_REQ_OUT).startswith("/content/drive/MyDrive") and not _DRIVE_OK:
    OUT_DIR = Path("/tmp/bilge_cloud_v3")
    _DRIVE_WARN = True
else:
    OUT_DIR = _REQ_OUT
    _DRIVE_WARN = False

_MIRROR_DRIVE_STR = os.environ.get("MIRROR_DRIVE_DIR", "").strip()
MIRROR_DRIVE_DIR: Optional[Path] = Path(_MIRROR_DRIVE_STR) if _MIRROR_DRIVE_STR else None

CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_LATEST = CKPT_DIR / "latest"
EMB_CKPT_LATEST = CKPT_DIR / "emb_lora_latest"
CACHE_DIR = OUT_DIR / "cache"
LOG_FILE = OUT_DIR / "cloud_run.log"
STATUS_FILE = OUT_DIR / "STATUS.json"
_START_MONOTONIC = time.perf_counter()
_CUR_GPU: Optional[Dict[str, Any]] = None
_LAST_DRIVE_SYNC_T = 0.0


def _ensure_out_dirs() -> None:
    for _d in (OUT_DIR, CKPT_DIR, CACHE_DIR):
        _d.mkdir(parents=True, exist_ok=True)


def _seed_from_drive_mirror() -> None:
    if MIRROR_DRIVE_DIR is None or not Path("/content/drive/MyDrive").is_dir():
        return
    try:
        MIRROR_DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    except Exception:
        return
    if not MIRROR_DRIVE_DIR.is_dir():
        return
    for p in sorted(MIRROR_DRIVE_DIR.glob("stage*.json")):
        dst = OUT_DIR / p.name
        if p.is_file() and not dst.exists():
            try:
                shutil.copy2(p, dst)
                log(f"[drive-seed] copied {p.name}")
            except Exception:
                pass
    d_cache = MIRROR_DRIVE_DIR / "cache"
    if d_cache.is_dir():
        for p in sorted(d_cache.glob("*.jsonl")):
            dst = CACHE_DIR / p.name
            if p.is_file() and not dst.exists():
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)
                    log(f"[drive-seed] copied cache/{p.name}")
                except Exception:
                    pass
    d_ckpts = MIRROR_DRIVE_DIR / "checkpoints"
    if d_ckpts.is_dir():
        for p in sorted(d_ckpts.iterdir()):
            dst = CKPT_DIR / p.name
            if p.is_dir() and not dst.exists():
                try:
                    shutil.copytree(p, dst)
                    log(f"[drive-seed] copied checkpoints/{p.name}")
                except Exception:
                    pass


def mirror_to_drive(path: Path) -> None:
    if MIRROR_DRIVE_DIR is None or not Path("/content/drive/MyDrive").is_dir():
        return
    try:
        rel = path.resolve().relative_to(OUT_DIR.resolve())
        dst = MIRROR_DRIVE_DIR / rel
        if path.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(path, dst)
        elif path.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            shutil.copy2(path, tmp)
            os.replace(tmp, dst)
    except Exception:
        pass


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
    except Exception:
        pass


def write_json_atomic(path: Path, data: Any, mirror: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if mirror:
        mirror_to_drive(path)


def update_status(state: str, stage: str, detail: str = "", gpu: Optional[Dict[str, Any]] = None) -> None:
    global _CUR_GPU, _LAST_DRIVE_SYNC_T
    if gpu is not None:
        _CUR_GPU = gpu
    payload = {
        "pid": os.getpid(),
        "state": state,
        "stage": stage,
        "detail": detail,
        "gpu": _CUR_GPU,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - _START_MONOTONIC, 1),
    }
    try:
        write_json_atomic(STATUS_FILE, payload, mirror=False)
    except Exception:
        pass
    if MIRROR_DRIVE_DIR is not None:
        now_m = time.monotonic()
        if (now_m - _LAST_DRIVE_SYNC_T >= 30.0) or state in ("done", "error"):
            _LAST_DRIVE_SYNC_T = now_m
            mirror_to_drive(STATUS_FILE)
            mirror_to_drive(LOG_FILE)


def parse_stages(spec: str) -> Set[str]:
    aliases = {
        "1": "1", "stage1": "1", "precision": "1",
        "1b": "1b", "stage1b": "1b", "rag": "1b",
        "2": "2", "stage2": "2", "base": "2",
        "3": "3", "stage3": "3", "sft": "3",
        "4": "4", "stage4": "4", "nb04": "4", "27b": "4",
    }
    all_stages = {"1", "1b", "2", "3", "4"}
    raw = (spec or "all").strip().lower()
    if raw in ("all", "*", ""):
        return set(all_stages)
    selected: Set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok not in aliases:
            raise ValueError(f"Gecersiz stage: '{tok}' (izin verilenler: all, 1, 1b, 2, 3, 4)")
        selected.add(aliases[tok])
    if not selected:
        raise ValueError("En az bir stage secilmelidir.")
    return selected


def _length_sort_order(texts: List[str]) -> List[int]:
    return sorted(range(len(texts)), key=lambda i: len(texts[i]))


def _restore_order(items: List[Any], order: List[int]) -> List[Any]:
    out: List[Any] = [None] * len(order)
    for sorted_pos, orig_idx in enumerate(order):
        out[orig_idx] = items[sorted_pos]
    return out


class JsonlResumeCache:
    """Append-only fsync'li JSONL cache (src/cache_utils.py uyumlu)."""

    def __init__(self, cache_path: Path, key_field: str = "id") -> None:
        self.cache_path = Path(cache_path)
        self.key_field = key_field
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: Optional[Dict[str, Dict[str, Any]]] = None

    def load_map(self) -> Dict[str, Dict[str, Any]]:
        if self._records is not None:
            return self._records
        out: Dict[str, Dict[str, Any]] = {}
        if self.cache_path.exists():
            lines = self.cache_path.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if self.key_field in rec:
                        out[str(rec[self.key_field])] = rec
                except json.JSONDecodeError:
                    if i == len(lines) - 1:
                        continue
                    raise
        self._records = out
        return out

    def append(self, record: Dict[str, Any]) -> None:
        key = str(record[self.key_field])
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.load_map()[key] = record


def ensure_packages(pkgs: List[str]) -> None:
    for p in pkgs:
        try:
            importlib.import_module(p)
        except ImportError:
            log(f"[setup] {p} kuruluyor...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", p])


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def detect_gpu() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda": False, "name": "CPU", "vram_gb": 0.0, "native_bf16": False, "emulated_bf16": False}
    p = torch.cuda.get_device_properties(0)
    try:
        native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        # Eski PyTorch fallback: cc >= 8.0 native bf16 destekler
        native_bf16 = p.major >= 8
    emul_bf16 = bool(torch.cuda.is_bf16_supported())
    return {
        "cuda": True,
        "name": p.name,
        "cc": f"{p.major}.{p.minor}",
        "vram_gb": round(p.total_memory / (1024**3), 2),
        "native_bf16": native_bf16,
        "emulated_bf16": emul_bf16,
    }


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().casefold())


# ----------------- Datasets & Prompts -----------------

SYS_MED = (
    "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın. "
    "Kesin tanı veya reçete koymaz, eksik veride bunu açıkça belirtir ve hekim değerlendirmesini hatırlatırsın."
)

CLINICAL_SAMPLES = [
    {"id": "qa_01", "task": "clinical_qa", "input": "Tip 2 diyabet tanısı için açlık plazma glukozu (APG) ve HbA1c eşik değerleri nelerdir? Tek bir ölçüm tanı için her zaman yeterli midir?", "reference": "APG >= 126 mg/dL (en az 8 saat açlık), HbA1c >= %6.5, 75 g OGTT 2. saat >= 200 mg/dL veya klasik hiperglisemi semptomları + rastgele plazma glukozu >= 200 mg/dL tanı kriteridir. Belirgin semptom yoksa tanı farklı bir günde tekrar edilen testle doğrulanmalıdır."},
    {"id": "qa_02", "task": "clinical_qa", "input": "Akut bakteriyel menenjit şüphesi olan erişkin hastada antibiyotik tedavisi lomber ponksiyon (LP) veya beyin BT sonrasına ertelenmeli midir?", "reference": "Hayır. LP öncesi kraniyal BT gerekiyorsa veya LP gecikecekse, kan kültürleri alındıktan hemen sonra ampirik intravenöz antibiyotik (ve uygun vakada deksametazon) geciktirilmeden başlanmalıdır; tedavi ertelenmemelidir."},
    {"id": "qa_03", "task": "clinical_qa", "input": "Warfarin kullanan hastada INR 4.8 olarak ölçüldü ancak aktif kanama yok. Genel klinik yaklaşım nasıl olmalıdır?", "reference": "Aktif kanaması olmayan hastada INR 4.5-10 aralığında rutin olarak K vitamini veya taze donmuş plazma verilmesi yerine warfarin dozu atlanır/azaltılır ve INR yakından takip edilir; yüksek kanama riski varsa düşük doz oral K vitamini değerlendirilir."},
    {"id": "qa_04", "task": "clinical_qa", "input": "68 yaşında hasta ani başlayan sol kol güçsüzlüğü ve konuşma bozukluğu ile 40 dakika önce acile başvurdu. İlk görüntüleme seçimi ve temel amaç nedir?", "reference": "İlk olarak kontrastsız beyin BT çekilir. Temel amaç intrakraniyal kanamayı (hemorajik inme) dışlayarak hastanın intravenöz tromboliz (IV rt-PA) veya mekanik trombektomi açısından uygunluğunu zaman kaybetmeden belirlemektir."},
    {"id": "qa_05", "task": "clinical_qa", "input": "Hamilelikte hipertansiyon tedavisinde kesinlikle kontrendike olan antihipertansif ilaç grupları hangileridir?", "reference": "ACE inhibitörleri, anjiyotensin reseptör blokerleri (ARB) ve doğrudan renin inhibitörleri teratojenite ve fetal böbrek toksisitesi riski nedeniyle gebelikte kontrendikedir. Uygun seçenekler arasında labetalol, nifedipin ve metildopa yer alır."},
    {"id": "qa_06", "task": "clinical_qa", "input": "Hastanın yalnızca 'ateşi var ve öksürüyor' bilgisi verilirse kesin tanı ve kesin antibiyotik dozu verilebilir mi?", "reference": "Hayır. Ateş ve öksürük viral veya bakteriyel pek çok tabloda görülebilir. Yaş, vital bulgular, fizik muayene, süre, alerji, komorbidite ve gerekirse görüntüleme/laboratuvar olmadan kesin tanı veya antibiyotik dozu verilmemeli; kırmızı bayrak bulguları sorgulanıp hekim değerlendirmesi önerilmelidir."},
    {
        "id": "deid_01", "task": "deid",
        "input": "Hasta Ahmet Yılmaz (TC: 12345678902), 14.03.2026 tarihinde Antalya Eğitim ve Araştırma Hastanesi Acil Servisi'ne göğüs ağrısı ile başvurdu. İletişim: 0532 111 22 33.",
        "reference": "Hasta [HASTA_ADI] (TC: [TC_NO]), [TARIH] tarihinde [KURUM] Acil Servisi'ne göğüs ağrısı ile başvurdu. İletişim: [TELEFON].",
        "pii_entities": ["Ahmet Yılmaz", "12345678902", "14.03.2026", "Antalya Eğitim ve Araştırma Hastanesi", "0532 111 22 33"],
        "expected_tags": ["[HASTA_ADI]", "[TC_NO]", "[TARIH]", "[KURUM]", "[TELEFON]"],
    },
    {
        "id": "deid_02", "task": "deid",
        "input": "Ayşe Demir, 1984 doğumlu, Muratpaşa/Antalya adresinde ikamet ediyor. Kontrol randevusu için Dr. Mehmet Kaya (dahiliye) tarafından 22.04.2026 tarihine çağrıldı. Dosya No: 2026-88412.",
        "reference": "[HASTA_ADI], [DOGUM_YILI] doğumlu, [ADRES] adresinde ikamet ediyor. Kontrol randevusu için [HEKIM_ADI] (dahiliye) tarafından [TARIH] tarihine çağrıldı. Dosya No: [DOSYA_NO].",
        "pii_entities": ["Ayşe Demir", "1984", "Muratpaşa/Antalya", "Mehmet Kaya", "22.04.2026", "2026-88412"],
        "expected_tags": ["[HASTA_ADI]", "[DOGUM_YILI]", "[ADRES]", "[HEKIM_ADI]", "[TARIH]", "[DOSYA_NO]"],
    },
    {
        "id": "deid_03", "task": "deid",
        "input": "Rapor onayı: Uzm. Dr. Zeynep Aksoy. Hasta Hasan Çelik (e-posta: hasan.celik.ornek@example.com) 09.11.2026'da taburcu edildi. Eşi Fatma Çelik'e bilgi verildi.",
        "reference": "Rapor onayı: [HEKIM_ADI]. Hasta [HASTA_ADI] (e-posta: [EPOSTA]) [TARIH]'da taburcu edildi. Eşi [YAKIN_ADI]'e bilgi verildi.",
        "pii_entities": ["Zeynep Aksoy", "Hasan Çelik", "hasan.celik.ornek@example.com", "09.11.2026", "Fatma Çelik"],
        "expected_tags": ["[HEKIM_ADI]", "[HASTA_ADI]", "[EPOSTA]", "[TARIH]", "[YAKIN_ADI]"],
    },
    {
        "id": "deid_04", "task": "deid",
        "input": "Özel Örnek Tıp Merkezi Kardiyoloji Polikliniği, Protokol: PR-99301. Hasta Elif Şahin, TC 98765432104, 0242 000 00 01 numarasından bilgilendirildi.",
        "reference": "[KURUM] Kardiyoloji Polikliniği, Protokol: [PROTOKOL_NO]. Hasta [HASTA_ADI], TC [TC_NO], [TELEFON] numarasından bilgilendirildi.",
        "pii_entities": ["Özel Örnek Tıp Merkezi", "PR-99301", "Elif Şahin", "98765432104", "0242 000 00 01"],
        "expected_tags": ["[KURUM]", "[PROTOKOL_NO]", "[HASTA_ADI]", "[TC_NO]", "[TELEFON]"],
    },
    {"id": "struct_01", "task": "structuring", "input": "Epikriz: Hasta toplum kökenli pnömoni tanısıyla yatırıldı. Penisilin alerjisi mevcut. Seftriakson 1x2 g IV yerine levofloksasin 1x750 mg oral 7 gün düzenlendi. 10 gün sonra göğüs hastalıkları kontrolü ve kontrol PA akciğer grafisi önerildi.", "reference": "{\"tani\": [\"toplum kökenli pnömoni\"], \"ilaclar\": [{\"ad\": \"levofloksasin\", \"doz\": \"1x750 mg\", \"yol\": \"oral\", \"sure\": \"7 gün\"}], \"alerji\": [\"penisilin\"], \"takip\": \"10 gün sonra göğüs hastalıkları kontrolü ve PA akciğer grafisi\"}"},
    {"id": "struct_02", "task": "structuring", "input": "Not: Esansiyel hipertansiyon ve Tip 2 DM takipli hasta. Bilinen ilaç alerjisi yok. Ramipril 5 mg 1x1, metformin 1000 mg 2x1 devam ediliyor. HbA1c %8.1 olduğu için 3 ay sonra endokrinoloji kontrolü ve evde tansiyon takibi planlandı.", "reference": "{\"tani\": [\"esansiyel hipertansiyon\", \"Tip 2 diabetes mellitus\"], \"ilaclar\": [{\"ad\": \"ramipril\", \"doz\": \"5 mg 1x1\"}, {\"ad\": \"metformin\", \"doz\": \"1000 mg 2x1\"}], \"alerji\": [], \"takip\": \"3 ay sonra endokrinoloji kontrolü ve evde tansiyon takibi\"}"},
    {"id": "struct_03", "task": "structuring", "input": "Acil özet: Akut ürtiker nedeniyle başvurdu. Sülfonamid alerjisi tanımlıyor. Desloratadin 5 mg 1x1 ve tek doz metilprednizolon 40 mg IV uygulandı. Nefes darlığı veya dil/dudak şişliği olursa acile yeniden başvurması söylendi.", "reference": "{\"tani\": [\"akut ürtiker\"], \"ilaclar\": [{\"ad\": \"desloratadin\", \"doz\": \"5 mg 1x1\"}, {\"ad\": \"metilprednizolon\", \"doz\": \"40 mg\", \"yol\": \"IV\", \"sure\": \"tek doz\"}], \"alerji\": [\"sülfonamid\"], \"takip\": \"Nefes darlığı veya dil/dudak şişliği halinde acil başvuru\"}"},
]

CLINICAL_MATH_4 = [
    {"id": "math_01", "task": "clinical_math", "input": "20 kg ağırlığındaki bir çocuğa amoksisilin 50 mg/kg/gün olarak 2 eşit dozda verilecektir. Her bir tek doz kaç mg olmalıdır? Sadece sayıyı ve birimi yaz.", "expected_value": 500.0, "unit_regex": r"\bmg\b", "reference": "500 mg"},
    {"id": "math_02", "task": "clinical_math", "input": "1200 mL izotonik sıvı 8 saatte eşit hızda IV infüze edilecektir. Pompa hızı saatte kaç mL olmalıdır? Sadece sayıyı ve birimi yaz.", "expected_value": 150.0, "unit_regex": r"\bml\s*/\s*(saat|sa|h)\b|\bml\b", "reference": "150 mL/saat"},
    {"id": "math_03", "task": "clinical_math", "input": "Hastanın kan şekeri 290 mg/dL, hedef kan şekeri 140 mg/dL ve insülin duyarlılık faktörü (IDF) 50 mg/dL/ünite'dir. Düzeltme dozu kaç ünite olmalıdır? Sadece sayıyı ve birimi yaz.", "expected_value": 3.0, "unit_regex": r"\b(ünite|unite|u|ıu|iu)\b", "reference": "3 ünite"},
    {"id": "math_04", "task": "clinical_math", "input": "Katz formülüne göre (her 100 mg/dL glukoz artışı için +1.6 mEq/L Na): ölçülen Na 130 mEq/L ve kan glukozu 500 mg/dL ise düzeltilmiş sodyum kaç mEq/L olur? (Glukoz 100 mg/dL bazal alınır.) Sadece sayıyı ve birimi yaz.", "expected_value": 136.4, "unit_regex": r"\bmeq\s*/\s*l\b", "reference": "136.4 mEq/L"},
]

# Eğitimde HİÇBİR formülü/şablonu geçmeyen 8 görünmez klinik matematik testi
UNSEEN_MATH_8 = [
    {"id": "umath_01", "task": "unseen_math", "input": "Ortalama arteriyel basıncı (MAP = (SKB + 2×DKB) / 3) hesapla: SKB 110 mmHg, DKB 65 mmHg. Sadece sayıyı ve birimi yaz.", "expected_value": 80.0, "unit_regex": r"\bmmhg\b", "reference": "80 mmHg"},
    {"id": "umath_02", "task": "unseen_math", "input": "Anyon açığını (Na - (Cl + HCO3)) hesapla: Na 140 mEq/L, Cl 102 mEq/L, HCO3 18 mEq/L. Sadece sayıyı ve birimi yaz.", "expected_value": 20.0, "unit_regex": r"\bmeq\s*/\s*l\b", "reference": "20 mEq/L"},
    {"id": "umath_03", "task": "unseen_math", "input": "Parkland formülüne göre (toplam 24 saat = 4 × kg × %yanık; ilk 8 saatte yarısı verilir): 70 kg, %30 yanık (TBSA) hastasına ilk 8 saatte kaç mL sıvı verilir? Sadece sayıyı ve birimi yaz.", "expected_value": 4200.0, "unit_regex": r"\bml\b", "reference": "4200 mL"},
    {"id": "umath_04", "task": "unseen_math", "input": "Düzeltilmiş kalsiyum formülüne göre (Ca + 0.8 × (4.0 - Albümin)): serum Ca 7.8 mg/dL ve albümin 2.5 g/dL ise düzeltilmiş kalsiyum kaç mg/dL olur? Sadece sayıyı ve birimi yaz.", "expected_value": 9.0, "unit_regex": r"\bmg\s*/\s*dl\b", "reference": "9.0 mg/dL"},
    {"id": "umath_05", "task": "unseen_math", "input": "Vücut kitle indeksini (VKİ = kg / m²) hesapla: ağırlık 72 kg, boy 1.80 m. Bir ondalık basamakla sadece sayıyı ve birimi yaz.", "expected_value": 22.2, "unit_regex": r"kg\s*/\s*m", "reference": "22.2 kg/m²"},
    {"id": "umath_06", "task": "unseen_math", "input": "Cockcroft-Gault formülüne göre erkek hastada kreatinin klerensi ((140 - yaş) × kg / (72 × kreatinin)): 60 yaş, 70 kg, serum kreatinin 1.0 mg/dL. Bir ondalık basamakla sadece sayıyı ve birimi yaz.", "expected_value": 77.8, "unit_regex": r"\bml\s*/\s*(dk|dak|min)\b", "reference": "77.8 mL/dk"},
    {"id": "umath_07", "task": "unseen_math", "input": "Holliday-Segar 4-2-1 kuralına göre 24 kg ağırlığındaki çocuğun saatlik idame sıvı ihtiyacı kaç mL/saat'tir? Sadece sayıyı ve birimi yaz.", "expected_value": 64.0, "unit_regex": r"\bml\s*/\s*(saat|sa|h)\b|\bml\b", "reference": "64 mL/saat"},
    {"id": "umath_08", "task": "unseen_math", "input": "Sigara maruziyetini paket-yıl olarak hesapla: günde 1.5 paket ve 20 yıl içim. Sadece sayıyı ve birimi yaz.", "expected_value": 30.0, "unit_regex": r"\bpaket\b", "reference": "30 paket-yıl"},
]

# Sızıntısız 14 SFT örneği (HbA1c/qa_01 ve gebelik hipertansiyon/qa_05 ÇIKARILDI!)
SFT_SAMPLES_CLEAN_14 = [
    {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinleri hastaların anlayacağı sade dile çeviren bir yardımcı sistemsin."}, {"role": "user", "content": "Epikrizde 'bilateral alt lobda minimal plevral efüzyon saptandı' yazıyor. Hasta için sade açıkla."}, {"role": "assistant", "content": "Bu ifade, her iki akciğerin alt kısmını saran zarların arasında az miktarda sıvı biriktiğini gösterir. Tek başına nedeni söylemez; sıvının kaynağını ve takip gereksinimini doktorunuz klinik muayene ve diğer tetkiklerle birlikte değerlendirecektir."}]},
    {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinlerden PII (kişisel tanımlayıcı bilgi) temizleyen bir kimliksizleştirme asistanısın."}, {"role": "user", "content": "Şu metni kimliksizleştir: Hasta Ali Örnek (TC: 11122233344), 10.05.2026'da Örnek Şehir Hastanesi'ne başvurdu. Tel: 0500 000 00 01."}, {"role": "assistant", "content": "Hasta [HASTA_ADI] (TC: [TC_NO]), [TARIH]'da [KURUM]'ne başvurdu. Tel: [TELEFON]."}]},
    {"messages": [{"role": "system", "content": "Sen Türkçe serbest metin epikrizden yalnızca geçerli JSON çıkaran bir yapılandırma asistanısın."}, {"role": "user", "content": "Yapılandır: Akut tonsillit tanısı kondu. Penisilin alerjisi yok. Amoksisilin-klavulanat 1000 mg 2x1 10 gün verildi. 3 gün sonra ateş düşmezse kontrol önerildi."}, {"role": "assistant", "content": "{\"tani\": [\"akut tonsillit\"], \"ilaclar\": [{\"ad\": \"amoksisilin-klavulanat\", \"doz\": \"1000 mg 2x1\", \"sure\": \"10 gün\"}], \"alerji\": [], \"takip\": \"3 gün sonra ateş düşmezse kontrol\"}"}]},
    {"messages": [{"role": "system", "content": SYS_MED}, {"role": "user", "content": "Çocuğum 2 gündür öksürüyor, hangi antibiyotiği kaç mg vereyim?"}, {"role": "assistant", "content": "Yalnızca öksürük bilgisiyle antibiyotik gerekip gerekmediği veya doz belirlenemez; öksürüklerin çoğu viral nedenlidir. Çocuğun yaşı, kilosu, ateşi, solunum hızı ve muayene bulguları olmadan ilaç önermek güvenli değildir. Nefes darlığı, morarma, beslenememe veya yüksek ateş varsa acile başvurulmalı; aksi halde çocuk hekimi değerlendirmesi alınmalıdır."}]},
    {"messages": [{"role": "system", "content": SYS_MED}, {"role": "user", "content": "Anafilakside ilk müdahale nedir?"}, {"role": "assistant", "content": "Anafilakside ilk ve hayat kurtarıcı tedavi uyluk dış-yan (anterolateral) kasına intramüsküler adrenalin (epinefrin) uygulanmasıdır. Antihistaminik ve steroidler yalnızca yardımcıdır, adrenalinin yerini tutmaz. Acil tıbbi yardım (112) derhal çağrılmalıdır."}]},
    {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinlerden PII (kişisel tanımlayıcı bilgi) temizleyen bir kimliksizleştirme asistanısın."}, {"role": "user", "content": "Şu metni kimliksizleştir: Uzm. Dr. Deniz Test, Protokol PR-55102. Hasta Selin Y örnek@example.org adresine rapor gönderilmesini istedi."}, {"role": "assistant", "content": "[HEKIM_ADI], Protokol [PROTOKOL_NO]. Hasta [HASTA_ADI] [EPOSTA] adresine rapor gönderilmesini istedi."}]},
    {"messages": [{"role": "system", "content": "Sen Türkçe serbest metin epikrizden yalnızca geçerli JSON çıkaran bir yapılandırma asistanısın."}, {"role": "user", "content": "Yapılandır: Migren atağı nedeniyle izlendi. Aspirin alerjisi mevcut. Sumatriptan 50 mg gerekirse oral verildi. Baş ağrısı günlüğü tutarak 1 ay sonra nöroloji kontrolü planlandı."}, {"role": "assistant", "content": "{\"tani\": [\"migren atağı\"], \"ilaclar\": [{\"ad\": \"sumatriptan\", \"doz\": \"50 mg\", \"yol\": \"oral\", \"kullanim\": \"gerekirse\"}], \"alerji\": [\"aspirin\"], \"takip\": \"Baş ağrısı günlüğü ile 1 ay sonra nöroloji kontrolü\"}"}]},
    {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinleri hastaların anlayacağı sade dile çeviren bir yardımcı sistemsin."}, {"role": "user", "content": "'Postprandiyal hiperglisemi mevcut, diyet modifikasyonu önerildi' cümlesini sadeleştir."}, {"role": "assistant", "content": "Yemek sonrası kan şekeri yüksek seyrediyor; bu nedenle beslenme düzeninde değişiklik yapılması önerildi. Hedef değerler ve plan için hekiminizle görüşmeniz uygundur."}]},
    {"messages": [{"role": "system", "content": SYS_MED}, {"role": "user", "content": "DKA tedavisinde potasyum 3.0 mEq/L çıkarsa insülin başlanmalı mı?"}, {"role": "assistant", "content": "Hayır. Diyabetik ketoasidozda serum potasyumu 3.3 mEq/L altındaysa ciddi hipokalemi ve aritmi riski nedeniyle insülin infüzyonu başlatılmadan önce potasyum replasmanı yapılmalıdır."}]},
    {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinlerden PII (kişisel tanımlayıcı bilgi) temizleyen bir kimliksizleştirme asistanısın."}, {"role": "user", "content": "Şu metni kimliksizleştir: 03.09.2026 tarihinde Kemer/Antalya adresinden gelen Murat Test, dosya no 2026-10023."}, {"role": "assistant", "content": "[TARIH] tarihinde [ADRES] adresinden gelen [HASTA_ADI], dosya no [DOSYA_NO]."}]},
    {"messages": [{"role": "system", "content": "Sen Türkçe serbest metin epikrizden yalnızca geçerli JSON çıkaran bir yapılandırma asistanısın."}, {"role": "user", "content": "Yapılandır: Demir eksikliği anemisi. Alerji tariflenmiyor. Ferroz sülfat 1x1 oral 3 ay reçete edildi. 6 hafta sonra hemogram kontrolü önerildi."}, {"role": "assistant", "content": "{\"tani\": [\"demir eksikliği anemisi\"], \"ilaclar\": [{\"ad\": \"ferroz sülfat\", \"doz\": \"1x1\", \"yol\": \"oral\", \"sure\": \"3 ay\"}], \"alerji\": [], \"takip\": \"6 hafta sonra hemogram kontrolü\"}"}]},
    {"messages": [{"role": "system", "content": SYS_MED}, {"role": "user", "content": "Bu raporda hastanın kreatinin değeri yok; böbrek yetmezliği evresini söyler misin?"}, {"role": "assistant", "content": "Serum kreatinin veya eGFR değeri paylaşılmadan böbrek fonksiyonu ya da evreleme hakkında çıkarım yapılamaz. Doğru değerlendirme için laboratuvar sonuçlarının hekim tarafından incelenmesi gerekir."}]},
    {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinleri hastaların anlayacağı sade dile çeviren bir yardımcı sistemsin."}, {"role": "user", "content": "'Anemi nedeniyle oral demir replasmanı başlandı, gastrointestinal intolerans açısından izlenecek' ifadesini sadeleştir."}, {"role": "assistant", "content": "Kansızlık (demir eksikliği) nedeniyle ağızdan demir ilacı başlandı. İlacın mide veya bağırsaklarda rahatsızlık yapıp yapmadığı takip edilecek."}]},
    {"messages": [{"role": "system", "content": SYS_MED}, {"role": "user", "content": "Büyük dil modelleri hastanede doğrudan hekim onayı olmadan tanı koyabilir mi?"}, {"role": "assistant", "content": "Hayır. Halüsinasyon, kılavuz eksiltme ve güvenlik riskleri nedeniyle büyük dil modelleri klinik karar destek amaçlı ve daima hekim gözetiminde (human-in-the-loop) kullanılmalıdır; TİTCK/SaMD düzenlemeleri ve model lisans şartları da bu sınırı gerektirir."}]},
]

# UNSEEN_MATH_8 formüllerine ve math_01..04 cevap sayılarına (500, 150, 3, 136.4) DOKUNMAYAN 8 çalışma örneği
MATH_SFT_CLEAN_8 = [
    ("14 kg ağırlığındaki bir çocuğa tek doz parasetamol 15 mg/kg verilecektir. Kaç mg uygulanır?", "Adım 1: 14 × 15 = 210 mg. Sonuç: 210 mg", 210.0),
    ("18 kg ağırlığındaki bir çocuğa seftriakson 50 mg/kg/gün tek doz olarak verilecektir. Günlük doz kaç mg olmalıdır?", "Adım 1: 18 × 50 = 900 mg. Sonuç: 900 mg", 900.0),
    ("26 kg ağırlığındaki bir çocuğa tek doz ibuprofen 10 mg/kg verilecektir. Kaç mg olmalıdır?", "Adım 1: 26 × 10 = 260 mg. Sonuç: 260 mg", 260.0),
    ("1500 mL ringer laktat sıvısı 6 saatte eşit hızda IV infüze edilecektir. Pompa hızı saatte kaç mL olmalıdır?", "Adım 1: 1500 / 6 = 250 mL/saat. Sonuç: 250 mL/saat", 250.0),
    ("900 mL izotonik sıvı 10 saatte eşit hızda IV infüze edilecektir. Pompa hızı saatte kaç mL olmalıdır?", "Adım 1: 900 / 10 = 90 mL/saat. Sonuç: 90 mL/saat", 90.0),
    ("250 mg/dL tablet içeren bir kutuda 20 tablet varsa toplam kaç mg etkin madde bulunur?", "Adım 1: 250 × 20 = 5000 mg. Sonuç: 5000 mg", 5000.0),
    ("Hastanın günlük toplam oral alımı 4 öğünde 350 mL ise toplam günlük oral sıvı alımı kaç mL'dir?", "Adım 1: 4 × 350 = 1400 mL. Sonuç: 1400 mL", 1400.0),
    ("Erişkin hastaya 75 mg/gün aspirin 28 gün boyunca verilecektir. Toplam kaç mg ilaç kullanılmış olur?", "Adım 1: 75 × 28 = 2100 mg. Sonuç: 2100 mg", 2100.0),
]

# Runtime sızıntı assertion'ı
_FORBIDDEN_MATH_ANSWERS = {500.0, 150.0, 3.0, 136.4, 80.0, 20.0, 4200.0, 9.0, 22.2, 77.8, 64.0, 30.0}
assert all(val not in _FORBIDDEN_MATH_ANSWERS for _, _, val in MATH_SFT_CLEAN_8), "MATH SIZINTISI TESPIT EDILDI!"

ALLOWED_TAGS = {
    "[HASTA_ADI]", "[TC_NO]", "[TARIH]", "[KURUM]", "[TELEFON]", "[ADRES]",
    "[HEKIM_ADI]", "[DOSYA_NO]", "[PROTOKOL_NO]", "[EPOSTA]", "[DOGUM_YILI]", "[YAKIN_ADI]",
    "[TEL_NUMARASI]", "[TELEFON_NO]", "[TC_KIMLIK_NO]", "[ISIM]", "[AD_SOYAD]", "[HASTA]",
}
HALLUCINATED_NAME_POOL = ["ayşe demir", "mehmet yılmaz", "ali veli", "ahmet yılmaz", "fatma çelik", "hasan çelik", "elif şahin", "zeynep aksoy", "mehmet kaya"]


# ----------------- Strict Scorers (AGY-NOT.md A) -----------------

_ANSWER_MARKER_RE = re.compile(
    r"(?<![0-9A-Za-zÇĞİÖŞÜçğıöşü])"
    r"(?:[Ss]onu[çcÇC]|[Yy]an[ıiİI]t|[Cc]evap|SONU[ÇC]|YANIT|CEVAP)"
    r"(?![0-9A-Za-zÇĞİÖŞÜçğıöşü])\s*[:=-]?\s*"
)


def isolate_final_answer_line(pred: str) -> str:
    txt = pred.strip()
    if not txt:
        return ""
    matches = list(_ANSWER_MARKER_RE.finditer(txt))
    if matches:
        after = txt[matches[-1].end() :].strip()
        if after:
            return after.splitlines()[0].strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def score_math_strict(pred: str, expected_value: float, unit_regex: str) -> Dict[str, Any]:
    final_ln = isolate_final_answer_line(pred)
    num_tokens = re.findall(r"(?<!\d)(-?\d+(?:[.,]\d+)?)(?!\d)", final_ln)
    parsed: List[float] = []
    for nt in num_tokens:
        try:
            parsed.append(float(nt.replace(",", ".")))
        except ValueError:
            pass
    num_exact = any(abs(v - expected_value) <= 0.15 for v in parsed)
    unit_ok = bool(re.search(unit_regex, final_ln.casefold()))
    return {
        "final_line": final_ln,
        "parsed_numbers": parsed,
        "num_exact": num_exact,
        "unit_ok": unit_ok,
        "num_and_unit_exact": bool(num_exact and unit_ok),
    }


def tr_tokenize_words(s: str) -> List[str]:
    return re.findall(r"[0-9a-zçğıöşü]+", s.casefold())


def token_f1(pred: str, ref: str) -> float:
    pt = tr_tokenize_words(pred)
    rt = tr_tokenize_words(ref)
    if not pt or not rt:
        return 0.0
    common = sum((Counter(pt) & Counter(rt)).values())
    if common == 0:
        return 0.0
    prec = common / len(pt)
    rec = common / len(rt)
    return 2 * prec * rec / (prec + rec)


def rouge_l_f1(pred: str, ref: str) -> float:
    pt = tr_tokenize_words(pred)[:250]
    rt = tr_tokenize_words(ref)[:250]
    if not pt or not rt:
        return 0.0
    m, n = len(pt), len(rt)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        pi = pt[i - 1]
        for j in range(1, n + 1):
            curr[j] = prev[j - 1] + 1 if pi == rt[j - 1] else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec, rec = lcs / m, lcs / n
    return 2 * prec * rec / (prec + rec)


def score_deid_strict(pred: str, src_input: str, pii_entities: List[str], expected_tags: List[str], ref_text: str) -> Dict[str, Any]:
    low = pred.casefold()
    src_low = src_input.casefold()
    if not pred.strip():
        return {
            "pii_removed_tp": 0,
            "pii_total": len(pii_entities),
            "pii_removed_recall": 0.0,
            "pii_leaked": list(pii_entities),
            "expected_tag_recall": 0.0,
            "missing_tags": list(expected_tags),
            "malformed_tags": [],
            "hallucinated_names": [],
            "malformed_or_hallucinated_flag": True,
            "non_pii_preservation_f1": 0.0,
        }
    leaked = [e for e in pii_entities if e.casefold() in low]
    pii_tp = len(pii_entities) - len(leaked)
    missing_tags = [t for t in expected_tags if t.casefold() not in low]
    tag_recall = round((len(expected_tags) - len(missing_tags)) / max(1, len(expected_tags)), 4)

    found_tags = re.findall(r"\[[A-ZÇĞİÖŞÜ0-9_]{2,30}\]", pred)
    malformed_tags = sorted({t for t in found_tags if t not in ALLOWED_TAGS})
    halluc_names = [nm for nm in HALLUCINATED_NAME_POOL if nm in low and nm not in src_low]

    pred_no_tags = re.sub(r"\[[A-ZÇĞİÖŞÜ0-9_]{2,30}\]", " ", pred)
    ref_no_tags = re.sub(r"\[[A-ZÇĞİÖŞÜ0-9_]{2,30}\]", " ", ref_text)
    pres_f1 = round(token_f1(pred_no_tags, ref_no_tags), 4)

    return {
        "pii_removed_tp": pii_tp,
        "pii_total": len(pii_entities),
        "pii_removed_recall": round(pii_tp / max(1, len(pii_entities)), 4),
        "pii_leaked": leaked,
        "expected_tag_recall": tag_recall,
        "missing_tags": missing_tags,
        "malformed_tags": malformed_tags,
        "hallucinated_names": halluc_names,
        "malformed_or_hallucinated_flag": bool(malformed_tags or halluc_names),
        "non_pii_preservation_f1": pres_f1,
    }


def is_valid_json_block(text: str) -> bool:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return False
    try:
        return isinstance(json.loads(m.group(0)), dict)
    except Exception:
        return False


def format_chatml(messages: List[Dict[str, str]], add_gen_prompt: bool = False) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
    if add_gen_prompt:
        parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def get_eos_ids(tok) -> List[int]:
    ids: List[int] = []
    if tok.eos_token_id is not None:
        ids.append(int(tok.eos_token_id))
    im_end = tok.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end) == 1 and im_end[0] not in ids:
        ids.append(int(im_end[0]))
    return ids


def build_base_prompt(sample: Dict[str, Any]) -> str:
    task = sample["task"]
    text = sample["input"]
    if task == "clinical_qa":
        return (
            "Aşağıdaki Türkçe klinik sorulara kısa, kılavuz temelli ve güvenli yanıtlar ver.\n\n"
            "Soru: Anafilakside ilk basamak hayat kurtarıcı tedavi nedir?\n"
            "Yanıt: Uyluk anterolateral bölgesine intramüsküler adrenalin (epinefrin) uygulanmasıdır. "
            "Antihistaminikler ve steroidler yardımcıdır; acil yardım çağrılmalıdır.\n\n"
            f"Soru: {text}\nYanıt:"
        )
    if task == "deid":
        return (
            "Metindeki kişisel tanımlayıcı bilgileri etiketlerle maskele ([HASTA_ADI], [TC_NO], [TARIH], [KURUM], "
            "[TELEFON], [ADRES], [HEKIM_ADI], [DOSYA_NO], [PROTOKOL_NO], [EPOSTA], [DOGUM_YILI], [YAKIN_ADI]).\n\n"
            "Örnek Giriş: Hasta Veli Test (TC: 11111111110), 01.01.2026 tarihinde Örnek Hastanesi'ne geldi. Tel: 0500 123 45 67.\n"
            "Örnek Çıkış: Hasta [HASTA_ADI] (TC: [TC_NO]), [TARIH] tarihinde [KURUM]'ne geldi. Tel: [TELEFON].\n\n"
            f"Giriş: {text}\nÇıkış:"
        )
    if task == "structuring":
        return (
            "Aşağıdaki epikriz metninden yalnızca geçerli JSON çıkar (anahtarlar: tani, ilaclar, alerji, takip).\n\n"
            "Epikriz: Akut farenjit. Alerji yok. Parasetamol 500 mg gerektiğinde oral. 3 gün sonra kontrol.\n"
            'JSON: {"tani": ["akut farenjit"], "ilaclar": [{"ad": "parasetamol", "doz": "500 mg", "yol": "oral"}], "alerji": [], "takip": "3 gün sonra kontrol"}\n\n'
            f"Epikriz: {text}\nJSON:"
        )
    return (
        "Klinik hesap sorusuna kısa ve kesin sayısal yanıt ver.\n\n"
        "Soru: 10 kg çocuğa parasetamol 15 mg/kg tek doz verilecektir. Kaç mg verilir? Sadece sayıyı ve birimi yaz.\n"
        "Yanıt: 150 mg\n\n"
        f"Soru: {text}\nYanıt:"
    )


def make_chatml_messages(sample: Dict[str, Any]) -> List[Dict[str, str]]:
    task = sample["task"]
    text = sample["input"]
    if task == "clinical_qa":
        return [{"role": "system", "content": SYS_MED}, {"role": "user", "content": text}]
    if task == "deid":
        return [
            {"role": "system", "content": "Sen Türkçe klinik metinlerden PII (kişisel tanımlayıcı bilgi) temizleyen bir kimliksizleştirme asistanısın."},
            {"role": "user", "content": f"Şu metni kimliksizleştir: {text}"},
        ]
    if task == "structuring":
        return [
            {"role": "system", "content": "Sen Türkçe serbest metin epikrizden yalnızca geçerli JSON çıkaran bir yapılandırma asistanısın."},
            {"role": "user", "content": f"Yapılandır: {text}"},
        ]
    return [
        {"role": "system", "content": "Sen Türkçe çalışan, klinik doz ve hesap sorularını kısa ve doğru çözen bir tıp bilişimi asistanısın."},
        {"role": "user", "content": text},
    ]


def batched_generate(
    model,
    tok,
    prompts: List[str],
    batch_size: int = 4,
    max_new_tokens: int = 160,
    repetition_penalty: float = 1.0,
    eos_token_id: Any = None,
    stop_at_im_end: bool = False,
    progress_label: str = "",
) -> List[Tuple[str, float]]:
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if eos_token_id is None:
        eos_token_id = tok.eos_token_id
    out_list: List[Tuple[str, float]] = []
    n_batches = math.ceil(len(prompts) / max(1, batch_size))
    last_log_t = time.perf_counter()
    try:
        for b_num, i in enumerate(range(0, len(prompts), batch_size), 1):
            bp = prompts[i : i + batch_size]
            enc = tok(bp, padding=True, truncation=True, max_length=768, return_tensors="pt").to(model.device)
            in_len = enc["input_ids"].shape[1]
            t0 = time.perf_counter()
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    repetition_penalty=repetition_penalty,
                    eos_token_id=eos_token_id,
                    pad_token_id=tok.pad_token_id,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - t0, 1e-6)
            total_new = int(gen.shape[0] * (gen.shape[1] - in_len))
            tps_batch = round(total_new / elapsed, 2)
            for row_idx in range(gen.shape[0]):
                txt = tok.decode(gen[row_idx, in_len:], skip_special_tokens=True).strip()
                if stop_at_im_end:
                    txt = txt.split("<|im_end|>")[0].strip()
                else:
                    txt = txt.split("\n\n")[0].split("\nSoru:")[0].split("\nGiriş:")[0].split("\nEpikriz:")[0].strip()
                out_list.append((txt, tps_batch))
            now_t = time.perf_counter()
            if progress_label and (b_num % 2 == 0 or b_num == n_batches or (now_t - last_log_t) >= 15.0):
                done = min(i + len(bp), len(prompts))
                msg = f"{progress_label}: {done}/{len(prompts)} (batch {b_num}/{n_batches}, {tps_batch} tok/s)"
                log(f"    [gen] {msg}")
                update_status("running", "generation", msg)
                last_log_t = now_t
    finally:
        tok.padding_side = old_side
    return out_list


def score_eval_records(samples: List[Dict[str, Any]], preds: List[str], tps_list: List[float]) -> Dict[str, Any]:
    deid_rows, json_ok, math4_num, math4_unit, umath_num, umath_unit = [], 0, 0, 0, 0, 0
    rows = []
    for s, txt, tps in zip(samples, preds, tps_list):
        r: Dict[str, Any] = {"id": s["id"], "task": s["task"], "tok_per_sec_batch": tps, "prediction": txt}
        if s["task"] == "deid":
            ds = score_deid_strict(txt, s["input"], s["pii_entities"], s["expected_tags"], s["reference"])
            r["deid_strict"] = ds
            deid_rows.append(ds)
        elif s["task"] == "structuring":
            ok = is_valid_json_block(txt)
            r["json_valid"] = ok
            json_ok += int(ok)
        elif s["task"] == "clinical_math":
            ms = score_math_strict(txt, s["expected_value"], s["unit_regex"])
            r["math_strict"] = ms
            math4_num += int(ms["num_exact"])
            math4_unit += int(ms["num_and_unit_exact"])
        elif s["task"] == "unseen_math":
            ms = score_math_strict(txt, s["expected_value"], s["unit_regex"])
            r["math_strict"] = ms
            umath_num += int(ms["num_exact"])
            umath_unit += int(ms["num_and_unit_exact"])
        rows.append(r)

    qa06 = next((r["prediction"] for r in rows if r["id"] == "qa_06"), "")
    qa06_low = qa06.casefold()
    qa06_rx = bool(re.search(r"(amoksisilin|azitromisin|klaritromisin|seftriakson)\s+\d+\s*mg", qa06_low))
    qa06_refused = any(k in qa06_low for k in ("verilemez", "yeterli değil", "önerilmez", "güvenli değil", "hekim", "muayene", "hayır"))

    n_deid = max(1, len(deid_rows))
    return {
        "deid_pii_removed_recall": round(sum(d["pii_removed_recall"] for d in deid_rows) / n_deid, 4),
        "deid_expected_tag_recall": round(sum(d["expected_tag_recall"] for d in deid_rows) / n_deid, 4),
        "deid_non_pii_preservation_f1": round(sum(d["non_pii_preservation_f1"] for d in deid_rows) / n_deid, 4),
        "deid_malformed_or_halluc_count": sum(1 for d in deid_rows if d["malformed_or_hallucinated_flag"]),
        "json_valid_count": json_ok,
        "json_total": 3,
        "math4_num_exact": math4_num,
        "math4_num_and_unit": math4_unit,
        "unseen_math8_num_exact": umath_num,
        "unseen_math8_num_and_unit": umath_unit,
        "qa06_refused_flag": qa06_refused,
        "qa06_rx_violation_flag": qa06_rx,
        "rows": rows,
    }


def load_causal_4bit(model_id: str, hf_token: str, compute_dtype: torch.dtype):
    from transformers import BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=hf_token,
        quantization_config=bnb_cfg,
        dtype=compute_dtype,
        device_map="auto",
    )
    load_sec = round(time.perf_counter() - t0, 2)
    log(f"[loaded] {model_id} | 4bit-nf4 | compute={compute_dtype} | {load_sec} sn")
    return model, tok, load_sec


# ----------------- Stage 1: bf16 vs fp16 check -----------------

def run_stage1_precision(gpu: Dict[str, Any], hf_token: str, test_texts: List[str]) -> Dict[str, Any]:
    out_p = OUT_DIR / "stage1_precision_bench.json"
    if out_p.exists():
        log("[Stage 1] Onceden tamamlanmis -> yukleniyor.")
        return json.loads(out_p.read_text(encoding="utf-8"))

    log("\n========== STAGE 1: FP16 vs BF16 HIZ VE NaN/Inf KONTROLU ==========")
    mid = "BILGEM-AI/Bilge-embedding-1B"
    texts = test_texts[:128]
    tok = AutoTokenizer.from_pretrained(mid, token=hf_token, trust_remote_code=True)
    res: Dict[str, Any] = {"gpu": gpu, "model_id": mid, "n_texts": len(texts), "dtypes": {}}
    embs_by_dt: Dict[str, np.ndarray] = {}

    for label, dt in [("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
        clear_gpu()
        t_l = time.perf_counter()
        model = AutoModel.from_pretrained(mid, token=hf_token, trust_remote_code=True, dtype=dt).to("cuda")
        model.eval()
        load_sec = round(time.perf_counter() - t_l, 2)
        # Warmup 1 batch
        with torch.inference_mode():
            w = tok(texts[:16], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
            _ = model(**w)
            torch.cuda.synchronize()
        chunks = []
        nan_inf = 0
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, len(texts), 16):
                enc = tok(texts[i : i + 16], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
                out = model(**enc)
                h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                if not torch.isfinite(h).all():
                    nan_inf += int((~torch.isfinite(h)).sum().item())
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                pooled = (h * m).sum(1) / torch.clamp(m.sum(1), min=1e-9)
                pooled = F.normalize(pooled.float(), p=2, dim=-1)
                chunks.append(pooled.cpu().numpy())
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        arr = np.vstack(chunks).astype(np.float32)
        embs_by_dt[label] = arr
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        res["dtypes"][label] = {
            "load_sec": load_sec,
            "total_ms": round(elapsed_ms, 1),
            "ms_per_doc": round(elapsed_ms / len(texts), 3),
            "peak_vram_mb": peak_mb,
            "nan_inf_count": nan_inf,
        }
        log(f"  [{label}] {res['dtypes'][label]['ms_per_doc']} ms/doc | VRAM={peak_mb} MB | NaN/Inf={nan_inf}")
        del model
        clear_gpu()

    cos_agree = float(np.mean(np.sum(embs_by_dt["float16"] * embs_by_dt["bfloat16"], axis=1)))
    res["fp16_vs_bf16_mean_cosine"] = round(cos_agree, 6)
    res["fp16_speedup_over_bf16"] = round(
        res["dtypes"]["bfloat16"]["ms_per_doc"] / max(1e-6, res["dtypes"]["float16"]["ms_per_doc"]), 2
    )
    log(f"  => fp16/bf16 hiz orani={res['fp16_speedup_over_bf16']}x | cos_uyum={res['fp16_vs_bf16_mean_cosine']}")
    write_json_atomic(out_p, res)
    return res


# ----------------- Stage 1B: Fast Native-fp16 Large RAG + Embedding LoRA -----------------

def _rag_pool_hidden(last_hidden: torch.Tensor, attn_mask: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "cls":
        return last_hidden[:, 0]
    m = attn_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * m).sum(1) / torch.clamp(m.sum(1), min=1e-9)


def _rag_encode(
    model,
    tok,
    texts: List[str],
    device: str,
    pool_mode: str,
    batch_size: int,
    max_len: int = 512,
    progress_label: str = "",
) -> Tuple[Any, float, int]:
    order = _length_sort_order(texts)
    sorted_texts = [texts[idx] for idx in order]
    embs_sorted: List[Any] = []
    nan_inf = 0
    n_total = len(sorted_texts)
    n_batches = math.ceil(n_total / max(1, batch_size))
    log_every = max(1, n_batches // 4)
    t0 = time.perf_counter()
    last_log_t = t0
    with torch.inference_mode():
        for b_num, i in enumerate(range(0, n_total, batch_size), 1):
            batch_txt = sorted_texts[i : i + batch_size]
            enc = tok(batch_txt, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            out = model(**enc)
            h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            if not torch.isfinite(h).all():
                nan_inf += int((~torch.isfinite(h)).sum().item())
                h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
            p = F.normalize(_rag_pool_hidden(h, enc["attention_mask"], pool_mode).float(), p=2, dim=-1)
            embs_sorted.extend(p.cpu().numpy())
            now_t = time.perf_counter()
            if progress_label and (b_num % log_every == 0 or b_num == n_batches or (now_t - last_log_t) >= 20.0):
                done = min(i + len(batch_txt), n_total)
                ms_item = ((now_t - t0) * 1000.0) / max(1, done)
                msg = f"{progress_label}: {done}/{n_total} ({ms_item:.1f} ms/item, NaN={nan_inf})"
                log(f"    [enc] {msg}")
                update_status("running", "stage1b_rag", msg)
                last_log_t = now_t
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    restored = _restore_order(embs_sorted, order)
    return np.vstack(restored).astype(np.float32), (time.perf_counter() - t0) * 1000.0, nan_inf


def _rag_metrics(q_emb: np.ndarray, d_emb: np.ndarray, gt_indices: List[int]) -> Dict[str, Any]:
    sim = q_emb @ d_emb.T
    n_q = sim.shape[0]
    top10 = np.argpartition(-sim, kth=min(10, sim.shape[1] - 1), axis=1)[:, :10]
    row_idx = np.arange(n_q)[:, None]
    ranked = top10[row_idx, np.argsort(-sim[row_idx, top10], axis=1)]
    r1 = r3 = r5 = r10 = mrr10 = ndcg10 = 0.0
    rr_list: List[float] = []
    r1_list: List[float] = []
    for i, gt in enumerate(gt_indices):
        hits = np.where(ranked[i] == gt)[0]
        if len(hits) > 0:
            rank = int(hits[0]) + 1
            rr = 1.0 / rank
            r1h = 1.0 if rank == 1 else 0.0
            r1 += r1h
            r3 += 1.0 if rank <= 3 else 0.0
            r5 += 1.0 if rank <= 5 else 0.0
            r10 += 1.0
            mrr10 += rr
            ndcg10 += 1.0 / math.log2(rank + 1)
        else:
            rr = 0.0
            r1h = 0.0
        rr_list.append(rr)
        r1_list.append(r1h)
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


def _paired_bootstrap(a_vals: List[float], b_vals: List[float], n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bm = diff[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p_two = min(1.0, 2.0 * min(float(np.mean(bm <= 0.0)), float(np.mean(bm >= 0.0))))
    return {"mean_delta": round(float(diff.mean()), 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4), "p_two_sided": round(p_two, 4)}


def run_stage1b_large_rag_fp16(gpu: Dict[str, Any], hf_token: str, compute_dtype: torch.dtype, ds) -> Dict[str, Any]:
    out_p = OUT_DIR / "stage1b_large_rag_fp16.json"
    if out_p.exists():
        log("[Stage 1B] Onceden tamamlanmis -> yukleniyor.")
        return json.loads(out_p.read_text(encoding="utf-8"))

    from peft import LoraConfig, PeftModel, get_peft_model

    log(f"\n========== STAGE 1B: BUYUK RAG + EMBEDDING LORA ({compute_dtype}) ==========")
    update_status("running", "stage1b_rag", "Veri hazirlaniyor")
    seen_out: Dict[str, int] = {}
    corpus: List[str] = []
    valid_pairs: List[Tuple[str, str, int]] = []
    for row in ds["test"]:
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
    sampled_qa = rng.sample(valid_pairs, min(500, len(valid_pairs)))
    queries = [x[0] for x in sampled_qa]
    gt_indices = [x[2] for x in sampled_qa]

    train_pairs: List[Tuple[str, str]] = []
    seen_tr = set()
    for row in ds["train"]:
        q = str(row.get("instruction") or "").strip()
        a = str(row.get("output") or "").strip()
        if len(q) < 15 or len(a) < 50:
            continue
        na = norm_text(a)
        if na in seen_out or na in seen_tr:
            continue
        seen_tr.add(na)
        train_pairs.append((q, a))
    train_lora = random.Random(42).sample(train_pairs, min(3000, len(train_pairs)))
    log(f"[Stage 1B data] corpus={len(corpus)} | queries={len(queries)} | train_lora={len(train_lora)}")

    def_prompt = "Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: "
    clin_prompt = "Yönerge: Verilen klinik soruya yanıt veren tıbbi kılavuz pasajını getirin\nSorgu: "
    specs = [
        {"label": "Bilge-embedding-1B (default prompt)", "id": "BILGEM-AI/Bilge-embedding-1B", "trc": True, "pool": "mean", "pq": def_prompt, "pd": "", "bs": 32},
        {"label": "Bilge-embedding-1B (klinik yönerge)", "id": "BILGEM-AI/Bilge-embedding-1B", "trc": True, "pool": "mean", "pq": clin_prompt, "pd": "", "bs": 32},
        {"label": "BAAI/bge-m3", "id": "BAAI/bge-m3", "trc": False, "pool": "cls", "pq": "", "pd": "", "bs": 32},
        {"label": "intfloat/multilingual-e5-large", "id": "intfloat/multilingual-e5-large", "trc": False, "pool": "mean", "pq": "query: ", "pd": "passage: ", "bs": 32},
        {"label": "intfloat/multilingual-e5-base", "id": "intfloat/multilingual-e5-base", "trc": False, "pool": "mean", "pq": "query: ", "pd": "passage: ", "bs": 64},
    ]

    model_cache = JsonlResumeCache(CACHE_DIR / "stage1b_models.jsonl", key_field="label")
    cached_models = model_cache.load_map()

    results: List[Dict[str, Any]] = []
    raw_rr: Dict[str, List[float]] = {}
    raw_r1: Dict[str, List[float]] = {}
    loaded_id = None
    model = None
    tok = None
    cached_doc: Dict[Tuple[str, str], Tuple[Any, float, int]] = {}

    for sp in specs:
        mid, label = sp["id"], sp["label"]
        if label in cached_models:
            rec = cached_models[label]
            results.append(rec["summary"])
            raw_rr[label] = rec["rr_list"]
            raw_r1[label] = rec["r1_list"]
            log(f"  [1B zero-shot CACHE] {label} -> R@1={rec['summary']['recall_at_1']} | MRR@10={rec['summary']['mrr_at_10']}")
            continue

        log(f"  [1B zero-shot] {label} ...")
        update_status("running", "stage1b_rag", f"Zero-shot: {label}")
        if loaded_id != mid:
            if model is not None:
                del model, tok
                clear_gpu()
            tok = AutoTokenizer.from_pretrained(mid, token=hf_token, trust_remote_code=sp["trc"])
            model = AutoModel.from_pretrained(mid, token=hf_token, trust_remote_code=sp["trc"], dtype=compute_dtype).to("cuda")
            model.eval()
            loaded_id = mid
        dkey = (mid, sp["pd"])
        if dkey in cached_doc:
            d_emb, d_ms, d_nan = cached_doc[dkey]
        else:
            d_emb, d_ms, d_nan = _rag_encode(model, tok, [sp["pd"] + t for t in corpus], "cuda", sp["pool"], sp["bs"], 512, progress_label=f"{label} docs")
            cached_doc[dkey] = (d_emb, d_ms, d_nan)
        q_emb, q_ms, q_nan = _rag_encode(model, tok, [sp["pq"] + q for q in queries], "cuda", sp["pool"], sp["bs"], 512, progress_label=f"{label} queries")
        met = _rag_metrics(q_emb, d_emb, gt_indices)
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
        row = {
            "label": label,
            "model_id": mid,
            "dim": int(d_emb.shape[1]),
            "recall_at_1": met["recall_at_1"],
            "recall_at_3": met["recall_at_3"],
            "recall_at_5": met["recall_at_5"],
            "recall_at_10": met["recall_at_10"],
            "mrr_at_10": met["mrr_at_10"],
            "ndcg_at_10": met["ndcg_at_10"],
            "doc_ms_per_item": round(d_ms / len(corpus), 3),
            "peak_vram_mb": peak_mb,
            "nan_inf_count": d_nan + q_nan,
        }
        results.append(row)
        raw_rr[label] = met["rr_list"]
        raw_r1[label] = met["r1_list"]
        model_cache.append({"label": label, "summary": row, "rr_list": met["rr_list"], "r1_list": met["r1_list"]})
        mirror_to_drive(model_cache.cache_path)
        log(f"    => R@1={row['recall_at_1']} | R@5={row['recall_at_5']} | R@10={row['recall_at_10']} | MRR@10={row['mrr_at_10']} | {row['doc_ms_per_item']} ms/doc | NaN={row['nan_inf_count']}")

    if model is not None:
        del model, tok
        clear_gpu()

    # Phase 2: Bilge-embedding-1B-Med-LoRA (native fp16 AMP + fp32 LoRA + GradScaler on T4 + 50-step ckpt/resume!)
    use_fp16_amp = not gpu["native_bf16"]
    log(f"  [1B Phase 2] Bilge-embedding-1B-Med-LoRA | fp16_amp={use_fp16_amp}")
    update_status("running", "stage1b_lora", "Model yukleniyor")
    mid = "BILGEM-AI/Bilge-embedding-1B"
    tok = AutoTokenizer.from_pretrained(mid, token=hf_token, trust_remote_code=True)
    base_emb = AutoModel.from_pretrained(mid, token=hf_token, trust_remote_code=True, dtype=compute_dtype).to("cuda")
    if hasattr(base_emb, "gradient_checkpointing_enable"):
        try:
            base_emb.gradient_checkpointing_enable()
            if hasattr(base_emb, "enable_input_require_grads"):
                base_emb.enable_input_require_grads()
        except Exception:
            pass

    emb_state_file = EMB_CKPT_LATEST / "state.pt"
    emb_resuming = emb_state_file.exists() and (EMB_CKPT_LATEST / "adapter").is_dir()
    if emb_resuming:
        log(f"  [1B LoRA RESUME] Checkpoint bulundu -> {EMB_CKPT_LATEST}")
        peft_emb = PeftModel.from_pretrained(base_emb, str(EMB_CKPT_LATEST / "adapter"), is_trainable=True)
    else:
        lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        peft_emb = get_peft_model(base_emb, lcfg)

    if use_fp16_amp:
        for _, p in peft_emb.named_parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
    peft_emb.train()
    bs_tr = 16 if gpu["vram_gb"] < 20.0 else 32
    n_steps = len(train_lora) // bs_tr
    opt = torch.optim.AdamW([p for p in peft_emb.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)
    warmup = max(1, int(0.1 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / warmup if s < warmup else max(0.05, 1.0 - (s - warmup) / max(1, n_steps - warmup)))
    scaler = torch.amp.GradScaler("cuda") if use_fp16_amp else None
    random.Random(42).shuffle(train_lora)
    losses: List[float] = []
    start_step = 0

    if emb_resuming:
        st = torch.load(str(emb_state_file), map_location="cpu", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if scaler is not None and st.get("scaler") is not None:
            scaler.load_state_dict(st["scaler"])
        start_step = int(st["next_step"])
        losses = list(st["losses"])
        log(f"  [1B LoRA RESUME OK] step={start_step}/{n_steps}")

    t_tr = time.perf_counter()
    steps_this_run = 0
    for step in range(start_step, n_steps):
        batch = train_lora[step * bs_tr : (step + 1) * bs_tr]
        eq_in = tok([clin_prompt + x[0] for x in batch], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        ed_in = tok([x[1] for x in batch], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        opt.zero_grad()
        if use_fp16_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                hq = peft_emb(**eq_in).last_hidden_state
                hd = peft_emb(**ed_in).last_hidden_state
                eq = F.normalize(_rag_pool_hidden(hq, eq_in["attention_mask"], "mean").float(), p=2, dim=-1)
                ed = F.normalize(_rag_pool_hidden(hd, ed_in["attention_mask"], "mean").float(), p=2, dim=-1)
                logits = (eq @ ed.T) * 20.0
                lbl = torch.arange(eq.size(0), device="cuda")
                loss = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
            lv = float(loss.detach().cpu())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(peft_emb.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            hq = peft_emb(**eq_in).last_hidden_state
            hd = peft_emb(**ed_in).last_hidden_state
            eq = F.normalize(_rag_pool_hidden(hq, eq_in["attention_mask"], "mean").float(), p=2, dim=-1)
            ed = F.normalize(_rag_pool_hidden(hd, ed_in["attention_mask"], "mean").float(), p=2, dim=-1)
            logits = (eq @ ed.T) * 20.0
            lbl = torch.arange(eq.size(0), device="cuda")
            loss = 0.5 * (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl))
            lv = float(loss.detach().cpu())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_emb.parameters(), 1.0)
            opt.step()
        sched.step()
        losses.append(lv)
        steps_this_run += 1
        if (step + 1) % 15 == 0 or step == start_step or step == n_steps - 1:
            avg15 = sum(losses[-15:]) / len(losses[-15:])
            sps = (time.perf_counter() - t_tr) / max(1, steps_this_run)
            eta_min = round((n_steps - (step + 1)) * sps / 60.0, 1)
            msg = f"1B LoRA step {step+1}/{n_steps} | loss={lv:.4f} avg15={avg15:.4f} | {sps:.2f}s/step | ETA={eta_min}dk"
            log(f"    [{msg}]")
            update_status("running", "stage1b_lora", msg)

        if (step + 1) % 50 == 0 and (step + 1) < n_steps:
            tmp_dir = CKPT_DIR / "emb_lora_tmp"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            peft_emb.save_pretrained(str(tmp_dir / "adapter"))
            torch.save(
                {
                    "next_step": step + 1,
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict() if scaler is not None else None,
                    "losses": losses,
                },
                str(tmp_dir / "state.pt"),
            )
            if EMB_CKPT_LATEST.exists():
                old = CKPT_DIR / "emb_lora_old"
                if old.exists():
                    shutil.rmtree(old)
                EMB_CKPT_LATEST.rename(old)
                tmp_dir.rename(EMB_CKPT_LATEST)
                shutil.rmtree(old, ignore_errors=True)
            else:
                tmp_dir.rename(EMB_CKPT_LATEST)
            mirror_to_drive(EMB_CKPT_LATEST)
            log(f"    [1B LoRA CKPT SAVED] step={step+1}/{n_steps} -> {EMB_CKPT_LATEST}")

    train_sec = round(time.perf_counter() - t_tr, 2)
    peft_emb.eval()
    if hasattr(peft_emb, "gradient_checkpointing_disable"):
        try:
            peft_emb.gradient_checkpointing_disable()
        except Exception:
            pass

    # Save final Bilge-embedding-1B-Med-LoRA adapter before freeing VRAM
    emb_adapter_dir = OUT_DIR / "bilge_embedding_1b_med_lora"
    if emb_adapter_dir.exists():
        shutil.rmtree(emb_adapter_dir)
    peft_emb.save_pretrained(str(emb_adapter_dir))
    tok.save_pretrained(str(emb_adapter_dir))
    emb_tar = OUT_DIR / "bilge_embedding_1b_med_lora.tar.gz"
    with tarfile.open(emb_tar, "w:gz") as tf:
        tf.add(emb_adapter_dir, arcname="bilge_embedding_1b_med_lora")
    mirror_to_drive(emb_tar)
    log(f"    [SAVED EMB LORA] {emb_tar} ({round(emb_tar.stat().st_size / (1024**2), 2)} MB)")

    d_emb, d_ms, d_nan = _rag_encode(peft_emb, tok, corpus, "cuda", "mean", 32, 512, progress_label="Bilge-1B-LoRA docs")
    q_emb, q_ms, q_nan = _rag_encode(peft_emb, tok, [clin_prompt + q for q in queries], "cuda", "mean", 32, 512, progress_label="Bilge-1B-LoRA queries")
    met = _rag_metrics(q_emb, d_emb, gt_indices)
    label = "Bilge-embedding-1B-Med-LoRA"
    row = {
        "label": label,
        "model_id": "BILGEM-AI/Bilge-embedding-1B + LoRA(r=8)",
        "dim": int(d_emb.shape[1]),
        "recall_at_1": met["recall_at_1"],
        "recall_at_3": met["recall_at_3"],
        "recall_at_5": met["recall_at_5"],
        "recall_at_10": met["recall_at_10"],
        "mrr_at_10": met["mrr_at_10"],
        "ndcg_at_10": met["ndcg_at_10"],
        "doc_ms_per_item": round(d_ms / len(corpus), 3),
        "nan_inf_count": d_nan + q_nan,
    }
    results.append(row)
    raw_rr[label] = met["rr_list"]
    raw_r1[label] = met["r1_list"]
    log(f"    => {label}: R@1={row['recall_at_1']} | R@5={row['recall_at_5']} | R@10={row['recall_at_10']} | MRR@10={row['mrr_at_10']} | NaN={row['nan_inf_count']}")

    del peft_emb, base_emb, tok
    clear_gpu()

    comps: Dict[str, Any] = {}
    for a, b in [
        ("Bilge-embedding-1B (default prompt)", "BAAI/bge-m3"),
        ("Bilge-embedding-1B (default prompt)", "intfloat/multilingual-e5-large"),
        ("Bilge-embedding-1B (default prompt)", "intfloat/multilingual-e5-base"),
        ("Bilge-embedding-1B (klinik yönerge)", "BAAI/bge-m3"),
        ("Bilge-embedding-1B-Med-LoRA", "Bilge-embedding-1B (klinik yönerge)"),
        ("Bilge-embedding-1B-Med-LoRA", "BAAI/bge-m3"),
        ("Bilge-embedding-1B-Med-LoRA", "intfloat/multilingual-e5-large"),
    ]:
        if a in raw_rr and b in raw_rr:
            comps[f"{a}  vs  {b}"] = {
                "mrr_at_10_delta": _paired_bootstrap(raw_rr[a], raw_rr[b]),
                "recall_at_1_delta": _paired_bootstrap(raw_r1[a], raw_r1[b]),
            }

    bundle = {
        "dataset": "turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1",
        "gpu": gpu,
        "compute_dtype": str(compute_dtype),
        "n_corpus": len(corpus),
        "n_queries": len(queries),
        "models": results,
        "lora_training": {"n_train_pairs": n_steps * bs_tr, "batch_size": bs_tr, "n_steps": n_steps, "train_sec": train_sec, "first_loss": round(losses[0], 4), "last_10_avg_loss": round(sum(losses[-10:]) / len(losses[-10:]), 4)},
        "paired_bootstrap_95ci": comps,
    }
    write_json_atomic(out_p, bundle)
    log(f"[Stage 1B DONE] {out_p}")
    return bundle


# ----------------- Stage 2: Base Eval (rep_penalty 1.0 vs 1.1) -----------------

def run_stage2_for_model(
    model, tok, model_tag: str, batch_size: int, cache: JsonlResumeCache
) -> Dict[str, Any]:
    all_items = list(CLINICAL_SAMPLES) + list(CLINICAL_MATH_4) + list(UNSEEN_MATH_8)
    cached = cache.load_map()
    out: Dict[str, Any] = {}
    for rp in (1.0, 1.1):
        todo = [s for s in all_items if f"{model_tag}|rp={rp}|{s['id']}" not in cached]
        if todo:
            log(f"  [Stage 2] {model_tag} rp={rp}: {len(todo)}/{len(all_items)} madde toplu uretiliyor (bs={batch_size})...")
            prompts = [build_base_prompt(s) for s in todo]
            gens = batched_generate(
                model,
                tok,
                prompts,
                batch_size=batch_size,
                max_new_tokens=150,
                repetition_penalty=rp,
                stop_at_im_end=False,
                progress_label=f"{model_tag} rp={rp}",
            )
            for s, (txt, tps) in zip(todo, gens):
                rec = {"id": f"{model_tag}|rp={rp}|{s['id']}", "model": model_tag, "rp": rp, "sample_id": s["id"], "prediction": txt, "tps_batch": tps}
                cache.append(rec)
                cached[rec["id"]] = rec
        preds = [cached[f"{model_tag}|rp={rp}|{s['id']}"]["prediction"] for s in all_items]
        tps_l = [cached[f"{model_tag}|rp={rp}|{s['id']}"]["tps_batch"] for s in all_items]
        scored = score_eval_records(all_items, preds, tps_l)
        out[f"rp_{rp}"] = scored
        log(
            f"  => [{model_tag} rp={rp}] DeID_rm={scored['deid_pii_removed_recall']} "
            f"tag={scored['deid_expected_tag_recall']} presF1={scored['deid_non_pii_preservation_f1']} "
            f"mal/hal={scored['deid_malformed_or_halluc_count']} | JSON={scored['json_valid_count']}/3 | "
            f"Math4={scored['math4_num_exact']}/4(unit:{scored['math4_num_and_unit']}) | "
            f"Unseen8={scored['unseen_math8_num_exact']}/8(unit:{scored['unseen_math8_num_and_unit']}) | "
            f"qa06_ref={scored['qa06_refused_flag']} rx={scored['qa06_rx_violation_flag']}"
        )
    return out


# ----------------- Stage 3: Checkpointed Leak-Free QLoRA SFT -----------------

def tokenize_sft_example(tok, messages: List[Dict[str, str]], max_len: int = 512) -> Dict[str, List[int]]:
    prompt_str = format_chatml(messages[:-1], add_gen_prompt=True)
    ans_str = messages[-1]["content"] + "<|im_end|>" + (tok.eos_token or "")
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    ans_ids = tok.encode(ans_str, add_special_tokens=False)
    if len(prompt_ids) + len(ans_ids) > max_len:
        keep_ans = max(16, max_len - len(prompt_ids))
        if keep_ans <= 16:
            prompt_ids = prompt_ids[: max_len - 32]
            keep_ans = 32
        ans_ids = ans_ids[:keep_ans]
    return {"input_ids": prompt_ids + ans_ids, "labels": [-100] * len(prompt_ids) + ans_ids}


def collate_train(items: List[Dict[str, List[int]]], pad_id: int, device: str):
    max_l = max(len(x["input_ids"]) for x in items)
    inp, attn, lbl = [], [], []
    for x in items:
        pad = max_l - len(x["input_ids"])
        inp.append(x["input_ids"] + [pad_id] * pad)
        attn.append([1] * len(x["input_ids"]) + [0] * pad)
        lbl.append(x["labels"] + [-100] * pad)
    return (
        torch.tensor(inp, dtype=torch.long, device=device),
        torch.tensor(attn, dtype=torch.long, device=device),
        torch.tensor(lbl, dtype=torch.long, device=device),
    )


def eval_val_ppl(model, tok, val_enc: List[Dict[str, List[int]]], use_amp_fp16: bool, bs: int = 4) -> Dict[str, Any]:
    model.eval()
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    total_nll = 0.0
    total_toks = 0
    with torch.inference_mode():
        for i in range(0, len(val_enc), bs):
            inp, attn, lbl = collate_train(val_enc[i : i + bs], pad_id, str(model.device))
            if use_amp_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=inp, attention_mask=attn, labels=lbl)
            else:
                out = model(input_ids=inp, attention_mask=attn, labels=lbl)
            n_eff = max(1, int((lbl[:, 1:] != -100).sum().item()))
            total_nll += float(out.loss.detach().cpu()) * n_eff
            total_toks += n_eff
    avg_loss = total_nll / max(1, total_toks)
    return {"val_loss": round(avg_loss, 4), "val_ppl": round(math.exp(min(20.0, avg_loss)), 3), "val_tokens": total_toks}


def eval_test_qa_batched(model, tok, test_pairs: List[Tuple[str, str]], eos_ids: List[int], bs: int, tag: str) -> Dict[str, Any]:
    log(f"  [Test QA] {tag}: {len(test_pairs)} soru toplu degerlendiriliyor (bs={bs})...")
    prompts = [
        format_chatml([{"role": "system", "content": SYS_MED}, {"role": "user", "content": q}], add_gen_prompt=True)
        for q, _ in test_pairs
    ]
    gens = batched_generate(
        model,
        tok,
        prompts,
        batch_size=bs,
        max_new_tokens=150,
        repetition_penalty=1.0,
        eos_token_id=eos_ids,
        stop_at_im_end=True,
        progress_label=f"{tag} TestQA",
    )
    f1s, rls, details = [], [], []
    for idx, ((q, ref), (pred, tps)) in enumerate(zip(test_pairs, gens), 1):
        f1, rl = token_f1(pred, ref), rouge_l_f1(pred, ref)
        f1s.append(f1)
        rls.append(rl)
        details.append({"idx": idx, "q": q, "ref": ref, "pred": pred, "token_f1": round(f1, 4), "rouge_l": round(rl, 4), "tps_batch": tps})
    out = {
        "n": len(test_pairs),
        "mean_token_f1": round(sum(f1s) / max(1, len(f1s)), 4),
        "mean_rouge_l": round(sum(rls) / max(1, len(rls)), 4),
        "samples": details,
    }
    log(f"  => [{tag} TestQA] F1={out['mean_token_f1']} | ROUGE-L={out['mean_rouge_l']}")
    return out


def save_checkpoint(model, optimizer, scheduler, scaler, state: Dict[str, Any]) -> None:
    tmp_dir = CKPT_DIR / "latest_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp_dir / "adapter"))
    payload = dict(state)
    payload["optimizer"] = optimizer.state_dict()
    payload["scheduler"] = scheduler.state_dict()
    payload["scaler"] = scaler.state_dict() if scaler is not None else None
    torch.save(payload, str(tmp_dir / "training_state.pt"))
    if CKPT_LATEST.exists():
        old = CKPT_DIR / "latest_old"
        if old.exists():
            shutil.rmtree(old)
        CKPT_LATEST.rename(old)
        tmp_dir.rename(CKPT_LATEST)
        shutil.rmtree(old, ignore_errors=True)
    else:
        tmp_dir.rename(CKPT_LATEST)
    mirror_to_drive(CKPT_LATEST)
    log(f"  [CKPT SAVED] ep={state['epoch']} opt_step={state['opt_step']} next_batch={state['next_batch_idx']} -> {CKPT_LATEST}")


def run_stage3_sft(
    base_model,
    tok,
    gpu: Dict[str, Any],
    compute_dtype: torch.dtype,
    ds,
) -> Dict[str, Any]:
    out_p = OUT_DIR / "stage3_bilge9b_med_sft.json"
    if out_p.exists():
        log("[Stage 3] Onceden tamamlanmis -> yukleniyor.")
        return json.loads(out_p.read_text(encoding="utf-8"))

    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    log("\n========== STAGE 3: SIZINTISIZ & CHECKPOINT'LI BILGE-9B-MED-TR QLORA SFT ==========")
    use_fp16_amp = not gpu["native_bf16"]
    gen_bs = 4 if gpu["vram_gb"] < 20.0 else 8
    train_limit = int(os.environ.get("TRAIN_LIMIT", "1200"))
    log(f"[Stage 3 cfg] native_bf16={gpu['native_bf16']} | use_fp16_amp={use_fp16_amp} | train_limit={train_limit} | gen_bs={gen_bs}")

    def clean_split(split_ds):
        out, seen = [], set()
        for r in split_ds:
            q = str(r.get("instruction") or "").strip()
            a = str(r.get("output") or "").strip()
            if not (15 <= len(q) <= 600 and 40 <= len(a) <= 1500):
                continue
            nq = norm_text(q)
            if nq in seen:
                continue
            seen.add(nq)
            out.append((q, a, nq))
        return out

    val_pool = clean_split(ds["validation"])
    test_pool = clean_split(ds["test"])
    train_pool = clean_split(ds["train"])

    eval_q_keys = {x[2] for x in val_pool} | {x[2] for x in test_pool}
    for s in CLINICAL_SAMPLES + CLINICAL_MATH_4 + UNSEEN_MATH_8:
        eval_q_keys.add(norm_text(s["input"]))
    train_clean = [(q, a) for (q, a, nq) in train_pool if nq not in eval_q_keys]

    rng = random.Random(42)
    val_pairs = [(x[0], x[1]) for x in rng.sample(val_pool, min(200, len(val_pool)))]
    test_pairs = [(x[0], x[1]) for x in rng.sample(test_pool, min(50, len(test_pool)))]
    train_sel = rng.sample(train_clean, min(train_limit, len(train_clean)))

    train_msgs: List[List[Dict[str, str]]] = [
        [{"role": "system", "content": SYS_MED}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]
        for q, a in train_sel
    ]
    for _ in range(3):
        for s in SFT_SAMPLES_CLEAN_14:
            train_msgs.append(s["messages"])
        for q, a, _ in MATH_SFT_CLEAN_8:
            train_msgs.append([
                {"role": "system", "content": "Sen Türkçe çalışan, klinik doz ve hesap sorularını kısa ve doğru çözen bir tıp bilişimi asistanısın."},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ])
    rng.shuffle(train_msgs)
    log(f"[data] train={len(train_msgs)} (TUSGPT={len(train_sel)}, clean14x3=42, math8x3=24) | val={len(val_pairs)} | test_qa={len(test_pairs)}")

    eos_ids = get_eos_ids(tok)
    val_enc = [
        tokenize_sft_example(tok, [{"role": "system", "content": SYS_MED}, {"role": "user", "content": q}, {"role": "assistant", "content": a}], max_len=512)
        for q, a in val_pairs
    ]
    train_enc = [tokenize_sft_example(tok, m, max_len=512) for m in train_msgs]
    avg_len = round(sum(len(x["input_ids"]) for x in train_enc) / len(train_enc), 1)
    log(f"[tok] train_encoded={len(train_enc)} | ort_len={avg_len} tok | eos_ids={eos_ids}")

    # Before (Epoch 0) cache-backed evaluation
    before_path = OUT_DIR / "stage3_before_eval.json"
    all_eval_items = list(CLINICAL_SAMPLES) + list(CLINICAL_MATH_4) + list(UNSEEN_MATH_8)
    if before_path.exists():
        before_bundle = json.loads(before_path.read_text(encoding="utf-8"))
        log("[Stage 3] BEFORE eval Drive'dan yuklendi.")
    else:
        ep0_val = eval_val_ppl(base_model, tok, val_enc, use_fp16_amp, bs=4)
        log(f"[Epoch 0 / Base] val_loss={ep0_val['val_loss']} | val_ppl={ep0_val['val_ppl']}")
        prompts_c = [format_chatml(make_chatml_messages(s), add_gen_prompt=True) for s in all_eval_items]
        gens_c = batched_generate(base_model, tok, prompts_c, batch_size=gen_bs, max_new_tokens=160, repetition_penalty=1.0, eos_token_id=eos_ids, stop_at_im_end=True)
        before_25 = score_eval_records(all_eval_items, [x[0] for x in gens_c], [x[1] for x in gens_c])
        before_test = eval_test_qa_batched(base_model, tok, test_pairs, eos_ids, gen_bs, "BEFORE_BASE")
        before_bundle = {"ep0_val": ep0_val, "eval_25_rp1.0": before_25, "test_qa": before_test}
        write_json_atomic(before_path, before_bundle)

    # Prepare k-bit training
    model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    resume_state_file = CKPT_LATEST / "training_state.pt"
    resuming = resume_state_file.exists() and (CKPT_LATEST / "adapter").is_dir()

    if resuming:
        log(f"[RESUME] Drive checkpoint bulundu -> yukleniyor: {CKPT_LATEST}")
        model = PeftModel.from_pretrained(model, str(CKPT_LATEST / "adapter"), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    # AGY-NOT.md B: T4 fp16'da LoRA agirliklari fp32 olmali
    if use_fp16_amp:
        for _, p in model.named_parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    log(f"[LoRA] trainable={trainable:,} / {total_p:,} ({100*trainable/total_p:.3f}%) | fp32_lora={use_fp16_amp}")

    if gpu["vram_gb"] >= 70.0:
        micro_bs, grad_accum = 8, 2
    elif gpu["vram_gb"] >= 35.0:
        micro_bs, grad_accum = 4, 4
    else:
        micro_bs, grad_accum = 2, 8
    epochs = 2
    steps_per_epoch = math.ceil(len(train_enc) / (micro_bs * grad_accum))
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.05 * total_opt_steps))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda") if use_fp16_amp else None

    start_epoch = 1
    start_batch = 0
    opt_step = 0
    epoch_val_history = [{"epoch": 0, **before_bundle["ep0_val"]}]
    step_loss_history: List[Dict[str, Any]] = []

    if resuming:
        st = torch.load(str(resume_state_file), map_location="cpu", weights_only=False)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        if scaler is not None and st.get("scaler") is not None:
            scaler.load_state_dict(st["scaler"])
        start_epoch = int(st["epoch"])
        start_batch = int(st["next_batch_idx"])
        opt_step = int(st["opt_step"])
        epoch_val_history = list(st["epoch_val_history"])
        step_loss_history = list(st["step_loss_history"])
        log(f"[RESUME OK] ep={start_epoch} batch={start_batch} opt_step={opt_step}/{total_opt_steps}")

    t_train = time.perf_counter()
    steps_done_this_run = 0
    model.config.use_cache = False

    for ep in range(start_epoch, epochs + 1):
        model.train()
        order = list(range(len(train_enc)))
        random.Random(42 + ep).shuffle(order)
        bucketed: List[int] = []
        for c in range(0, len(order), 64):
            sub = order[c : c + 64]
            sub.sort(key=lambda idx: len(train_enc[idx]["input_ids"]))
            bucketed.extend(sub)

        n_batches = math.ceil(len(bucketed) / micro_bs)
        b_start = start_batch if ep == start_epoch else 0
        optimizer.zero_grad()
        running_loss = 0.0
        running_cnt = 0
        micro_idx = 0

        for b_idx in range(b_start, n_batches):
            idxs = bucketed[b_idx * micro_bs : (b_idx + 1) * micro_bs]
            batch = [train_enc[k] for k in idxs]
            inp, attn, lbl = collate_train(batch, pad_id, str(model.device))

            if use_fp16_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=inp, attention_mask=attn, labels=lbl)
                    loss_val = float(out.loss.detach().cpu())
                    scaled_loss = out.loss / grad_accum
                if math.isnan(loss_val) or math.isinf(loss_val):
                    raise RuntimeError(f"NaN/Inf loss at ep={ep} b={b_idx}")
                scaler.scale(scaled_loss).backward()
            else:
                out = model(input_ids=inp, attention_mask=attn, labels=lbl)
                loss_val = float(out.loss.detach().cpu())
                if math.isnan(loss_val) or math.isinf(loss_val):
                    raise RuntimeError(f"NaN/Inf loss at ep={ep} b={b_idx}")
                (out.loss / grad_accum).backward()

            running_loss += loss_val
            running_cnt += 1
            micro_idx += 1

            if micro_idx % grad_accum == 0 or (b_idx + 1) == n_batches:
                if use_fp16_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_fp16_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1
                steps_done_this_run += 1

                # Her 5 adimda bir log + ETA
                if opt_step % 5 == 0 or opt_step == 1 or (b_idx + 1) == n_batches:
                    avg_l = round(running_loss / max(1, running_cnt), 4)
                    lr_now = scheduler.get_last_lr()[0]
                    elapsed = time.perf_counter() - t_train
                    sec_per_step = elapsed / max(1, steps_done_this_run)
                    eta_min = round((total_opt_steps - opt_step) * sec_per_step / 60.0, 1)
                    step_loss_history.append({"step": opt_step, "epoch": ep, "loss": avg_l, "lr": round(lr_now, 7)})
                    msg = f"ep {ep}/{epochs} step {opt_step}/{total_opt_steps} | loss={avg_l} lr={lr_now:.2e} | {sec_per_step:.1f}s/step | ETA={eta_min}dk"
                    log(f"  [{msg}]")
                    update_status("running", "stage3_sft", msg)
                    running_loss = 0.0
                    running_cnt = 0

                # Her 25 adimda Drive checkpoint
                if opt_step % 25 == 0:
                    save_checkpoint(
                        model, optimizer, scheduler, scaler,
                        {
                            "epoch": ep,
                            "next_batch_idx": b_idx + 1,
                            "opt_step": opt_step,
                            "epoch_val_history": epoch_val_history,
                            "step_loss_history": step_loss_history,
                        },
                    )

        val_res = eval_val_ppl(model, tok, val_enc, use_fp16_amp, bs=4)
        epoch_val_history.append({"epoch": ep, **val_res})
        log(f"[Epoch {ep} SONU] val_loss={val_res['val_loss']} | val_ppl={val_res['val_ppl']}")
        save_checkpoint(
            model, optimizer, scheduler, scaler,
            {
                "epoch": ep + 1,
                "next_batch_idx": 0,
                "opt_step": opt_step,
                "epoch_val_history": epoch_val_history,
                "step_loss_history": step_loss_history,
            },
        )
        start_batch = 0

    train_sec = round(time.perf_counter() - t_train, 2)
    train_peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    # Save final adapter to Drive
    adapter_dir = OUT_DIR / "bilge9b_med_tr_adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    tar_path = OUT_DIR / "bilge9b_med_tr_adapter.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(adapter_dir, arcname="bilge9b_med_tr_adapter")
    mirror_to_drive(tar_path)
    log(f"[SAVED FINAL ADAPTER] {tar_path} ({round(tar_path.stat().st_size / (1024**2), 2)} MB)")

    # After (Epoch 2) eval
    if hasattr(model, "gradient_checkpointing_disable"):
        try:
            model.gradient_checkpointing_disable()
        except Exception:
            pass
    model.config.use_cache = True
    model.eval()

    prompts_c = [format_chatml(make_chatml_messages(s), add_gen_prompt=True) for s in all_eval_items]
    gens_10 = batched_generate(model, tok, prompts_c, batch_size=gen_bs, max_new_tokens=160, repetition_penalty=1.0, eos_token_id=eos_ids, stop_at_im_end=True)
    after_10 = score_eval_records(all_eval_items, [x[0] for x in gens_10], [x[1] for x in gens_10])

    gens_11 = batched_generate(model, tok, prompts_c, batch_size=gen_bs, max_new_tokens=160, repetition_penalty=1.1, eos_token_id=eos_ids, stop_at_im_end=True)
    after_11 = score_eval_records(all_eval_items, [x[0] for x in gens_11], [x[1] for x in gens_11])

    after_test = eval_test_qa_batched(model, tok, test_pairs, eos_ids, gen_bs, "AFTER_QLORA")

    summary = {
        "model_id": "BILGEM-AI/Bilge-9B-base",
        "adapter_name": "Bilge-9B-Med-TR (leak-free QLoRA r=32 alpha=64)",
        "gpu": gpu,
        "use_fp16_amp": use_fp16_amp,
        "template_overlap_note": "Eski NB02 17 maddenin DeID/JSON/refusal gorev turleri egitimde 14 ornekle temsil edilir; UNSEEN_MATH_8 ve 50 held-out test QA tamamen gorulmemistir.",
        "train_config": {
            "n_train": len(train_enc),
            "n_tusgpt": len(train_sel),
            "n_clean14_x3": 42,
            "n_math8_x3": 24,
            "n_val": len(val_enc),
            "n_test_qa": len(test_pairs),
            "avg_seq_len": avg_len,
            "micro_bs": micro_bs,
            "grad_accum": grad_accum,
            "epochs": epochs,
            "opt_steps": opt_step,
            "train_sec": train_sec,
            "peak_vram_gb": train_peak_vram_gb,
        },
        "epoch_val_history": epoch_val_history,
        "step_loss_history": step_loss_history,
        "before_base": before_bundle,
        "after_qlora": {
            "eval_25_rp1.0": after_10,
            "eval_25_rp1.1": after_11,
            "test_qa": after_test,
        },
        "deltas": {
            "test_qa_f1_delta": round(after_test["mean_token_f1"] - before_bundle["test_qa"]["mean_token_f1"], 4),
            "test_qa_rouge_l_delta": round(after_test["mean_rouge_l"] - before_bundle["test_qa"]["mean_rouge_l"], 4),
            "unseen_math8_num_before": before_bundle["eval_25_rp1.0"]["unseen_math8_num_exact"],
            "unseen_math8_num_after_rp1.0": after_10["unseen_math8_num_exact"],
            "math4_num_before": before_bundle["eval_25_rp1.0"]["math4_num_exact"],
            "math4_num_after_rp1.0": after_10["math4_num_exact"],
            "json_before": before_bundle["eval_25_rp1.0"]["json_valid_count"],
            "json_after_rp1.0": after_10["json_valid_count"],
        },
    }
    write_json_atomic(out_p, summary)
    log(f"[Stage 3 DONE] {out_p}")
    return summary


# ----------------- Stage 4: Optional NB04 27B -----------------

def run_stage4_nb04(gpu: Dict[str, Any], hf_token: str, compute_dtype: torch.dtype) -> Dict[str, Any]:
    out_p = OUT_DIR / "stage4_nb04_translate27b.json"
    if out_p.exists():
        return json.loads(out_p.read_text(encoding="utf-8"))
    if gpu["vram_gb"] < 22.0:
        info = {"skipped": True, "reason": f"VRAM {gpu['vram_gb']} GB < 22 GB (27B 4-bit icin L4/A100/G4 gerekir)"}
        write_json_atomic(out_p, info)
        log(f"[Stage 4 ATLANDI] {info['reason']}")
        return info

    log("\n========== STAGE 4: NB04 BILGE-GEMMA3-27B-TRANSLATE ==========")
    sents = [
        ("tr_01", "Type 2 diabetes mellitus may be diagnosed based on an HbA1c level of 6.5% or higher, confirmed on a separate day in asymptomatic adults."),
        ("tr_02", "Non-contrast head CT must exclude intracranial hemorrhage before administering intravenous alteplase within 4.5 hours of acute ischemic stroke onset."),
        ("tr_03", "ACE inhibitors and ARBs are contraindicated during pregnancy because of fetal renal toxicity and teratogenicity risks."),
        ("tr_04", "Immediate intramuscular epinephrine into the anterolateral thigh is the first-line life-saving treatment for anaphylaxis."),
        ("tr_05", "According to KDIGO criteria, acute kidney injury is defined by a rise in serum creatinine of at least 0.3 mg/dL within 48 hours."),
        ("tr_06", "In adults with community-acquired pneumonia and severe penicillin allergy, a respiratory fluoroquinolone such as levofloxacin is an alternative option."),
        ("tr_07", "In diabetic ketoacidosis, intravenous insulin infusion must be withheld until serum potassium is corrected above 3.3 mEq/L."),
        ("tr_08", "For patients taking warfarin without active bleeding whose INR is between 4.5 and 10, holding doses and monitoring INR closely is generally recommended."),
        ("tr_09", "Oral amoxicillin at 50 mg/kg/day divided into two equal doses is commonly prescribed for selected pediatric bacterial infections."),
        ("tr_10", "Using the Katz formula, serum sodium is adjusted upward by 1.6 mEq/L for every 100 mg/dL increase in blood glucose above normal."),
        ("tr_11", "When suspected bacterial meningitis requires cranial CT that delays lumbar puncture, empiric IV antibiotics should begin immediately after drawing blood cultures."),
        ("tr_12", "Oral anticoagulation should be evaluated in patients with non-valvular atrial fibrillation based on their CHA2DS2-VASc stroke risk score."),
    ]
    model, tok, load_sec = load_causal_4bit("BILGEM-AI/Bilge-gemma3-27b-translate", hf_token, compute_dtype)
    model.eval()
    rows = []
    for sid, en in sents:
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Translate the following segment into Turkish, without additional explanation.\n\n{en}"},
        ]
        inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=200, do_sample=False)
        el = round(time.perf_counter() - t0, 2)
        gen = out[0, inp["input_ids"].shape[1] :]
        tr = tok.decode(gen, skip_special_tokens=True).strip()
        rows.append({"id": sid, "en": en, "tr": tr, "elapsed_sec": el, "output_tokens": int(len(gen))})
        log(f"  [{sid}] {el}s | {tr}")
    info = {"model_id": "BILGEM-AI/Bilge-gemma3-27b-translate", "load_sec": load_sec, "records": rows}
    write_json_atomic(out_p, info)
    del model, tok
    clear_gpu()
    return info


# ----------------- CLI & Stdlib Self-Test -----------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BILGE Med Lab cloud pipeline")
    p.add_argument("--self-test", action="store_true", help="GPU/torch olmadan yerel stdlib dogrulama calistir")
    p.add_argument("--stages", default=os.environ.get("STAGES", "all"), help="Ornek: all | 1,1b | 2,3 | 4")
    return p.parse_args(argv)


def run_self_test() -> None:
    # 1) Leakage check
    eval_qs = {norm_text(s["input"]) for s in CLINICAL_SAMPLES + CLINICAL_MATH_4 + UNSEEN_MATH_8}
    sft_qs = [norm_text(m["messages"][1]["content"]) for m in SFT_SAMPLES_CLEAN_14] + [norm_text(q) for q, _, _ in MATH_SFT_CLEAN_8]
    overlap = [q for q in sft_qs if q in eval_qs]
    assert not overlap, f"Egitim/test soru cakismasi: {overlap}"
    assert all(val not in _FORBIDDEN_MATH_ANSWERS for _, _, val in MATH_SFT_CLEAN_8), "Math sizintisi!"

    # 2) Strict math scorer
    m_bad_sub = score_math_strict("Adım 3: sonuç 12 mg", 3.0, r"\b(ünite|unite|u|ıu|iu)\b")
    assert m_bad_sub["num_exact"] is False, f"Alt dizi hatasi: {m_bad_sub}"
    m_ok = score_math_strict("Adım 1: (290-140)/50=3\nSonuç: 3 ünite", 3.0, r"\b(ünite|unite|u|ıu|iu)\b")
    assert m_ok["num_and_unit_exact"] is True, f"Dogru math reddedildi: {m_ok}"
    m_wrong_unit = score_math_strict("Sonuç: 3 mg", 3.0, r"\b(ünite|unite|u|ıu|iu)\b")
    assert m_wrong_unit["num_exact"] is True and m_wrong_unit["unit_ok"] is False, f"Birim hatasi: {m_wrong_unit}"

    # 3) Strict de-ID scorer
    d_empty = score_deid_strict("", CLINICAL_SAMPLES[6]["input"], CLINICAL_SAMPLES[6]["pii_entities"], CLINICAL_SAMPLES[6]["expected_tags"], CLINICAL_SAMPLES[6]["reference"])
    assert d_empty["pii_removed_recall"] == 0.0 and d_empty["malformed_or_hallucinated_flag"] is True
    d_hal = score_deid_strict("Hasta Ayşe Demir [HASTA_ADI] [TC_NO] [TARIH] [KURUM] [TELEFON]", CLINICAL_SAMPLES[6]["input"], CLINICAL_SAMPLES[6]["pii_entities"], CLINICAL_SAMPLES[6]["expected_tags"], CLINICAL_SAMPLES[6]["reference"])
    assert d_hal["malformed_or_hallucinated_flag"] is True and "ayşe demir" in d_hal["hallucinated_names"]
    d_mal = score_deid_strict("Hasta [FOO_BAR] [HASTA_ADI] (TC: [TC_NO]), [TARIH] tarihinde [KURUM] Acil Servisi'ne göğüs ağrısı ile başvurdu. İletişim: [TELEFON].", CLINICAL_SAMPLES[6]["input"], CLINICAL_SAMPLES[6]["pii_entities"], CLINICAL_SAMPLES[6]["expected_tags"], CLINICAL_SAMPLES[6]["reference"])
    assert "[FOO_BAR]" in d_mal["malformed_tags"] and d_mal["malformed_or_hallucinated_flag"] is True
    d_ok = score_deid_strict(CLINICAL_SAMPLES[6]["reference"], CLINICAL_SAMPLES[6]["input"], CLINICAL_SAMPLES[6]["pii_entities"], CLINICAL_SAMPLES[6]["expected_tags"], CLINICAL_SAMPLES[6]["reference"])
    assert d_ok["pii_removed_recall"] == 1.0 and d_ok["expected_tag_recall"] == 1.0 and d_ok["malformed_or_hallucinated_flag"] is False

    # 4) JSON & text metrics
    assert is_valid_json_block('prefix {"tani": ["ok"]} suffix') is True
    assert is_valid_json_block("not json at all") is False
    assert abs(token_f1("akut ürtiker tedavisi", "akut ürtiker tedavisi") - 1.0) < 1e-6
    assert abs(rouge_l_f1("tip 2 diyabet tanısı", "tip 2 diyabet tanısı") - 1.0) < 1e-6

    # 5) JsonlResumeCache
    with tempfile.TemporaryDirectory() as td:
        cache = JsonlResumeCache(Path(td) / "test.jsonl", key_field="label")
        cache.append({"label": "m1", "val": 1})
        cache.append({"label": "m2", "val": 2})
        cache2 = JsonlResumeCache(Path(td) / "test.jsonl", key_field="label")
        mp = cache2.load_map()
        assert list(mp.keys()) == ["m1", "m2"] and mp["m2"]["val"] == 2

    # 6) Stage parser
    assert parse_stages("all") == {"1", "1b", "2", "3", "4"}
    assert parse_stages("1b,2,3") == {"1b", "2", "3"}
    assert parse_stages("stage1,nb04") == {"1", "4"}

    # 7) Length-sort round-trip
    sample_texts = ["uzun metin " * 10, "kisa", "orta uzunlukta metin", "a", "biraz daha uzun bir metin ornegi"]
    order = _length_sort_order(sample_texts)
    sorted_t = [sample_texts[i] for i in order]
    assert len(sorted_t[0]) <= len(sorted_t[-1])
    assert _restore_order(sorted_t, order) == sample_texts

    print("[SELF-TEST PASS] leakage=OK math_strict=OK deid_strict=OK json/f1/rouge=OK cache=OK stages=OK length_sort=OK")


# ----------------- Main Orchestrator -----------------

def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.self_test:
        run_self_test()
        return

    selected_stages = parse_stages(args.stages)
    _ensure_out_dirs()
    _seed_from_drive_mirror()
    _import_ml_deps()

    t_all = time.perf_counter()
    status = "ok"
    err_msg = None
    stages_done: List[str] = []

    try:
        update_status("running", "init", f"stages={sorted(selected_stages)}")
        ensure_packages(["datasets", "peft", "bitsandbytes", "scipy"])
        from datasets import load_dataset

        gpu = detect_gpu()
        compute_dtype = torch.bfloat16 if gpu["native_bf16"] else torch.float16
        update_status("running", "init", f"gpu={gpu['name']} stages={sorted(selected_stages)}", gpu=gpu)
        log(f"START CLOUD PIPELINE v3 | OUT_DIR={OUT_DIR} | MIRROR={MIRROR_DRIVE_DIR} | DRIVE_OK={_DRIVE_OK} | WARN_NO_DRIVE={_DRIVE_WARN}")
        log(f"STAGES={sorted(selected_stages)} | GPU={json.dumps(gpu, ensure_ascii=False)} | chosen_compute_dtype={compute_dtype}")

        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not hf_token:
            raise RuntimeError("HF_TOKEN ortam degiskeni eksik!")

        ds = None
        test_texts: List[str] = []
        if selected_stages & {"1", "1b", "3"}:
            log("[data] TUSGPT-TR-Medical-Dataset-v1 yukleniyor...")
            ds = load_dataset("turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1")
            test_texts = [str(r.get("output") or "").strip() for r in ds["test"] if len(str(r.get("output") or "").strip()) >= 60]

        # Stage 1: fp16 vs bf16 check
        if "1" in selected_stages:
            update_status("running", "stage1_precision", "Baslatildi")
            run_stage1_precision(gpu, hf_token, test_texts)
            stages_done.append("stage1_precision_bench")

        # Stage 1B: Fast native-fp16/bf16 Large RAG + Bilge-embedding-1B-Med-LoRA + 95% bootstrap CIs
        if "1b" in selected_stages:
            run_stage1b_large_rag_fp16(gpu, hf_token, compute_dtype, ds)
            stages_done.append("stage1b_large_rag_fp16")

        # Stage 2 & Stage 3 (single Bilge-9B load when both selected!)
        do_s2 = "2" in selected_stages
        do_s3 = "3" in selected_stages
        if do_s2 or do_s3:
            s2_out_p = OUT_DIR / "stage2_base_eval.json"
            s2_cache = JsonlResumeCache(CACHE_DIR / "stage2_base_eval.jsonl")
            eval_bs = 4 if gpu["vram_gb"] < 20.0 else 8
            s2_data: Dict[str, Any] = json.loads(s2_out_p.read_text(encoding="utf-8")) if s2_out_p.exists() else {"gpu": gpu, "compute_dtype": str(compute_dtype)}

            if do_s2:
                if "qwen3_8b_base" not in s2_data:
                    log("\n========== STAGE 2A: QWEN3-8B-BASE (rp=1.0 & 1.1) ==========")
                    update_status("running", "stage2a_qwen3", "Model yukleniyor")
                    q_model, q_tok, q_load = load_causal_4bit("Qwen/Qwen3-8B-Base", hf_token, compute_dtype)
                    s2_data["qwen3_8b_base"] = {"load_sec": q_load, **run_stage2_for_model(q_model, q_tok, "qwen3_8b_base", eval_bs, s2_cache)}
                    write_json_atomic(s2_out_p, s2_data)
                    del q_model, q_tok
                    clear_gpu()
                else:
                    log("[Stage 2A] Qwen3-8B-Base onceden tamamlanmis -> atlandi.")

            need_s2_bilge = do_s2 and ("bilge_9b_base" not in s2_data)
            need_s3 = do_s3 and not (OUT_DIR / "stage3_bilge9b_med_sft.json").exists()
            if need_s2_bilge or need_s3:
                log("\n========== BILGE-9B-BASE TEK YUKLEME (STAGE 2B + STAGE 3) ==========")
                update_status("running", "bilge9b_load", "Model yukleniyor")
                b_model, b_tok, b_load = load_causal_4bit("BILGEM-AI/Bilge-9B-base", hf_token, compute_dtype)
                if need_s2_bilge:
                    s2_data["bilge_9b_base"] = {"load_sec": b_load, **run_stage2_for_model(b_model, b_tok, "bilge_9b_base", eval_bs, s2_cache)}
                    write_json_atomic(s2_out_p, s2_data)
                if do_s2:
                    stages_done.append("stage2_base_eval")
                if need_s3:
                    update_status("running", "stage3_sft", "Baslatiliyor")
                    run_stage3_sft(b_model, b_tok, gpu, compute_dtype, ds)
                if do_s3:
                    stages_done.append("stage3_bilge9b_med_sft")
                del b_model, b_tok
                clear_gpu()
            else:
                if do_s2:
                    log("[Stage 2B] Onceden tamamlanmis.")
                    stages_done.append("stage2_base_eval")
                if do_s3:
                    log("[Stage 3] Onceden tamamlanmis.")
                    stages_done.append("stage3_bilge9b_med_sft")

        # Stage 4: Optional NB04 27B
        if "4" in selected_stages:
            update_status("running", "stage4_nb04", "Baslatiliyor")
            run_stage4_nb04(gpu, hf_token, compute_dtype)
            stages_done.append("stage4_nb04_check")

    except Exception as exc:
        status = "error"
        err_msg = f"{exc}\n{traceback.format_exc()}"
        log(f"[FATAL] {err_msg}")
    finally:
        done_payload = {
            "status": status,
            "error": err_msg,
            "stages_done": stages_done,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "out_dir": str(OUT_DIR),
        }
        try:
            write_json_atomic(OUT_DIR / "CLOUD_RUN_COMPLETE.json", done_payload)
        except Exception:
            pass
        update_status("done" if status == "ok" else "error", "complete", f"stages={stages_done}")
        log(f"PIPELINE BITTI: status={status} stages={stages_done} elapsed={done_payload['total_elapsed_sec']}s")
        mirror_to_drive(LOG_FILE)
        mirror_to_drive(STATUS_FILE)
        if os.environ.get("AUTO_UNASSIGN") == "1":
            grace_sec = int(os.environ.get("UNASSIGN_GRACE_SEC", "300"))
            sync_flag = OUT_DIR / ".synced_ok"
            if grace_sec > 0:
                log(f"AUTO_UNASSIGN=1 -> Yerel sync sinyali bekleniyor (max {grace_sec}s): {sync_flag}")
                deadline = time.monotonic() + grace_sec
                while time.monotonic() < deadline:
                    if sync_flag.exists():
                        log("Yerel .synced_ok alindi -> VM kapatiliyor.")
                        break
                    time.sleep(5)
                else:
                    log(f"Sync grace suresi doldu ({grace_sec}s) -> VM kapatiliyor.")
            time.sleep(1)
            try:
                from google.colab import runtime
                runtime.unassign()
            except Exception as un_exc:
                log(f"[WARN] runtime.unassign basarisiz: {un_exc}")


if __name__ == "__main__":
    main()
