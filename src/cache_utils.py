"""Kneez usulü kapanmaya dayanıklı önbellek ve Google Colab ortam yardımcıları.

Standart kütüphane ile bağımsız çalışır; PyTorch ve google.colab yalnızca
mevcut olduğunda tembel (lazy) olarak içe aktarılır.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set


def make_cache_key(sample_id: str, model_id: str = "", prompt: str = "") -> str:
    """sample_id tabanlı veya prompt+model özetiyle deterministik anahtar üretir."""
    if not model_id and not prompt:
        return sample_id
    digest = hashlib.sha256(f"{model_id}::{prompt}".encode("utf-8")).hexdigest()[:12]
    return f"{sample_id}__{digest}"


class JsonlResumeCache:
    """Append-only, fsync korumalı JSONL önbelleği.

    Colab oturumu aniden kapansa bile diske/Drive'a yazılan her satır korunur;
    yeniden başlatıldığında tamamlanan kayıtlar atlanır.
    """

    def __init__(self, cache_path: str | Path, key_field: str = "id") -> None:
        self.cache_path = Path(cache_path)
        self.key_field = key_field
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._completed: Optional[Set[str]] = None

    def load_all(self, ignore_corrupt_tail: bool = True) -> List[Dict[str, Any]]:
        """Tüm geçerli JSONL kayıtlarını okur."""
        if not self.cache_path.exists():
            return []
        records: List[Dict[str, Any]] = []
        with self.cache_path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError:
                if ignore_corrupt_tail and idx == len(lines) - 1:
                    # Runtime tam yazma anında kesildiyse son yarım satırı güvenle atla.
                    continue
                raise
        return records

    def load_completed_ids(self) -> Set[str]:
        """Tamamlanmış anahtar kümesini yükler ve bellekte önbelleğe alır."""
        completed: Set[str] = set()
        for rec in self.load_all():
            key = rec.get(self.key_field)
            if key is not None:
                completed.add(str(key))
        self._completed = completed
        return set(completed)

    def has(self, key: str) -> bool:
        if self._completed is None:
            self.load_completed_ids()
        assert self._completed is not None
        return str(key) in self._completed

    def append(self, record: Dict[str, Any]) -> None:
        """Kaydı anında diske yazar (flush + fsync)."""
        key = record.get(self.key_field)
        if key is None:
            raise ValueError(f"Record missing required key field '{self.key_field}'")
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        if self._completed is None:
            self._completed = set()
        self._completed.add(str(key))

    def filter_pending(
        self, items: Iterable[Dict[str, Any]], key_fn=None
    ) -> List[Dict[str, Any]]:
        """Henüz işlenmemiş öğeleri sırasını koruyarak döndürür."""
        completed = self.load_completed_ids()
        pending: List[Dict[str, Any]] = []
        for item in items:
            key = str(key_fn(item) if key_fn else item[self.key_field])
            if key not in completed:
                pending.append(item)
        return pending


def detect_gpu_profile() -> Dict[str, Any]:
    """Çalışma ortamındaki GPU'yu, bf16 desteğini ve tahmini Colab CU/saat hızını raporlar."""
    profile: Dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": "CPU",
        "vram_gb": 0.0,
        "bf16_supported": False,
        "compute_dtype": "float32",
        "estimated_cu_per_hour": 0.0,
        "recommendation": "Yerel CPU veya hazırlık modu (0 CU). 9B model için Colab L4 önerilir.",
    }
    try:
        import torch  # type: ignore
    except ImportError:
        return profile

    if not torch.cuda.is_available():
        return profile

    props = torch.cuda.get_device_properties(0)
    gpu_name = props.name
    vram_gb = round(props.total_memory / (1024**3), 2)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    upper = gpu_name.upper()

    if "A100" in upper:
        est_cu = 11.5
        rec = "A100: Çok hızlı ancak CU maliyeti yüksek (~10.5–13 CU/saat). Yalnız ağır koşularda kullan."
    elif "L4" in upper:
        est_cu = 3.5
        rec = "L4 (24 GB): Bilge-9B QLoRA ve Bilge-embedding-1B için ideal fiyat/performans noktası."
    elif "T4" in upper:
        est_cu = 1.7
        rec = "T4 (16 GB): Embedding ve hafif çıkarım için ideal. Native bf16 yok; compute_dtype=float16 kullan."
    else:
        est_cu = 3.0
        rec = f"{gpu_name}: bf16_supported={bf16_ok}, VRAM={vram_gb} GB."

    profile.update(
        {
            "cuda_available": True,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "bf16_supported": bf16_ok,
            "compute_dtype": "bfloat16" if bf16_ok else "float16",
            "estimated_cu_per_hour": est_cu,
            "recommendation": rec,
        }
    )
    return profile


def get_hf_token(secret_name: str = "HF_TOKEN", required: bool = True) -> Optional[str]:
    """Colab Secrets veya ortam değişkeninden Hugging Face token'ı güvenli şekilde okur."""
    token: Optional[str] = None
    try:
        from google.colab import userdata  # type: ignore

        token = userdata.get(secret_name)
    except Exception:
        token = None

    if not token:
        token = os.environ.get(secret_name) or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if not token and required:
        raise RuntimeError(
            "HF_TOKEN bulunamadı.\n"
            "BILGEM-AI modelleri gated (lisans onaylı) olduğu için şu adımları tamamla:\n"
            "1. https://huggingface.co/BILGEM-AI/Bilge-9B-base ve\n"
            "   https://huggingface.co/BILGEM-AI/Bilge-embedding-1B sayfalarında lisansı onayla.\n"
            "2. Hugging Face Settings → Access Tokens üzerinden 'Read' token oluştur.\n"
            "3. Colab'da sol paneldeki anahtar (Secrets) bölümüne HF_TOKEN adıyla ekle "
            "veya yerelde `export HF_TOKEN=hf_...` çalıştır."
        )
    return token


def setup_drive_workspace(
    project_dir: str = "/content/drive/MyDrive/bilge-med-lab",
    set_hf_home: bool = True,
) -> Dict[str, Path]:
    """Colab'da Google Drive'ı bağlar ve kalıcı cache/checkpoint/results klasörlerini kurar."""
    is_colab = False
    try:
        from google.colab import drive  # type: ignore

        is_colab = True
        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
    except ImportError:
        is_colab = False

    base = Path(project_dir) if is_colab else Path.cwd() / "runtime_workspace"
    paths = {
        "base": base,
        "data": base / "data",
        "cache": base / "cache",
        "checkpoints": base / "checkpoints",
        "results": base / "results",
        "hf_cache": base / "hf_cache",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)

    if set_hf_home:
        os.environ.setdefault("HF_HOME", str(paths["hf_cache"]))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(paths["hf_cache"] / "hub"))

    return paths


def safe_unassign_colab(enabled: bool = True) -> bool:
    """Colab çalışma zamanını otomatik kapatarak boşta Compute Unit yanmasını önler."""
    if not enabled:
        return False
    try:
        from google.colab import runtime  # type: ignore

        print("Colab oturumu kapatılıyor (AUTO_UNASSIGN=True)...")
        runtime.unassign()
        return True
    except ImportError:
        return False
