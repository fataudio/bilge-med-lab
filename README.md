# BİLGE Med Lab (`bilge-med-lab`)

## Tek Tık `Open in Colab`

> **Private repo notu:** Colab'da ilk açılışta GitHub yetki penceresi çıkarsa *"Include private repos"* kutusunu bir kez işaretlemen yeterli.

| Notebook | Hedef GPU / Bütçe | Aç |
|---|---|---|
| `01_bilge_embedding_rag_bench.ipynb` | T4 / L4 (~1–2 CU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/01_bilge_embedding_rag_bench.ipynb) |
| `02_bilge_9b_base_inference_cache.ipynb` | L4 24 GB (~4–5 CU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/02_bilge_9b_base_inference_cache.ipynb) |
| `03_bilge_9b_qlora_medical_sft.ipynb` | L4 24 GB (~10–15 CU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/03_bilge_9b_qlora_medical_sft.ipynb) |
| `04_bilge_27b_med_translate_4bit.ipynb` | L4 (sıkı) / A100 (~3–8 CU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/04_bilge_27b_med_translate_4bit.ipynb) |

TÜBİTAK BİLGEM'in **BİLGE** açık ağırlıklı Türkçe model ailesini (`Bilge-9B-base`, `Bilge-embedding-1B`, `Bilge-gemma3-27b-translate`) **Tıp Bilişimi** senaryolarında düşük Compute Unit (Colab Pro · 100 CU) ile test etmek için kurulmuş, **CPU/GPU ayrık ve kapanmaya dayanıklı** deney laboratuvarı.

> **Sürüm gereksinimi:** Resmî model kartı uyarınca `transformers>=5` ve `dtype=` parametresi kullanılır (`torch_dtype=` yerine).

> Bu depo kasıtlı olarak Obsidian Vault dışındadır (`/Users/fat/Developer/bilge-med-lab/`). Akademik rapor ve notlar Vault içindeki `10-Notes/Tıp-Bilişimi/Bilge-Modeli-Tip-Bilisimi-Analizi.md` dosyasında yaşar.

## Mimari: Kneez Usulü Hibrit Akış

1. **Yerel Mac CPU (0 CU):** Veri hazırlığı, tokenizer kıyaslaması (`src/local_tokenizer_bench.py`) ve değerlendirme metrikleri (`src/eval_metrics.py`: `Recall@1/3`, `MRR`, KVKK `missed_pii`, `Cohen's κ`, `Krippendorff's α`).
2. **Colab Pro GPU (~15–25 CU bütçe, 75 CU yedekte):**
   - `JsonlResumeCache`: Her satır `flush + os.fsync()` ile Google Drive'a yazılır; runtime koptuğunda kaldığı `sample_id`'den devam eder.
   - `checkpoints/`: Eğitimde her 10 adımda LoRA adaptörü Drive'a kaydedilir (`resume_from_checkpoint` aktif).
   - `AUTO_UNASSIGN = False` (güvenli varsayılan): Uzun koşularda `True` yapıldığında iş bitince `google.colab.runtime.unassign()` çalışıp boşta CU yakılmasını önler.

## 100 Compute Unit Bütçe Planı

| Aşama | Ortam | Tahmini CU | Çıktı |
|---|---|---:|---|
| Tokenizer & metrikler | Yerel Mac (CPU) | **0 CU** | `results/tokenizer_benchmark.{csv,md}` |
| `01_bilge_embedding_rag_bench.ipynb` | Colab T4 / L4 | **~1–2 CU** | `results/nb01_embedding_bench.json` |
| `02_bilge_9b_base_inference_cache.ipynb` | Colab L4 (24 GB) | **~4–5 CU** | `cache/nb02_bilge9b_outputs.jsonl` |
| `03_bilge_9b_qlora_medical_sft.ipynb` | Colab L4 (24 GB) | **~10–15 CU** | `checkpoints/bilge9b_med_lora/` + karşılaştırma |
| `04_bilge_27b_med_translate_4bit.ipynb` | Colab L4 (sıkı) / A100 (rahat) | **~3–8 CU** | `cache/nb04_translate_27b.jsonl` |

## Başlamadan Önce (Tek Seferlik HF Onayı)

`BILGEM-AI` modelleri Hugging Face üzerinde **gated** (lisans onaylı) durumdadır:
1. Şu üç sayfada lisans koşullarını onayla (`Bilge-9B-base` ve `Bilge-gemma3-27b-translate` onaylandıysa `Bilge-embedding-1B` erişimini de kontrol et):
   - `https://huggingface.co/BILGEM-AI/Bilge-9B-base` (`bilge-community-1.0`)
   - `https://huggingface.co/BILGEM-AI/Bilge-embedding-1B` (`bilge-community-1.0`)
   - `https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate` (Gemma Terms of Use + Bilge Additional Terms)
2. Hugging Face **Settings → Access Tokens** üzerinden `Read` yetkili bir token oluştur.
3. Google Colab sol menüdeki **Secrets (Anahtar)** bölümüne `HF_TOKEN` adıyla kaydet.

## Hızlı Çalıştırma Sırası

```bash
# 1) Yerel birim test (ek paket gerektirmez)
python3 src/eval_metrics.py --self-test

# 2) Yerel tokenizer kıyaslaması (0 CU)
pip install -r requirements-local.txt
export HF_TOKEN=hf_...
python3 src/local_tokenizer_bench.py
```

3. `notebooks/01_bilge_embedding_rag_bench.ipynb` → Colab'a yükle, T4 veya L4 seç, çalıştır.
4. `notebooks/02_bilge_9b_base_inference_cache.ipynb` → Colab'a yükle, **L4 (24 GB)** seç, çalıştır.
5. `notebooks/03_bilge_9b_qlora_medical_sft.ipynb` → Colab'a yükle, **L4 (24 GB)** seç, çalıştır.
6. `notebooks/04_bilge_27b_med_translate_4bit.ipynb` → Colab'a yükle, **L4 (24 GB, 4-bit sıkı)** veya **A100 (rahat)** seç, çalıştır.

## KVKK / Veri Güvenliği

`data/` altındaki tüm dosyalar **sentetik veya kamuya açık temel kılavuz özetleridir**; gerçek hasta verisi içermez. Gerçek klinik veri kullanmadan önce etik kurul + kurum izni + on-prem anonimleştirme zorunludur.
