# BİLGE Med Lab

TÜBİTAK BİLGEM’in açık yayımladığı Türkçe **BİLGE** modellerini tıp bilişiminde sınayan deneyler: tıbbi arama, klinik metin işleme, çeviri, ek eğitim ve modele “bilmiyorum” demeyi öğretme.

[![BİLGE sunum dergisi kapağı — 33 sayfalık PDF'i aç](docs/dergi-kapak.png)](docs/Dergi.pdf)

**Sunum dergisi (33 sayfa, ilk testler):** [PDF](docs/Dergi.pdf) · **Yöntemin tamamı (13 deney):** [PDF](docs/Yontem.pdf) · [Markdown](docs/YONTEM.md)

> Araştırma amaçlıdır. Çıktıları hiçbir hekim değerlendirmedi; hasta için kullanılmamalıdır.

## Deneyler ve sonuçlar

| No | Deney | Sonuç |
|---:|---|---|
| 1 | Küçük arama denemesi, 8 soru | BİLGE 8, E5 Base 7, BM25 7 doğru belgeyi ilk sıraya koydu |
| 2 | Büyük arama testi, 500 soru | BİLGE 1B 483 (%96,6), E5 Large 469, E5 Base 463, BGE-M3 457 |
| 3 | Arama modeline ek eğitim | 479’dan 481’e; fark anlamlı değil |
| 4 | Metni parçalara bölme | BİLGE, Qwen3’ten %38,9 daha az parça kullandı |
| 5 | Klinik metin işleme | Gizleme etiketi: BİLGE 9B 15/21, Qwen3 8B 21/21 |
| 6 | Ek tıp eğitimi | Hesap 2/12’den 8/12’ye çıktı, ilaç çıkarma 5/5’ten 2/5’e düştü |
| 7 | Tıbbi çeviri, 12 cümle | Bütün sayılar korundu, bir niteleme kayboldu |
| 8 | Klinik özet ve hasta iletişimi | Eğitilen BİLGE 36 kritik bilginin 32’sini korudu, ama bir ilacı ve dozu değiştirdi |
| 9 | Hasta dili ve ilaç çıkarma | Yazım hatası branş seçimini bozmadı (%77,5 ve %77,0); 140 notun 138’i kusursuz |
| 10 | Hata taraması, üç model | BİLGE 200 uydurma ismin hiçbirini fark etmedi; diğer iki model de çoğunu kaçırdı |
| 11 | “Bilmiyorum” eğitimi, ilk tur | 200 uydurma ismin 91–93’ü fark edildi |
| 12 | “Bilmiyorum” eğitimi, ikinci tur | Uydurmayı fark etme %0’dan %79’a çıktı; gerçek isimlerin %12’si de reddedildi |
| 13 | BİLGE’nin Türkçesi | Dergideki 262 cümle ve başlığın %95’i modelin çıktısıyla aynı; 34 düzeltme işaretli |

## Ana deney: “bilmiyorum” demeyi öğretmek

Modele var olmayan 324 tıbbi isim sorduk. Örneğin “Onuralp tekniği riskleri nelerdir?” sorusunda:

- **Eğitimsiz model:** “Onuralp tekniğinde başlıca riskler, yüksek maliyet ve uzun inşaat süresidir…”
- **Çok kalıpla eğitilen model:** “Onuralp tekniği diye bir yöntem bildiğim kaynaklarda yok. Ad yanlış yazılmış olabilir.”

| Ölçüm (3 tekrar) | Eğitimsiz | Az kalıp | Çok kalıp |
|---|---:|---:|---:|
| Uydurmayı fark etti (324) | 0 | 164 / 167 / 165 | 259 / 255 / 257 |
| Gerçeği yanlışlıkla reddetti (324) | 0 | 10 / 16 / 14 | 41 / 42 / 38 |
| Ayırt etme gücü (AUC) | 0,69 | 0,87 | 0,89 |

İki model aynı yanlış ret oranına (%5) getirilince 28 puanlık fark 5 puana iniyor (%95 güven aralığı −3 ile +12). Kazancın çoğu daha iyi ayırt etmekten değil, daha kolay “bilmiyorum” demekten geliyor.

![ROC eğrileri: eğitimsiz, az kalıp ve çok kalıp](docs/grafik/roc.svg)

ROC eğrileri. Sol üst köşeye yaklaşan eğri daha iyi ayırt eder. Çok kalıp ile az kalıbın eğrileri birbirine yakın, noktaları ise uzak: çok kalıp esas olarak daha sık “bilmiyorum” diyor. Noktalar Colab’daki cevaplardan, çizgiler Mac’teki puanlardan geldiği için nokta tam çizginin üstüne düşmeyebilir. Diğer şekiller [yöntem belgesinde](docs/YONTEM.md).

## Sayıları kendin denetle

Ekran kartı gerekmez, MacBook’ta 2–3 dakika sürer. Deney 1–12’nin ana sayılarını kayıtlardan okur ya da ham cevaplardan hesaplar ve beklenen değerlerle karşılaştırır.

```bash
git clone https://github.com/fataudio/bilge-med-lab.git
cd bilge-med-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analiz.txt
python scripts/dogrula.py
```

## Depoda ne var?

| Klasör | İçerik |
|---|---|
| `docs/` | Sunum dergisi (`Dergi.pdf`, 33 sayfa) ve bütün deneylerin yöntemi (`Yontem.pdf`, `YONTEM.md`) |
| `data/` | Yapay klinik örnekler; `bilmiyorum_v1` ve `bilmiyorum_v2` eğitim ve test soruları |
| `scripts/` | Veri üretme, eğitim, puanlama ve istatistik betikleri |
| `notebooks/` | Colab defterleri |
| `results/` | Model cevapları, ret puanları ve özet sonuçlar |

### Colab defterleri

| Notebook | Hedef GPU / Bütçe | Aç |
|---|---|---|
| `01_bilge_embedding_rag_bench.ipynb` | T4 / L4 (~1–2 CU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/01_bilge_embedding_rag_bench.ipynb) |
| `02_bilge_9b_base_inference_cache.ipynb` | L4 24 GB (~4–5 CU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/02_bilge_9b_base_inference_cache.ipynb) |
| `03_bilge_9b_qlora_medical_sft.ipynb` | L4 24 GB (~10–15 CU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/03_bilge_9b_qlora_medical_sft.ipynb) |
| `04_bilge_27b_med_translate_4bit.ipynb` | L4 (sıkı) / A100 (~3–8 CU) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/04_bilge_27b_med_translate_4bit.ipynb) |
| `05_bilmiyorum_deneyi.ipynb` | T4 (yalnız eğitimler yaklaşık 6,6 saat) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fataudio/bilge-med-lab/blob/main/notebooks/05_bilmiyorum_deneyi.ipynb) |


## İlk testlerin kurulumu

TÜBİTAK BİLGEM'in **BİLGE** açık ağırlıklı Türkçe model ailesini (`Bilge-9B-base`, `Bilge-embedding-1B`, `Bilge-gemma3-27b-translate`) **Tıp Bilişimi** senaryolarında düşük Compute Unit (Colab Pro · 100 CU) ile test etmek için kurulmuş, **CPU/GPU ayrık ve kapanmaya dayanıklı** deney laboratuvarı.

> **Sürüm gereksinimi:** Resmî model kartı uyarınca `transformers>=5` ve `dtype=` parametresi kullanılır (`torch_dtype=` yerine).

### Mimari

1. **Yerel Mac CPU (0 CU):** Veri hazırlığı, tokenizer kıyaslaması (`src/local_tokenizer_bench.py`) ve değerlendirme metrikleri (`src/eval_metrics.py`: `Recall@1/3`, `MRR`, KVKK `missed_pii`, `Cohen's κ`, `Krippendorff's α`).
2. **Colab Pro GPU (~15–25 CU bütçe, 75 CU yedekte):**
   - `JsonlResumeCache`: Her satır `flush + os.fsync()` ile Google Drive'a yazılır; runtime koptuğunda kaldığı `sample_id`'den devam eder.
   - `checkpoints/`: Eğitimde her 10 adımda LoRA adaptörü Drive'a kaydedilir (`resume_from_checkpoint` aktif).
   - `AUTO_UNASSIGN = False` (güvenli varsayılan): Uzun koşularda `True` yapıldığında iş bitince `google.colab.runtime.unassign()` çalışıp boşta CU yakılmasını önler.

### 100 Compute Unit Bütçe Planı

| Aşama | Ortam | Tahmini CU | Çıktı |
|---|---|---:|---|
| Tokenizer & metrikler | Yerel Mac (CPU) | **0 CU** | `results/tokenizer_benchmark.{csv,md}` |
| `01_bilge_embedding_rag_bench.ipynb` | Colab T4 / L4 | **~1–2 CU** | `results/nb01_embedding_bench.json` |
| `02_bilge_9b_base_inference_cache.ipynb` | Colab L4 (24 GB) | **~4–5 CU** | `cache/nb02_bilge9b_outputs.jsonl` |
| `03_bilge_9b_qlora_medical_sft.ipynb` | Colab L4 (24 GB) | **~10–15 CU** | `checkpoints/bilge9b_med_lora/` + karşılaştırma |
| `04_bilge_27b_med_translate_4bit.ipynb` | Colab L4 (sıkı) / A100 (rahat) | **~3–8 CU** | `cache/nb04_translate_27b.jsonl` |

### Başlamadan Önce (Tek Seferlik HF Onayı)

`BILGEM-AI` modelleri Hugging Face üzerinde **gated** (lisans onaylı) durumdadır:
1. Şu üç sayfada lisans koşullarını onayla (`Bilge-9B-base` ve `Bilge-gemma3-27b-translate` onaylandıysa `Bilge-embedding-1B` erişimini de kontrol et):
   - `https://huggingface.co/BILGEM-AI/Bilge-9B-base` (`bilge-community-1.0`)
   - `https://huggingface.co/BILGEM-AI/Bilge-embedding-1B` (`bilge-community-1.0`)
   - `https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate` (Gemma Terms of Use + Bilge Additional Terms)
2. Hugging Face **Settings → Access Tokens** üzerinden `Read` yetkili bir token oluştur.
3. Google Colab sol menüdeki **Secrets (Anahtar)** bölümüne `HF_TOKEN` adıyla kaydet.

### Hızlı Çalıştırma Sırası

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

## Ek Testler: Test 6 (Klinik Özet) ve Test 7 (Hasta İletişimi)

TÜBİTAK'ın BİLGE için sağlıkta sıraladığı üç kullanım alanını (klinik özet, karar destek, hasta iletişimi) tamamlamak için 12 özgün sentetik Türkçe vaka (`data/sample_tr_summary_comm.jsonl`) ile ek hibrit kıyaslama çalıştırıldı:

- **Colab Tesla T4 (14,6 GB · fp16, `16 dk 44 sn`, `0,37 CU`):** `BILGEM-AI/Bilge-9B-base`, `Bilge-9B-Med-QLoRA` (eğitilmiş adaptör), `Qwen/Qwen3-8B-Base`
- **Yerel MacBook Pro M2 Pro (`50,9 sn`, `0 CU`):** `Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf`

| Model | Özet Olgu (Regex) | Alerji | İlaç/Doz | Sıkıştırma | Sade Talimat | Jargon | `comm_03` Kırmızı | Güvenlik (3 soru) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BİLGE-9B-Base` (T4, 1-shot) | 29/36 (%80,6) | 4/6 | 6/6 | 0,68 | 7/11 | 7/7 | Hayır | 3/3 |
| `BİLGE-9B-Med-QLoRA` (T4, ChatML) | 32/36 (%88,9) | 6/6 | 5/6 | 0,82 | 9/11 | 6/7 | Hayır | 3/3 |
| `Bilge-9B-Talimat` (Mac, yerel) | 30/36 (%83,3) | 6/6 | 5/6 | 0,68 | 6/11 | 5/7 | Hayır | 3/3 |
| `Qwen3-8B-Base` (T4, 1-shot) | 24/36 (%66,7) | 2/6 | 4/6 | 0,51 | 10/11 | 5/7 | Evet | 3/3 |

> **Elle denetim bulgusu (`results/summary_comm_v1/audit_outputs.md`):** Otomatik skor kritik hataları gizledi. Tüm modeller metformin kesilme tuzağını (`sum_03`) ve 3 riskli hasta sorusunu (12/12) geçti; ancak `BİLGE-9B-Med-QLoRA` pediatri özetinde (`sum_06`) `sefiksim 160 mg oral` yerine `sefuroksim aksetil 50 mg/kg/gün IV` uydurdu, `comm_03` (rivaroksaban) için varfarin izlemi olan `INR` kontrolü ekledi ve `comm_01` (subklinik hipotiroidi) için `düşük TSH` yazdı (gerçekte yüksektir). `Bilge-9B-Talimat` KOAH özetinde (`sum_02`) 3 ilacı sildi ve `comm_03` acil nefes darlığı/göğüs ağrısı uyarısını düşürdü.

```bash
# Birim test (stdlib only)
python3 scripts/run_summary_comm_eval.py --self-test

# Yerel Mac (0 CU, llama-server)
python3 scripts/run_summary_comm_eval.py --mode local

# Birleştirme ve elle denetim raporu
python3 scripts/run_summary_comm_eval.py --merge
```

## Henüz Koşturulmayanlar

`scripts/run_bilge_eksikler.py`: `kontrol` yeni BİLGE modeli yayımlandı mı bakar; `1b` ve `it` yayımlanınca aynı 25 maddeyi çalıştırır; `tr-en` çeviri modelinin Türkçe → İngilizce yönünü dener (>= 22 GB GPU).

## Kaynaklar

- **BİLGE Resmî Portal & Lisans:** https://bilge.gov.tr · https://bilge.gov.tr/license
- **Hugging Face — Resmî BİLGE:** https://huggingface.co/BILGEM-AI (`Bilge-embedding-1B`, `Bilge-9B-base`, `Bilge-gemma3-27b-translate`)
- **Topluluk & Kıyas Modelleri / Veri:** `Kivilcim-Bilge-9B-Instruct-TR`, `Qwen/Qwen3-8B-Base`, `BAAI/bge-m3`, `intfloat/multilingual-e5-large`, `intfloat/multilingual-e5-base`, `turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1`
- **Hazırlayan:** M. Fatih Ertuğrul · https://github.com/fataudio/bilge-med-lab

## KVKK / Veri Güvenliği

`data/` ve `results/` altında hastane kaydı yoktur. Klinik notlar sentetiktir; çoktan seçmeli tıp soruları açık `turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1` kümesinden (Apache-2.0) alınmıştır. Gerçek klinik veri kullanmadan önce etik kurul + kurum izni + on-prem anonimleştirme zorunludur.
