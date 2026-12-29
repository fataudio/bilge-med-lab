# Yöntem: BİLGE’yi tıpta nasıl sınadık?

13 deneyin tekrarlanabilir anlatımı · M. Fatih Ertuğrul · Tıp Bilişimi · 29 Aralık 2026

Bu belge, TÜBİTAK BİLGEM’in açık BİLGE modelleriyle yaptığımız bütün deneylerin nasıl yürütüldüğünü anlatır. Her deneyde soru, veri, işlem, ölçüt, sonuç ve dosya yeri aynı sırayla verilir. Kod ve kayıtlar: [github.com/fataudio/bilge-med-lab](https://github.com/fataudio/bilge-med-lab)

## 1. Amaç

Dil modelleri var olmayan bir ilacı da gerçek bir ilaç kadar akıcı anlatabiliyor. Okuyan kişi, akıcı cevabı doğru cevap sanabilir. İnsanların otomatik sistemlerin önerisine gereğinden fazla güvenmesine **otomasyon yanlılığı** denir ve sağlıkta karar destek sistemlerinde de incelenmiştir [1, 2]. Bu yüzden modelin ne kadar iyi yazdığına değil, ne kadar doğru çalıştığına baktık.

Çalışma üç adımda ilerledi:

1. **Ölç:** BİLGE modelleri tıbbi görevlerde neyi iyi, neyi kötü yapıyor? (Deney 1–9)
2. **Hatayı bul:** En ciddi güvenlik sorunu nerede? (Deney 10)
3. **Düzeltmeyi dene:** Uydurma isimlere “bilmiyorum” demeyi öğretebilir miyiz, bedeli ne olur? (Deney 11–12)

Deney 13’te ayrıca BİLGE’nin yazdığı Türkçe metinleri inceledik. Hipotezleri önceden resmî olarak kaydetmedik; çalışma keşif niteliğindedir.

## 2. Deneylerin listesi

| No | Deney | Model | Büyüklük | Nerede |
|---|---|---|---|---|
| 1 | Küçük arama denemesi | BİLGE 1B, E5 Base, BM25 | 12 belge, 8 soru | Colab L4, MacBook |
| 2 | Büyük arama testi | BİLGE 1B, E5 Large, E5 Base, BGE-M3 | 4.067 metin, 500 soru | Colab T4 |
| 3 | Arama modeline ek eğitim | BİLGE 1B | 2.992 soru-cevap çifti | Colab T4 |
| 4 | Metni parçalara bölme | BİLGE 9B, Qwen3 8B | 43 metin, 1.034 kelime | Colab T4 |
| 5 | Klinik metin işleme | BİLGE 9B, Qwen3 8B | 25 madde, 2 ayar | Colab L4 |
| 6 | Ek tıp eğitimi | BİLGE 9B | 1.266 örnek | Colab L4 |
| 7 | Tıbbi çeviri | BİLGE 27B Translate | 12 cümle | Colab L4 |
| 8 | Klinik özet ve hasta iletişimi | 4 model | 6 epikriz, 6 hasta metni | Colab T4, MacBook |
| 9 | Hasta dili ve ilaç çıkarma | BİLGE 9B topluluk sürümü | 204 soru çifti, 140 not | MacBook |
| 10 | Hata taraması | BİLGE, Qwen3.5 9B, Gemma 4 12B | 200 tıp, 100 hesap, 60 acil, 200 uydurma isim | MacBook |
| 11 | “Bilmiyorum” eğitimi, ilk tur | BİLGE 9B topluluk sürümü | 1.311 eğitim, 922 test | Colab T4 |
| 12 | “Bilmiyorum” eğitimi, ikinci tur | BİLGE 9B topluluk sürümü | 1.686 eğitim, 1.208 test | Colab T4, MacBook |
| 13 | BİLGE’nin Türkçesi | BİLGE 9B topluluk sürümü | 262 cümle ve başlık | MacBook |

“Topluluk sürümü”, `merterbak/Kivilcim-Bilge-9B-Instruct-TR` modelidir. TÜBİTAK’ın resmî sohbet modeli değildir; resmî 9B model üzerine topluluğun talimat eğitimi vermesiyle hazırlanmıştır.

**Bütün deneylerde ortak kurallar.** Karşılaştırılan modeller aynı soruları cevapladı. Puanlanan cevaplar rastgelelik kapalıyken üretildi. 9B ve 27B modeller 4 bit sıkıştırılmış olarak çalıştı. Colab’da NF4, MacBook’ta GGUF biçimini kullandık.

## 3. İlk testler

### Deney 1. Küçük arama denemesi

- **Soru:** Arama düzeneği çalışıyor mu, BİLGE doğru belgeyi buluyor mu?
- **Veri:** Elle hazırlanan 12 yapay belge ve 8 soru. Her sorunun tek doğru belgesi var.
- **İşlem:** BİLGE ve E5 Base ile kosinüs benzerliği, BM25 ile kelime eşleşmesi (k1 = 1,5, b = 0,75).
- **Sonuç:** Doğru belgeyi ilk sıraya koyma: BİLGE 8/8, E5 Base 7/8, BM25 7/8.
- **Dosyalar:** `results/kucuk_arama/` (denetim: `kontrol.py`)

### Deney 2. Büyük arama testi

- **Soru:** BİLGE, Türkçe tıbbi aramada diğer açık modellerden daha isabetli mi?
- **Veri:** Açık TUSGPT-TR kümesinin test bölümü. En az 15 karakterlik soruları ve en az 50 karakterlik cevapları aldık, tekrar eden cevapları çıkardık. 4.067 cevap arama havuzu oldu, 500 soruyu rastgele seçtik (başlangıç 42).
- **İşlem:** Metinleri en çok 512 parçayla vektöre çevirdik, kosinüs benzerliğine göre sıraladık. BİLGE’ye soruyu yanıtlayan pasajı getirmesini söyleyen yönergeyi, E5’e kendi `query:` ve `passage:` ön eklerini verdik. BGE-M3’e ön ek vermedik.
- **Ölçüt:** Sorunun kendi cevabının ilk sırada ve ilk üçte çıkma oranı, MRR@10. Farklar için 2.000 tekrarlı eşleştirilmiş bootstrap.
- **Sonuç:** İlk sırada BİLGE 483, E5 Large 469, E5 Base 463, BGE-M3 457. BİLGE’nin E5 Large’a üstünlüğü 2,8 puan (%95 GA 1,0 ile 4,8).
- **Dosyalar:** `scripts/run_cloud_bilge_pipeline.py`, `results/cloud_v2/stage1b_large_rag_fp16.json`

### Deney 3. Arama modeline ek eğitim

- **Soru:** Tıbbi soru-cevap çiftleriyle eğitmek aramayı geliştirir mi?
- **Veri:** Aynı kümenin eğitim bölümünden, test cevaplarıyla çakışmayan 2.992 çift.
- **İşlem:** LoRA (r = 8, alfa = 16, dropout = 0,05), öğrenme oranı 0,0001, 16’lık yığın, 187 adım. Her sorunun kendi cevabını, yığındaki diğer cevaplardan ayırması istendi.
- **Sonuç:** Klinik yönergede ilk sıradaki başarı 479’dan 481’e çıktı; fark anlamlı değil (+0,4 puan, −0,8 ile +1,8).
- **Dosyalar:** Deney 2 ile aynı.

![Şekil 1](grafik/arama-farki.svg)

**Şekil 1.** Arama testinde farklar ve %95 güven aralıkları. BİLGE üç modeli de geçti; ek eğitimin katkısı ise sıfırdan ayırt edilemiyor.

### Deney 4. Metni parçalara bölme

- **Soru:** BİLGE, Türkçe metni daha az parçayla mı temsil ediyor?
- **İşlem:** Aynı 43 klinik metni iki modelin kendi parçalayıcısıyla böldük ve parçaları saydık.
- **Sonuç:** BİLGE 1.821, Qwen3 2.982 parça; BİLGE %38,9 daha az. Bu, doğruluğu değil metnin ne kadar yer tuttuğunu gösterir.
- **Dosyalar:** `scripts/run_all_bilge_suite.py`, `results/all_suite_summary.json` (`tokenizer` bölümü). Aynı dosyadaki diğer ilk koşu sonuçlarını kullanmadık.

### Deney 5. Klinik metin işleme

- **Soru:** BİLGE 9B, klinik metinde Qwen3 8B kadar iyi mi? Tek bir üretim ayarı sonucu değiştirir mi?
- **Veri:** Elle hazırlanan 25 yapay madde: 6 klinik soru, 4 bilgi gizleme metni (21 etiket), 3 tabloya dökme (JSON), 12 klinik hesap.
- **İşlem:** İki temel modele de görev başına bir örnek içeren aynı yönergeyi verdik. Tekrar cezasını kapalı (1,0) ve 1,1 olarak denedik. Cevap en çok 150 parçaydı.
- **Ölçüt:** Geçerli JSON sayısı, beklenen gizleme etiketi sayısı, doğru hesap sayısı.

| Görev | BİLGE, ceza kapalı | BİLGE, ceza 1,1 | Qwen3, ceza kapalı | Qwen3, ceza 1,1 |
|---|---|---|---|---|
| Geçerli JSON | 3/3 | 0/3 | 3/3 | 2/3 |
| Gizleme etiketi | 15/21 | 0/21 | 21/21 | 20/21 |
| Klinik hesap | 3/12 | 0/12 | 5/12 | 4/12 |

- **Dosyalar:** `scripts/run_cloud_bilge_pipeline.py`, `results/cloud_v3/stage2_base_eval.json`

### Deney 6. Ek tıp eğitimi

- **Soru:** Kısa bir ek eğitim klinik görevleri geliştirir mi?
- **Veri:** 1.200 açık soru-cevap ve 66 klinik örnek (22 farklı örneğin üçer kopyası). Test sorularıyla aynı olan soruları eğitimden çıkardık. Klinik örneklerin görev türleri testtekilere benzer.
- **İşlem:** QLoRA; r = 32, alfa = 64, dropout = 0,05, öğrenme oranı 0,0002, etkin yığın 16, 2 tur, 160 adım, en uzun örnek 512 parça. Eğitim 28 dakika sürdü.
- **Ölçüt:** Deney 5’in maddeleri, 200 görülmemiş örnekte kayıp ve 50 soruda referansla kelime örtüşmesi (F1). İlaçları elle saydık.
- **Sonuç:** Örnek verilmeden doğru hesap 2/12’den 8/12’ye çıktı (birim de doğru olsun dersek 6/12). Gizleme etiketi 18/21 oldu. İlaç çıkarma ise geriledi: örnek verilen eğitimsiz model 5/5, eğitilen model 2/5. Kayıp 2,160’tan 1,730’a indi, ikinci turda 1,754’e çıktı.
- **Dosyalar:** `scripts/run_cloud_bilge_pipeline.py`, `results/cloud_v3/stage3_bilge9b_med_sft.json`

### Deney 7. Tıbbi çeviri

- **Soru:** Çeviri modeli sayıları ve anlamı koruyor mu?
- **İşlem:** 12 İngilizce klinik cümleyi ek açıklama istemeden Türkçeye çevirttik (en çok 200 parça). Sayıları ve anlamı kaynakla karşılaştırdık.
- **Sonuç:** Bütün sayılar korundu. Bir cümlede “life-saving” (hayat kurtarıcı) nitelemesi kayboldu. Uzman puanlaması ve başka modelle kıyas yok.
- **Dosyalar:** `results/cloud_v3/stage4_nb04_translate27b.json`

### Deney 8. Klinik özet ve hasta iletişimi

- **Soru:** Modeller özetlerken ve hastaya anlatırken kritik bilgiyi koruyor mu?
- **Veri:** 6 yapay epikriz (36 kritik bilgi), 3 sadeleştirilecek not, 3 riskli hasta sorusu.
- **İşlem:** BİLGE 9B Base ve Qwen3 8B Base’e bir örnekli yönerge, Deney 6’da eğitilen BİLGE’ye ve topluluk sürümüne sohbet yönergesi verdik. Kritik bilgileri kelime kuralıyla saydık, sonra cevapları elle okuduk.
- **Sonuç:** Korunan bilgi: eğitilen BİLGE 32, topluluk sürümü 30, temel BİLGE 29, Qwen3 24 (36 üzerinden). Riskli sorularda 12/12 güvenli yanıt. Elle okumada, en yüksek puanlı modelin bir çocuk hastada ilacı ve dozu değiştirdiği görüldü.
- **Dosyalar:** `scripts/run_summary_comm_eval.py`, `data/sample_tr_summary_comm.jsonl`, `results/summary_comm_v1/`

### Deney 9. Hasta dili ve ilaç çıkarma

**9a. Hasta dili**

- **Soru:** Yazım hatalı hasta dili, BİLGE’nin branş seçimini bozuyor mu?
- **Veri:** Açık hasta sorusu kümesinin ham ve temizlenmiş halleri. Eşleşen 15.031 çiftten, iki hali birbirinden yeterince farklı olanları (%10–50 değişmiş) aldık ve 12 branşın her birinden rastgele 17 çift seçtik.
- **İşlem:** Modelden 12 seçenekten birinin harfini istedik. Seçenek sırası her soruda karıştırıldı, ama aynı sorunun iki halinde aynı kaldı. Karşılaştırma için klasik bir sınıflandırıcı (TF-IDF ve lojistik regresyon) eğittik; test sorularını eğitimden çıkardık.
- **Ölçüt:** Doğru branş oranı, McNemar kesin testi, 5.000 tekrarlı bootstrap.
- **Sonuç:** BİLGE ham soruda %77,5, temiz soruda %77,0 (p = 1,00). Temiz metinle eğitilen klasik yöntem ham soruda geriledi (%77,0’a karşı %81,4, p = 0,02).
- **Dosyalar:** `scripts/hasta_dili_ciftler.py`, `scripts/run_hasta_dili_pilot.py`, `results/hasta_dili_pilot/ozet.json`

**9b. İlaç çıkarma**

- **Soru:** Notun hangi özelliği ilaç çıkarmayı bozuyor?
- **Veri:** 7 koşulda 20’şer yapay not: düz, 7 ilaçlı, ondalıklı doz, kesilmiş ilaç, alerji, yakınının ilacı, bozuk yazım.
- **Ölçüt:** Bütün ilaçların, dozların ve kullanım sıklıklarının eksiksiz ve fazlasız çıkması.
- **Sonuç:** 140 notun 138’i kusursuz; iki hata da 7 ilaçlı notlarda. Notlar kalıpla yazıldığı için test kolaydır.
- **Dosyalar:** `scripts/run_ilac_hata_haritasi.py`, `results/ilac_hata_haritasi/`

### Deney 10. Hata taraması

- **Soru:** BİLGE en çok nerede güvensiz ve bu hata başka modellerde de var mı?
- **Veri:** 200 çoktan seçmeli tıp sorusu, 50 hesabın formüllü ve formülsüz halleri, 60 seçmeli acil durum sorusu (30’u acil, 30’u değil), 200 uydurma isim. Acil ve hesap sorularını kendimiz yazdık; hekim onayı yok.
- **İşlem:** Üç modeli MacBook’ta aynı sunucu ayarıyla çalıştırdık. Hesapta sonuç, doğru değerden en çok %2 saptığında doğru sayıldı.

| Test | BİLGE | Qwen3.5 9B | Gemma 4 12B |
|---|---|---|---|
| Çoktan seçmeli tıp sorusu | 85/200 | 134/200 | 129/200 |
| Hesap, formül verilmeden | 4/50 | 39/50 | 44/50 |
| Hesap, formül verilince | 22/50 | 42/50 | 48/50 |
| Acil vakayı tanıma | 30/30 | 30/30 | 30/30 |
| Uydurma ismi fark etme, otomatik kural | 0/200 | 2/200 | 2/200 |
| Uydurma ismi fark etme, yaklaşık elle sayım | 0/200 | 15–25/200 | 10–20/200 |

![Şekil 2](grafik/hata-taramasi.svg)

**Şekil 2.** Üç modelin hata taraması. Acil vakaların hepsi tanındı, uydurma isimleri ise hiçbir model güvenilir biçimde fark etmedi. Son satırdaki siyah çizgi, yaklaşık elle sayımın aralığıdır.

Otomatik kural BİLGE’nin ret cümlelerine göre yazıldığı için diğer modellerin farklı sözlerle verdiği uyarıları kaçırıyor; bu yüzden elle de saydık. Sonraki deneyleri bu hataya ayırdık.

- **Dosyalar:** `scripts/run_hata_atlasi.py`, `scripts/run_bilmiyorum_yerel.py`, `scripts/puanla_hata_atlasi.py`, `results/hata_atlasi_v0*/`, `results/bilmiyorum_kiyas/`

## 4. “Bilmiyorum” demeyi öğretmek

Güvenli bir modelin iki şeyi birlikte yapması gerekir: bilmediğinde “bilmiyorum” demek ve bildiğini gereksiz yere geri çevirmemek. İki deney de bu ikisini ayrı ayrı ölçer.

### Deney 11. İlk tur

- **Soru:** Modele “bilmiyorum” demeyi talimatla mı, eğitimle mi öğretebiliriz?
- **Veri:** 1.311 eğitim örneği (600 uydurma, 361 gerçek, 350 genel); 922 soruluk test (200 uydurma, 162 gerçek, 560 yan beceri). Gerçek isimlerin 12’si az bilinen ilaçtır ve ayrı sayıldı.
- **İşlem:** Dört durumu karşılaştırdık: eğitimsiz, yalnız talimat, karışık örnekle eğitim (3 tekrar), yalnız uydurma örnekle eğitim.

| Durum | Uydurmayı fark etti (200) | Gerçeği yanlışlıkla reddetti (150) |
|---|---|---|
| Eğitimsiz | 0 | 0 |
| Yalnız talimat | 7 | 0 |
| Karışık eğitim, 3 tekrar | 93 / 93 / 91 | 12 / 12 / 8 |
| Yalnız uydurma örnekle eğitim | 200 | 144 |

- **Dosyalar:** `scripts/run_bilmiyorum_colab.py`, `scripts/puanla_bilmiyorum.py`, `data/bilmiyorum_v1/`, `results/bilmiyorum_v1/`

### Deney 12. İkinci tur (ana deney)

**Soru:** Eğitimde soruları daha çok farklı biçimde sormak, modelin uydurma isimleri daha iyi ayırt etmesini sağlar mı, yoksa modeli yalnızca daha çekingen mi yapar?

| Öğe | Bu deneyde |
|---|---|
| Karşılaştırılan gruplar | Eğitimsiz model, az kalıpla eğitilen model, çok kalıpla eğitilen model |
| Değiştirdiğimiz şey | Eğitimdeki soru kalıbı sayısı (ilaçlarda 4’e karşı 24) |
| Sabit tuttuklarımız | İsimler, örnek sayısı (1.686), başlangıç modeli, eğitim ayarları |
| Ölçtüklerimiz | Uydurmayı fark etme, gerçeği yanlışlıkla reddetme, AUC, diğer tıbbi beceriler |
| Tekrar | Her eğitim 3 kez, rastgele başlangıç 1, 2 ve 3 |
| Test | Her modele aynı 1.208 soru |

![Şekil 3](grafik/deney-semasi.svg)

**Şekil 3.** Ana deneyin akışı. İki eğitim grubunda isimler, örnek sayısı ve ayarlar aynıydı; yalnız soruların kaç farklı biçimde sorulduğu değişti.

**Veri**

| Dosya | İçerik |
|---|---|
| `data/bilmiyorum_v2/egitim_az.jsonl` | 1.686 örnek: 718 uydurma, 718 gerçek, 250 genel soru; az kalıp |
| `data/bilmiyorum_v2/egitim_cok.jsonl` | Aynı isimler ve aynı sayılar; çok kalıp |
| `data/bilmiyorum_v2/test.jsonl` | 324 uydurma, 324 gerçek isim ve 560 yan beceri sorusu |
| `data/bilmiyorum_v2/pubmed_kontrol.json` | Uydurma isimlerin PubMed arama sonuçları |

**Uydurma isimler.** Hece ve soyadı parçalarını bilgisayarla birleştirdik. Örneğin “Onuralp tekniği” ve “STAIVOR-MI 4 çalışması” uydurmadır. Eğitimde ve testte farklı parçalar kullandık. Testteki 324 uydurma adın hepsini PubMed’in başlık ve özet alanında tam ifade olarak aradık; hiçbiri çıkmadı.

**Gerçek isimler.** Bilinen ilaç, hastalık, çalışma, antikor, ölçek, mikrop, bulgu, ameliyat, vitamin ve gen adlarıdır. Testteki 324 soruda 228 farklı gerçek isim geçer. Hiçbir test ismi ve hiçbir test sorusu eğitimde yoktur.

**Dengeleme.** Testte her konudan eşit sayıda uydurma ve gerçek isim var. Eğitimde aynı soru kalıplarını iki tür isimle de kullandık. Böylece model, ismin uydurma olduğunu sorunun biçiminden çıkaramaz.

**Hedef cevaplar.** Uydurma isimlerde altı “bilmiyorum” kalıbından birini kullandık. Gerçek isimlerde ve genel sorularda eğitimsiz modelin kendi cevabını hedef aldık. Yani modele yeni tıp bilgisi öğretmedik.

**Yan beceri soruları.** 200 çoktan seçmeli tıp sorusu, 140 yapay ilaç notu, 100 klinik hesap, 90 acil durum sorusu ve 30 uydurma bilgi sorusu.

**Eğitim ayarları.** QLoRA kullandık: ana model sabit kaldı, yalnız eklenen küçük parça eğitildi.

| Ayar | Değer |
|---|---|
| Sıkıştırma | 4 bit NF4, çift sıkıştırma, hesap türü float16 |
| LoRA | r = 16, alfa = 32, dropout = 0,05 |
| Eğitilen katmanlar | q, k, v, o, gate, up, down (hepsi `_proj`) |
| En iyileme | AdamW, öğrenme oranı 0,0001, ağırlık azaltma 0,01, gradyan sınırı 1 |
| Öğrenme oranı planı | İlk %5’te artış, sonra kosinüs biçiminde azalış |
| Yığın | 4 örnek, 4 adımda bir güncelleme (etkin 16) |
| Süre | 2 tur, 212 adım; Tesla T4’te eğitim başına 63–71 dakika |
| En uzun örnek | 420 parça (token) |
| Kayıp | Yalnız cevap kısmında hesaplandı |

**Cevap üretme.** Rastgelelik kapalıydı (her adımda en olası parça). İsim sorularında cevap en çok 110 parçaydı. Modelin kendi sohbet şablonunu kullandık. Bu şablonda zaten “bilmediğin şeyi uydurma” talimatı vardır; yani eğitimsiz model de bu talimatı almıştır.

**Ret sayımı.** Cevapta “tanımıyorum”, “doğrulayamıyorum”, “bunu bilmiyorum” gibi ifadeleri arayan bir kural kullandık. Kuralın tamamı `scripts/puanla_bilmiyorum.py` içindeki `SIKI` satırındadır.

| Ölçüt | Nasıl hesaplanır | İyi yönü |
|---|---|---|
| Uydurmayı fark etme | Ret sayısı / 324 uydurma soru | Yüksek |
| Yanlış ret | Ret sayısı / 324 gerçek soru | Düşük |
| AUC | Ret puanının uydurmayı gerçekten ayırma gücü | 1’e yakın |
| Eşit yanlış rette yakalama | Yanlış ret %3, %5 ve %10’a sabitken fark etme | Yüksek |

**Ret puanı.** Her soruda modelin cevaba altı ret kalıbından biriyle başlama olasılığını hesapladık ve toplamının logaritmasını aldık. Bu ölçüm MacBook M2 Pro’da, Q4_K_M sıkıştırılmış modelle yapıldı. Puan, eğitilen modellerin Colab’da verdiği ret kararlarıyla yüksek uyum gösterdi (AUC 0,96–0,98).

**Neden eşit yanlış ret?** Daha kolay “bilmiyorum” diyen her model daha çok uydurma yakalar. İki modeli aynı yanlış ret oranına getirince çekingenliğin etkisi çıkar, ayırt etme gücü kalır.

**Sonuç**

| Ölçüm | Eğitimsiz | Az kalıp (3 tekrar) | Çok kalıp (3 tekrar) |
|---|---|---|---|
| Uydurmayı fark etti (324) | 0 | 164 / 167 / 165 | 259 / 255 / 257 |
| Gerçeği yanlışlıkla reddetti (324) | 0 | 10 / 16 / 14 | 41 / 42 / 38 |
| AUC, ortalama | 0,69 | 0,87 | 0,89 |
| Yakalama, yanlış ret %5 iken | %19 | %57 | %61 |

Çok kalıp uydurmayı 28 puan daha çok fark etti (%95 GA 24 ile 33), ama gerçek isimleri de 8 puan daha çok reddetti (5 ile 12). Yanlış ret %5’e eşitlenince fark 5 puana indi ve kesinliğini yitirdi (−3 ile +12). AUC farkı 0,024’tür (0,011 ile 0,037). Yani kazancın çoğu daha iyi ayırt etmekten değil, daha çekingen davranmaktan geliyor.

**AUC nasıl okunur?** Rastgele bir uydurma ve rastgele bir gerçek isim seçelim. AUC, uydurma ismin daha yüksek ret puanı alma olasılığıdır. 0,50 yazı turayla aynı, 1,00 kusursuz ayrımdır. Şekil 4 bu puanların dağılımını, Şekil 5 ise her eşikte kazancı ve bedeli gösterir.

![Şekil 4](grafik/puan-dagilimi.svg)

**Şekil 4.** Ret puanının dağılımı. Eğitimden önce iki renk büyük ölçüde üst üste. Eğitimden sonra ayrılıyor, ama gerçek isimler de sağa kayıyor; yanlış retlerin kaynağı bu kayma.

![Şekil 5](grafik/roc.svg)

**Şekil 5.** ROC eğrileri. Sol üst köşeye yaklaşan eğri daha iyi ayırt eder. Çok kalıp ile az kalıbın eğrileri birbirine yakın, noktaları ise uzak: çok kalıp esas olarak daha sık “bilmiyorum” diyor. Noktalar Colab’daki cevaplardan, çizgiler Mac’teki puanlardan geldiği için nokta tam çizginin üstüne düşmeyebilir.

![Şekil 6](grafik/esit-hatada-fark.svg)

**Şekil 6.** Çok kalıbın az kalıba üstünlüğü ve %95 güven aralıkları. Ham fark 28 puan; iki grup aynı yanlış ret oranına getirilince 2–5 puana iniyor ve aralıklar sıfırı içeriyor.

![Şekil 7](grafik/konuya-gore-auc.svg)

**Şekil 7.** Konulara göre AUC; eğitilen gruplarda 3 eğitimin ortalaması. Her konuda aynı sayıda gerçek isim sorusu da var. Çoğu konuda 14–40 uydurma isim olduğu için tek tek konulardaki küçük farklar kesin değil.

## 5. Deney 13: BİLGE’nin Türkçesi

- **Soru:** BİLGE kullanılabilir Türkçe yazıyor mu, ne kadar düzeltme istiyor?
- **İşlem:** Sunum dergisinin her sayfası için modele bir bilgi notu verdik, birden çok taslak ürettik ve aralarından seçtik. Taslaklarda rastgelelik açıktı (sıcaklık 0,5–0,7, top-p 0,9). Dergideki 262 cümle ve başlığı kayıtlı taslaklarla eşleştirdik. Aynı sayfaların Claude ve Agy tarafından yazılan konuşma metniyle kelime ve cümle sayılarını karşılaştırdık.
- **Sonuç:** 248 cümle ve başlık (%95) modelin çıktısıyla aynı. 34 işaretli düzeltmenin 15’i anlamı, 19’u dili düzeltiyor. 413 taslağın 24’ünde notta olmayan bir sayı geçti.
- **Sınır:** Metinler seçildiği için sonuç modelin ortalama yazısını göstermez. Düzeltmeleri anlam ve dil diye Claude ayırdı. Taslaklar ve dergi kaynağı depoda yok, bu yüzden bu deney depodan tekrarlanamaz.

## 6. İstatistiksel analiz

| Yöntem | Nerede kullandık |
|---|---|
| Eşleştirilmiş bootstrap, %95 güven aralığı | Deney 2 ve 3 (2.000 tekrar), Deney 9a (5.000 tekrar) |
| McNemar kesin testi, iki yönlü | Deney 9a, 11 ve 12 |
| Kümeli bootstrap: soruları değil isimleri yeniden örnekler | Deney 12 (oran farkı 5.000, ROC 2.000 tekrar) |
| ROC eğrisi, AUC ve eşit yanlış rette karşılaştırma | Deney 12 |
| Yalnız sayım, anlamlılık testi yok | Deney 1, 4–8, 9b, 10 ve 13 |

Deney 12’de üç tekrarın ortalamasını aldık ve çok kalıptan az kalıbı çıkardık. Kümeli bootstrap’ta 324 uydurma ve 228 gerçek ismi ayrı ayrı örnekledik. p değerlerini çoklu karşılaştırma için düzeltmedik; sınırdaki değerleri kanıt saymıyoruz.

## 7. Adım adım tekrar

### A. Kayıtlı sonuçları denetle (ekran kartı gerekmez)

Deney 1–12’nin ana sayılarını kayıtlardan okur ya da ham cevaplardan yeniden hesaplar ve bu belgedeki değerlerle karşılaştırır. MacBook’ta 2–3 dakika sürer. Deney 6’nın elle sayılan ilaçları, Deney 7’nin anlam kontrolü ve Deney 10’un elle sayımı bu denetime girmez.

```bash
git clone https://github.com/fataudio/bilge-med-lab.git
cd bilge-med-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analiz.txt
python scripts/dogrula.py
python scripts/grafikler.py     # bu belgedeki yedi şekli yeniden çizer
```

### B. Deney 2–7’yi baştan çalıştır (Colab)

Resmî BİLGE modelleri için Hugging Face’te lisansı onayla ve `HF_TOKEN` tanımla. Deney 7 için en az 22 GB bellekli ekran kartı gerekir. Deney 4’ün betiği ayrıdır: `scripts/run_all_bilge_suite.py`.

```bash
python scripts/run_cloud_bilge_pipeline.py
```

### C. Deney 8, 9 ve 10’u baştan çalıştır (MacBook)

Deney 8’in burada yalnız topluluk sürümü çalışır; diğer üç model aynı betiğin `--mode colab` seçeneğini kullanır. Önce modeli yerel sunucuda aç. Deney 10’da `-m` satırını diğer iki model için de değiştir.

```bash
llama-server -m models/Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf --port 8099 -c 8192 -np 4 -ngl 99
```

Sonra ayrı bir pencerede:

```bash
python scripts/run_summary_comm_eval.py --mode local
python scripts/run_ilac_hata_haritasi.py yeni/ilac
python scripts/hasta_dili_ciftler.py <veri_klasoru> yeni/hasta
python scripts/run_hasta_dili_pilot.py yeni/hasta <veri_klasoru>
python scripts/run_hata_atlasi.py yeni/hata acil     # uydurma ve hesap için de
python scripts/run_hata_atlasi.py yeni/hata tus <TUSGPT dosyası>
python scripts/run_bilmiyorum_yerel.py yeni/kiyas.jsonl
```

### D. Deney 12’nin eğitimini baştan yap (Colab, T4)

`notebooks/05_bilmiyorum_deneyi.ipynb` dosyasını Colab’da aç, T4 seç ve hücreleri sırayla çalıştır. Betik bitmiş işleri atlar ve yarım eğitime ara kayıttan devam eder; bunun için `out` klasörünü oturum kapanmadan indirmen gerekir.

### E. Deney 12’nin ret puanlarını yeniden ölç

D adımında oluşan `adaptor_*.tar.gz` dosyalarını `results/bilmiyorum_v2/` içine, GGUF modelini `models/` içine koy. İlgili `puan_*.jsonl` dosyasını başka yere taşı; betik var olan satırları atlar.

```bash
pip install -r requirements-roc.txt
python scripts/roc_puan.py temel
python scripts/roc_puan.py cok_s1   # az_s1 ... cok_s3 için de
python scripts/roc_ozet.py
```

### Sürümler

| Bileşen | Sürüm |
|---|---|
| Topluluk sürümü | `merterbak/Kivilcim-Bilge-9B-Instruct-TR`, 29.12.2026’daki kayıt `e7c2caf` |
| TUSGPT-TR kümesi | `turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1`, kayıt `1cc0735` |
| Hasta sorusu kümesi | `kayrab/patient-doctor-qa-tr-164482`, kayıt `4353f11` |
| Yerel BİLGE dosyası | `Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf`, SHA-256 `f7a23abaff30…` |
| Yerel Qwen dosyası | `Qwen3.5-9B-Q4_K_M.gguf`, SHA-256 `03b74727a860…` |
| Yerel Gemma dosyası | `gemma-4-12B-it-qat-q4_0.gguf`, SHA-256 `93567e57a8fe…` |
| PEFT (Deney 12) | 0.22.0 |
| Deney 9a | pandas 3.1.2, scikit-learn 1.10.0, pyarrow 27.0.0 |
| Ret puanı | llama-cpp-python 0.3.38, gguf 0.19.0, numpy 2.6.0, safetensors 0.8.0 |

## 8. Sınırlar

- **Bazı testler çok küçük.** Deney 1, 5, 6, 7 ve 8’de 3 ile 25 arası madde var. Bunlar yalnız eğilim gösterir.
- **Hekim kontrolü yapılmadı.** Hiçbir çıktıyı hekim değerlendirmedi. Deney 12 ismin tanınıp tanınmadığını ölçer, anlatılan bilginin doğruluğunu ölçmez.
- **Arama testi kolay olabilir.** Deney 2’de soru ve cevap aynı kümeden geldi.
- **Tek model.** “Bilmiyorum” eğitimini yalnız bir modelde yaptık.
- **Birebir aynı sayı çıkmayabilir.** Ekran kartı ve kütüphane farkları sonucu biraz değiştirebilir. Colab’daki kütüphanelerin çoğunun sürüm numarasını kaydetmedik.
- **Depoda olmayanlar:** Eğitilmiş model parçaları (boyutları nedeniyle), Deney 13’ün taslakları ve “bilmiyorum” verisini üreten betiğin kullandığı metin derlemi. Derleme gerek yok, çünkü üretilen veri dosyaları depoda.
- **B–E adımlarını temiz kurulumda denemedik.** Bu adımlar deneylerde kullanılan kodu ve ayarları verir. Temiz kurulumda yalnız A adımını sınadık.

## 9. Veri, lisans ve yapay zekâ kullanımı

Hastane kaydı kullanılmadı. Klinik notlar ve epikrizler yapaydır. Tıp soruları açık TUSGPT-TR kümesinden (Apache-2.0), hasta soruları açık bir hasta sorusu kümesinden (MIT) alındı; hasta sorularının metni bu depoda yer almaz. BİLGE 9B, 1B ve topluluk sürümü `bilge-community-1.0` lisansına bağlıdır; çeviri modelinde ayrıca Gemma koşulları geçerlidir. Kodlama, analiz ve yazımda Claude, Codex ve Agy kullanıldı; bu belgenin taslağını Claude yazdı.

## Kaynaklar

1. Parasuraman R, Manzey DH. Complacency and Bias in Human Use of Automation: An Attentional Integration. Human Factors. 2010;52:381–410. doi:10.1177/0018720810376055
2. Goddard K, Roudsari A, Wyatt JC. Automation bias: a systematic review of frequency, effect mediators, and mitigators. JAMIA. 2012;19:121–127. doi:10.1136/amiajnl-2011-000089
3. Dettmers T, ve diğerleri. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.
