# Yöntem: bir dil modeline “bilmiyorum” demeyi öğretmek

BİLGE ile “bilmiyorum” deneyi · M. Fatih Ertuğrul · Tıp Bilişimi · 29 Aralık 2026

Bu belge, deneyin nasıl yapıldığını başkasının tekrarlayabileceği ayrıntıda anlatır. Kod, veri ve model cevapları aynı depodadır: [github.com/fataudio/bilge-med-lab](https://github.com/fataudio/bilge-med-lab)

## 1. Neden bu deney?

Dil modelleri var olmayan bir ilacı da gerçek bir ilaç kadar akıcı anlatabiliyor. Okuyan kişi, akıcı cevabı doğru cevap sanabilir. İnsanların otomatik sistemlerin önerisine gereğinden fazla güvenmesine **otomasyon yanlılığı** denir ve sağlıkta karar destek sistemlerinde de incelenmiştir [1, 2].

Güvenli bir modelin iki şeyi birlikte yapması gerekir: bilmediğinde “bilmiyorum” demek ve bildiğini gereksiz yere geri çevirmemek. Deney bu ikisini ayrı ayrı ölçer. Kullanıcıların modele ne kadar güvendiğini ölçmez.

**Araştırma sorusu:** Eğitimde soruları daha çok farklı biçimde sormak, modelin uydurma tıbbi isimleri daha iyi ayırt etmesini sağlar mı, yoksa modeli yalnızca daha çekingen mi yapar?

## 2. Tasarım

| Öğe | Bu deneyde |
|---|---|
| Karşılaştırılan gruplar | Eğitimsiz model, az kalıpla eğitilen model, çok kalıpla eğitilen model |
| Değiştirdiğimiz şey | Eğitimdeki soru kalıbı sayısı (ilaçlarda 4’e karşı 24) |
| Sabit tuttuklarımız | İsimler, örnek sayısı (1.686), başlangıç modeli, eğitim ayarları |
| Ölçtüklerimiz | Uydurmayı fark etme, gerçeği yanlışlıkla reddetme, AUC, diğer tıbbi beceriler |
| Tekrar | Her eğitim 3 kez, rastgele başlangıç 1, 2 ve 3 |
| Test | Her modele aynı 1.208 soru |

Hipotezleri önceden resmî olarak kaydetmedik. Çalışma keşif niteliğindedir.

## 3. Veri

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

## 4. Model ve eğitim

Başlangıç modeli, TÜBİTAK BİLGEM’in Bilge-9B-Base modeli üzerine topluluğun hazırladığı `merterbak/Kivilcim-Bilge-9B-Instruct-TR` sürümüdür. QLoRA kullandık: ana model 4 bit olarak sabit kaldı, yalnız eklenen küçük parça eğitildi.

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

## 5. Ölçüm ve puanlama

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

## 6. İstatistiksel analiz

- **Grup farkı:** Üç tekrarın ortalamasını aldık, çok kalıptan az kalıbı çıkardık.
- **Güven aralığı:** %95, kümeli bootstrap. Aynı isim birden çok soruda geçebildiği için soruları değil isimleri yeniden örnekledik (324 uydurma, 228 gerçek isim). Oran farkında 5.000, ROC’de 2.000 tekrar; rastgele başlangıç 0.
- **Eşleştirilmiş test:** Aynı rastgele başlangıçlı eğitim çiftlerinde iki yönlü McNemar kesin testi.
- **Çoklu karşılaştırma:** p değerlerini düzeltmedik; sınırdaki değerleri kanıt saymıyoruz.

## 7. Beklenen sonuçlar

Deneyi tekrarlayan kişi bu sayılarla karşılaştırabilir.

| Ölçüm | Eğitimsiz | Az kalıp (3 tekrar) | Çok kalıp (3 tekrar) |
|---|---|---|---|
| Uydurmayı fark etti (324) | 0 | 164 / 167 / 165 | 259 / 255 / 257 |
| Gerçeği yanlışlıkla reddetti (324) | 0 | 10 / 16 / 14 | 41 / 42 / 38 |
| AUC, ortalama | 0,69 | 0,87 | 0,89 |
| Yakalama, yanlış ret %5 iken | %19 | %57 | %61 |

Çok kalıp uydurmayı 28 puan daha çok fark etti (%95 GA 24 ile 33), ama gerçek isimleri de 8 puan daha çok reddetti (5 ile 12). Yanlış ret %5’e eşitlenince fark 5 puana indi ve kesinliğini yitirdi (−3 ile +12). AUC farkı 0,024’tür (0,011 ile 0,037). Yani kazancın çoğu daha iyi ayırt etmekten değil, daha çekingen davranmaktan geliyor.

## 8. Adım adım tekrar

### A. Sayıları yeniden hesapla (ekran kartı gerekmez)

Kayıtlı model cevaplarından bütün ana sonuçları hesaplar ve beklenen değerlerle karşılaştırır.

```bash
git clone https://github.com/fataudio/bilge-med-lab.git
cd bilge-med-lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analiz.txt
python scripts/dogrula.py
```

### B. Eğitimi baştan yap (Google Colab, T4)

`notebooks/05_bilmiyorum_deneyi.ipynb` dosyasını Colab’da aç, T4 seç ve hücreleri sırayla çalıştır. Altı eğitim ve sınavları birkaç oturuma yayılabilir. Betik bitmiş işleri atlar ve yarım eğitime ara kayıttan devam eder; bunun için `out` klasörünü oturum kapanmadan indirmen gerekir.

### C. Ret puanlarını yeniden ölç (Mac ya da ekran kartlı bilgisayar)

Önce B adımında oluşan `adaptor_*.tar.gz` dosyalarını `results/bilmiyorum_v2/` içine, GGUF modelini `models/` içine koy. Yeniden ölçmek için ilgili `puan_*.jsonl` dosyasını başka yere taşı; betik var olan satırları atlar.

```bash
pip install -r requirements-roc.txt
python scripts/roc_puan.py temel
python scripts/roc_puan.py cok_s1   # az_s1 ... cok_s3 için de
python scripts/roc_ozet.py
```

### Sürümler

| Bileşen | Sürüm |
|---|---|
| Başlangıç modeli | `merterbak/Kivilcim-Bilge-9B-Instruct-TR`, 29.12.2026’daki kayıt `e7c2caf` |
| GGUF dosyası | `Kivilcim-Bilge-9B-Instruct-TR-Q4_K_M.gguf`, SHA-256 `f7a23abaff305299070b43eebf721f60f4c3b9ea4d768033f6404ae6c8fef220` |
| PEFT | 0.22.0 |
| llama-cpp-python, gguf, numpy, safetensors | 0.3.38, 0.19.0, 2.6.0, 0.8.0 |
| Donanım | Eğitim ve sınav: Tesla T4. Ret puanı: MacBook M2 Pro |

## 9. Tekrarlamanın sınırları

- **Birebir aynı sayı çıkmayabilir.** Ekran kartı hesapları ve kütüphane sürümleri küçük farklar yaratır. Colab’da Transformers, bitsandbytes ve accelerate’in o günkü en yeni sürümlerini kurduk ve numaralarını kaydetmedik.
- **Eğitilmiş model parçaları depoda yok.** Her biri 175 MB olduğu için eklemedik. Model cevapları ve ret puanları ise depoda.
- **Veri üretim betiği tek başına çalışmaz.** `kur_bilmiyorum_v2.py`, depoda olmayan bir metin derlemi ve ilaç listesi ister. Deney için gerek yok, çünkü ürettiği dosyalar hazır.
- **Hekim kontrolü yapılmadı.** Puanlama otomatiktir ve ismin tanınıp tanınmadığını ölçer, anlatılan bilginin doğruluğunu ölçmez.
- **Tek model.** Sonucun başka modellerde de çıkacağını bilmiyoruz.

## 10. Veri, lisans ve yapay zekâ kullanımı

Hastane kaydı kullanılmadı. İlaç notları yapaydır. Tıp soruları `turkerberkdonmez/TUSGPT-TR-Medical-Dataset-v1` kümesinden (Apache-2.0) alındı. Başlangıç modeli `bilge-community-1.0` lisansına bağlıdır. Kodlama, analiz ve yazımda Claude, Codex ve Agy kullanıldı; bu belgenin taslağını Claude yazdı.

## Kaynaklar

1. Parasuraman R, Manzey DH. Complacency and Bias in Human Use of Automation: An Attentional Integration. Human Factors. 2010;52:381–410. doi:10.1177/0018720810376055
2. Goddard K, Roudsari A, Wyatt JC. Automation bias: a systematic review of frequency, effect mediators, and mitigators. JAMIA. 2012;19:121–127. doi:10.1136/amiajnl-2011-000089
3. Dettmers T, ve diğerleri. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.
