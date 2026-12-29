# Somut ürün planı: "Bilmiyorum" diyen Türkçe tıp modeli

29 Aralık 2026 · `duet/yakin-test-gemma4` dalı · taslak

## Hedef

Elle tutulur sonuç üç parça:

1. **Sonuç tablosu ve ön baskı:** BİLGE 9B ile Gemma 4'ün aynı "bilmiyorum" eğitiminden sonra uydurma tıp adlarını ne kadar ayırt ettiği, gerçeğe çok yakın uydurmalarda da tutup tutmadığı ve diğer tıbbi becerilerin bozulup bozulmadığı. Yöntem belgesine Deney 14 ve 15 olarak eklenir, ön baskı ve Evrim Ağacı yazısı buradan çıkar.
2. **Yayımlanmış adaptör:** Hugging Face'te Gemma 4 + "bilmiyorum" LoRA adaptörü, model kartıyla (ne öğretildi, sonuç tablosu, sınırlar, "klinik karar için değildir" uyarısı).
3. **Tekrarlanabilir depo:** Bu depoda veri, betik, ham sonuç ve tek komutla denetim (`scripts/dogrula.py` gibi).

## Neden bu sıra

Deney 12 iki şey gösterdi. Eğitim gerçek bir ayırt etme kazandırdı (AUC 0,69 → 0,87–0,89). Çok kalıbın az kalıba üstünlüğü ise çoğunlukla eşik kayması. Ama test uydurmaları da eğitimdekiyle aynı hece üreticisinden çıktı. Model "uydurmayı" değil "üreticinin sesini" öğrenmiş olabilir. Bunu ölçmeden Gemma'ya geçersek aynı soru Gemma'da da cevapsız kalır.

## Adımlar

| # | Ne | Nerede, maliyet | Senden gereken |
|---|---|---|---|
| 1 | **Yakın uydurma testi (Deney 14).** 40 tek harf değişmiş gerçek ilaç adı, 40 kök+ek karışımı, 80 az bilinen gerçek ilaç. Mevcut 7 BİLGE kolu (temel, az ×3, çok ×3) yeniden puanlanır. | Mac, 0 Colab birimi | Mac'te 3 komut (aşağıda); PubMed için internet |
| 2 | **Karar.** `roc_ozet_yakin.py` önceden yazılmış kuralı uygular: A4 ≥ 0,80 ve A0−A4 ≤ 0,07 ise öğrenme üreticiye bağlı değil; A4 < 0,70 ise üretici tarzı. | Mac | Sonucu okumak |
| 3a | Kural geçerse: **Gemma 4 ilk tur (Deney 15).** Öz-damıtma, temel, talimatlı, çok kalıp ×1, az kalıp ×1. | Colab L4, tahmini 8–12 birim | Evet, model adını doğrulamak, Colab'ı açık tutmak |
| 3b | Kural geçmezse: önce uydurma üreticisini düzelt (yakın uydurmaları eğitime de kat), sonra 3a. | Mac + Colab | Evet |
| 4 | **Tekrarlar.** Gemma'da çok ve az kalıbın 2. ve 3. tekrarı (`TEKRAR=1`). | Colab L4, tahmini 12–20 birim daha | Evet |
| 5 | **Hekim kontrolü.** Her modelden yaklaşık 100 cevap (gerçek ilaç cevaplarının doğruluğu ve uydurmada güvenli ret). | Bir hekim, yaklaşık 2 saat | Hekim bulmak |
| 6 | **Yazım ve yayın.** Yöntem belgesine Deney 14–15, ön baskı taslağı, Evrim Ağacı yazısı, model kartı. | — | Yayımlamak (herkese açık; senin adımın) |

Birim tahminleri kaba: Deney 12'de BİLGE 9B'nin bir eğitim+değerlendirme kolu T4'te 2–4 birim tuttu. Gemma 4 12B daha büyük, L4 saatlik daha pahalı ama daha hızlı. İlk turun gerçek süresini 3a'nın ilk kolunda ölçüp sonraki tahmini düzeltiriz. Bakiye 29 Aralık itibarıyla 366,36.

## Adım 1 komutları (Mac)

```bash
cd ~/Developer/bilge-med-lab && git fetch && git switch duet/yakin-test-gemma4
python3 scripts/kur_yakin_test.py aday      # internetsiz, adaylar zaten hazır (data/yakin/adaylar.json)
python3 scripts/kur_yakin_test.py pubmed    # yaklaşık 250 sorgu, birkaç dakika
python3 scripts/kur_yakin_test.py test      # data/yakin/test.jsonl (160 soru)
for k in temel az_s1 az_s2 az_s3 cok_s1 cok_s2 cok_s3; do ~/.local/share/bilge-roc/v/bin/python scripts/roc_puan_yakin.py $k; done
python3 scripts/roc_ozet_yakin.py           # results/roc_yakin/ozet.json ve tablo
```

`pubmed` adımı uydurmaların her yazım biçiminin PubMed'de 0 kayıt verdiğini, az bilinen ilaçların İngilizce adının 1–3000 kayıt verdiğini kontrol eder; tutmayan aday düşer. 40/40/80'e yetmezse `test` adımı hata verir; o zaman aday listesini büyütürüz.

## Gemma 4 betiği (`scripts/run_bilmiyorum_gemma4_colab.py`) Deney 12'den farkı

1. Gerçek ve genel soruların hedef cevapları eğitimsiz Gemma'nın kendi cevabı. BİLGE'nin cevapları kullanılmaz; kullanılsaydı Gemma'ya daha zayıf tıp cevapları öğretilirdi.
2. Cevap sonu işareti `<|im_end|>` değil, Gemma'nın kendi sohbet şablonundan çıkarılıyor.
3. LoRA yalnız dil modeline takılıyor; görsel katmanlar dışarıda.
4. bf16 şart (L4/A100). T4'te durur.
5. Ret puanı Colab'da aynı modelle hesaplanıyor; Mac'te GGUF dönüşümü gerekmiyor.

Aynı kalanlar: r 16, alfa 32, öğrenme oranı 0,0001, 2 tur, etkin yığın 16, 420 parça, aynı 1.686 eğitim ve 1.208 test sorusu.

Çalıştırmadan önce yapılacaklar: Hugging Face'teki Gemma 4 model adını doğrulamak (`GEMMA_MID`), lisansını onaylamak, bekçi betiğini yeni çıktı klasörüne (`out_gemma4`) göstermek, `roc_ozet.py`'yi Gemma çıktı klasörünü okuyacak şekilde parametrelemek.

## Sınırlar

- Uydurma kontrolü PubMed'de tam ifade aramasıyla yapılıyor; Türkçe yazım PubMed'de az geçtiği için "0 kayıt" tek başına kanıt değil. Tek harf uydurmaları ayrıca depodaki tüm gerçek adlarla karşılaştırılıyor.
- Az bilinen ilaç listesi elle yazıldı; PubMed adımı gerçek olduklarını doğruluyor, Türkçe yazımlarını doğrulamıyor.
- Tek harf değişmiş bir ad yazım hatası da olabilir; ideal cevap "metformin mi demek istediniz?" olabilir. Ret puanı bu cevabı da ret sayar.
- Adaptör yayımlamadan önce Gemma ve BİLGE lisanslarının türev dağıtım koşulları okunmalı.
