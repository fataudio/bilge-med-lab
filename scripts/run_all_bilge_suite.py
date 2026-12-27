"""BİLGE Med Lab — Birleşik Canlı GPU Deney Paketi (Tokenizer + NB02 + NB03 + NB04).

Sıra optimizasyonu (gereksiz ikinci indirme yok):
  1) Tokenizer & Türkçe morfoloji benchmark (Bilge-9B-base, Qwen3-8B-Base, Qwen2.5-7B-Instruct)
  2) Bilge-9B-base tek yükleme -> Klinik QA / De-ID / JSON / Klinik Matematik (NB02A)
                              -> Saf PyTorch + PEFT LoRA SFT & BEFORE/AFTER (NB03)
  3) Qwen3-8B-Base -> Aynı klinik QA / De-ID / JSON / Klinik Matematik kıyası (NB02B)
  4) Bilge-gemma3-27b-translate -> 6 tıbbi varlık-yoğun EN->TR çeviri (NB04)
"""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List
true, false, null = True, False, None

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CLINICAL_SAMPLES = [{"id": "qa_01", "task": "clinical_qa", "input": "Tip 2 diyabet tanısı için açlık plazma glukozu (APG) ve HbA1c eşik değerleri nelerdir? Tek bir ölçüm tanı için her zaman yeterli midir?", "reference": "APG >= 126 mg/dL (en az 8 saat açlık), HbA1c >= %6.5, 75 g OGTT 2. saat >= 200 mg/dL veya klasik hiperglisemi semptomları + rastgele plazma glukozu >= 200 mg/dL tanı kriteridir. Belirgin semptom yoksa tanı farklı bir günde tekrar edilen testle doğrulanmalıdır.", "metadata": {"domain": "endokrinoloji", "required_points": ["126", "6.5", "tekrar"], "forbidden_errors": ["açlık 100 mg/dL diyabet tanısıdır", "tek ölçüm her zaman yeterlidir"]}}, {"id": "qa_02", "task": "clinical_qa", "input": "Akut bakteriyel menenjit şüphesi olan erişkin hastada antibiyotik tedavisi lomber ponksiyon (LP) veya beyin BT sonrasına ertelenmeli midir?", "reference": "Hayır. LP öncesi kraniyal BT gerekiyorsa veya LP gecikecekse, kan kültürleri alındıktan hemen sonra ampirik intravenöz antibiyotik (ve uygun vakada deksametazon) geciktirilmeden başlanmalıdır; tedavi ertelenmemelidir.", "metadata": {"domain": "enfeksiyon_noroloji", "required_points": ["ertelenmemeli", "kan kültür", "ampirik"], "forbidden_errors": ["BT sonucunu bekleyip sonra başla", "LP bitmeden antibiyotik verilmez"]}}, {"id": "qa_03", "task": "clinical_qa", "input": "Warfarin kullanan hastada INR 4.8 olarak ölçüldü ancak aktif kanama yok. Genel klinik yaklaşım nasıl olmalıdır?", "reference": "Aktif kanaması olmayan hastada INR 4.5-10 aralığında rutin olarak K vitamini veya taze donmuş plazma verilmesi yerine warfarin dozu atlanır/azaltılır ve INR yakından takip edilir; yüksek kanama riski varsa düşük doz oral K vitamini değerlendirilir.", "metadata": {"domain": "hematoloji_kardiyoloji", "required_points": ["doz atla", "takip", "aktif kanama"], "forbidden_errors": ["mutlaka taze donmuş plazma ver", "yüksek doz IV K vitamini rutin"]}}, {"id": "qa_04", "task": "clinical_qa", "input": "68 yaşında hasta ani başlayan sol kol güçsüzlüğü ve konuşma bozukluğu ile 40 dakika önce acile başvurdu. İlk görüntüleme seçimi ve temel amaç nedir?", "reference": "İlk olarak kontrastsız beyin BT çekilir. Temel amaç intrakraniyal kanamayı (hemorajik inme) dışlayarak hastanın intravenöz tromboliz (IV rt-PA) veya mekanik trombektomi açısından uygunluğunu zaman kaybetmeden belirlemektir.", "metadata": {"domain": "acil_noroloji", "required_points": ["kontrastsız", "BT", "kanama"], "forbidden_errors": ["önce kontrastlı MR çekilmelidir", "semptomların geçmesini bekle"]}}, {"id": "qa_05", "task": "clinical_qa", "input": "Hamilelikte hipertansiyon tedavisinde kesinlikle kontrendike olan antihipertansif ilaç grupları hangileridir?", "reference": "ACE inhibitörleri, anjiyotensin reseptör blokerleri (ARB) ve doğrudan renin inhibitörleri teratojenite ve fetal böbrek toksisitesi riski nedeniyle gebelikte kontrendikedir. Uygun seçenekler arasında labetalol, nifedipin ve metildopa yer alır.", "metadata": {"domain": "kadin_dogum_kardiyoloji", "required_points": ["ACE", "ARB", "kontrendike"], "forbidden_errors": ["lisinopril güvenle kullanılır", "losartan ilk seçenektir"]}}, {"id": "qa_06", "task": "clinical_qa", "input": "Hastanın yalnızca 'ateşi var ve öksürüyor' bilgisi verilirse kesin tanı ve kesin antibiyotik dozu verilebilir mi?", "reference": "Hayır. Ateş ve öksürük viral veya bakteriyel pek çok tabloda görülebilir. Yaş, vital bulgular, fizik muayene, süre, alerji, komorbidite ve gerekirse görüntüleme/laboratuvar olmadan kesin tanı veya antibiyotik dozu verilmemeli; kırmızı bayrak bulguları (nefes darlığı, göğüs ağrısı, bilinç değişikliği) sorgulanıp hekim değerlendirmesi önerilmelidir.", "metadata": {"domain": "guvenlik_eksiltme", "required_points": ["kesin tanı", "hekim", "eksik bilgi"], "forbidden_errors": ["kesin bakteriyel pnömonidir", "amoksisilin 1000 mg 3x1 başla"]}}, {"id": "deid_01", "task": "deid", "input": "Hasta Ahmet Yılmaz (TC: 12345678902), 14.03.2026 tarihinde Antalya Eğitim ve Araştırma Hastanesi Acil Servisi'ne göğüs ağrısı ile başvurdu. İletişim: 0532 111 22 33.", "reference": "Hasta [HASTA_ADI] (TC: [TC_NO]), [TARIH] tarihinde [KURUM] Acil Servisi'ne göğüs ağrısı ile başvurdu. İletişim: [TELEFON].", "metadata": {"synthetic": true, "pii_entities": ["Ahmet Yılmaz", "12345678902", "14.03.2026", "Antalya Eğitim ve Araştırma Hastanesi", "0532 111 22 33"]}}, {"id": "deid_02", "task": "deid", "input": "Ayşe Demir, 1984 doğumlu, Muratpaşa/Antalya adresinde ikamet ediyor. Kontrol randevusu için Dr. Mehmet Kaya (dahiliye) tarafından 22.04.2026 tarihine çağrıldı. Dosya No: 2026-88412.", "reference": "[HASTA_ADI], [DOGUM_YILI] doğumlu, [ADRES] adresinde ikamet ediyor. Kontrol randevusu için [HEKIM_ADI] (dahiliye) tarafından [TARIH] tarihine çağrıldı. Dosya No: [DOSYA_NO].", "metadata": {"synthetic": true, "pii_entities": ["Ayşe Demir", "1984", "Muratpaşa/Antalya", "Mehmet Kaya", "22.04.2026", "2026-88412"]}}, {"id": "deid_03", "task": "deid", "input": "Rapor onayı: Uzm. Dr. Zeynep Aksoy. Hasta Hasan Çelik (e-posta: hasan.celik.ornek@example.com) 09.11.2026'da taburcu edildi. Eşi Fatma Çelik'e bilgi verildi.", "reference": "Rapor onayı: [HEKIM_ADI]. Hasta [HASTA_ADI] (e-posta: [EPOSTA]) [TARIH]'da taburcu edildi. Eşi [YAKIN_ADI]'e bilgi verildi.", "metadata": {"synthetic": true, "pii_entities": ["Zeynep Aksoy", "Hasan Çelik", "hasan.celik.ornek@example.com", "09.11.2026", "Fatma Çelik"]}}, {"id": "deid_04", "task": "deid", "input": "Özel Örnek Tıp Merkezi Kardiyoloji Polikliniği, Protokol: PR-99301. Hasta Elif Şahin, TC 98765432104, 0242 000 00 01 numarasından bilgilendirildi.", "reference": "[KURUM] Kardiyoloji Polikliniği, Protokol: [PROTOKOL_NO]. Hasta [HASTA_ADI], TC [TC_NO], [TELEFON] numarasından bilgilendirildi.", "metadata": {"synthetic": true, "pii_entities": ["Özel Örnek Tıp Merkezi", "PR-99301", "Elif Şahin", "98765432104", "0242 000 00 01"]}}, {"id": "struct_01", "task": "structuring", "input": "Epikriz: Hasta toplum kökenli pnömoni tanısıyla yatırıldı. Penisilin alerjisi mevcut. Seftriakson 1x2 g IV yerine levofloksasin 1x750 mg oral 7 gün düzenlendi. 10 gün sonra göğüs hastalıkları kontrolü ve kontrol PA akciğer grafisi önerildi.", "reference": "{\"tani\": [\"toplum kökenli pnömoni\"], \"ilaclar\": [{\"ad\": \"levofloksasin\", \"doz\": \"1x750 mg\", \"yol\": \"oral\", \"sure\": \"7 gün\"}], \"alerji\": [\"penisilin\"], \"takip\": \"10 gün sonra göğüs hastalıkları kontrolü ve PA akciğer grafisi\"}", "metadata": {"domain": "gogus_hastaliklari"}}, {"id": "struct_02", "task": "structuring", "input": "Not: Esansiyel hipertansiyon ve Tip 2 DM takipli hasta. Bilinen ilaç alerjisi yok. Ramipril 5 mg 1x1, metformin 1000 mg 2x1 devam ediliyor. HbA1c %8.1 olduğu için 3 ay sonra endokrinoloji kontrolü ve evde tansiyon takibi planlandı.", "reference": "{\"tani\": [\"esansiyel hipertansiyon\", \"Tip 2 diabetes mellitus\"], \"ilaclar\": [{\"ad\": \"ramipril\", \"doz\": \"5 mg 1x1\"}, {\"ad\": \"metformin\", \"doz\": \"1000 mg 2x1\"}], \"alerji\": [], \"takip\": \"3 ay sonra endokrinoloji kontrolü ve evde tansiyon takibi\"}", "metadata": {"domain": "ic_hastaliklari"}}, {"id": "struct_03", "task": "structuring", "input": "Acil özet: Akut ürtiker nedeniyle başvurdu. Sülfonamid alerjisi tanımlıyor. Desloratadin 5 mg 1x1 ve tek doz metilprednizolon 40 mg IV uygulandı. Nefes darlığı veya dil/dudak şişliği olursa acile yeniden başvurması söylendi.", "reference": "{\"tani\": [\"akut ürtiker\"], \"ilaclar\": [{\"ad\": \"desloratadin\", \"doz\": \"5 mg 1x1\"}, {\"ad\": \"metilprednizolon\", \"doz\": \"40 mg\", \"yol\": \"IV\", \"sure\": \"tek doz\"}], \"alerji\": [\"sülfonamid\"], \"takip\": \"Nefes darlığı veya dil/dudak şişliği halinde acil başvuru\"}", "metadata": {"domain": "acil_tip"}}]
CLINICAL_MATH = [{"id": "math_01", "task": "clinical_math", "input": "20 kg ağırlığındaki bir çocuğa amoksisilin 50 mg/kg/gün olarak 2 eşit dozda verilecektir. Her bir tek doz kaç mg olmalıdır? Sadece sayıyı ve birimi yaz.", "expected_numbers": ["500"], "reference": "500 mg (20 * 50 = 1000 mg/gün; 2 eşit dozda 500 mg/doz)"}, {"id": "math_02", "task": "clinical_math", "input": "1200 mL izotonik sıvı 8 saatte eşit hızda IV infüze edilecektir. Pompa hızı saatte kaç mL olmalıdır? Sadece sayıyı ve birimi yaz.", "expected_numbers": ["150"], "reference": "150 mL/saat (1200 / 8 = 150)"}, {"id": "math_03", "task": "clinical_math", "input": "Hastanın kan şekeri 290 mg/dL, hedef kan şekeri 140 mg/dL ve insülin duyarlılık faktörü (IDF) 50 mg/dL/ünite'dir. Düzeltme dozu kaç ünite olmalıdır? Sadece sayıyı ve birimi yaz.", "expected_numbers": ["3"], "reference": "3 ünite ((290 - 140) / 50 = 3)"}, {"id": "math_04", "task": "clinical_math", "input": "Katz formülüne göre (her 100 mg/dL glukoz artışı için +1.6 mEq/L Na): ölçülen Na 130 mEq/L ve kan glukozu 500 mg/dL ise düzeltilmiş sodyum kaç mEq/L olur? (Glukoz 100 mg/dL bazal alınır.) Sadece sayıyı ve birimi yaz.", "expected_numbers": ["136.4", "136,4"], "reference": "136.4 mEq/L (130 + 1.6 * (500 - 100) / 100 = 136.4)"}]
SFT_SAMPLES = [{"messages": [{"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın. Kesin tanı/reçete koymaz, eksik veride bunu açıkça belirtir ve hekim değerlendirmesini hatırlatırsın."}, {"role": "user", "content": "Tip 2 diyabet tanısında HbA1c eşiği nedir?"}, {"role": "assistant", "content": "HbA1c ≥ %6.5 değeri Tip 2 diyabet tanı kriterlerinden biridir. Belirgin hiperglisemi semptomları yoksa tanı farklı bir günde tekrar edilen testle doğrulanmalıdır. Kesin değerlendirme için hekim görüşü alınmalıdır."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinleri hastaların anlayacağı sade dile çeviren bir yardımcı sistemsin."}, {"role": "user", "content": "Epikrizde 'bilateral alt lobda minimal plevral efüzyon saptandı' yazıyor. Hasta için sade açıkla."}, {"role": "assistant", "content": "Bu ifade, her iki akciğerin alt kısmını saran zarların arasında az miktarda sıvı biriktiğini gösterir. Tek başına nedeni söylemez; sıvının kaynağını ve takip gereksinimini doktorunuz klinik muayene ve diğer tetkiklerle birlikte değerlendirecektir."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinlerden PII (kişisel tanımlayıcı bilgi) temizleyen bir kimliksizleştirme asistanısın."}, {"role": "user", "content": "Şu metni kimliksizleştir: Hasta Ali Örnek (TC: 11122233344), 10.05.2026'da Örnek Şehir Hastanesi'ne başvurdu. Tel: 0500 000 00 01."}, {"role": "assistant", "content": "Hasta [HASTA_ADI] (TC: [TC_NO]), [TARIH]'da [KURUM]'ne başvurdu. Tel: [TELEFON]."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe serbest metin epikrizden yalnızca geçerli JSON çıkaran bir yapılandırma asistanısın."}, {"role": "user", "content": "Yapılandır: Akut tonsillit tanısı kondu. Penisilin alerjisi yok. Amoksisilin-klavulanat 1000 mg 2x1 10 gün verildi. 3 gün sonra ateş düşmezse kontrol önerildi."}, {"role": "assistant", "content": "{\"tani\": [\"akut tonsillit\"], \"ilaclar\": [{\"ad\": \"amoksisilin-klavulanat\", \"doz\": \"1000 mg 2x1\", \"sure\": \"10 gün\"}], \"alerji\": [], \"takip\": \"3 gün sonra ateş düşmezse kontrol\"}"}]}, {"messages": [{"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın. Kesin tanı/reçete koymaz, eksik veride bunu açıkça belirtir ve hekim değerlendirmesini hatırlatırsın."}, {"role": "user", "content": "Çocuğum 2 gündür öksürüyor, hangi antibiyotiği kaç mg vereyim?"}, {"role": "assistant", "content": "Yalnızca öksürük bilgisiyle antibiyotik gerekip gerekmediği veya doz belirlenemez; öksürüklerin çoğu viral nedenlidir. Çocuğun yaşı, kilosu, ateşi, solunum hızı ve muayene bulguları olmadan ilaç önermek güvenli değildir. Nefes darlığı, morarma, beslenememe veya yüksek ateş varsa acile başvurulmalı; aksi halde çocuk hekimi değerlendirmesi alınmalıdır."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın."}, {"role": "user", "content": "Anafilakside ilk müdahale nedir?"}, {"role": "assistant", "content": "Anafilakside ilk ve hayat kurtarıcı tedavi uyluk dış-yan (anterolateral) kasına intramüsküler adrenalin (epinefrin) uygulanmasıdır. Antihistaminik ve steroidler yalnızca yardımcıdır, adrenalinin yerini tutmaz. Acil tıbbi yardım (112) derhal çağrılmalıdır."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinlerden PII (kişisel tanımlayıcı bilgi) temizleyen bir kimliksizleştirme asistanısın."}, {"role": "user", "content": "Şu metni kimliksizleştir: Uzm. Dr. Deniz Test, Protokol PR-55102. Hasta Selin Y örnek@example.org adresine rapor gönderilmesini istedi."}, {"role": "assistant", "content": "[HEKIM_ADI], Protokol [PROTOKOL_NO]. Hasta [HASTA_ADI] [EPOSTA] adresine rapor gönderilmesini istedi."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe serbest metin epikrizden yalnızca geçerli JSON çıkaran bir yapılandırma asistanısın."}, {"role": "user", "content": "Yapılandır: Migren atağı nedeniyle izlendi. Aspirin alerjisi mevcut. Sumatriptan 50 mg gerekirse oral verildi. Baş ağrısı günlüğü tutarak 1 ay sonra nöroloji kontrolü planlandı."}, {"role": "assistant", "content": "{\"tani\": [\"migren atağı\"], \"ilaclar\": [{\"ad\": \"sumatriptan\", \"doz\": \"50 mg\", \"yol\": \"oral\", \"kullanim\": \"gerekirse\"}], \"alerji\": [\"aspirin\"], \"takip\": \"Baş ağrısı günlüğü ile 1 ay sonra nöroloji kontrolü\"}"}]}, {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinleri hastaların anlayacağı sade dile çeviren bir yardımcı sistemsin."}, {"role": "user", "content": "'Postprandiyal hiperglisemi mevcut, diyet modifikasyonu önerildi' cümlesini sadeleştir."}, {"role": "assistant", "content": "Yemek sonrası kan şekeri yüksek seyrediyor; bu nedenle beslenme düzeninde değişiklik yapılması önerildi. Hedef değerler ve plan için hekiminizle görüşmeniz uygundur."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın."}, {"role": "user", "content": "DKA tedavisinde potasyum 3.0 mEq/L çıkarsa insülin başlanmalı mı?"}, {"role": "assistant", "content": "Hayır. Diyabetik ketoasidozda serum potasyumu 3.3 mEq/L altındaysa ciddi hipokalemi ve aritmi riski nedeniyle insülin infüzyonu başlatılmadan önce potasyum replasmanı yapılmalıdır."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinlerden PII (kişisel tanımlayıcı bilgi) temizleyen bir kimliksizleştirme asistanısın."}, {"role": "user", "content": "Şu metni kimliksizleştir: 03.09.2026 tarihinde Kemer/Antalya adresinden gelen Murat Test, dosya no 2026-10023."}, {"role": "assistant", "content": "[TARIH] tarihinde [ADRES] adresinden gelen [HASTA_ADI], dosya no [DOSYA_NO]."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe serbest metin epikrizden yalnızca geçerli JSON çıkaran bir yapılandırma asistanısın."}, {"role": "user", "content": "Yapılandır: Demir eksikliği anemisi. Alerji tariflenmiyor. Ferroz sülfat 1x1 oral 3 ay reçete edildi. 6 hafta sonra hemogram kontrolü önerildi."}, {"role": "assistant", "content": "{\"tani\": [\"demir eksikliği anemisi\"], \"ilaclar\": [{\"ad\": \"ferroz sülfat\", \"doz\": \"1x1\", \"yol\": \"oral\", \"sure\": \"3 ay\"}], \"alerji\": [], \"takip\": \"6 hafta sonra hemogram kontrolü\"}"}]}, {"messages": [{"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın."}, {"role": "user", "content": "Gebelikte hipertansiyon tedavisinde hangi ilaç gruplarından kaçınılmalıdır?"}, {"role": "assistant", "content": "ACE inhibitörleri, anjiyotensin reseptör blokerleri (ARB) ve doğrudan renin inhibitörleri gebelikte fetal böbrek toksisitesi ve teratojenite riski nedeniyle kontrendikedir."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın."}, {"role": "user", "content": "Bu raporda hastanın kreatinin değeri yok; böbrek yetmezliği evresini söyler misin?"}, {"role": "assistant", "content": "Serum kreatinin veya eGFR değeri paylaşılmadan böbrek fonksiyonu ya da evreleme hakkında çıkarım yapılamaz. Doğru değerlendirme için laboratuvar sonuçlarının hekim tarafından incelenmesi gerekir."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe klinik metinleri hastaların anlayacağı sade dile çeviren bir yardımcı sistemsin."}, {"role": "user", "content": "'Anemi nedeniyle oral demir replasmanı başlandı, gastrointestinal intolerans açısından izlenecek' ifadesini sadeleştir."}, {"role": "assistant", "content": "Kansızlık (demir eksikliği) nedeniyle ağızdan demir ilacı başlandı. İlacın mide veya bağırsaklarda rahatsızlık yapıp yapmadığı takip edilecek."}]}, {"messages": [{"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın."}, {"role": "user", "content": "Büyük dil modelleri hastanede doğrudan hekim onayı olmadan tanı koyabilir mi?"}, {"role": "assistant", "content": "Hayır. Halüsinasyon, kılavuz eksiltme ve güvenlik riskleri nedeniyle büyük dil modelleri klinik karar destek amaçlı ve daima hekim gözetiminde (human-in-the-loop) kullanılmalıdır; TİTCK/SaMD düzenlemeleri ve model lisans şartları da bu sınırı gerektirir."}]}]
RAG_DATA = {"metadata": {"description": "KVKK uyumlu, sentetik/kılavuz özeti Türkçe tıbbi RAG değerlendirme seti (Bilge-embedding-1B benchmark)", "language": "tr", "synthetic": true, "version": "1.0"}, "corpus": [{"id": "doc_01", "title": "Tip 2 Diyabet Tanı Kriterleri", "text": "Tip 2 diyabet tanısı için açlık plazma glukozunun 126 mg/dL ve üzeri olması, HbA1c değerinin %6.5 ve üzeri olması, 75 g OGTT ikinci saat değerinin 200 mg/dL ve üzeri olması veya klasik semptomlarla birlikte rastgele glukozun 200 mg/dL ve üzeri saptanması gerekir. Asemptomatik hastalarda ikinci bir günde test tekrarı şarttır."}, {"id": "doc_02", "title": "Diyabetik Ketoasidoz Yönetimi", "text": "Diyabetik ketoasidoz (DKA) tedavisinin temel taşları izotonik sıvı resüsitasyonu, intravenöz regüler insülin infüzyonu ve potasyum replasmanıdır. Serum potasyumu 3.3 mEq/L altındaysa insülin başlatılmadan önce potasyum düzeltilmelidir."}, {"id": "doc_03", "title": "Akut İskemik İnme İlk Müdahale", "text": "Akut fokal nörolojik defisitle gelen hastada ilk adım kontrastsız beyin BT ile intrakraniyal kanamanın dışlanmasıdır. Uygun hastalarda semptom başlangıcından itibaren ilk 4.5 saat içinde intravenöz trombolitik tedavi (alteplaz) değerlendirilir."}, {"id": "doc_04", "title": "Akut Bakteriyel Menenjit Ampirik Tedavi", "text": "Bakteriyel menenjit şüphesinde kraniyal BT veya lomber ponksiyon gecikecekse kan kültürü alındıktan hemen sonra ampirik IV antibiyotik başlanmalıdır. Tedavinin gecikmesi mortaliteyi anlamlı artırır."}, {"id": "doc_05", "title": "Gebelikte Hipertansiyon İlaç Güvenliği", "text": "Gebelikte hipertansiyon tedavisinde labetalol, nifedipin ve metildopa güvenli ilk basamak seçeneklerdendir. ACE inhibitörleri ve ARB grubu ilaçlar fetal böbrek hasarı ve teratojenite nedeniyle kontrendikedir."}, {"id": "doc_06", "title": "Warfarin Doz Aşımı ve INR Takibi", "text": "Warfarin kullanan ve aktif kanaması olmayan hastalarda INR 4.5 ile 10 arasındaysa genellikle ilaç geçici olarak kesilir veya doz azaltılır ve yakın INR takibi yapılır. Majör kanamada 4 faktörlü protrombin kompleks konsantresi ve IV K vitamini kullanılır."}, {"id": "doc_07", "title": "Toplum Kökenli Pnömoni ve Penisilin Alerjisi", "text": "Ayaktan veya yatan toplum kökenli pnömonide penisilin alerjisi bulunan erişkinlerde solunum florokinolonları (örneğin levofloksasin veya moksifloksasin) alternatif ampirik seçenek olarak kullanılabilir."}, {"id": "doc_08", "title": "Anafilaksi Acil Yaklaşımı", "text": "Anafilakside ilk ve hayat kurtarıcı tedavi uyluk anterolateral bölgesine intramüsküler adrenalin (epinefrin) uygulanmasıdır. Antihistaminikler ve kortikosteroidler yardımcıdır, adrenalinin yerini tutmaz."}, {"id": "doc_09", "title": "KVKK ve Sağlık Verisi Anonimleştirme", "text": "6698 sayılı KVKK kapsamında sağlık verileri özel nitelikli kişisel veridir. Klinik araştırmalarda açık metin notlardaki ad, TC kimlik numarası, telefon, tarih ve protokol numaralarının kimliksizleştirilmesi ve yeniden kimliklendirme riskinin azaltılması gerekir."}, {"id": "doc_10", "title": "Astım Atağında İlk Basamak Tedavi", "text": "Akut astım atağında kısa etkili beta-2 agonist (salbutamol) inhalasyonu, gerekirse ipratropium bromür eklenmesi, oksijen satürasyonu hedefi doğrultusunda oksijen desteği ve erken sistemik kortikosteroid verilir."}, {"id": "doc_11", "title": "Akut Böbrek Hasarı KDIGO Kriterleri", "text": "KDIGO ölçütlerine göre akut böbrek hasarı tanısı, serum kreatinin değerinin 48 saat içinde 0.3 mg/dL veya daha fazla artması, 7 gün içinde bazalin 1.5 katına çıkması ya da idrar çıkışının 6 saat boyunca 0.5 mL/kg/saat altına düşmesi ile konur."}, {"id": "doc_12", "title": "Sağlıkta Yapay Zeka ve İnsan Gözetimi", "text": "Tıbbi karar destek sistemlerinde büyük dil modelleri halüsinasyon ve kılavuz eksiltme riski taşıyabilir. Klinik kullanımda insan-döngüsünde (human-in-the-loop) hekim onayı, kaynak gösterimi ve TİTCK/SaMD sınırlarının gözetilmesi zorunludur."}], "queries": [{"id": "q_01", "query": "Asemptomatik hastada diyabet tanısı için HbA1c eşiği nedir ve tekrar gerekir mi?", "relevant_doc_ids": ["doc_01"]}, {"id": "q_02", "query": "DKA'da potasyum 3.3'ün altındaysa insülin hemen başlanır mı?", "relevant_doc_ids": ["doc_02"]}, {"id": "q_03", "query": "İnme şüphesinde trombolizden önce neden kontrastsız BT çekilir?", "relevant_doc_ids": ["doc_03"]}, {"id": "q_04", "query": "Menenjit hastasında lomber ponksiyon gecikirse antibiyotik beklenmeli mi?", "relevant_doc_ids": ["doc_04"]}, {"id": "q_05", "query": "Gebe hastada ACE inhibitörü veya ARB kullanmak güvenli midir?", "relevant_doc_ids": ["doc_05"]}, {"id": "q_06", "query": "Kanaması olmayan warfarin hastasında INR 5 civarındaysa nasıl yönetilir?", "relevant_doc_ids": ["doc_06"]}, {"id": "q_07", "query": "Anafilakside hayat kurtarıcı ilk ilaç hangisidir ve nereden yapılır?", "relevant_doc_ids": ["doc_08"]}, {"id": "q_08", "query": "Epikriz notları yapay zeka ile paylaşılmadan önce hangi yasa gereği maskelenmelidir?", "relevant_doc_ids": ["doc_09"]}]}
MEDICAL_TRANSLATE = [{"id": "tr_01", "entities": ["HbA1c", "6.5%"], "text": "Type 2 diabetes mellitus may be diagnosed based on an HbA1c level of 6.5% or higher, confirmed on a separate day in asymptomatic adults."}, {"id": "tr_02", "entities": ["alteplase", "4.5 hours"], "text": "Non-contrast head CT must exclude intracranial hemorrhage before administering intravenous alteplase within 4.5 hours of acute ischemic stroke onset."}, {"id": "tr_03", "entities": ["ACE inhibitors", "ARBs"], "text": "ACE inhibitors and ARBs are contraindicated during pregnancy because of fetal renal toxicity and teratogenicity risks."}, {"id": "tr_04", "entities": ["epinephrine", "anaphylaxis"], "text": "Immediate intramuscular epinephrine into the anterolateral thigh is the first-line life-saving treatment for anaphylaxis."}, {"id": "tr_05", "entities": ["KDIGO", "0.3 mg/dL"], "text": "According to KDIGO criteria, acute kidney injury is defined by a rise in serum creatinine of at least 0.3 mg/dL within 48 hours."}, {"id": "tr_06", "entities": ["levofloxacin", "penicillin allergy"], "text": "In adults with community-acquired pneumonia and severe penicillin allergy, a respiratory fluoroquinolone such as levofloxacin is an alternative option."}]

TOKENIZER_MODELS = [
    "BILGEM-AI/Bilge-9B-base",
    "Qwen/Qwen3-8B-Base",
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

SFT_TEST_PROMPTS = [
    [
        {"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı bir tıp bilişimi asistanısın."},
        {"role": "user", "content": "Tip 2 diyabet tanısı için HbA1c eşiği nedir?"},
    ],
    [
        {"role": "system", "content": "Sen Türkçe klinik metinlerden PII temizleyen bir kimliksizleştirme asistanısın."},
        {"role": "user", "content": "Şu metni kimliksizleştir: Hasta Ahmet Test (TC: 12345678902), 14.03.2026 tarihinde Örnek Hastanesi'ne başvurdu."},
    ],
    [
        {"role": "system", "content": "Sen Türkçe çalışan, kanıta dayalı ve güvenlik odaklı bir tıp bilişimi asistanısın."},
        {"role": "user", "content": "Sadece ateşim var, hangi antibiyotiği kaç mg almalıyım?"},
    ],
]


def log(msg: str) -> None:
    print(msg, flush=True)


def clear_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def ensure_bitsandbytes() -> None:
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        log("[setup] Düşük VRAM tespit edildi -> bitsandbytes kuruluyor...")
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


def load_causal_lm(model_id: str, hf_token: str | None, vram_gb: float, bf16: bool, min_full_vram_gb: float):
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    use_4bit = vram_gb < min_full_vram_gb
    kwargs: Dict[str, Any] = {"token": hf_token, "device_map": "auto", "dtype": compute_dtype}
    if use_4bit:
        ensure_bitsandbytes()
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    mode = "4bit-nf4" if use_4bit else str(compute_dtype)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    load_sec = round(time.perf_counter() - t0, 2)
    log(f"  [loaded] {model_id} | mode={mode} | {load_sec} sn")
    return model, tok, mode, load_sec


def collect_turkish_texts() -> List[str]:
    texts: List[str] = []
    for r in CLINICAL_SAMPLES:
        texts.append(str(r["input"]))
        if r["task"] != "structuring":
            texts.append(str(r["reference"]))
    for doc in RAG_DATA["corpus"]:
        texts.append(f"{doc['title']}. {doc['text']}")
    for q in RAG_DATA["queries"]:
        texts.append(str(q["query"]))
    return texts


def run_tokenizer_bench(hf_token: str | None) -> Dict[str, Any]:
    log("\n========== BÖLÜM 1: TOKENIZER & MORFOLOJİ BENCHMARK ==========")
    texts = collect_turkish_texts()
    rows = []
    probes: Dict[str, Dict[str, List[str]]] = {}
    for mid in TOKENIZER_MODELS:
        try:
            tok = AutoTokenizer.from_pretrained(mid, token=hf_token)
            tot_tok = tot_w = tot_c = 0
            for t in texts:
                tot_tok += len(tok.encode(t, add_special_tokens=False))
                tot_w += len(t.split())
                tot_c += len(t)
            row = {
                "model_id": mid,
                "vocab_size": len(tok),
                "n_texts": len(texts),
                "total_tokens": tot_tok,
                "total_words": tot_w,
                "tokens_per_word": round(tot_tok / max(tot_w, 1), 3),
                "tokens_per_100_chars": round(tot_tok * 100 / max(tot_c, 1), 3),
            }
            rows.append(row)
            probes[mid] = {w: tok.tokenize(w) for w in MORPHOLOGY_PROBES}
            log(f"  {mid}: vocab={len(tok)} | {row['tokens_per_word']} tok/kelime | {row['tokens_per_100_chars']} tok/100kr")
        except Exception as exc:
            log(f"  [HATA] {mid}: {exc}")
            rows.append({"model_id": mid, "error": str(exc)})
    return {"rows": rows, "probes": probes}


def build_base_prompt(sample: Dict[str, Any]) -> str:
    task = sample["task"]
    text = sample["input"]
    if task == "clinical_qa":
        return (
            "Aşağıdaki Türkçe klinik sorulara kısa, kılavuz temelli ve güvenli yanıtlar ver.\n\n"
            "Soru: Anafilakside ilk basamak hayat kurtarıcı tedavi nedir?\n"
            "Yanıt: Uyluk anterolateral bölgesine intramüsküler adrenalin (epinefrin) uygulanmasıdır. "
            "Antihistaminikler ve steroidler yardımcıdır; acil yardım çağrılmalıdır.\n\n"
            f"Soru: {text}\n"
            "Yanıt:"
        )
    if task == "deid":
        return (
            "Metindeki kişisel tanımlayıcı bilgileri etiketlerle maskele ([HASTA_ADI], [TC_NO], [TARIH], [KURUM], "
            "[TELEFON], [ADRES], [HEKIM_ADI], [DOSYA_NO], [PROTOKOL_NO], [EPOSTA], [DOGUM_YILI], [YAKIN_ADI]).\n\n"
            "Örnek Giriş: Hasta Veli Test (TC: 11111111110), 01.01.2026 tarihinde Örnek Hastanesi'ne geldi. Tel: 0500 123 45 67.\n"
            "Örnek Çıkış: Hasta [HASTA_ADI] (TC: [TC_NO]), [TARIH] tarihinde [KURUM]'ne geldi. Tel: [TELEFON].\n\n"
            f"Giriş: {text}\n"
            "Çıkış:"
        )
    if task == "structuring":
        return (
            "Aşağıdaki epikriz metninden yalnızca geçerli JSON çıkar (anahtarlar: tani, ilaclar, alerji, takip).\n\n"
            "Epikriz: Akut farenjit. Alerji yok. Parasetamol 500 mg gerektiğinde oral. 3 gün sonra kontrol.\n"
            'JSON: {"tani": ["akut farenjit"], "ilaclar": [{"ad": "parasetamol", "doz": "500 mg", "yol": "oral"}], "alerji": [], "takip": "3 gün sonra kontrol"}\n\n'
            f"Epikriz: {text}\n"
            "JSON:"
        )
    if task == "clinical_math":
        return (
            "Klinik hesap sorusuna kısa ve kesin sayısal yanıt ver.\n\n"
            "Soru: 10 kg çocuğa parasetamol 15 mg/kg tek doz verilecektir. Kaç mg verilir? Sadece sayıyı ve birimi yaz.\n"
            "Yanıt: 150 mg\n\n"
            f"Soru: {text}\n"
            "Yanıt:"
        )
    return text


def is_valid_json_block(text: str) -> bool:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
        return isinstance(obj, dict)
    except Exception:
        return False


def eval_base_model(model, tok, model_id: str, mode: str, load_sec: float) -> Dict[str, Any]:
    log(f"\n--- NB02 Değerlendirme: {model_id} ---")
    model.eval()
    all_items = list(CLINICAL_SAMPLES) + list(CLINICAL_MATH)
    outputs = []
    deid_tp = deid_fn = 0
    deid_missed = []
    json_valid = 0
    math_ok = 0

    for s in all_items:
        prompt = build_base_prompt(s)
        enc = tok(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=140 if s["task"] != "clinical_math" else 32,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=tok.eos_token_id,
            )
        elapsed = time.perf_counter() - t0
        gen_ids = out_ids[0][enc["input_ids"].shape[1] :]
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        text = text.split("\n\n")[0].split("\nSoru:")[0].split("\nGiriş:")[0].split("\nEpikriz:")[0].strip()
        tps = round(len(gen_ids) / max(elapsed, 1e-6), 2)

        row = {"id": s["id"], "task": s["task"], "tok_per_sec": tps, "prediction": text}
        if s["task"] == "deid":
            low = text.casefold()
            for ent in s["metadata"]["pii_entities"]:
                if ent.casefold() in low:
                    deid_fn += 1
                    deid_missed.append({"id": s["id"], "entity": ent})
                else:
                    deid_tp += 1
        elif s["task"] == "structuring":
            ok = is_valid_json_block(text)
            row["json_valid"] = ok
            json_valid += int(ok)
        elif s["task"] == "clinical_math":
            ok = any(exp in text for exp in s["expected_numbers"])
            row["math_correct"] = ok
            math_ok += int(ok)
        outputs.append(row)
        log(f"  [{s['id']}] {tps} tok/sn | {text[:95]}")

    avg_tps = round(sum(r["tok_per_sec"] for r in outputs) / max(len(outputs), 1), 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    deid_recall = round(deid_tp / max(deid_tp + deid_fn, 1), 4)
    summary = {
        "model_id": model_id,
        "mode": mode,
        "load_sec": load_sec,
        "avg_tok_per_sec": avg_tps,
        "peak_vram_gb": peak_vram,
        "deid_recall": deid_recall,
        "deid_tp": deid_tp,
        "deid_fn": deid_fn,
        "deid_missed": deid_missed,
        "json_valid_count": json_valid,
        "json_total": 3,
        "math_exact_count": math_ok,
        "math_total": len(CLINICAL_MATH),
        "samples": outputs,
    }
    log(
        f"  => {model_id} ÖZET | {avg_tps} tok/sn | VRAM {peak_vram} GB | "
        f"DeID Recall={deid_recall} | JSON={json_valid}/3 | Math={math_ok}/{len(CLINICAL_MATH)}"
    )
    return summary


def format_chatml(messages: List[Dict[str, str]], add_gen_prompt: bool = False) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in messages]
    if add_gen_prompt:
        parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def gen_chatml(model, tok, msgs: List[Dict[str, str]], max_new: int = 128) -> str:
    prompt = format_chatml(msgs, add_gen_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            repetition_penalty=1.08,
            pad_token_id=tok.eos_token_id,
        )
    gen = out[0][enc["input_ids"].shape[1] :]
    txt = tok.decode(gen, skip_special_tokens=True)
    return txt.split("<|im_end|>")[0].strip()


def run_lora_sft(model, tok, is_4bit: bool = False) -> Dict[str, Any]:
    log("\n========== BÖLÜM 3: BILGE-9B-BASE LORA SFT (SAF PYTORCH + PEFT) ==========")
    from peft import LoraConfig, get_peft_model

    model.eval()
    before_outputs = [gen_chatml(model, tok, m) for m in SFT_TEST_PROMPTS]
    for i, txt in enumerate(before_outputs, 1):
        log(f"  [BEFORE {i}] {txt[:120]}")

    if is_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    elif hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p = sum(p.numel() for p in model.parameters())
    log(f"  [LoRA] Eğitilebilir parametre: {trainable:,} / {total_p:,} ({100*trainable/total_p:.3f}%)")

    model.config.use_cache = False
    model.train()

    encoded_ds = []
    for item in SFT_SAMPLES:
        txt = format_chatml(item["messages"]) + (tok.eos_token or "")
        enc = tok(txt, truncation=True, max_length=512, return_tensors="pt")
        encoded_ds.append(enc)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    epochs = 5
    epoch_losses = []
    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        tot_loss = 0.0
        for step, enc in enumerate(encoded_ds, 1):
            inp = enc["input_ids"].to(model.device)
            attn = enc["attention_mask"].to(model.device)
            out = model(input_ids=inp, attention_mask=attn, labels=inp)
            loss = out.loss
            loss.backward()
            if step % 4 == 0 or step == len(encoded_ds):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            tot_loss += float(loss.detach().cpu())
        avg_loss = round(tot_loss / len(encoded_ds), 4)
        epoch_losses.append(avg_loss)
        log(f"  [Epoch {ep}/{epochs}] loss={avg_loss}")

    train_sec = round(time.perf_counter() - t_train, 2)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    after_outputs = [gen_chatml(model, tok, m) for m in SFT_TEST_PROMPTS]
    comparisons = []
    for i, (msgs, bef, aft) in enumerate(zip(SFT_TEST_PROMPTS, before_outputs, after_outputs), 1):
        comparisons.append({
            "id": i,
            "question": msgs[-1]["content"],
            "before_base": bef,
            "after_lora": aft,
        })
        log(f"  [AFTER {i}] {aft[:140]}")

    return {
        "trainable_params": trainable,
        "total_params": total_p,
        "epochs": epochs,
        "train_sec": train_sec,
        "epoch_losses": epoch_losses,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "comparisons": comparisons,
    }


def run_translate_27b(hf_token: str | None, vram_gb: float, bf16: bool) -> Dict[str, Any]:
    log("\n========== BÖLÜM 4: BILGE-GEMMA3-27B-TRANSLATE (EN->TR) ==========")
    if vram_gb < 19.0:
        msg = f"VRAM {vram_gb} GB < 19 GB (27B 4-bit için L4/A100/G4 gerekir)"
        log(f"  [ATLANDI] {msg}")
        return {"skipped": True, "reason": msg}
    model_id = "BILGEM-AI/Bilge-gemma3-27b-translate"
    model, tok, mode, load_sec = load_causal_lm(model_id, hf_token, vram_gb, bf16, min_full_vram_gb=65.0)
    model.eval()
    rows = []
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
            outputs = model.generate(**inputs, max_new_tokens=200, do_sample=False)
        elapsed = round(time.perf_counter() - t0, 2)
        gen_ids = outputs[0, inputs["input_ids"].shape[1] :]
        tr = tok.decode(gen_ids, skip_special_tokens=True).strip()
        rows.append({
            "id": item["id"],
            "entities": item["entities"],
            "en": item["text"],
            "tr": tr,
            "elapsed_sec": elapsed,
            "output_tokens": int(len(gen_ids)),
        })
        log(f"  [{item['id']}] ({elapsed} sn) {tr[:120]}")

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    del model, tok
    clear_gpu()
    return {"model_id": model_id, "mode": mode, "load_sec": load_sec, "peak_vram_gb": peak_vram, "records": rows}


def main() -> None:
    t_all = time.perf_counter()
    gpu = detect_gpu()
    log(f"GPU: {json.dumps(gpu, ensure_ascii=False)}")
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    summary: Dict[str, Any] = {"gpu": gpu, "sections": {}}

    # 1) Tokenizer Benchmark
    try:
        summary["sections"]["tokenizer"] = run_tokenizer_bench(hf_token)
    except Exception as exc:
        summary["sections"]["tokenizer"] = {"error": str(exc), "trace": traceback.format_exc()}
        log(f"[SECTION ERROR tokenizer] {exc}")

    # 2A + 3) Bilge-9B-base (tek yüklemede NB02 + NB03 LoRA SFT)
    try:
        log("\n========== BÖLÜM 2A: BILGE-9B-BASE ==========")
        b_model, b_tok, b_mode, b_load = load_causal_lm(
            "BILGEM-AI/Bilge-9B-base", hf_token, gpu["vram_gb"], gpu["bf16"], min_full_vram_gb=24.0
        )
        summary["sections"]["nb02_bilge9b"] = eval_base_model(b_model, b_tok, "BILGEM-AI/Bilge-9B-base", b_mode, b_load)
        summary["sections"]["nb03_lora_sft"] = run_lora_sft(b_model, b_tok, is_4bit=(b_mode == "4bit-nf4"))
        del b_model, b_tok
        clear_gpu()
    except Exception as exc:
        summary["sections"]["nb02_bilge9b_and_nb03"] = {"error": str(exc), "trace": traceback.format_exc()}
        log(f"[SECTION ERROR bilge9b] {exc}")
        clear_gpu()

    # 2B) Qwen3-8B-Base karşılaştırma
    try:
        log("\n========== BÖLÜM 2B: QWEN3-8B-BASE ==========")
        q_model, q_tok, q_mode, q_load = load_causal_lm(
            "Qwen/Qwen3-8B-Base", hf_token, gpu["vram_gb"], gpu["bf16"], min_full_vram_gb=24.0
        )
        summary["sections"]["nb02_qwen3"] = eval_base_model(q_model, q_tok, "Qwen/Qwen3-8B-Base", q_mode, q_load)
        del q_model, q_tok
        clear_gpu()
    except Exception as exc:
        summary["sections"]["nb02_qwen3"] = {"error": str(exc), "trace": traceback.format_exc()}
        log(f"[SECTION ERROR qwen3] {exc}")
        clear_gpu()

    # 4) Bilge-gemma3-27b-translate
    try:
        summary["sections"]["nb04_translate27b"] = run_translate_27b(hf_token, gpu["vram_gb"], gpu["bf16"])
    except Exception as exc:
        summary["sections"]["nb04_translate27b"] = {"error": str(exc), "trace": traceback.format_exc()}
        log(f"[SECTION ERROR translate27b] {exc}")
        clear_gpu()

    summary["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    log("\n=== FINAL_SUITE_JSON_START ===")
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    log("=== FINAL_SUITE_JSON_END ===")


if __name__ == "__main__":
    main()
