"""BİLGE ailesinde henüz koşturmadığımız modellerin ve yönlerin testi.

  kontrol : BILGEM-AI hesabında yeni model var mı bakar (GPU ve token istemez)
  1b      : Bilge-1B-base        -> aynı 25 madde, ceza 1.0 / 1.1 (Mac'te koşar, ücretsiz)
  it      : Bilge-gemma3-27B-it  -> aynı 25 madde, sohbet şablonuyla (4-bit, >= 22 GB GPU)
  tr-en   : Bilge-gemma3-27b-translate, Türkçe -> İngilizce 12 cümle (4-bit, >= 22 GB GPU)

2026-12-27 itibarıyla Bilge-1B-base ve Bilge-gemma3-27B-it sitede tanıtılıyor ama
indirilemiyor ("Takipte kalın"). Kesin depo adı bilinmediği için ad, hesabın model
listesinden bulunur; gerekirse --model-id ile elle verilir.

Sorular, örnek yönergeler ve puanlayıcı run_cloud_bilge_pipeline.py'den alınır;
sonuçlar Bilge-9B-base ve Qwen3-8B-Base koşularıyla (stage2_base_eval.json) aynı ölçektedir.

  python3 scripts/run_bilge_eksikler.py kontrol
  python3 scripts/run_bilge_eksikler.py 1b
  python3 scripts/run_bilge_eksikler.py 1b --model-id Qwen/Qwen3-1.7B-Base   # kıyas
  python3 scripts/run_bilge_eksikler.py it
  python3 scripts/run_bilge_eksikler.py tr-en
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("CLOUD_OUT_DIR", ROOT / "results" / "eksikler"))
os.environ["CLOUD_OUT_DIR"] = str(OUT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cloud_bilge_pipeline as P  # noqa: E402

BILINEN = {
    "BILGEM-AI/Bilge-9B-base",
    "BILGEM-AI/Bilge-embedding-1B",
    "BILGEM-AI/Bilge-gemma3-27b-translate",
}
DESEN = {"1b": r"bilge-1b(-base)?$", "it": r"bilge-gemma3-27b-it$"}

# (kimlik, Türkçe cümle, İngilizce çıktıda bulunması gereken öğeler; her grupta biri yeterli)
TR_EN = [
    ("te_01", "Erişkinde açlık plazma glukozunun 126 mg/dL ve üzerinde olması diyabet lehinedir.", [["126"], ["mg/dl"], ["fasting"], ["diabetes"]]),
    ("te_02", "Serum potasyumu 3,3 mEq/L'nin altındaysa insülin infüzyonu başlatılmamalıdır.", [["3.3"], ["meq/l"], ["not", "withheld", "avoid"], ["insulin"]]),
    ("te_03", "Hastanın penisilin alerjisi olduğu için seftriakson yerine levofloksasin 750 mg verildi.", [["penicillin"], ["ceftriaxone"], ["levofloxacin"], ["750"]]),
    ("te_04", "Anafilakside hayat kurtarıcı ilk tedavi kas içine uygulanan adrenalindir.", [["life-saving", "lifesaving", "life saving"], ["intramuscular"], ["adrenaline", "epinephrine"], ["anaphylaxis"]]),
    ("te_05", "Gebelikte ACE inhibitörleri kontrendikedir.", [["ace inhibitor"], ["contraindicated"], ["pregnan"]]),
    ("te_06", "INR 4,8 bulundu, aktif kanama saptanmadı; varfarin dozu atlandı.", [["4.8"], ["inr"], ["no active", "without active", "not detected"], ["warfarin"]]),
    ("te_07", "Ağrı sol kola yayılıyor, nefes darlığı eşlik etmiyor.", [["left arm"], ["dyspn", "shortness of breath"], ["no ", "not ", "without"]]),
    ("te_08", "Çocuğa 50 mg/kg/gün amoksisilin iki eşit dozda başlandı.", [["50"], ["mg/kg"], ["amoxicillin"], ["two"]]),
    ("te_09", "Kontrastsız beyin BT'de kanama izlenmedi.", [["non-contrast", "noncontrast", "unenhanced", "without contrast"], ["ct scan", "brain ct", "head ct", "cranial ct", "ct of", "tomography"], ["hemorrhage", "haemorrhage", "bleeding"], ["no ", "not "]]),
    ("te_10", "Kreatinin 48 saat içinde 0,9'dan 1,4 mg/dL'ye yükseldi.", [["48"], ["0.9"], ["1.4"], ["creatinine"]]),
    ("te_11", "Hasta 20 yıl boyunca günde 1,5 paket sigara içmiş, 5 yıldır içmiyor.", [["20"], ["1.5", "one and a half"], ["5", "five"], ["pack"]]),
    ("te_12", "Metformin 1000 mg günde iki kez devam edilecek, 3 ay sonra HbA1c bakılacak.", [["metformin"], ["1000", "1,000"], ["twice", "two times"], ["3 month", "three month"], ["hba1c"]]),
]


def hesap_modelleri() -> list[str]:
    with urllib.request.urlopen("https://huggingface.co/api/models?author=BILGEM-AI&limit=100", timeout=30) as r:
        return sorted(m["id"] for m in json.load(r))


def model_bul(is_adi: str) -> str | None:
    return next((m for m in hesap_modelleri() if re.search(DESEN[is_adi], m, re.I)), None)


def kontrol() -> None:
    hepsi = hesap_modelleri()
    for m in hepsi:
        print(("koşuldu   " if m in BILINEN else "YENİ      ") + m)
    for ad, etiket in (("1b", "Bilge-1B-base"), ("it", "Bilge-gemma3-27B-it")):
        if not any(re.search(DESEN[ad], m, re.I) for m in hepsi):
            print(f"bekliyor  {etiket} (henüz yayımlanmamış)")


def yukle(model_id: str, dort_bit: bool):
    P._import_ml_deps()
    P._ensure_out_dirs()
    torch = P.torch
    token = os.environ.get("HF_TOKEN")
    if dort_bit:
        gpu = P.detect_gpu()
        if gpu["vram_gb"] < 22.0:
            sys.exit(f"27B 4-bit için en az 22 GB GPU gerekir; burada: {gpu['name']} {gpu['vram_gb']} GB")
        P.ensure_packages(["bitsandbytes", "accelerate"])
        dtype = torch.bfloat16 if gpu["native_bf16"] else torch.float16
        model, tok, _ = P.load_causal_4bit(model_id, token, dtype)
        return model, tok, {"gpu": gpu, "hassasiyet": "4bit-nf4"}
    cihaz = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32 if cihaz == "cpu" else torch.float16
    tok = P.AutoTokenizer.from_pretrained(model_id, token=token)
    model = P.AutoModelForCausalLM.from_pretrained(model_id, token=token, dtype=dtype).to(cihaz)
    P.log(f"[yüklendi] {model_id} | {cihaz} | {dtype}")
    return model, tok, {"gpu": {"name": cihaz}, "hassasiyet": str(dtype)}


def bitis_kimlikleri(model, tok) -> list[int]:
    e = model.generation_config.eos_token_id
    e = [] if e is None else [e] if isinstance(e, int) else list(e)
    return sorted({*e, *([tok.eos_token_id] if tok.eos_token_id is not None else [])})


def sohbet_metni(tok, icerik: str) -> str:
    kw = {"tokenize": False, "add_generation_prompt": True}
    metin = tok.apply_chat_template([{"role": "user", "content": icerik}], **kw)
    # Tokenizer başlangıç belirtecini kendisi ekler; şablondaki ikinciyi at.
    return metin.removeprefix(tok.bos_token) if tok.bos_token else metin


def kaydet(ad: str, model_id: str, ortam: dict, sonuc: dict) -> None:
    yol = OUT / f"{ad}_{model_id.split('/')[-1]}.json"
    P.write_json_atomic(yol, {"model_id": model_id, "tarih": time.strftime("%F %T"), **ortam, **sonuc}, mirror=False)
    print(f"\nKaydedildi: {yol}")


def ozet(ad: str, s: dict) -> None:
    print(f"{ad:>8} | JSON {s['json_valid_count']}/3 | etiket {s['deid_expected_tag_recall']:.2f} | "
          f"hesap {s['math4_num_exact'] + s['unseen_math8_num_exact']}/12")


def kos_1b(model_id: str) -> None:
    model, tok, ortam = yukle(model_id, dort_bit=False)
    etiket = model_id.split("/")[-1]
    onbellek = P.JsonlResumeCache(P.CACHE_DIR / f"1b_{etiket}.jsonl", key_field="id")
    s = P.run_stage2_for_model(model, tok, etiket, 1, onbellek)
    kaydet("1b", model_id, ortam, s)
    for k, v in s.items():
        ozet(k, v)


def kos_it(model_id: str, dort_bit: bool) -> None:
    model, tok, ortam = yukle(model_id, dort_bit)
    maddeler = P.CLINICAL_SAMPLES + P.CLINICAL_MATH_4 + P.UNSEEN_MATH_8
    istemler = [sohbet_metni(tok, P.build_base_prompt(m)) for m in maddeler]
    s = {}
    for rp in (1.0, 1.1):
        g = P.batched_generate(model, tok, istemler, batch_size=1, max_new_tokens=400, repetition_penalty=rp,
                               eos_token_id=bitis_kimlikleri(model, tok), stop_at_im_end=True, progress_label=f"it rp={rp}")
        s[f"rp_{rp}"] = P.score_eval_records(maddeler, [t for t, _ in g], [h for _, h in g])
    kaydet("it", model_id, ortam, s)
    for k, v in s.items():
        ozet(k, v)


def eksik_ogeler(ceviri: str, gruplar: list[list[str]]) -> list[str]:
    # Sayılar bütün olarak aranır: "5", "1.5" ya da "50" içinde sayılmaz.
    d = ceviri.casefold() + " "

    def var(a: str) -> bool:
        return bool(re.search(rf"(?<![\d.,]){re.escape(a)}(?![\d]|[.,]\d)", d)) if a[0].isdigit() else a in d

    return ["/".join(g) for g in gruplar if not any(var(a) for a in g)]


def kos_tr_en(model_id: str, dort_bit: bool) -> None:
    model, tok, ortam = yukle(model_id, dort_bit)
    istemler = [sohbet_metni(tok, "Translate the following segment into English, without additional explanation.\n\n" + tr)
                for _, tr, _ in TR_EN]
    g = P.batched_generate(model, tok, istemler, batch_size=1, max_new_tokens=200,
                           eos_token_id=bitis_kimlikleri(model, tok), stop_at_im_end=True, progress_label="tr-en")
    satirlar = [{"id": i, "tr": tr, "en": en, "eksik": eksik_ogeler(en, gr), "toplam": len(gr)}
                for (i, tr, gr), (en, _) in zip(TR_EN, g)]
    toplam = sum(r["toplam"] for r in satirlar)
    korunan = toplam - sum(len(r["eksik"]) for r in satirlar)
    kaydet("tr-en", model_id, ortam, {"korunan_oge": korunan, "toplam_oge": toplam, "kayitlar": satirlar})
    for r in satirlar:
        print(f"{r['id']} {'tamam' if not r['eksik'] else 'EKSİK ' + str(r['eksik'])} | {r['en']}")
    print(f"Korunan öğe: {korunan}/{toplam}. Eksik görünenleri gözle kontrol et; eş anlamlı olabilir.")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("is_adi", choices=["kontrol", "1b", "it", "tr-en"])
    a.add_argument("--model-id")
    a.add_argument("--tam", action="store_true", help="4-bit yerine tam ağırlık (küçük modelle deneme için)")
    n = a.parse_args()
    if n.is_adi == "kontrol":
        return kontrol()
    mid = n.model_id or ("BILGEM-AI/Bilge-gemma3-27b-translate" if n.is_adi == "tr-en" else model_bul(n.is_adi))
    if not mid:
        sys.exit("Bu model henüz yayımlanmamış. 'kontrol' ile bak; adı farklıysa --model-id ver.")
    if n.is_adi == "1b":
        kos_1b(mid)
    elif n.is_adi == "it":
        kos_it(mid, not n.tam)
    else:
        kos_tr_en(mid, not n.tam)


if __name__ == "__main__":
    main()
