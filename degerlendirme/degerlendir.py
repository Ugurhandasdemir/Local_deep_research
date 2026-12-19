#!/usr/bin/env python3
"""Ortak değerlendirme betiği: tek komutla bir model + bir set -> bir sonuç satırı (Y-55, ADIM 4).

Hedef kullanım:
    python3 degerlendirme/degerlendir.py --model intfloat/multilingual-e5-base --set scifact --bolum test
    python3 degerlendirme/degerlendir.py --model ... --set scifact --qrels data/raw/scifact_temiz/test_temiz.tsv

Akış (her adım ilgili dosyada):
    beir_yukle.yukle -> onekler.onek_al -> kodla_ara.kodla (dokümanlar, sorgular) -> kodla_ara.ara
    -> metrikler.ndcg_at_k / recall_at_k (her sorgu için, sonra ortalama) -> sonuc_satiri

Şu an yalnız "metin" önekli modeller (E5, BGE-M3, Qwen3 gibi) destekleniyor. Jina (task) ve
Gemma (model) yolları ayrı destek ister; sessizce yanlış sonuç üretmesin diye hata verilir.
"""
import argparse
import importlib.metadata
import json
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from beir_yukle import yukle
from kodla_ara import SEED, ara, dokuman_metni, kodla
from metrikler import ndcg_at_k, recall_at_k
from onekler import onek_al, yukle_ayarlari

# Tarif dosyası repo kökündeki data/ altında. Yolu dosyaya göre kurarız ki çalışma dizini önemli olmasın.
TARIF_YOLU = Path(__file__).resolve().parent.parent / "data" / "VERI-TARIFI.md"

# Kütüphane sürümleri için PyPI dağıtım adları (import adı değil, paket adı).
KUTUPHANELER = ["sentence-transformers", "torch", "numpy", "transformers"]


def tarif_surumu_oku(yol=TARIF_YOLU):
    """-> str: tarif dosyasının ilk satırındaki sürüm numarası ("1", "3" ...); bulunamazsa "bilinmiyor".

    Neden yalnız ilk satır: tarif başlığı "# Veri tarifi (sürüm N, tarih)" biçimindedir. Her sonuç
    hangi tarif sürümüyle alındığını yazmalı (tarif §2 madde 6).
    """
    try:
        with open(yol, encoding="utf-8") as f:
            ilk_satir = f.readline()
    except FileNotFoundError:
        return "bilinmiyor"
    eslesme = re.search(r"sürüm (\d+)", ilk_satir)
    return eslesme.group(1) if eslesme else "bilinmiyor"


def ortalama_metrikler(siralamalar, qrels):
    """-> (ndcg10, recall100, olculen, atlanan): sorgu başına metrik, sonra ortalama.

    siralamalar: qid -> en benzerden başlayan doküman id listesi.
    qrels: qid -> doğru doküman id kümesi.

    Doğru kümesi boş olan sorgu atlanır ve sayılır. Neden: nDCG ve Recall orada tanımsız (0'a bölme),
    sıfır yazmak ortalamayı sessizce düşürür. Tarif: "paydada kim var" sorusu açıkça raporlanır.
    """
    eksik = [q for q in qrels if q not in siralamalar]
    if eksik:
        raise ValueError(
            f"qrels'te olup sıralamada olmayan {len(eksik)} sorgu var, örn. {eksik[:3]}"
        )

    ndcg_toplam = 0.0
    recall_toplam = 0.0
    olculen = 0
    atlanan = 0
    for qid in sorted(qrels):  # sıralı gezmek sonucu her çalıştırmada aynı kılar
        dogrular = qrels[qid]
        if not dogrular:
            atlanan += 1
            continue
        ndcg_toplam += ndcg_at_k(siralamalar[qid], dogrular, 10)
        recall_toplam += recall_at_k(siralamalar[qid], dogrular, 100)
        olculen += 1

    # Hiç ölçülebilir sorgu yoksa ortalama tanımsız. Sıfıra bölmek yerine anlaşılır hata veriyoruz.
    if olculen == 0:
        raise ValueError("hiç ölçülebilir sorgu yok (tüm sorguların doğru kümesi boş)")
    return ndcg_toplam / olculen, recall_toplam / olculen, olculen, atlanan


def kutuphane_surumleri():
    """-> dict: paket adı -> sürüm. Kurulu değilse None (hata fırlatmaz)."""
    surumler = {}
    for paket in KUTUPHANELER:
        try:
            surumler[paket] = importlib.metadata.version(paket)
        except importlib.metadata.PackageNotFoundError:
            surumler[paket] = None
    return surumler


def _torch_cihazi():
    """-> str: CUDA varsa GPU adı, yoksa "cpu". torch hiç kurulu değilse None."""
    # torch'u fonksiyon içinde alıyoruz: modül torch olmadan da açılabilsin (testler, hafif ortam).
    try:
        import torch
    except ImportError:
        return None
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def _tohumla():
    """random, numpy ve torch tohumlarını SEED'e çeker. Aynı girdi, aynı sonuç için."""
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def model_revizyonu(model):
    """-> str | None: modelin HF revision (commit hash) bilgisi. Bulunamazsa None, hata fırlatmaz.

    Önce modelin yüklendiği snapshot hash'i (transformers config'indeki _commit_hash) alınır.
    model_card_data.base_model_revision yalnız yedek: ince ayarlı modelde o, TEMEL modelin sürümüdür.
    Sonuç satırı bu bilgi olmadan da yazılmalı.
    """
    try:
        rev = model[0].auto_model.config._commit_hash
        if rev:
            return rev
    except Exception:  # noqa: BLE001  (model yapısı farklıysa sessizce geç)
        pass
    try:
        return model.model_card_data.base_model_revision
    except Exception:  # noqa: BLE001
        return None


def sonuc_satiri(*, set_adi, bolum, qrels_yolu, model_adi, model_revizyonu_degeri,
                 maks_token, ndcg10, recall100, sorgu_sayisi, atlanan_sorgu, sure_sn):
    """-> dict: tek sonuç satırı (tarif §2 madde 6'daki alanlar).

    Tarif sürümü ve donanım/kütüphane bilgisi burada toplanır: sonuç ne ile, hangi ortamda alındı,
    sonradan doğrulanabilsin diye.
    """
    return {
        "tarif_surumu": tarif_surumu_oku(),
        "set": set_adi,
        "bolum": bolum,
        "qrels": str(qrels_yolu),
        "model": model_adi,
        "model_revision": model_revizyonu_degeri,
        "seed": SEED,
        "donanim": {
            "platform": platform.platform(),
            "islemci": platform.processor(),
            "torch_cihaz": _torch_cihazi(),
        },
        "kutuphaneler": kutuphane_surumleri(),
        "maks_token": maks_token,
        "sorgu_sayisi": sorgu_sayisi,
        "atlanan_sorgu": atlanan_sorgu,
        "ndcg@10": round(ndcg10, 5),
        "recall@100": round(recall100, 5),
        "sure_sn": round(sure_sn, 3),
        # UTC ve ISO 8601: farklı makinelerden gelen satırlar aynı biçimde sıralanabilsin.
        "zaman": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def model_yukle(model_adi, cihaz):
    """Gerçek SentenceTransformer'ı yükler. Testler bu fonksiyonu sahteyle değiştirir.

    Neden ayrı fonksiyon: indirme ve ağır kütüphane burada kalır; metrik ve satır mantığı model
    olmadan sınanabilir. Import burada: sentence_transformers kurulu değilse modül yine açılır.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_adi, device=cihaz, **yukle_ayarlari(model_adi))


def degerlendir(model_adi, set_klasoru, bolum="test", qrels_yolu=None,
                batch=32, maks_token=512, cihaz=None):
    """-> dict: sonuç satırı. Akış: veri -> önek -> kodla -> ara -> metrik -> satır."""
    baslangic = time.perf_counter()
    _tohumla()

    corpus, sorgular, qrels = yukle(set_klasoru, bolum, qrels_yolu)
    yontem, sorgu_onek, dok_onek = onek_al(model_adi)
    # Neden hata: "task" ve "model" yolları önek metniyle çalışmaz. Onları metin önekiyle çalıştırmak
    # modeli yanlış girdiyle ölçer ve sonucu sessizce bozar. Destek gelene kadar durdurulur.
    if yontem != "metin":
        raise NotImplementedError(
            f"{model_adi} için '{yontem}' yöntemi henüz desteklenmiyor. "
            "Jina (task) ve Gemma (model) yolları ayrı destek ister; bu betik şu an yalnız "
            "metin önekli modelleri değerlendirir."
        )
    if not sorgular:
        raise ValueError("değerlendirilecek sorgu yok (qrels boş ya da okunamadı)")

    model = model_yukle(model_adi, cihaz)

    # Sıralama belirleyici olsun diye id'leri sıralıyoruz: dict sırası dosya sırasına bağlıdır.
    dok_idleri = sorted(corpus)
    dok_metinleri = [dokuman_metni(corpus[i]) for i in dok_idleri]
    dok_vek = kodla(model, dok_metinleri, onek=dok_onek, batch=batch, maks_token=maks_token)

    sorgu_idleri = sorted(sorgular)
    sorgu_vek = kodla(
        model, [sorgular[q] for q in sorgu_idleri], onek=sorgu_onek, batch=batch, maks_token=maks_token
    )

    sirali = ara(sorgu_vek, dok_vek, dok_idleri, k=100)
    siralamalar = dict(zip(sorgu_idleri, sirali))

    ndcg10, recall100, olculen, atlanan = ortalama_metrikler(siralamalar, qrels)

    qrels_gercek = qrels_yolu if qrels_yolu is not None else Path(set_klasoru) / "qrels" / f"{bolum}.tsv"
    return sonuc_satiri(
        set_adi=Path(set_klasoru).name,
        bolum=bolum,
        qrels_yolu=qrels_gercek,
        model_adi=model_adi,
        model_revizyonu_degeri=model_revizyonu(model),
        maks_token=maks_token,
        ndcg10=ndcg10,
        recall100=recall100,
        sorgu_sayisi=olculen,
        atlanan_sorgu=atlanan,
        sure_sn=time.perf_counter() - baslangic,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ortak retrieval değerlendirmesi (Y-55).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", dest="set_adi", required=True, help="scifact | nfcorpus | trec-covid")
    ap.add_argument("--bolum", default="test")
    ap.add_argument("--qrels", default=None, help="temiz qrels yolu (Y-54)")
    ap.add_argument("--cikti", default=None, help="sonuç satırını JSON olarak ekle")
    ap.add_argument("--veri-kok", default="data/raw", help="BEIR setlerinin üst klasörü")
    ap.add_argument("--batch", type=int, default=32, help="kodlama grup boyutu")
    ap.add_argument("--maks-token", type=int, default=512, help="doküman kırpma sınırı (tarif: 512)")
    ap.add_argument("--cihaz", default=None, help="cuda | cpu; boş bırakılırsa kütüphane seçer")
    args = ap.parse_args(argv)

    satir = degerlendir(
        args.model,
        Path(args.veri_kok) / args.set_adi,
        bolum=args.bolum,
        qrels_yolu=args.qrels,
        batch=args.batch,
        maks_token=args.maks_token,
        cihaz=args.cihaz,
    )
    print(json.dumps(satir, ensure_ascii=False, indent=2))

    if args.cikti:
        yol = Path(args.cikti)
        # Üst klasör yoksa oluşturulur. "a" (ekle) modu: önceki sonuç satırları silinmez.
        yol.parent.mkdir(parents=True, exist_ok=True)
        with open(yol, "a", encoding="utf-8") as f:
            f.write(json.dumps(satir, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
