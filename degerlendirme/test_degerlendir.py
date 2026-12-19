"""degerlendir.py için kontrol (Y-55, adım 4). Çalıştır:  python3 degerlendirme/test_degerlendir.py

Gerçek model indirilmez: model_yukle, sahte bir nesneyle değiştirilir. Beklenen sayılar elle hesaplanmıştır.
Hem pytest hem doğrudan çalıştırma için yalnız standart kütüphane kullanılır (monkeypatch yerine elle yama).
"""
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import degerlendir as d  # noqa: E402

# nDCG@10 hesapları (log2 tabanlı ideal): 1 / log2(3) = 0.6309298, ideal(2 doğru) = 1.6309298
# Sorgu A: doğrular D1, D2; sıra D1, x, D2  -> dcg = 1 + 1/log2(4) = 1.5 -> ndcg = 0.9197208, recall@100 = 1
# Sorgu B: doğru D3, D9; sıra x, D3          -> dcg = 0.6309298 -> ndcg = 0.3868528, recall@100 = 1/2
A_NDCG = 0.9197208
B_NDCG = 0.3868528


def yakin(a, b, tol=5e-6):
    return math.isclose(a, b, abs_tol=tol)


def hata_bekle(tip, fn, *args):
    """fn(*args) verilen tipte hata fırlatmazsa test başarısız olur (pytest.raises yerine, iki runner için de)."""
    try:
        fn(*args)
    except tip:
        return
    raise AssertionError(f"{fn.__name__}: {tip.__name__} beklenirdi")


# Sahte BEIR seti: 4 doküman, 2 sorgu. Metinler doğrudan vektöre eşlenir (önek sonrası).
VEKTORLER = {
    "sorgu bir": [1.0, 0.0],
    "sorgu iki": [0.0, 1.0],
    "dok bir": [1.0, 0.0],   # sorgu 1 ile skor 1.0
    "dok iki": [0.6, 0.8],   # sorgu 1: 0.6, sorgu 2: 0.8
    "dok uc": [0.0, 1.0],    # sorgu 2 ile skor 1.0
    "dok dort": [0.8, 0.6],  # sorgu 1: 0.8, sorgu 2: 0.6
}


class SahteModel:
    """SentenceTransformer gibi davranır: encode() ve max_seq_length. Gelen metinleri kaydeder."""

    max_seq_length = 8192

    def __init__(self):
        self.cagrilar = []  # her encode çağrısının metin listesi (sırayla)

    def encode(self, metinler, batch_size, normalize_embeddings, convert_to_numpy, show_progress_bar):
        self.cagrilar.append(list(metinler))
        # ": " ile ayrılmış önek ("query: ", "passage: ") atılıp kalan metin sözlükten alınır.
        vek = np.array([VEKTORLER[m.split(": ", 1)[1]] for m in metinler], dtype=np.float32)
        if normalize_embeddings:
            vek = vek / np.linalg.norm(vek, axis=1, keepdims=True)
        return vek


def kucuk_beir(klasor):
    """Geçici klasöre küçük BEIR seti yazar: corpus.jsonl, queries.jsonl, qrels/test.tsv."""
    klasor = Path(klasor)
    (klasor / "qrels").mkdir(parents=True)
    corpus = [
        {"_id": "D1", "title": "", "text": "dok bir"},
        {"_id": "D2", "title": "", "text": "dok iki"},
        {"_id": "D3", "title": "", "text": "dok uc"},
        {"_id": "D4", "title": "", "text": "dok dort"},
    ]
    sorgular = [
        {"_id": "q1", "text": "sorgu bir"},
        {"_id": "q2", "text": "sorgu iki"},
    ]
    with open(klasor / "corpus.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(o, ensure_ascii=False) for o in corpus) + "\n")
    with open(klasor / "queries.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(o, ensure_ascii=False) for o in sorgular) + "\n")
    with open(klasor / "qrels" / "test.tsv", "w", encoding="utf-8") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        f.write("q1\tD1\t1\nq1\tD2\t1\nq2\tD3\t1\n")
    return klasor


def test_ortalama_iki_sorgu_elle_hesap():
    siralamalar = {"A": ["D1", "x", "D2"], "B": ["x", "D3"]}
    qrels = {"A": {"D1", "D2"}, "B": {"D3", "D9"}}
    ndcg10, recall100, olculen, atlanan = d.ortalama_metrikler(siralamalar, qrels)
    assert olculen == 2 and atlanan == 0
    assert yakin(ndcg10, (A_NDCG + B_NDCG) / 2)  # 0.6532868
    assert yakin(recall100, (1.0 + 0.5) / 2)     # 0.75


def test_bos_dogrulu_sorgu_atlanir_ve_sayilir():
    siralamalar = {"A": ["D1", "x", "D2"], "B": ["x", "D3"]}
    qrels = {"A": {"D1", "D2"}, "B": set()}
    ndcg10, recall100, olculen, atlanan = d.ortalama_metrikler(siralamalar, qrels)
    assert olculen == 1 and atlanan == 1
    # B paydaya girmez: ortalama yalnız A'nın değeridir (sıfır olarak sayılsaydı 0.4599 çıkardı).
    assert yakin(ndcg10, A_NDCG)
    assert yakin(recall100, 1.0)


def test_hepsi_bos_ise_hata_verir():
    # Sıfıra bölme olmamalı: anlaşılır ValueError beklenir.
    hata_bekle(ValueError, d.ortalama_metrikler, {"A": ["x"], "B": ["y"]}, {"A": set(), "B": set()})


def test_qrels_da_var_siralamada_yoksa_hata_verir():
    # q2 doğru kümesiyle geliyor ama sıralamada yok: sessizce atlamak sonucu bozar.
    hata_bekle(ValueError, d.ortalama_metrikler, {"A": ["D1"]}, {"A": {"D1"}, "B": {"D3"}})


def test_tarif_surumu_okunur():
    with tempfile.TemporaryDirectory() as tmp:
        yol = Path(tmp) / "tarif.md"
        yol.write_text("# Veri tarifi (sürüm 3, 2026-12-01)\n\nGövde sürüm 9 diye geçiyor.\n", encoding="utf-8")
        assert d.tarif_surumu_oku(yol) == "3"


def test_tarif_surumu_yoksa_bilinmiyor():
    with tempfile.TemporaryDirectory() as tmp:
        yol = Path(tmp) / "tarif.md"
        yol.write_text("# Başka bir başlık\n\nSürüm yok.\n", encoding="utf-8")
        assert d.tarif_surumu_oku(yol) == "bilinmiyor"
        assert d.tarif_surumu_oku(Path(tmp) / "yok.md") == "bilinmiyor"


def test_metin_olmayan_model_yuklemeden_hata_verir():
    # jina "task" yöntemi: NotImplementedError, model yüklenmeden önce. Yükleyici çağrılırsa test düşer.
    eski = d.model_yukle

    def yuklenmemeli(model_adi, cihaz):
        raise AssertionError("model yüklenmemeliydi")

    d.model_yukle = yuklenmemeli
    try:
        with tempfile.TemporaryDirectory() as tmp:
            klasor = kucuk_beir(Path(tmp) / "set")
            hata_bekle(NotImplementedError, d.degerlendir, "jinaai/jina-embeddings-v3", klasor)
    finally:
        d.model_yukle = eski


def test_uctan_uca_sahte_model():
    eski = d.model_yukle
    sahte = SahteModel()
    d.model_yukle = lambda model_adi, cihaz: sahte
    try:
        with tempfile.TemporaryDirectory() as tmp:
            klasor = kucuk_beir(Path(tmp) / "set")
            satir = d.degerlendir("intfloat/multilingual-e5-base", klasor, bolum="test", batch=8, maks_token=256)
    finally:
        d.model_yukle = eski

    gerekli = {
        "tarif_surumu", "set", "bolum", "qrels", "model", "model_revision", "seed", "donanim",
        "kutuphaneler", "maks_token", "sorgu_sayisi", "atlanan_sorgu", "ndcg@10", "recall@100",
        "sure_sn", "zaman",
    }
    assert gerekli <= set(satir), f"eksik alanlar: {gerekli - set(satir)}"
    assert satir["set"] == "set" and satir["bolum"] == "test"
    assert satir["seed"] == 42 and satir["maks_token"] == 256
    assert satir["sorgu_sayisi"] == 2 and satir["atlanan_sorgu"] == 0
    # Elle hesap: q1 nDCG = 0.9197208 (D1 1., D2 3. sırada), q2 nDCG = 1.0 (D3 1. sırada); ortalama 0.95986.
    assert yakin(satir["ndcg@10"], 0.95986, tol=1e-5)
    assert yakin(satir["recall@100"], 1.0)
    # Önekler: doküman çağrısı "passage: ", sorgu çağrısı "query: " ile gitmeli (kodla sırası: doküman, sorgu).
    dok_cagrisi, sorgu_cagrisi = sahte.cagrilar
    assert all(m.startswith("passage: ") for m in dok_cagrisi)
    assert all(m.startswith("query: ") for m in sorgu_cagrisi)
    assert sahte.max_seq_length == 256


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in sorted(globals().items()) if ad.startswith("test_")]
    basarisiz = 0
    for ad, f in testler:
        try:
            f()
            print(f"  ok     {ad}")
        except Exception as e:  # noqa: BLE001
            basarisiz += 1
            print(f"  HATA   {ad}: {type(e).__name__}: {e}")
    print(f"{len(testler) - basarisiz}/{len(testler)} geçti")
    sys.exit(1 if basarisiz else 0)
