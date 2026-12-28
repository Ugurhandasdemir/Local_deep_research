"""index_document_for_all_scenarios hata davranışı (Y-46). Çalıştır:  python3 tests/test_vector_indexes.py

Gerçek model ya da veritabanı kullanmaz; gömme ve yazma sahte işlevlerle değiştirilir.
"""
import os
import sys
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vector_indexes  # noqa: E402

METIN = "Deneme cümlesi. " * 40


@contextmanager
def sahte_ortam(hedefler, bozuk_modeller, denemeler):
    """Sahte işlevleri takar, test bitince gerçeklerini geri koyar."""
    adlar = ("scenario_targets", "_encode", "index_document_for_config")
    asillar = {ad: getattr(vector_indexes, ad) for ad in adlar}

    def sahte_encode(model_key, chunks):
        denemeler.append(model_key)
        if model_key in bozuk_modeller:
            raise OSError("model bulunamadı")
        return [[0.0] for _ in chunks]

    vector_indexes.scenario_targets = lambda: hedefler
    vector_indexes._encode = sahte_encode
    vector_indexes.index_document_for_config = lambda filename, chunks, emb, cfg: len(chunks)
    try:
        yield
    finally:
        for ad, islev in asillar.items():
            setattr(vector_indexes, ad, islev)


HEDEFLER = [
    {"scenario": "a", "db": "chromadb", "embedding": "bozuk"},
    {"scenario": "b", "db": "milvus", "embedding": "bozuk"},
    {"scenario": "c", "db": "chromadb", "embedding": "saglam"},
]


def test_bozuk_model_digerlerini_durdurmaz():
    denemeler = []
    with sahte_ortam(HEDEFLER, {"bozuk"}, denemeler):
        sonuc = vector_indexes.index_document_for_all_scenarios("x.pdf", METIN)

    assert [r["status"] for r in sonuc] == ["error", "error", "success"], sonuc
    assert sonuc[0]["message"] == sonuc[1]["message"] == "model bulunamadı", sonuc
    assert denemeler == ["bozuk", "saglam"], denemeler  # bozuk model bir kez denenir


def test_butun_modeller_bozuksa_hata_firlar():
    with sahte_ortam(HEDEFLER, {"bozuk", "saglam"}, []):
        try:
            vector_indexes.index_document_for_all_scenarios("x.pdf", METIN)
        except OSError:
            return
    raise AssertionError("hiçbir model çalışmadı ama hata fırlamadı")


if __name__ == "__main__":
    test_bozuk_model_digerlerini_durdurmaz()
    test_butun_modeller_bozuksa_hata_firlar()
    print("tamam")
