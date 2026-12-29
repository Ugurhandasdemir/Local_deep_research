"""Yükleme uçlarının indeksleme sonucunu doğru bildirmesi (Y-49).

Gerçek model ya da veritabanı kullanmaz; gömme ve indekse yazma sahte işlevlerle değiştirilir.
"""
import asyncio
import types

import pytest

import main
import vector_indexes

UZUN_METIN = "Deneme cümlesi. " * 40
KISA_METIN = "Kısa metin."


@pytest.fixture
def yukle(monkeypatch, tmp_path):
    """yukle(uc, metin, calisan_dbler) ilgili ucu çağırır, yanıtını döner."""
    monkeypatch.setattr(main, "PDF_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(main, "save_pdf_to_db", lambda ad, icerik: None)
    monkeypatch.setattr(vector_indexes, "_encode", lambda model, parcalar: [[0.0]] * len(parcalar))

    def _yukle(uc, metin, calisan_dbler):
        def sahte_yazma(dosya, parcalar, gommeler, hedef):
            if hedef["db"] not in calisan_dbler:
                raise ConnectionError("veritabanı kapalı")
            return len(parcalar)

        monkeypatch.setattr(vector_indexes, "index_document_for_config", sahte_yazma)
        if uc == "ingest":
            istek = main.PDFMetniVerisi(pdf_metni=metin, pdf_adi="x.pdf")
            return asyncio.run(main.ingestPdf(istek))

        cozulen = types.SimpleNamespace(full_text=metin, page_count=1, extracted_page_count=1)
        monkeypatch.setattr(main, "extract_pdf_text", lambda icerik: cozulen)
        return main._store_and_index_pdf("x.pdf", b"%PDF")

    return _yukle


@pytest.mark.parametrize("uc", ["ingest", "upload"])
def test_hicbir_indekse_yazilamazsa_hata_doner(yukle, uc):
    yanit = yukle(uc, UZUN_METIN, calisan_dbler=set())

    assert yanit["status"] == "error"
    assert "başarıyla" not in yanit["message"]
    assert "0/3" in yanit["message"]
    assert yanit["chunks_added"] == 0
    # Neden başarısız olduğu yanıtta kalmalı
    assert [r["message"] for r in yanit["index_results"]] == ["veritabanı kapalı"] * 3


@pytest.mark.parametrize("uc", ["ingest", "upload"])
def test_parca_uretilemezse_hata_doner(yukle, uc):
    yanit = yukle(uc, KISA_METIN, calisan_dbler={"chromadb", "milvus", "weaviate"})

    assert yanit["status"] == "error"
    assert "başarıyla" not in yanit["message"]
    assert yanit["chunks_added"] == 0


@pytest.mark.parametrize("uc", ["ingest", "upload"])
def test_kismi_basari_kac_indeks_oldugunu_soyler(yukle, uc):
    yanit = yukle(uc, UZUN_METIN, calisan_dbler={"chromadb"})

    assert yanit["status"] == "success"
    assert "1/3" in yanit["message"]
    assert yanit["chunks_added"] > 0


def test_bos_sonuc_listesi_basari_sayilmaz():
    durum, _ = main.pdf_index_outcome("x.pdf", [])
    assert durum == "error"
