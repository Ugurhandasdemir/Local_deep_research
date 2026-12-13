"""PDF doğrulama ve metin çıkarma modülü (Y-45, Y-50).

API katmanından gelen veriyi diske ve veritabanına yazmadan önce RAM'de doğrular.
"""

import base64
import binascii
import io
from dataclasses import dataclass

from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError


# Bozuk Base64, PDF veya metinsiz PDF durumlarını tek bir özel hata (custom exception) altında toplar.
class PdfValidationError(ValueError):
    """Geçersiz base64, bozuk PDF veya metinsiz (taranmış) PDF hatası."""


# Değiştirilemez(immutable) olduğunu belirtir
@dataclass(frozen=True)
class ParsedPDF:
    full_text: str
    page_count: int
    extracted_page_count: int


def decode_pdf_base64(pdf_base64: str) -> bytes:
    """Base64 metnini sıkı doğrulama ile ham PDF baytlarına çevirir."""
    cleaned_text = (pdf_base64 or "").strip()

    # text boşsa boş pdf almadan durdur.
    if not cleaned_text:
        raise PdfValidationError("PDF base64 boş olamaz.")

    try:
        # Y-50: validate=True bozuk karakterlerin sessizce atılmasını engeller.
        pdf_bytes = base64.b64decode(cleaned_text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise PdfValidationError(f"Geçersiz base64 verisi: {exc}") from exc

    if not pdf_bytes:
        raise PdfValidationError("Base64 içeriği boş dosya üretti.")

    return pdf_bytes


def extract_pdf_text(pdf_bytes: bytes) -> ParsedPDF:
    """Ham PDF baytlarını bellekte doğrular ve metinli sayfaları çıkarır."""
    page_count = 0
    extracted_pages: list[str] = []

    if not pdf_bytes:
        raise PdfValidationError("PDF içeriği boş olamaz.")

    try:
        # Y-50: Diske yazmadan önce bellek içinde (BytesIO) geçerli PDF kontrolü.
        pdf_stream = io.BytesIO(pdf_bytes)
        reader = PdfReader(pdf_stream)
        page_count = len(reader.pages)
    except (PdfReadError, ValueError, OSError) as exc:
        raise PdfValidationError(f"Geçersiz değer: {exc}") from exc

    for page_num, page in enumerate(reader.pages, 1):
        try:
            raw_text = (page.extract_text() or "").strip()
        except Exception as page_error:# noqa: BLE001 -> Extensiondaki sarı çizgi giderilmesi için eklendi
            print(f"  ! Sayfa {page_num} çıkartılamadı: {page_error}", flush=True)
            continue

        # Y-45: Boş sayfaya ---PAGE n--- eklemeden atla (taranmış PDF tuzağı).
        if not raw_text:
            continue

        extracted_pages.append(f"{raw_text}\n---PAGE {page_num}---")

    if not extracted_pages:
        raise PdfValidationError("PDF'teki sayfalar boş veya resimlerden oluşuyor.")

    full_text = "\n".join(extracted_pages) + "\n"

    return ParsedPDF(
        full_text=full_text,
        extracted_page_count=len(extracted_pages),
        page_count=page_count,
    )
