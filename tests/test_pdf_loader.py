import base64
import io

import pytest
from PyPDF2 import PdfWriter

from backend.ingestion import pdf_loader
from backend.ingestion.pdf_loader import (
    PdfValidationError,
    decode_pdf_base64,
    extract_pdf_text,
)


class FakePage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class FakePdfReader:
    def __init__(self, _stream):
        self.pages = [
            FakePage("Birinci sayfa"),
            FakePage(None),
            FakePage("   "),
            FakePage("Dorduncu sayfa"),
        ]


def test_decode_pdf_base64_valid():
    raw = b"%PDF-1.4 test"  # Örnek bayt dizisi
    text = base64.b64encode(raw).decode(
        "ascii"
    )  # Örnek bayt dizisini base64 metnine çevir.

    assert decode_pdf_base64(text) == raw


def test_decode_pdf_base64_empty_raises():

    with pytest.raises(PdfValidationError):
        decode_pdf_base64("")

    with pytest.raises(PdfValidationError):
        decode_pdf_base64("   ")


def test_decode_pdf_base64_invalid_chars_raises():
    with pytest.raises(PdfValidationError):
        decode_pdf_base64(pdf_base64="!!!bozuk-base64!!!")


def test_extract_pdf_text_empty_bytes_raises():
    with pytest.raises(PdfValidationError):
        extract_pdf_text(pdf_bytes=b"")


def test_extract_pdf_text_invalid_pdf_raises():
    with pytest.raises(PdfValidationError):
        extract_pdf_text(pdf_bytes=b"PDF olmayan ham bayt")


def test_extract_pdf_text_blank_pdf_raises():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    with pytest.raises(PdfValidationError):
        extract_pdf_text(pdf_bytes=buf.getvalue())


def test_extract_pdf_text_skips_empty_pages(monkeypatch):
    monkeypatch.setattr(pdf_loader, "PdfReader", FakePdfReader)
    parsed = extract_pdf_text(b"%PDF-fake")
    assert parsed.page_count == 4
    assert parsed.extracted_page_count == 2
    assert "Birinci sayfa\n---PAGE 1---" in parsed.full_text
    assert "---PAGE 2---" not in parsed.full_text
    assert "---PAGE 3---" not in parsed.full_text
    assert "Dorduncu sayfa\n---PAGE 4---" in parsed.full_text