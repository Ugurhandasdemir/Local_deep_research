"""compute_quality_metrics tekrar eden kimlik davranışı (Y-47). Çalıştır:  python3 tests/test_metrik_tekrar.py"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark import compute_quality_metrics  # noqa: E402


def test_tekrar_eden_kimlik_bir_kez_sayilir():
    m = compute_quality_metrics([[5, 5, 5, 7, 9]], [[5, 7]], ks=(3,))
    assert m["recall@3"] == 1.0, m
    assert m["ndcg@3"] == 1.0, m


def test_tekrar_ilgili_belgeyi_geriye_itmez():
    m = compute_quality_metrics([[9, 9, 5]], [[5]], ks=(10,))
    assert m["mrr@10"] == 0.5, m
    assert math.isclose(m["ndcg@10"], 1 / math.log2(3)), m


if __name__ == "__main__":
    test_tekrar_eden_kimlik_bir_kez_sayilir()
    test_tekrar_ilgili_belgeyi_geriye_itmez()
    print("tamam")
