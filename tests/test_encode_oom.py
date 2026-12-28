"""encode_with_fallback OOM davranışı (Y-33). Çalıştır:  python3 tests/test_encode_oom.py

GPU ve gerçek model gerekmez; SentenceTransformer sahte sınıfla değiştirilir.
"""
import os
import sys
import types
import weakref

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import benchmark  # noqa: E402


def kos(oom_kosulu, denemeler, taban=object):
    """oom_kosulu(cihaz, batch) True dönerse sahte model OOM verir."""

    class SahteModel(taban):
        def __init__(self, path, device):
            super().__init__()
            self.device = device

        def encode(self, texts, batch_size, **ek):
            denemeler.append((self.device, batch_size))
            if oom_kosulu(self.device, batch_size):
                raise torch.cuda.OutOfMemoryError("bellek yetmedi")
            return np.zeros((len(texts), 2))

    eski_modul = sys.modules.get("sentence_transformers")
    eski_cihaz = benchmark._resolve_encode_device
    sys.modules["sentence_transformers"] = types.SimpleNamespace(SentenceTransformer=SahteModel)
    benchmark._resolve_encode_device = lambda cfg: "cuda"
    try:
        return benchmark.encode_with_fallback({"path": "x", "batch": 4}, [["a"]], show_progress=False)
    finally:
        benchmark._resolve_encode_device = eski_cihaz
        if eski_modul is None:
            del sys.modules["sentence_transformers"]
        else:
            sys.modules["sentence_transformers"] = eski_modul


def test_gpu_hic_sigmazsa_cpuya_duser():
    denemeler = []
    _, cihaz, batch = kos(lambda c, b: c == "cuda", denemeler)
    assert (cihaz, batch) == ("cpu", 4), (cihaz, batch)
    assert denemeler == [("cuda", 4), ("cuda", 2), ("cuda", 1), ("cpu", 4)], denemeler


def test_kucuk_batch_sigarsa_gpuda_kalir():
    _, cihaz, batch = kos(lambda c, b: b > 2, [])
    assert (cihaz, batch) == ("cuda", 2), (cihaz, batch)


def test_cpuda_da_sigmazsa_hata_firlar():
    try:
        kos(lambda c, b: True, [])
    except RuntimeError:
        return
    raise AssertionError("hiçbir cihazda sığmadı ama hata fırlamadı")


def test_oom_veren_model_yeni_denemeden_once_bellekten_cikar():
    canli = weakref.WeakSet()
    yuklemede_canli = []

    class Sayan:
        def __init__(self):
            yuklemede_canli.append(len(canli))
            canli.add(self)

    kos(lambda c, b: c == "cuda", [], Sayan)
    assert yuklemede_canli == [0, 0, 0, 0], yuklemede_canli


if __name__ == "__main__":
    test_gpu_hic_sigmazsa_cpuya_duser()
    test_kucuk_batch_sigarsa_gpuda_kalir()
    test_cpuda_da_sigmazsa_hata_firlar()
    test_oom_veren_model_yeni_denemeden_once_bellekten_cikar()
    print("tamam")
