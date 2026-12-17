"""ctypes access to the fork's reference decoder (libggml-base: ggml_trellis_decode_rows / ggml_trellis_dequantize)."""
from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from shared.paths import LLAMA_BIN_DIR, LLAMA_CPP_DIR
TRL1 = 44


@lru_cache
def lib(path: str | None = None):
    path = path or os.environ.get("NARIQ_GGML_BASE", str(LLAMA_BIN_DIR / "libggml-base.so"))
    L = ctypes.CDLL(path)
    p = ctypes.c_void_p
    L.ggml_trellis_decode_rows.argtypes = [ctypes.c_int, p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, p, p]
    L.ggml_trellis_decode_rows.restype = None
    L.ggml_trellis_dequantize.argtypes = [ctypes.c_int, p, ctypes.c_int64, ctypes.c_int64, p, p, p, p, p, p,
                                          ctypes.c_int, p]
    L.ggml_trellis_dequantize.restype = ctypes.c_bool
    L.ggml_trellis_rht.argtypes = [p, ctypes.c_int64, ctypes.c_int]
    L.ggml_trellis_rht.restype = None
    return L


def _ptr(a):
    return None if a is None else a.ctypes.data


def raw_codes(words: np.ndarray) -> np.ndarray:
    """Encoder codes [K/16, N/16, 8k] int32 words -> file bytes (output-tile-major, as conversion/trellis.py writes)."""
    return np.ascontiguousarray(words.transpose(1, 0, 2)).view(np.uint8)


def decode_grid(words: np.ndarray, k: int, s16: np.ndarray | None = None) -> np.ndarray:
    """Rotated weights [N, K] = grid * s16 straight from the codes."""
    kt, nt, _ = words.shape
    K, N = 16 * kt, 16 * nt
    raw = raw_codes(words)
    out = np.empty((N, K), dtype=np.float32)
    s = None if s16 is None else np.ascontiguousarray(s16, dtype=np.float16)
    lib().ggml_trellis_decode_rows(TRL1 + k - 1, _ptr(raw), K, 0, N, _ptr(s), _ptr(out))
    return out


def dequantize(words, k, s16, pre, post, desc, pin=None, pout=None) -> np.ndarray:
    kt, nt, _ = words.shape
    K, N = 16 * kt, 16 * nt
    raw = raw_codes(words)
    out = np.empty((N, K), dtype=np.float32)
    desc = np.ascontiguousarray(desc, dtype=np.int32)
    args = [np.ascontiguousarray(s16, dtype=np.float16), np.ascontiguousarray(pre, dtype=np.float32),
            np.ascontiguousarray(post, dtype=np.float32),
            None if pin is None else np.ascontiguousarray(pin, dtype=np.int32),
            None if pout is None else np.ascontiguousarray(pout, dtype=np.int32)]
    ok = lib().ggml_trellis_dequantize(TRL1 + k - 1, _ptr(raw), K, N, *[_ptr(a) for a in args], _ptr(desc), len(desc),
                                       _ptr(out))
    if not ok:
        raise ValueError("ggml_trellis_dequantize rejected the inputs")
    return out


def rht(v: np.ndarray, block: int) -> np.ndarray:
    v = np.ascontiguousarray(v, dtype=np.float32).copy()
    lib().ggml_trellis_rht(_ptr(v), v.size, block)
    return v
