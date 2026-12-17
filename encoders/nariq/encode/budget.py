"""Exact storage cost of a NariQ file (paper: "A file at B bpw uses B bits per text-model parameter, including codes,
scales, labels, embeddings and the output layer"; "an exact-cost check enforces the storage limit").

Per coded matrix [N outputs, K inputs] at k bits: codes N K k, s16 F16 [K/16], pre F32 [K], post F32 [N], and an I32
gather on a permuted or V-head-reordered side (pin [K] / pout [N]). Banded heads add an I32 vocabulary gather.
Everything else in the text model is stored F32 by the converter (as in the released files).
"""
from __future__ import annotations

from . import qwen35

# modules whose GGUF tensor carries an input or output gather (permuted side or linear-attention V-head order)
OUT_GATHER = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "linear_attn.in_proj_qkv",
              "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b"}
IN_GATHER = {"self_attn.o_proj", "linear_attn.out_proj"}


def side_bits(K: int, N: int, pin: bool, pout: bool) -> int:
    return 16 * (K // 16) + 32 * K + 32 * N + (32 * K if pin else 0) + (32 * N if pout else 0)


def coded_cost(K: int, N: int, k: int, pin: bool, pout: bool) -> int:
    return N * K * k + side_bits(K, N, pin, pout)


def gathers_of(module: str) -> tuple[bool, bool]:
    if module.startswith(("lm_head.", "embed_tokens")):
        return False, False
    leaf = qwen35.leaf_of(module)
    return leaf in IN_GATHER, leaf in OUT_GATHER


def file_bits(dims: dict[str, tuple[int, int]], assignment: dict[str, int], plain_params: int,
              vocab_gathers: int = 0, vocab: int = 0) -> int:
    """Tensor bits of the file: coded modules of `assignment` (dims: module -> (K, N)), plain F32 tensors, and
    `vocab_gathers` I32 vocabulary gathers of `vocab` entries."""
    total = 32 * plain_params + 32 * vocab * vocab_gathers
    for m, k in assignment.items():
        K, N = dims[m]
        total += coded_cost(K, N, k, *gathers_of(m))
    return total


def fixed_bits(dims: dict[str, tuple[int, int]], modules, plain_params: int, vocab_gathers: int, vocab: int) -> int:
    """The width-independent part (C_fixed in eq. 3): side tensors, gathers and plain tensors."""
    return file_bits(dims, {m: 0 for m in modules}, plain_params, vocab_gathers, vocab)


def paper_bits(dims: dict[str, tuple[int, int]], assignment: dict[str, int], plain_params: int) -> int:
    """The budget the released files satisfy (B bpw x text parameters): codes, s16 (16 bits per 16 inputs) and pre /
    post at 16 bits per entry, plain tensors at BF16; gathers are not counted. Fitted to the three released
    Qwen3.8-27B files (tests/test_budget.py): every one satisfies it with 0.0002-0.003 bpw to spare."""
    total = 16 * plain_params
    for m, k in assignment.items():
        K, N = dims[m]
        total += N * K * k + K + 16 * K + 16 * N
    return total
