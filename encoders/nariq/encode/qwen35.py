"""Qwen3.5 / 3.8 text model: which linears are coded and with which side transforms (as in the released NariQ files)."""
from __future__ import annotations

# leaf -> (rows kind, rows block, cols kind, cols block)
SIDES = {
    "self_attn.q_proj": ("rhtp", 4096, "rht", 128),
    "self_attn.k_proj": ("rhtp", 1024, "rht", 128),
    "self_attn.v_proj": ("rhtp", 1024, "rht", 128),
    "self_attn.o_proj": ("rht", 128, "rhtp", 2048),
    "linear_attn.in_proj_qkv": ("rhtp", 2048, "rht", 128),
    "linear_attn.in_proj_z": ("rhtp", 2048, "rht", 128),
    "linear_attn.in_proj_a": ("none", 0, "rht", 128),
    "linear_attn.in_proj_b": ("none", 0, "rht", 128),
    "linear_attn.out_proj": ("rht", 128, "rhtp", 2048),
    "mlp.gate_proj": ("rht", 1024, "rht", 128),
    "mlp.up_proj": ("rht", 1024, "rht", 128),
    "mlp.down_proj": ("rht", 128, "rht", 1024),
}
FIXED_BITS = {"linear_attn.in_proj_a": 5, "linear_attn.in_proj_b": 5}
PREFIX = "model.language_model."


def layer_modules(layer: int, layer_type: str) -> list[str]:
    attn = "self_attn" if layer_type == "full_attention" else "linear_attn"
    return [f"{PREFIX}layers.{layer}.{leaf}" for leaf in SIDES if leaf.startswith(attn) or leaf.startswith("mlp.")]


def leaf_of(module: str) -> str:
    return ".".join(module.split(".")[-2:])


def _clamp_block(kind: str, block: int, dim: int) -> int:
    if kind == "none" or block == 0:
        return 0
    b = 1 << (min(block, dim).bit_length() - 1)
    while b > 16 and dim % b != 0:
        b //= 2
    return b


def sides_for(leaf: str, n_rows: int, n_cols: int) -> tuple[str, int, str, int]:
    """Side transform spec for a module, clamping Hadamard block widths to fit smaller model dims (e.g. 2B)."""
    rk, rb, ck, cb = SIDES[leaf]
    return rk, _clamp_block(rk, rb, n_rows), ck, _clamp_block(ck, cb, n_cols)


def coded_modules(text_config: dict) -> list[str]:
    out = []
    for i, t in enumerate(text_config["layer_types"][: text_config["num_hidden_layers"]]):
        out += layer_modules(i, t)
    return out
