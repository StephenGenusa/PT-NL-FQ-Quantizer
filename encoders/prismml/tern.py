# Rotated group-128 ternary (PTQ1_0) weight format utilities in PyTorch.
#   rotation        W_stored = W * D * H  (signs D, then normalized Walsh-Hadamard H in blocks, on the input axis)
#   quantizer       per group of 128: keep the 86 largest magnitudes, least-squares scale, FP16 scale
#   checkpoint      a Hugging Face directory of rotated, snapped FP32 weights plus hadamard_packing.json,
#                   which convert_hf_to_gguf.py and llama-quantize turn into a PTQ1_0 GGUF
#   decode          PTQ1_0 GGUF -> trits and scales in Hugging Face tensor layout
# Valid for Qwen3.5-2B (16 key heads and 16 value heads: the converter reorders no rows).
import json
import os
import re
import sys

import numpy as np
import torch

from shared.paths import MODELS_DIR, REPO_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(REPO_ROOT)

G, KEEP = 128, 86
DEAD = 1e-7          # a group whose largest magnitude is below this is stored as all zeros, scale 0
DEFAULT_HADAMARD_BLOCK = 1024
BASE_DIR = str(MODELS_DIR / "Qwen3.5-2B")
PRE = "model.language_model."
EMBED = PRE + "embed_tokens.weight"

KIND = {
    "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z", "ssm_out": "linear_attn.out_proj",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
}
# float tensors: GGUF suffix -> (Hugging Face suffix, relation of the stored value to the checkpoint value)
FLOAT = {
    "attn_norm.weight": ("input_layernorm.weight", "1+"), "post_attention_norm.weight": ("post_attention_layernorm.weight", "1+"),
    "attn_q_norm.weight": ("self_attn.q_norm.weight", "1+"), "attn_k_norm.weight": ("self_attn.k_norm.weight", "1+"),
    "ssm_norm.weight": ("linear_attn.norm.weight", "="), "ssm_conv1d.weight": ("linear_attn.conv1d.weight", "="),
    "ssm_a": ("linear_attn.A_log", "-exp"), "ssm_dt.bias": ("linear_attn.dt_bias", "="),
    "ssm_alpha.weight": ("linear_attn.in_proj_a.weight", "="), "ssm_beta.weight": ("linear_attn.in_proj_b.weight", "="),
}


def hf_name(gguf_name):
    # GGUF tensor name -> (Hugging Face name, relation or None for a ternary tensor)
    if gguf_name == "token_embd.weight":
        return EMBED, None
    if gguf_name == "output_norm.weight":
        return PRE + "norm.weight", "1+"
    m = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
    if m[2] in FLOAT:
        return f"{PRE}layers.{m[1]}.{FLOAT[m[2]][0]}", FLOAT[m[2]][1]
    return f"{PRE}layers.{m[1]}.{KIND[m[2][:-len('.weight')]]}.weight", None


def is_ternary(name, shape):
    # Every 2-D language-model weight except linear-attention scalar projections in_proj_a / in_proj_b
    return name.startswith(PRE) and len(shape) == 2 and ".in_proj_a." not in name and ".in_proj_b." not in name


def fwht(x, blk):
    # normalized Sylvester Walsh-Hadamard transform on blocks of blk along the last axis. Its own inverse.
    shp = x.shape
    x = x.reshape(-1, blk)
    h = 1
    while h < blk:
        x = x.reshape(-1, blk // (2 * h), 2, h)
        x = torch.stack([x[:, :, 0, :] + x[:, :, 1, :], x[:, :, 0, :] - x[:, :, 1, :]], dim=2).reshape(-1, blk)
        h *= 2
    return (x / blk ** 0.5).reshape(shp)


def rotate(w, sign, blk):
    return fwht(w * sign, blk)


def unrotate(w, sign, blk):
    return fwht(w, blk) * sign


def keep86(wr, chunk=1 << 20):
    # wr: rotated weights (rows, n_in) FP32. Returns trits int8 (same shape) and scales FP32 (rows, n_in / G),
    # the scale already rounded to FP16. Ties at the cut-off are broken by position (torch.topk).
    g = wr.reshape(-1, G)
    t = torch.empty(g.shape, dtype=torch.int8, device=g.device)
    s = torch.empty(g.shape[0], dtype=torch.float32, device=g.device)
    for i in range(0, g.shape[0], chunk):
        x = g[i:i + chunk]
        a = x.abs()
        mask = torch.zeros_like(x, dtype=torch.bool).scatter_(1, a.topk(KEEP, dim=1).indices, True)
        si = ((a * mask).sum(1) / KEEP).half().float()
        si[a.amax(1) < DEAD] = 0
        ti = (torch.sign(x) * mask).to(torch.int8)
        ti[si == 0] = 0                             # dead group, or a scale that rounds to zero in FP16
        t[i:i + chunk], s[i:i + chunk] = ti, si
    return t.reshape(wr.shape), s.reshape(wr.shape[0], -1)


def dense(t, s):
    # trits and scales -> rotated FP32 weights exactly equal to FP16(scale) * trit
    return (t.reshape(-1, G).float() * s.reshape(-1, 1)).reshape(t.shape)


POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)


def decode_ptq1_0(raw):
    b = raw.reshape(-1, 28)
    qs = b[:, :24].astype(np.uint16)
    qh = b[:, 24:26].astype(np.uint16)
    tr = ((((qs[:, :, None] * POW3) & 0xFF) * 3) >> 8).astype(np.int8) - 1
    th = ((((qh[:, :, None] * POW3[:4]) & 0xFF) * 3) >> 8).astype(np.int8) - 1
    out = np.concatenate([
        tr[:, :16, :].transpose(0, 2, 1).reshape(-1, 80),
        tr[:, 16:, :].transpose(0, 2, 1).reshape(-1, 40),
        th.transpose(0, 2, 1).reshape(-1, 8)], axis=1)
    s = b[:, 26:28].copy().view(np.float16).astype(np.float32).reshape(-1)
    return out, s


def read_gguf(path):
    # returns (ternary {hf name: (trits int8 (out, in), scales f32 (out, in / G))}, floats {hf name: checkpoint value},
    #          signs {width: tensor}, block size)
    from gguf import GGUFReader, GGMLQuantizationType
    r = GGUFReader(path)
    blk = int(r.fields["prism.hadamard.block_size"].contents())
    widths = r.fields["prism.hadamard.sign_widths"].contents()
    vals = np.array(r.fields["prism.hadamard.sign_values"].contents(), dtype=np.float32)
    signs, o = {}, 0
    for w in widths:
        signs[int(w)] = torch.from_numpy(vals[o:o + w].copy())
        o += w
    tern, flt = {}, {}
    for t in r.tensors:
        name, rel = hf_name(t.name)
        if t.tensor_type == GGMLQuantizationType.PTQ1_0:
            n_in, n_out = int(t.shape[0]), int(t.shape[1])
            tr, sc = decode_ptq1_0(np.asarray(t.data).reshape(-1))
            tern[name] = (torch.from_numpy(tr.reshape(n_out, n_in)), torch.from_numpy(sc.reshape(n_out, n_in // G)))
        else:
            assert rel is not None, t.name
            a = torch.from_numpy(np.asarray(t.data, dtype=np.float32).copy())
            flt[name] = (a, rel)
    return tern, flt, signs, blk


def undo_relation(a, rel):
    return a if rel == "=" else a - 1 if rel == "1+" else torch.log(-a)


def base_tensors(src=BASE_DIR, keep=lambda k: k.startswith(PRE)):
    # language-model tensors of a Hugging Face checkpoint as FP32
    from safetensors import safe_open
    out = {}
    for fn in sorted(os.listdir(src)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(src, fn), "pt") as f:
                for k in f.keys():
                    if keep(k):
                        out[k] = f.get_tensor(k).float()
    return out


def write_checkpoint(out_dir, tensors, signs=None, blk=None, folded=None, src=BASE_DIR):
    # tensors: {hf name: FP32 tensor}. With signs, the folded tensors are already rotated and the manifest is written.
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    for fn in os.listdir(src):
        if fn.endswith((".json", ".jinja", ".txt")) and fn not in ("model.safetensors.index.json", "hadamard_packing.json"):
            dst = os.path.join(out_dir, fn)
            if not os.path.exists(dst):
                os.symlink(os.path.join(os.path.abspath(src), fn), dst)
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(out_dir, "model.safetensors"))
    if signs is None:
        return
    recs = [dict(name=k, axis=-1, role="inverse-after-lookup" if k == EMBED else "fold-before-matmul") for k in folded]
    manifest = dict(
        schema_version=3, kind="hadamard-weight-fold", status="requires-matching-runtime", tied_output=True,
        transform=dict(name="normalized-signed-sylvester-walsh-hadamard", block_size=blk, sign_mode="explicit"),
        signs={str(w): [int(x) for x in v.tolist()] for w, v in signs.items()}, tensors=recs)
    json.dump(manifest, open(os.path.join(out_dir, "hadamard_packing.json"), "w"))


def make_signs(widths, blk=DEFAULT_HADAMARD_BLOCK, seed=0):
    """Generate deterministic Rademacher {-1, +1} Hadamard sign vectors per input width."""
    signs = {}
    for w in sorted({int(x) for x in widths}):
        if w % blk != 0:
            raise ValueError(f"width {w} is not divisible by Hadamard block size {blk}")
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + w * 1000003)
        bits = torch.randint(0, 2, (w,), generator=gen, dtype=torch.int64)
        signs[w] = torch.where(bits == 1, 1.0, -1.0).to(torch.float32)
    return signs, int(blk)


def load_manifest_signs(ckpt_dir):
    """Load explicit Hadamard sign vectors and block size from hadamard_packing.json."""
    manifest_path = os.path.join(ckpt_dir, "hadamard_packing.json")
    manifest = json.load(open(manifest_path, "r", encoding="utf-8"))
    blk = int(manifest["transform"]["block_size"])
    signs = {int(w): torch.tensor(vals, dtype=torch.float32) for w, vals in manifest["signs"].items()}
    return signs, blk


def signs_for_model(src=BASE_DIR, blk=DEFAULT_HADAMARD_BLOCK, seed=0):
    """Load signs from hadamard_packing.json if present; otherwise generate deterministic signs for all ternary widths."""
    manifest_path = os.path.join(src, "hadamard_packing.json")
    if os.path.isfile(manifest_path):
        return load_manifest_signs(src)
    from safetensors import safe_open
    widths = set()
    for fn in sorted(os.listdir(src)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(src, fn), "pt") as f:
                for k in f.keys():
                    shape = f.get_slice(k).get_shape()
                    if is_ternary(k, shape):
                        widths.add(int(shape[1]))
    if not widths:
        raise ValueError(f"no ternary safetensors weights found in {src}")
    eff_blk = int(blk)
    while eff_blk > 1 and any(w % eff_blk != 0 for w in widths):
        eff_blk //= 2
    return make_signs(widths, blk=eff_blk, seed=seed)


def read_signs(path):
    # Sign vectors by width and block size from an existing Hadamard-folded GGUF
    from gguf import GGUFReader
    r = GGUFReader(path)
    blk = int(r.fields["prism.hadamard.block_size"].contents())
    vals = np.array(r.fields["prism.hadamard.sign_values"].contents(), dtype=np.float32)
    signs, o = {}, 0
    for w in r.fields["prism.hadamard.sign_widths"].contents():
        signs[int(w)] = torch.from_numpy(vals[o:o + w].copy())
        o += w
    return signs, blk
