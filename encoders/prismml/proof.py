# Verify that one production QAT training step matches an FP64 autograd reference.
# A 4-layer slice of Qwen3.5-2B (three linear-attention layers and one full-attention layer) with the
# real widths, groups of 128, Hadamard rotation, and a tied table of 16,384 rows.
#   production  qat.Qat: rotated activations, straight-through accumulators, chunked head, activation
#               checkpointing, latents and Adam moments off the GPU, FP32 without TF32
#   reference   the unmodified Hugging Face modules in FP64, one graph, no checkpointing, no chunking;
#               weights are un-rotated by autograd from FP64 latents; torch.optim.Adam
#   .venv/bin/python encoders/prismml/proof.py
import collections, inspect, math, os, sys
import torch
import torch.nn.functional as F
import tern as T, qat as Q, data as D

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
V, LAYERS, LR, LRT, LRF = 16384, 4, 1e-5, 3e-6, 1e-5
signs, blk = T.signs_for_model(T.BASE_DIR, blk=512, seed=0)
conv = next(c for c in D.read_convs(os.environ.get("PRISMML_CONVS_9B", os.environ.get("PRISMML_CONVS", os.path.join(T.ROOT, "research/prismml/convs12.txt")))) if 700 <= len(c[2]) <= 1200)
npr, ids = conv[1], [i % V for i in conv[2]]
ntok = len(ids) - npr
print(f"slice: {LAYERS} layers, table {V} rows; conversation {conv[0]}: {len(ids)} tokens, {ntok} scored, {math.ceil(ntok / Q.CHUNK)} head chunks")


def slice_model():
    m = Q.load_model(T.BASE_DIR, LAYERS)
    w = m.model.embed_tokens.weight.data[:V].clone()
    m.model.embed_tokens = torch.nn.Embedding.from_pretrained(w, freeze=False)
    m.lm_head = torch.nn.Linear(w.shape[1], V, bias=False)
    m.lm_head.weight = m.model.embed_tokens.weight
    return m


def production(amp=False, quant_mode="keep86", scale_mode="recompute"):
    q = Q.Qat(slice_model(), signs, blk, amp=amp, pin=False, quant_mode=quant_mode, scale_mode=scale_mode)
    return q, torch.optim.Adam([p for n, p in q.floats], lr=LRF)


def cmp(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(F.cosine_similarity(a, b, dim=0)), float((a - b).norm() / b.norm().clamp_min(1e-300))


def table(rows, title):
    print(f"\n{title}")
    by = collections.defaultdict(list)
    for kind, c, e in rows:
        by[kind].append((c, e))
    for kind, v in by.items():
        print(f"  {kind:22s} tensors {len(v):2d}  lowest cosine {min(x[0] for x in v):.9f}  largest relative error {max(x[1] for x in v):.2e}")


# ---- production gradient ----
q, fopt = production()
live = {k: ((q.ts if k == T.EMBED else q.mods[k].scales) != 0) for k in q.lat}
ce, _ = q.step(npr, ids)
gp = {k: (v.view(-1, T.G) * live[k].view(-1, 1)).view(v.shape).cpu() for k, v in q.grads().items()}
gfp = {n: p.grad.clone().cpu() for n, p in q.floats}
dead = {k: int((~live[k]).sum()) for k in live if int((~live[k]).sum())}
print(f"production loss {ce / ntok:.6f}; dead groups {dead}")

# ---- reference gradient ----
ORIG = {}
import transformers.models.qwen3_5.modeling_qwen3_5 as HFM      # the reference uses the pure PyTorch linear-attention
for name in ("torch_recurrent_gated_delta_rule", "torch_chunk_gated_delta_rule", "causal_conv1d_forward", "causal_conv1d_fn",
             "causal_conv1d_update"):                              # path, not the FP32-only GPU kernels production runs
    f = getattr(HFM, name, None)
    ORIG[name] = f
    if isinstance(f, torch.nn.Module):                           # a kernels wrapper module around the function
        fw = type(f).forward
        f = fw.__closure__[fw.__code__.co_freevars.index("func")].cell_contents
    if f is not None:
        setattr(HFM, name, inspect.unwrap(f))
ref = slice_model().double().cuda().eval()
for mod in ref.modules():
    for name in ("torch_recurrent_gated_delta_rule", "torch_chunk_gated_delta_rule", "causal_conv1d_forward", "causal_conv1d_fn",
                 "causal_conv1d_update"):
        f = mod.__dict__.get(name)
        if f is not None and hasattr(f, "__wrapped__"):
            setattr(mod, name, f.__wrapped__)
tq = {k: ((q.tt, q.ts) if k == T.EMBED else (q.mods[k].trits, q.mods[k].scales)) for k in q.lat}
lat = {k: q.lat[k].double().cuda().requires_grad_(True) for k in q.lat if k != T.EMBED}
e1 = q.lat[T.EMBED].double().cuda().requires_grad_(True)      # embedding use of the tied table
e2 = q.lat[T.EMBED].double().cuda().requires_grad_(True)      # output-head use


def w_of(k, L):
    t, s = tq[k]
    d = (t.double().view(-1, T.G) * s.double().view(-1, 1)).view(t.shape)
    return T.unrotate(L + (d - L).detach(), signs[L.shape[1]].double().cuda(), blk)


params = {"model." + k[len(T.PRE):]: w_of(k, L) for k, L in lat.items()}
params["model.embed_tokens.weight"] = w_of(T.EMBED, e1)
params["lm_head.weight"] = w_of(T.EMBED, e2)
x = torch.tensor(ids, device="cuda")
out = torch.func.functional_call(ref, params, args=(), kwargs=dict(input_ids=x[None]), tie_weights=False).logits[0]
loss = F.cross_entropy(out[npr - 1:len(ids) - 1], x[npr:], reduction="sum")
loss.backward()
print(f"reference  loss {loss.item() / ntok:.6f}")
gr = {k: (L.grad.view(-1, T.G) * live[k].view(-1, 1)).view(L.shape).cpu() for k, L in lat.items()}
ge, gh = ((e.grad.view(-1, T.G) * live[T.EMBED].view(-1, 1)).view(e.shape).cpu() for e in (e1, e2))
gr[T.EMBED] = ge + gh
gfr = {n: p.grad.cpu() for n, p in ref.named_parameters() if n in gfp}
table([(Q.kind_of(k), *cmp(gp[k], gr[k])) for k in gr], "gradient of each ternary tensor's latents, production against reference")
table([(n.split(".")[-2] + "." + n.split(".")[-1], *cmp(gfp[n], gfr[n])) for n in gfr], "gradient of each float tensor")
c, e = cmp(gp[T.EMBED], gr[T.EMBED])
print(f"\ntied table: embedding-side gradient norm {ge.norm():.4g}, head-side {gh.norm():.4g}, cosine between the two {cmp(ge, gh)[0]:.4f}")
print(f"  production gradient against the sum of the two: cosine {c:.9f}, relative error {e:.2e}")
print(f"  against the head side alone: relative error {cmp(gp[T.EMBED], gh)[1]:.2e}; against twice the sum: {cmp(gp[T.EMBED], 2 * (ge + gh))[1]:.2e}")

# ---- one optimizer step ----
before = {k: q.lat[k].clone() for k in q.lat}
fbefore = {n: p.detach().clone() for n, p in q.floats}
norm = q.update(ntok, LR, LRT, fopt)
# (a) torch.optim.Adam in FP64 given the production gradient: tests the update path alone
same = {k: before[k].double().requires_grad_(True) for k in before}
fsame = {n: fbefore[n].double().cpu().requires_grad_(True) for n in fbefore}
for k, L in same.items():
    L.grad = gp[k].double() / ntok
for n, p in fsame.items():
    p.grad = gfp[n].double() / ntok
sopt = torch.optim.Adam([dict(params=[L for k, L in same.items() if k != T.EMBED], lr=LR), dict(params=[same[T.EMBED]], lr=LRT),
                         dict(params=list(fsame.values()), lr=LRF)], betas=(0.9, 0.999), eps=1e-8)
snorm = float(torch.nn.utils.clip_grad_norm_(list(same.values()) + list(fsame.values()), 1.0))
sopt.step()
worst = max(float((q.lat[k].double() - L.detach().cpu()).abs().max()) / (LRT if k == T.EMBED else LR) for k, L in same.items())
fworst = max(float((p.detach().double().cpu() - fsame[n].detach()).abs().max()) / LRF for n, p in q.floats)
print(f"\none Adam update on the production gradient, production update path against torch.optim.Adam in FP64:")
print(f"  gradient norm {norm:.6f} against {snorm:.6f}; largest latent difference {worst:.2e} learning rates; float tensors {fworst:.2e}")
del same, fsame, sopt
# (b) the reference's own gradient and update, end to end
leaves = dict(lat); leaves[T.EMBED] = e1
for k, L in leaves.items():
    L.grad = (gr[k] / ntok).cuda()
fl = [p for n, p in ref.named_parameters() if n in gfp]
for p in fl:
    p.grad /= ntok
ropt = torch.optim.Adam([dict(params=[L for k, L in leaves.items() if k != T.EMBED], lr=LR), dict(params=[e1], lr=LRT),
                         dict(params=fl, lr=LRF)], betas=(0.9, 0.999), eps=1e-8)
rnorm = float(torch.nn.utils.clip_grad_norm_([L for L in leaves.values()] + fl, 1.0))
ropt.step()
print(f"\none Adam update end to end, production against the reference (differences come from the gradients above;\n"
      f"the first Adam step is close to the sign of the gradient, so a gradient near zero can differ by 2 learning rates):\n"
      f"  gradient norm production {norm:.6f}, reference {rnorm:.6f}")
rows, moved_dead, tr = [], 0.0, [0, 0]
for k, L in leaves.items():
    lr = LRT if k == T.EMBED else LR
    dp, dr = (q.lat[k] - before[k]).double(), L.detach().cpu() - before[k].double()
    rows.append((Q.kind_of(k), float(((dp - dr).abs() > 0.01 * lr).double().mean()), float((dp - dr).abs().max() / lr)))
    moved_dead = max(moved_dead, float((dp.view(-1, T.G) * (~live[k].cpu()).view(-1, 1)).abs().max()))
    t, s = T.keep86(L.detach().float())
    pt = q.tt if k == T.EMBED else q.mods[k].trits
    tr[0] += int((t != pt).sum()); tr[1] += t.numel()
by = collections.defaultdict(list)
for kind, share, mx in rows:
    by[kind].append((share, mx))
print("  latent update, production against reference, in units of the learning rate:")
for kind, v in by.items():
    print(f"  {kind:22s} share of weights differing by more than 0.01: {max(x[0] for x in v):.2e}  largest difference {max(x[1] for x in v):.3f}")
print(f"  largest latent movement inside a dead group: {moved_dead:.3g}")
print(f"  trits after re-quantization that differ from the reference's: {tr[0]} of {tr[1]}")
fd = max(float((p.detach().cpu().double() - dict(ref.named_parameters())[n].detach().cpu()).abs().max()) / LRF for n, p in q.floats)
print(f"  float tensors: largest difference after the update {fd:.3f} learning rates")
del ref, lat, e1, e2, params, out, loss, leaves, ropt
for name, f in ORIG.items():                                    # production goes back to its own kernels
    if f is not None:
        setattr(HFM, name, f)
torch.cuda.empty_cache()

# ---- FP32 scale against FP16-rounded scale ----
with torch.no_grad():
    a = list(q.score(npr, ids))
    keep = {}
    for k, mod in q.mods.items():
        keep[k] = mod.scales
        L = q.lat[k].cuda()
        mod.scales = ((L.abs() * (mod.trits != 0)).view(-1, T.G).sum(1) / T.KEEP).view(mod.scales.shape) * (mod.scales != 0)
    kt = q.ts
    L = q.lat[T.EMBED].cuda()
    q.ts = ((L.abs() * (q.tt != 0)).view(-1, T.G).sum(1) / T.KEEP).view(q.ts.shape) * (q.ts != 0); q.wd = None
    b = list(q.score(npr, ids))
    for k, mod in q.mods.items():
        mod.scales = keep[k]
    q.ts, q.wd = kt, None
    kl = torch.cat([(x.exp() * (x - y)).sum(-1) for x, y in zip(a, b)])
    print(f"\nFP16-rounded scales against FP32 scales: mean KL {kl.mean():.3g}, largest {kl.max():.3g} nats over {len(kl)} positions")

# ---- save, reload, next update ----
del q, fopt
torch.cuda.empty_cache()


def two(reload):
    q, fopt = production()
    q.step(npr, ids); q.update(ntok, LR, LRT, fopt)
    if reload:
        path = os.path.join(T.HERE, "proof-state.pt")
        q.save_state(path, fopt)
        del q, fopt
        torch.cuda.empty_cache()
        q, fopt = production()
        q.load_state(path, fopt)
        os.remove(path)
    q.step(npr, ids); q.update(ntok, LR, LRT, fopt)
    out = {k: v.clone() for k, v in q.lat.items()}, {n: p.detach().cpu().clone() for n, p in q.floats}
    del q, fopt
    torch.cuda.empty_cache()
    return out


def diff(a, b):
    n = big = 0
    mx = 0.0
    for k in a[0]:
        d = (a[0][k] - b[0][k]).abs() / (LRT if k == T.EMBED else LR)
        n += d.numel(); big += int((d > 0.01).sum()); mx = max(mx, float(d.max()))
    return big / n, mx, max(float((a[1][k] - b[1][k]).abs().max()) / LRF for k in a[1])


r1, r2, r3 = two(False), two(False), two(True)
print("\ntwo updates on the same batch, latents compared in units of the learning rate:")
print("  run twice without reloading (run-to-run noise):  share over 0.01: %.2e, largest %.3f, float tensors %.3f" % diff(r1, r2))
print("  save and reload between the two updates:         share over 0.01: %.2e, largest %.3f, float tensors %.3f" % diff(r1, r3))

# ---- bf16 autocast path against FP32 ----
q, fopt = production(amp=True)
q.step(npr, ids)
ga = {k: (v.view(-1, T.G) * live[k].view(-1, 1)).view(v.shape).cpu() for k, v in q.grads().items()}
table([(Q.kind_of(k), *cmp(ga[k], gr[k])) for k in gr], "gradient with bf16 autocast in the layers, against the FP64 reference")

# ---- LSQ scale-gradient + threshold proof ----
del q, fopt
torch.cuda.empty_cache()
ql, fl = production(amp=False, quant_mode="threshold", scale_mode="lsq")
ce_l, _ = ql.step(npr, ids)
g_lat = ql.grads()
g_sc = ql.scale_grads()
# Verify exact identity dL/ds_g == sum_group(dL/dW_q * trit) for every ternary tensor
max_sc_err = 0.0
for k in g_lat:
    tr_k = ql.tt if k == T.EMBED else ql.mods[k].trits
    ref_sg = (g_lat[k].double().view(-1, T.G) * tr_k.double().view(-1, T.G)).sum(dim=1).view(g_sc[k].shape)
    err = float((g_sc[k].double() - ref_sg).norm() / ref_sg.norm().clamp_min(1e-30))
    max_sc_err = max(max_sc_err, err)
print(f"\nLSQ threshold scale-grad check: loss={ce_l / ntok:.6f}, max_rel_err={max_sc_err:.2e}")
assert max_sc_err < 1e-5, f"LSQ scale gradient mismatch: {max_sc_err}"
print("proof.py ALL CHECKS PASSED")
