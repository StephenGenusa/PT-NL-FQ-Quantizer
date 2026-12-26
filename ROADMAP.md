# Unified Quantization Roadmap: Fortified Existing-`llama.cpp` Sub-3-Bit Pipelines

Date: 2026-12-15
Workspace: `PT-NL-FQ-Quantizer` (targeting unified `llama.cpp`)
Large work directory: `$QUANT_WORK_ROOT` (configured via `.env`)
Reference hardware: 1x NVIDIA RTX 4090 (24 GB VRAM), 62 GB RAM
Target models: BF16 `Qwen3.5-{0.8B,2B,4B,9B}`, `Qwen3-{4B,8B}`, `Llama-3.2-{1B,3B}`, `Llama-3-{8B}`, `Gemma-4-{E2B,E4B,12B}`, `Mistral-7B-v0.3`; datasets `PopQA`, `LAMA`, `TwoHopFact`

---

## 1. Mandate & Scope

### Mandate

Build a repeatable, open, scientifically verified sub-3-bit quantization workflow that:
1. **Targets existing `llama.cpp` runtimes only** -- zero new unsupported inference codecs. Every produced file runs natively in unified `llama.cpp` (`PTQ1_0` / `PQ2_0` / `Q2_0`, `native_trellis` `TRL1`-`TRL6`, and FITQ).
2. **Maximizes hallucination-free retention of original training information** -- by auditing each model's unique structural anomalies and below-SNR ("dark memory") factual weaknesses upfront, fortifying fragile knowledge before/during quantization, and gating every quant on a 3-bucket factual audit (`target_weak`, `paraphrase_holdout`, `untouched_control`) plus KL/PPL/task benchmarks.
3. **Proves the full loop end-to-end on `Qwen3.5-2B` (1x RTX 4090) first**, then scales cleanly to `Qwen3.5-4B` / `9B` / `27B` and additional cached dense architectures.

### In Scope vs. Out of Scope

- **In scope:**
  - **Track A (`PTQ1_0` / `PQ2_0` / `Q2_0`, ~1.76 bpw ternary):** Rotated group-128 ternary PTQ + LSQ/STE QAT with teacher KL.
  - **Track B (`native_trellis`, 3.0 / 2.5 / 2.0 bpw):** NariQ trellis PTQ + YAQA two-sided rounding + masked-KL bit allocation + 70:30 scale/norm tuning.
  - **Pre-Quant Fortification (`platos_key` + curvature/teacher SNR boosting):** Model-specific weak-fact mining (`PopQA` + LAMA), self-primed and sibling-donor (`Qwen3.5-9B -> 2B`) residual fortification tested across 3 mechanisms (`M1` curvature/alloc protection, `M2` FWSP 1-layer `Q8_0`/`FP16` splice, `M3` fortified-teacher KL distillation).
  - **Codec-agnostic techniques harvested from `submodules/fitq` (Apache-2.0):** See Section 2.2 Harvest Matrix below.
- **Explicitly out of scope:**
  - Creating or porting a new `.fitq` serving codec into `llama.cpp`.
  - Runtime PyTorch hook sidecars (`platos_key` `SubjectDeltaBank`, `rescue`, `server`) or cross-family stitching/OT (`stitch.py`, `unsupervised.py`).
  - Quantizing FWSP double-SiLU neurons (`beta=28`) down to 1.76-2.5 bit directly (cancellation breaks under low-bit noise; FWSP is only used when its 1 patched MLP stays `Q8_0`/`FP16` or on the FP teacher for KL distillation).

---

## 2. Shared Codec-Agnostic Architecture & FITQ Harvest Matrix

### 2.1 Five-Layer Pipeline (Shared Across Track A & Track B)

| Layer | Purpose | Compute | Provenance / Files |
|---|---|---|---|
| **L1. Pre-Quant Weight Audit** | Detect dead rows, low-stable-rank gates, row/col/norm outliers, spectral spikes | CPU | Adapted from `platos_key/wsp.py` -> `encoders/prismml/audit_weights.py` (done) |
| **L2. Below-SNR Fortification** | Mine each model's unique fragile/dark facts (`PopQA`/LAMA), build `delta_i` (self-primed `D1` or Cayley-Stiefel `teacher_kl`/`jepa`-refined donor `D2`), fortify via `M1` / `M2` / `M3` | GPU (fwd/extract/Stiefel) + CPU (Procrustes/LDA/FWSP) | `platos_key/{eval,distill,jepa,wsp}.py` -> `shared/` (Stage 4A) |
| **L3. Leak-Disjoint Calibration** | SPDX-audited 7-domain calibration/eval (0 overlap vs 7 benchmarks), single-doc padding, assistant-only `kl_mask`, pos-0 sink guard | CPU | Adapted from `submodules/fitq/fitq/text/` -> `shared/calib_7domain.py` (done) |
| **L4. Second-Order Curvature Engine** | Single-pass FP64 reverse Cholesky / `block_ldl`, live-only dead-channel Hessian prep, 2-sided Kronecker LDLQ, Fisher `H_out`, 2-point KL probe | GPU | Adapted from `submodules/fitq/fitq/convert/{rounding,twosided,hout}.py` + `budget/probe_math.py` |
| **L5. Unified Eval & Anti-Hallucination Gate** | Format check, CPU==CUDA & `llama.cpp` KL parity, 3-bucket factual audit (`target`/`paraphrase`/`control`), PPL, GSM8K/IFEval, `llama-bench` | GPU + CPU | `shared/{fact_audit,score_gguf}.py`, `eval/klclean/klscore`, `encoders/nariq/encode/check_{compat,kl}.py` |

### 2.2 FITQ (`submodules/fitq`, `v2.0.1`, Apache-2.0) Technical Analysis & Harvest Matrix

We track `submodules/fitq` at **`v2.0.1` (`ee2a20d`)** (`check_spec_20.py` 19/19 vectors + Container v2 PASS + `--plant-fault` RED control; `reader2/fitq_golden.py` PASS on `vectors_v2/EXPECTED.json`). FITQ 2.0 replaced the v1 `.fitq` container with sharded `safetensors` + `fitq_manifest.json` + LUT-free `fq0p5`-`fq6` (`0.50-6.00 bpw`), upgraded the corpora to v5 (`raw_anchor` replacing `long_context`, removing FineWeb ODC-BY), fused 1-backward-pass Fisher sensitivity + `H_out`, and added `+0 B` `gamma_H` energy-preserving row scales, `K_l` shrink-direction KL pricing, and `fitq heal`. We harvest its codec-agnostic advances into Tracks A & B:

| # | FITQ Technique | Why Harvest It | Status | Verified Result / Location |
|---|---|---|---|---|
| F1 | **Single-pass FP64 reverse Cholesky** (`convert/rounding.py`) | ~2x faster than 3-pass `chol->inv->chol`, exact FP64 accuracy | **DONE** | `ptq_gptq.py` (`7.30e-14` parity); FP64 `solve_triangular` `block_ldl` in `nariq/encode/linear.py` (`<1e-12` parity) |
| F2 | **Live-only dead-channel Hessian prep** (`convert/rounding.py`) | Decouples zero/dead rows before live-only diagonal normalization so dead channels never wash out scale | **DONE** | Implemented & unit-tested in both `ptq_gptq.py` and `nariq/encode/linear.py` |
| F3 | **v5 7-domain leak-disjoint corpora + single-doc padding + assistant `kl_mask`** (`text/`) | 3,211 calib / 288 eval records, strictly permissive SPDX (ODC-BY removed), `raw_anchor` domain + `long_*` sub-domains; zero cross-doc seam contamination | **DONE (v5 upgraded)** | `shared/calib_7domain.py` + `shared/tests/test_calib_7domain.py` (3/3 PASS against v5 `default_calib`/`default_eval` + legacy alias) |
| F4 | **Wavefront 2-sided Kronecker LDLQ + single-pass sampled-label Fisher `H_out`** (`convert/{twosided,hout}.py`, `budget/fisher_hout.py`) | Exact `tr(H_out Delta H_in Delta^T)` in 1 fwd + 1 bwd pass (huge 9B/27B speedup vs multi-iter YAQA) | **Track A DONE; Track B A/B queued (Stage 4B)** | Track A L0 canary: `4.32x` lower Kronecker loss, `2.44s`; full unrotated 1.76-bit `PTQ1_0` hurt (`80.3` vs `30.9` PPL). Queued to A/B vs iterative YAQA on rotated 2.5/3.0-bit Track B |
| F5 | **Fused 1-backward-pass Fisher sensitivity + `H_out`** (`budget/{fisher_sens,fisher_hout,fisher_math}.py`, FITQ 2.0) | Replaces v1 2-point probe + separate `H_out` pass with ONE backward pass producing both sensitivity curves and `H_out` (hours saved at 9B/27B) | **Queued (Stage 4B)** | Benchmark against NariQ 2-pass `gradpass` + 4-iter YAQA on `Qwen3.5-2B` before scaling to 9B/27B |
| F6 | **`@register_family` multi-arch plugin pattern** (`convert/families/`) | Cleanly decouples model-specific layer naming/norms/attention from quantizer core (30 families in FITQ 2.0.1) | **Queued (Stage 5.3)** | Apply when extending Track A & Track B to cached `Llama-3.2-3B` / `Qwen3-4B` |
| F7 | **Activation-weighted output-energy row scales (`gamma_H`, FITQ `v2.0.1` `8d7f7f2`)** (`convert/trellis.py`) | Scales post-rounding scales by `clamp(sqrt(tr(W H W^T) / tr(Q H Q^T)), 1.0, 1.50)` to undo least-squares amplitude shrinkage at `+0 B` storage/runtime cost without anisotropic overshoot | **DONE & GPU-VERIFIED (both tracks)** | Track A (`ptq_gptq.py --energy-preserve h`): new PTQ floor **`convs12 PPL 30.93 -> 26.02 (-15.9%)`, `KL 2.418 -> 2.253 (-6.8%)`, `agree 48.0% -> 49.0%`** (`+0 B`). Track B (`linear.py --energy-preserve h`, 2.5 bpw untuned): **dev KL `0.2053 -> 0.2038 (-0.69%)`** (`gamma_H` mean `1.0053` at 2-bit -> `1.0001` at 5-bit, `0` overshoot) |
| F8 | **Combined orthogonal shrink-direction KL pricing (`K_l`, FITQ `v2.0.1` `8d7f7f2`)** (`budget/fisher_math.py`) | Captures coherent scale sensitivity `K_l = 0.5 * E[<g, y_layer>^2]` for free inside 1-bwd Fisher pass and prices `D(w)` via exact least-squares or energy-preserving orthogonal curves | **Allocator DONE; fused capture queued (Stage 4B.2)** | `project_shrink_kl_curve` + `--shrink-kl` / `--energy-preserving` implemented & unit-tested in `encoders/nariq/encode/alloc.py` (`test_alloc.py`) |
| F9 | **`+0 B` post-quantization forward-KL scale healing** (`fitq/heal/`) | Tunes native FP32 `s_row` scales via forward KL against BF16 teacher with reversible sidecar and general safety guard | **Reference** | Cross-reference against Track B `tune.py` and Stage `4A.3` M3 fortified-teacher KL distillation |

---

## 3. Master Ordered Task & Test Plan

### Stages 0-3: Completed Baseline & Unfortified 2B Proof (DONE)

| ID | Deliverable | Verified Result |
|---|---|---|
| `0.1-0.7` | Inventory, `Qwen3.5-2B` weight audit, `submodules/fitq` spec check, NariQ encoder setup & CPU build | All 36 `in_proj_a/b` flagged low-stable-rank (2.23-3.89); 14 dead rows in `L0.in_proj_qkv`; `L1/L2` `row=1201` outlier (4.3x p99); `fitq` 19/19 PASS |
| `1.1-1.4` | Wavefront 2-sided Fisher `H_out`, FP64 `block_ldl` + live-only Hessian prep, `calib_7domain.py`, `fact_audit.py` + `score_gguf.py` | All CPU self-tests + 1-layer & 4-layer GPU canaries PASS; `Qwen3.5-2B` BF16 32-fact smoke baseline: **29/32 (90.6%)**, **11 weak/dark memories** |
| `2.1` | Track A `PTQ1_0` floor sweep (4 full 2B arms) | Winner: `ptq_1s_opt_pe` (`--propagate --embed-gptq`): **`convs12 PPL 30.91`, `KL 2.418`, `agree 48.0%`** (226x drop vs naive `Q(base)` `6,995`). Naive `repair_row_outliers(3.0)` hurt (`41.69`); unrotated 2-sided Fisher hurt (`80.26`). |
| `2.2` | Track A QAT GPU proof & VRAM bench | `proof.py` ALL PASS (LSQ scale-grad `7.59e-8`); chunked `T.EMBED` Adam & `_sq_norm_f64` -> **18.5 GB peak VRAM, 0 OOMs, 1,600 tok/s** with live BF16 teacher; exact PyTorch (`8.290`) <-> `llama.cpp` (`8.2895`) parity; fixed `L/S` across `freeze_trits` unfreeze & bin-clamped `--init-continuous-from`. |
| `2.3-P1` | Track A Pilot P1 (3M tok, `threshold` + `lsq` + BF16 KL, 1.06 h) | `pilot_p1.gguf` (`398.8 MiB`): **`convs12 PPL 4.8618`, `KL 0.605`, `agree 73.3%`, `800.4 tok/s`** (beats prior 3M-tok pilots `5.64 / 0.76`; cosine LR choked at `nnz=69.8/128`, `fact_audit 3.1%`). |
| `3.1` | NariQ CUDA build (`sm_89`) & full test suite | **76/76 `nariq/encode/tests` PASS (0 skipped, 91.6s)**, **2/2 CUDA `ctest` PASS**. |
| `3.2` | End-to-end unfortified `Qwen3.5-2B` NariQ (`3.0` & `2.5 bpw`) | Fixed tied-embedding untied `lm_head` accounting in `alloc.py` (`a6336c9`).<br>- `nariq-2b-3.0.gguf` (`860.7 MiB`, `2.9998 bpw`): dev KL `0.0473 -> 0.0464 -> 0.0365`; CPU==CUDA `ppl 7.455`; `check_kl` `2.2%`; **`README PPL 8.96`, `89.7%` fact ret (3 lost), `75%` weak ret**.<br>- `nariq-2b-2.5.gguf` (`718.2 MiB`, `2.4996 bpw`): dev KL `0.1031 -> 0.0965 -> 0.0804`; CPU==CUDA `ppl 7.671`; `check_kl` `1.2%`; **`README PPL 9.37`, `51.7%` fact ret (14 lost), `37.5%` weak ret**. |
| `3.3` | Unified cross-track `llama-bench` + same-text PPL | Complete measured table populated in Section 4 below. |

---

### Stage 4A: Model-Specific Below-SNR Fortification (`platos_key` + Curvature/Teacher SNR Boosting) -- IMMEDIATE PRIORITY

*Why this is first:* Our unfortified `nariq-2b-2.5.gguf` (`718 MiB`) retains near-BF16 fluency (`README PPL 9.37` vs `8.61`), yet drops from `89.7% -> 51.7%` factual retention (`37.5%` on weak memories). With `sequential + bands + yaqa` already cached on disk, `2.5 bpw` is a fast (~12-15 min/arm), high-contrast microscope to test fortification rigorously before scaling.

| ID | Task | Compute | Pass / Fail Exit Gate |
|---|---|---|---|
| `4A.1` | **DONE** -- Built `shared/build_popqa_bench.py`, mined 600 PopQA facts on `Qwen3.5-2B` BF16 -> 3 disjoint-subject buckets (`target_weak` 100 = 60 fragile + 40 dark, `paraphrase_holdout` 100 Prompt B, `untouched_control` 100) saved in `$QUANT_WORK_ROOT/evals/popqa_3bucket.json`, and scored BF16 + unfortified `nariq-2b-3.0`, `nariq-2b-2.5`, public `PTQ1_0` ref, and `pilot_p1`. | Done | **PASS:** Even at `3.0 bpw` (`KL 0.046`), NariQ keeps `87.8%` of `untouched_control` while losing `50%` of `target_weak`; at `2.5 bpw`, it loses `55%` of `target_weak` (`29%` acc) and drops `paraphrase_holdout` to `13%`. |
| `4A.2` | **DONE** -- Built `shared/fortify_popqa.py` comparing **D1 (self-primed, zero external donor)** vs **D2 (sibling donor `Qwen3.5-9B -> 2B`**, `n_cal=2500`, `pca512_ls` `cos=0.866`, `top1=0.96`). Matched-prefix **D1** at `L8` (`full_attention`, `mp_raw`, `u=pa`, `tau=0.60`, `alpha=1.0`, zero donor, zero hooks) decisively beat closed-form `D2` (`9B` had high alignment residual `rel_err=0.50` on hybrid GDN layers): zero-hook FWSP lifted `paraphrase_holdout` **`23% -> 32%` (`+10/-1`, `+9` net, beating `9B`'s `28%`)**, `target_weak` `60% -> 61%`, `untouched_control` `41% -> 41%` (`+0`, `bg_max=0.0006`). Exported vanilla `uniform_pad=True` (`d_ff=6400`) HF checkpoint to `$QUANT_WORK_ROOT/fortify/qwen35_2b_fwsp_u6400` and verified exact `AutoModelForCausalLM` reload parity. | Done | **PASS:** Zero-hook FWSP checkpoint verified bit-for-bit on vanilla HF reload (`61% / 32% / 41%`, `0` control regression). |
| `4A.2b` | **QUEUED (pending GPU) -- Global Cayley-Stiefel `teacher_kl` / `jepa` Refinement (`platos_key/jepa.py`) for Label-Free Scalable Donor `D2`:** Closed-form Procrustes (`4A.2`) wasted alignment capacity on syntax/GDN directions (`rel_err=0.50`). Run a 1-min GDN checkpointing canary on `Qwen3.5-2B`, then refine the `Qwen3.5-9B -> 2B` `ProcrustesMap` (and optionally a 2-3 donor ensemble using cached `Qwen3.5-9B` + `Llama-3-8B` + `Mistral-7B-v0.3`) via `refine_procrustes_jepa` (`orthogonal_map="cayley"`, comparing `teacher_kl` top-256 KL vs `jepa`) on disjoint PopQA calibration pairs. Exports back to a standard immutable `ProcrustesMap` (`kappa == 1`, zero target answer labels needed, scales to thousands of weak entities via `SubjectDeltaBank` on the BF16 teacher only). | GPU (~10-15 min; 1-min canary first) | `row_orth_err <= 1e-5`; beats closed-form `D2` (`-1 / +0`) cleanly on `popqa_3bucket.json` (`target_weak` + `paraphrase_holdout`) with `<= 1%` control drift. Compare head-to-head vs `D1 FWSP` (`+1 / +9`) and plug winner into `M3b`. |
| `4A.3` | **IN PROGRESS (`M1` & `M3` DONE; `M2` & `M3b` queued)** -- Built `calib_7dom_plus_popqa_a.npz` (100 `target_weak` Prompt A facts strictly in `calibration`; `dev`/`reserve` identical) and added `--keep-plain` + `--fact-group/--fact-share` (`0.15`) to `encoders/nariq/encode/`. Ran **M1** and **M3** at exact `2.4996 bpw` (`729 MB`, `0 MB` overhead, CPU+CUDA `check_compat` PASS, `check_kl` `1.2-1.4%` parity):<br>- **M1 (Factual Calib + Alloc + Tune, 0 MB overhead):** `target_weak` `29% -> 46%` (`73.3%` ret), `paraphrase_holdout` `13% -> 18%`, `untouched_control` `30% -> 40%` (`92.7%` ret), `check_kl=0.0967`.<br>- **M3 (D1 FWSP-Fortified BF16 Teacher -> Unfortified 2.5 bpw Student, 0 MB overhead):** **`target_weak` `29% -> 52%` (`78.3%` ret, +23 pts)**, **`paraphrase_holdout` `13% -> 25%` (+12 pts, beats BF16 23% and 3.0 bpw 19%)**, **`untouched_control` `30% -> 42%` (`92.7%` ret, beats BF16 41% and 3.0 bpw 36%)**, `check_kl=0.0969` (`1.2%` parity).<br>- **M3b (Cayley-Stiefel `teacher_kl`/`jepa` Donor-Fortified Teacher -> Unfortified 2.5 bpw Student, 0 MB overhead):** Attach `4A.2b` `SubjectDeltaBank` to BF16 teacher only (no MLP width limit, zero target answer labels) and distill into unfortified `2.5 bpw` student; test scaling beyond 100 entities (PopQA + LAMA).<br>- **M2 (Pre-Quant FWSP + 1 Protected Plain BF16 MLP Layer `layers.7.mlp`):** Script ready (`shared/run_stage4a3_matrix.sh m2`). | GPU (~15 min for `M2`, ~12 min for `M3b`) | **M3 EXCEEDS GATE:** Beats unfortified `2.5 bpw` AND `3.0 bpw` on all 3 PopQA buckets and beats BF16 on unseen `paraphrase_holdout` & `untouched_control` with `0 MB` GGUF overhead. Complete `M2` and `M3b` to close the full matrix. |
| `4A.4` | **Track A Pilot P2 (`keep86_floor`) + Winning Fortification on `1.76 bpw` (`PTQ1_0`):**<br>- **P2a (Unfortified `keep86_floor`):** Run `qat.py` from `ptq_1s_opt_pe_ep_h` (`26.02` PPL floor) with `--quant-mode keep86_floor` (`nnz >= 86/128`) and `--schedule flat` / `6M` tokens (~1.5 h GPU) to break past `pilot_p1` (`4.86` PPL) toward `< 3.6` PPL & functional factual recall.<br>- **P2b (Fortified `PTQ1_0`):** Apply the winning `4A.3` fortification (`M1`/`M2`/`M3`) to the `P2a` recipe and measure exact 3-bucket PopQA retention + `convs12` PPL + GSM8K/IFEval. | GPU (~1.5 h per arm; run 20-update canary first) | `P2a` beats `pilot_p1` (`convs12 PPL < 3.8`, `KL < 0.40`, functional PopQA recall); `P2b` confirms whether the winning fortification transfers across codecs (`native_trellis` -> `PTQ1_0`). |

---

### Stage 4B: FITQ 2.0.1 Scaling & Quality Multipliers on Track A & Track B (Before 9B / 27B)

*Why here:* Once the 2B quality + fortification recipe is locked, validating FITQ 2.0.1's `+0 B` energy-preserving scales (`gamma_H`) and fused 1-backward-pass Fisher (`H_out` + sensitivity + `K_l` shrink-KL pricing) on 2B improves low-bit KL and cuts 9B/27B encode time by `3-5x` without sacrificing factual retention.

| ID | Task | Compute | Pass / Fail Exit Gate |
|---|---|---|---|
| `4B.1` | **Single-Pass Fisher `H_out` + `gamma_H` (`--energy-preserve h`) A/B on Track B (`2.5` & `3.0 bpw`) and Track A PTQ:** `gamma_H` GPU A/B **PASS** on both tracks (Track A PTQ floor **`30.93 -> 26.02` PPL / `KL 2.418 -> 2.253`**; Track B 2.5 bpw untuned **dev KL `0.2053 -> 0.2038`** at `+0 B`). Remaining: wire FITQ 2.0's 1-forward + 1-backward sampled-label Fisher `H_out` into NariQ's `reencode.py` and compare vs stock 4-iter YAQA Sketch A on `Qwen3.5-2B`. | GPU (~15 min remaining) | `gamma_H` **PASS** on both tracks; Fisher `H_out` within `<= 2%` of YAQA's `check_kl` and 3-bucket PopQA retention at `>= 2x` faster wall time. |
| `4B.2` | **Fused 1-Backward-Pass Fisher Sensitivity + `K_l` Shrink-KL Pricing (`alloc.py --shrink-kl`) vs. 2-Pass `gradpass`:** Capture `F_noise` and coherent scale sensitivity `K_l = 0.5 * E[<g, y_layer>^2]` inside the single Fisher backward pass (`fitq/budget/{fisher_sens,fisher_math}.py`), feed `K_l` into `nariq/encode/alloc.py --shrink-kl` (already implemented), and compare bit assignment, KL, and PopQA retention vs 2-pass `gradpass`. | GPU (~15 min) | Matches or beats 2-pass `gradpass` KL within `<= 3%` and PopQA retention within noise at `>= 3x` faster allocation pass. |

---

### Stage 5: Scaling to Larger Models (`4B` / `9B` / `27B`) & Second Architecture

Executed after Stage 4A & 4B gates pass on `Qwen3.5-2B`:

| ID | Task | Compute / Notes | Exit Gate |
|---|---|---|---|
| `5.1` | **Scale Verified Fortified Pipeline to Cached `Qwen3.5-4B` & `Qwen3.5-9B` (Local RTX 4090):** Add linear-attention V-head row reordering for Track A (`n_kv != n_v` on 9B); run full `Audit -> Mine Weak PopQA -> Fortify -> Quantize (Track B 3.0/2.5 bpw & Track A PTQ/QAT) -> 3-Bucket Gate` locally using cached `Qwen--Qwen3.5-4B` and `unsloth--Qwen3.5-9B`. | Local 24 GB VRAM (layer-streamed); outputs in `QuantEncodingWork/` | Both 4B and 9B beat unfortified baselines on 3-bucket PopQA retention with near-BF16 KL and verified CPU==CUDA GGUF parity. |
| `5.2` | **Scale to `Qwen3.8-27B` (`native_trellis` 3.0/2.5 bpw & Track A):** Apply Stage 4A/4B winning fortification + speedups into `cloud/run_all.sh` (96 GB GPU VM or local 24 GB layer-streamed path); evaluate on disjoint coding + math + 3-bucket PopQA. | Decide local vs cloud 96 GB after `5.1` timings | Near-BF16 parity across agentic coding, math, and factual retention. |
| `5.3` | **Multi-Architecture Extension (`@register_family` from `submodules/fitq`):** Factor Qwen3.5 specifics into an `ArchSpec` plugin registry; validate full `Audit -> Fortify -> Quantize -> Gate` on a second cached dense family (`meta-llama--Llama-3.2-3B` or `Qwen--Qwen3-4B`, donor `Meta-Llama-3-8B` / `Qwen3-8B`). | Local RTX 4090 | End-to-end green on a non-Qwen3.5 architecture in unified `llama.cpp`. |

---

## 4. Measured Cross-Track Benchmark Table (`Qwen3.5-2B` on 1x RTX 4090)

| Model / Format | Runtime | bpw | Size (MiB) | README PPL | `convs12` PPL | KL to BF16 | 32-Fact Acc / Ret (`a_only`) | Weak Fact Ret | 4090 `tg128` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Qwen3.5-2B` BF16 | `llama.cpp` | 16.0 | 3,707 | **8.61** | 2.66 | 0.000 | 90.6% / 100% (0) | 100% (11) | 216.9 / 205.7 t/s |
| Public `PTQ1_0` 2B (benchmark ref) | `unified llama.cpp` | 1.76 | 398.8 | 12.97 | 3.05 | 0.181 | 65.6% / 72.4% (8) | 50.0% | 799.6 t/s (3.69x) |
| **Track A:** `ptq_1s_opt_pe` (PTQ only) | `unified llama.cpp` | 1.76 | 398.8 | 96.05 | 30.93 | 2.418 | 0.0% / 0.0% (29) | 0.0% | ~800 t/s |
| **Track A:** `ptq_1s_opt_pe_ep_h` (PTQ + `gamma_H`) | `unified llama.cpp` | 1.76 | 398.8 | -- | **26.02** | **2.253** | -- | -- | ~800 t/s |
| **Track A:** `pilot_p1` (3M tok QAT) | `unified llama.cpp` | 1.76 | 398.8 | 29.50 | **4.86** | 0.605 | 3.1% / 3.5% (28) | 0.0% | **800.4 t/s (3.69x)** |
| **Track B:** `nariq-2b-2.5.gguf` | `unified llama.cpp` | 2.50 | 718.2 | **9.37** | -- | **0.091** | 46.9% / 51.7% (14) | 37.5% | **487.4 t/s (2.37x)** |
| **Track B:** `nariq-2b-3.0.gguf` | `unified llama.cpp` | 3.00 | 860.7 | **8.96** | -- | **0.046** | **84.4% / 89.7% (3)** | **75.0%** | **452.3 t/s (2.20x)** |
| **Track B:** `nariq-2b-max4.4.gguf` (ref) | `unified llama.cpp` | ~4.4 | 1,324 | -- | -- | **0.021** | **93.8% / 96.6% (1)** | **87.5%** | -- |

### 4.1 Stage 4A 3-Bucket Long-Tail PopQA Fortification Table (`Qwen3.5-2B`, 300 facts)

| Model / Arm | bpw | GGUF Size | `target_weak` (100: 60 frag + 40 dark) | `paraphrase_holdout` (100 unseen Prompt B) | `untouched_control` (100 disjoint) | `check_kl` |
|---|---:|---:|---|---|---|---:|
| `Qwen3.5-2B` BF16 (source) | 16.00 | 3,707 MiB | **60.0%** (ref) | **23.0%** (ref) | **41.0%** (ref) | 0.000 |
| `Qwen3.5-9B` BF16 (donor ref) | 16.00 | ~18 GB | 72.0% (+21/-9) | 28.0% (+9/-4) | 61.0% (+20/-0) | -- |
| `Qwen3.5-2B` BF16 + D1 FWSP (`L8`, 0 hooks) | 16.00 | 4.63 GB HF | 61.0% (+6/-5) | **32.0%** (+10/-1, +9 net) | 41.0% (+1/-1, +0 net) | -- |
| Public `PTQ1_0` 2B (benchmark ref) | 1.76 | 398.8 MiB | 39.0% (61.7% ret, -23/+2) | 25.0% (56.5% ret, -10/+12) | 36.0% (78.0% ret, -9/+4) | 0.181 |
| Track A `pilot_p1` (3M tok QAT) | 1.76 | 398.8 MiB | 6.0% (8.3% ret) | 4.0% (4.3% ret) | 4.0% (4.9% ret) | 0.605 |
| Track B `nariq-2b-3.0` (unfortified) | 3.00 | 860.7 MiB | 33.0% (50.0% ret, -30/+3) | 19.0% (60.9% ret, -9/+5) | 36.0% (87.8% ret, -5/+0) | 0.046 |
| Track B `nariq-2b-2.5` (B0 unfortified) | 2.50 | 718.2 MiB | 29.0% (45.0% ret, -33/+2) | 13.0% (52.2% ret, -11/+1) | 30.0% (70.7% ret, -12/+1) | 0.091 |
| **Track B `2.5 bpw` + M1 (Factual Calib/Alloc/Tune, 0 MB)** | **2.50** | **729 MB** | **46.0%** (73.3% ret, -16/+2) | **18.0%** (52.2% ret, -11/+6) | **40.0%** (92.7% ret, -3/+2) | 0.097 |
| **Track B `2.5 bpw` + M3 (FWSP-Teacher KL, 0 MB)** | **2.50** | **729 MB** | **52.0%** (**78.3% ret**, -13/+5) | **25.0%** (**60.9% ret**, -9/+11) | **42.0%** (**92.7% ret**, -3/+4) | 0.097 |
| Track B `2.5 bpw` + M2 (Pre-Quant FWSP + 1 Plain MLP) | ~2.76 | pending | pending GPU | pending GPU | pending GPU | pending |
| Track B `2.5 bpw` + M3b (Cayley-Stiefel `teacher_kl`/`jepa` Donor-Teacher KL, 0 MB) | 2.50 | 729 MB | pending GPU (`4A.2b`) | pending GPU (`4A.2b`) | pending GPU (`4A.2b`) | pending |

---

## 5. Attribution & Operating Rules

- **Attribution & Submodules:** Any code adapted from `submodules/fitq` retains Apache-2.0 attribution (`FITQ by Morrowmake, https://github.com/Morrowmake/fitq`, per Apache-2.0 section 4(d)). `platos-key-for-humans` is included as a git submodule at `submodules/platos-key-for-humans/` (installed editable into `.venv`).
- **Compute Allocation Policy:**
  - **CPU:** Dataset prep/splitting, static weight audits, Procrustes/LDA/FWSP closed-form linear algebra, GGUF format verification, and unit tests.
  - **GPU (RTX 4090):** All neural forward/backward passes, dark-memory mining, hidden-state extraction, PTQ/QAT/trellis encoding, and `llama.cpp` evals. Never run slow transformer passes on CPU when GPU is available.
- **Standing Rules (User-Confirmed):**
  - **Code review before GPU runs:** Review modified code (math, shapes, VRAM, edge cases, unit tests) before launching GPU jobs so GPU time is not wasted.
  - **Small canary tests before long runs:** Always run a small canary test and verify output format, numerical sanity, and speed before committing to multi-hour runs.
  - **Large files off the repo tree:** Write all large artifacts (checkpoints, GGUFs, Hessian/Fisher stores, calib datasets, eval dumps) to `$QUANT_WORK_ROOT`. Keep the git working tree clean of large binaries.
  - **Style:** ASCII punctuation only in code, docs, and commits.
