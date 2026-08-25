# Plan: fix humming `check_tensor_bs2` crash on NVFP4 mixed-quant dense linears

## Problem

Serving `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` with
`--moe-backend humming --linear-backend humming` crashes in the memory-profile
dummy run:

```
RuntimeError: check_tensor_bs2, humming/csrc/launcher/tensor.h:214,
  bs2 must not be none if is_tensor_weight_scale_2
  → humming/ops/__init__.py humming_gemm → torch.ops.humming.launch_kernel
```

Reproduces identically on **stock vLLM 0.27.1 (NGC)** and the **wtdcode dsv4 fork
0.27.1+wtdcode.dsv4.v3** → the bug is in `humming`, not vLLM custom code.
Upstream `inclusionAI/humming` (main=a81c45e, issue/PR tracker, topic branches)
has **no** fix for this.

## Root cause (established)

- In `humming/config/config.py`, `LayerConfig.__post_init__` sets
  `is_tensor_weight_scale_2` / `is_channel_weight_scale_2` from
  `weight_scale_2_type`; a non-`NONE` value is emitted when the vLLM weight
  schema uses the NVFP4 group-scale + extracted-second-scale scheme.
- The ModelOpt NVFP4 checkpoint carries `weight_scale_2` **only on MoE weights**
  (5,935 keys, all `experts.*/shared_experts.*_proj.weight_scale_2`). Dense
  projections (`in_proj/out_proj`, attention q/k/v/o, `mtp.*`) are FP8
  single-scale — **no** `weight_scale_2`.
- vLLM's humming path resolves `weight_scale_2 = getattr(layer,
  meta.weight_scale_2_name, None)` → `None` for dense layers, while the
  compiled kernel config still declares `is_tensor_weight_scale_2=true` → the
  launcher's `check_tensor_bs2` rejects the missing tensor.

## Fix (proposed)

In `humming`, when a layer config demands a 2nd weight scale
(`is_tensor_weight_scale_2` / `is_channel_weight_scale_2`) but no
`weight_scale_2` tensor is supplied, backfill an **identity** tensor —
mirroring `humming/transform.py`, which already synthesizes `torch.ones(...)`
for a missing `weight_scale_2` at bake time.

- Tensor-type scale_2 (dense): `torch.ones(1, dtype=float32)` (bs2 expects
  shape `{1}` for `gemm_type=dense`, `{num_experts}` otherwise).
- Verification that this is *correct* (not masking): the checkpoint genuinely
  has no second scale on these dense layers, so identity is accurate; MoE
  layers are unaffected (their `weight_scale_2` is baked and non-None).

### Exact scope / where

Smallest correct change: guard in `humming/ops/__init__.py::humming_gemm`
(and `launch_kernel`) OR `humming/layer.py::forward_layer`. Prefer doing it in
`humming_forward`/`forward_layer` where the meta is available, so the flag and
the tensor are reconciled in one place. Confirm exact emission site with the
standalone repro first.

## Steps

1. [DONE-ish] Confirm no upstream fix (main + PRs/issues + topic branches). ✅
2. Standalone repro:
   a. Capture the real failing `layer_config`/compute/tuning + tensor
      shapes/dtypes from a patched ~3-min stock run (sitecustomize hook).
   b. Replay `ops.humming_gemm` with `weight_scale_2=None` → expect the same
      `check_tensor_bs2` (repro); with `weight_scale_2=torch.ones(1)` → passes
      bs2 check (fix concept proven).
3. Implement fix in repo + unit test guarding both dense (tensor-scale_2) and
   MoE (baked scale_2) paths.
4. Bump dev version → `0.1.14.dev4`; build cu130 (stock) + cu132 (dsv4)
   native wheels; upload to devpi `jp7/cu132`.
5. Rebuild `vllm-openai-humfix:0.1.14.dev4` and `vllm-dsv4-humfix:0.1.14.dev4`.
6. Programmatic verify (pytest + precompiled-launcher load + scale_2 backfill
   path); then **real serve** on stock image → expect startup-complete; then
   repeat on dsv4 image. Hand serve back to user.
7. Keep plan doc **untracked** (out of commits). Repair `git status` (unstaged
   state from earlier partial commit).

## Risks / notes

- Backfill must be identity **only when a real second scale is absent** — do
  not overwrite an actually-present `weight_scale_2`.
- `bs2` for tensor scale_2 expects `{1}` per expert-dense; verify dtype float32.
- Channel-scale_2 path (`is_channel_weight_scale_2`) must also be covered if
  the failing config turns out channel instead of tensor.

## VALIDATED: Root cause + fix (2026-08-25, stock image)

**Root cause (final):** vLLM 0.27.1 ModelOpt-NVFP4 **humming MoE bake drops the per-expert global scale**.

- `ModelOptNvFp4FusedMoE.process_weights_after_loading` bakes with real `layer.w13_weight_scale_2` (loaded from checkpoint `weight_scale_2`, ~8.65e-05), but
- `oracle/nvfp4.py::convert_to_nvfp4_moe_kernel_format` HUMMING branch re-reads `getattr(layer, "w13_global_scale"/"w2_global_scale", None)` (modelopt names the param `*_weight_scale_2`, not `*_global_scale`) → `None`,
- the returned `w13_scale_2=None` is `replace_parameter(layer, "w13_weight_scale_2", None)` → **param stripped**,
- humming forward later reads `w13_weight_scale_2=None` → `LayerConfig` demands TENSOR scale_2 → `check_tensor_bs2` (tensor.h:214).

**Fix (one compact patch in `oracle/nvfp4.py` HUMMING branch, both forks):** when `*_global_scale` is None, fall back to `*_weight_scale_2`, and alias `layer.w*_global_scale = value` so `humming_utils` reads (make_humming_moe_quant_config) also succeed. Real per-expert global scale is numerically required; identity/ones is NOT acceptable.

**Evidence (end-to-end, stock `vllm-openai-humfix:0.1.14.dev2`, runtime patch via fix_scale2.py):**

- Engine init 275.16 s, DSpark CUDA graphs 4/4, `Application startup complete`, `/v1/models` OK.
- Real completion: "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital" (coherent → numerics correct).
- No `check_tensor_bs2` / EngineCore failure.

**Remaining:** bake `oracle/nvfp4.py` patch into dev4 images (`vllm-openai-humfix:0.1.14.dev4`, then `vllm-dsv4-humfix:0.1.14.dev4`); port patch to dsv4's vllm copy; re-run serve on dsv4; cleanup validation container `humfix-fixctl`.

## CLOSED: not proceeding with humming kernels (2026-08-25)

User measured plain vLLM serve (no humming) at **~65 tok/s** vs humming MoE/linear
backend + this fix at **~55 tok/s** on the same Box/AGX Orin. Throughput decided it:
the NVFP4 MoE is tiny (A3B), so humming's dispatch overhead beats its compute win.
humming-kernel effort dropped for this model; no dev4 image baked (scratch
`~/humming-fix/bake` removed). The `check_tensor_bs2` root cause + fix above remain
valid/documented if ever needed. Containers cleaned up (GPU/8000 free).
