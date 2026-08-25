# vLLM NVFP4 + humming MoE: per-expert global scale fix

Captured so the working fix is not lost. See also `patches/vllm-oracle-nvfp4-moe-scale2.patch`.

## Problem

Serving `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` on Jetson AGX Orin
(sm_87) with `--moe-backend humming --linear-backend humming --quantization modelopt_fp4`
crashed on the first MoE forward (memory-profile dummy run):

```
RuntimeError: check_tensor_bs2, /src/humming/csrc/launcher/./tensor.h:214,
  bs2 must not be none if is_tensor_weight_scale_2
  -> humming/ops/__init__.py::humming_gemm -> torch.ops.humming.launch_kernel
```

Reproduced identically on stock vLLM 0.27.1 (NGC image) and the wtdcode dsv4 fork,
so the bug is in the vLLM NVFP4-humming MoE weight plumbing, not in vLLM custom fork code.
No upstream (inclusionAI/humming) fix exists.

## Root cause

Nemotron-3.5-30B-A3B-NVFP4 MoE `w13`/`w2` projections are W4A16-NVFP4: packed fp4
weight, per-channel fp8 scale, **and** a per-expert scalar global scale
(`weight_scale_2`, ~8.65e-05; 5,935 checkpoint keys). The global scale is
numerically required: `FP8_MAX = activation_abs_max * global_scale[expert_id]`.

- `ModelOptNvFp4FusedMoE.process_weights_after_loading` bakes the layer with the
  **real** `layer.w13_weight_scale_2` / `layer.w2_weight_scale_2` (loaded from the
  checkpoint via `uses_weight_scale_2_pattern()` → `_load_per_tensor_weight_scale`).
- `oracle/nvfp4.py::convert_to_nvfp4_moe_kernel_format` **HUMMING** branch then
  re-reads the global scale under `getattr(layer, "w13_global_scale"/"w2_global_scale", None)` —
  but ModelOpt keeps it under the name `*_weight_scale_2`, so both reads return `None`.
- The convert returns `None` for scale_2, and
  `replace_parameter(layer, "w13_weight_scale_2", None)` **strips the loaded param**.
- humming's forward later reads `layer.w13_weight_scale_2 = None`, yet its
  `LayerConfig` (W4A16-NVFP4 schema) sets `weight_scale_2_type=TENSOR`, so the
  launcher's `is_tensor_weight_scale_2` check rejects the missing `bs2` tensor.

Why not identity-backfill: the global scale is **real** (`~1e-4`); forcing 1.0
silently corrupts outputs. The fix must pass the real per-expert value.

## Fix

One compact change in `vllm/model_executor/layers/fused_moe/oracle/nvfp4.py`, in
`convert_to_nvfp4_moe_kernel_format`'s `NvFp4MoeBackend.HUMMING` branch: when
`*_global_scale` is absent, fall back to the ModelOpt name `*_weight_scale_2`, and
alias it back onto `layer.w*_global_scale` so the humming oracle and
`humming_utils.make_humming_moe_quant_config` reads also succeed.

Apply from the vLLM repo root:

```bash
git apply patches/vllm-oracle-nvfp4-moe-scale2.patch
```

## Validation (end-to-end, stock image)

- Engine init 275.16 s; DSpark CUDA graphs captured 4/4; `Application startup complete`;
  `/v1/models` served.
- Real completion: "The capital of France is Paris. The capital of Germany is
  Berlin. The capital of Italy is Rome. The capital" → coherent output (numerics correct).
- No `check_tensor_bs2` / EngineCore failure.

## Status note (perf decision, 2026-08-25)

This fix makes the humming NVFP4 MoE path **work correctly**, but on this model/box
it is not faster: ~55 tok/s (humming + fix) vs ~65 tok/s (plain vLLM NVFP4 MoE, no
humming flags). The A3B MoE is tiny, so humming's dispatch overhead outweighs its
compute win. Current serving uses plain vLLM (no `--moe-backend humming`). This patch
is preserved for correctness/completeness and in case a larger-MoE model makes the
humming kernel worthwhile.
