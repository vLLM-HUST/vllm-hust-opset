# Qwen3.5 Gated DeltaNet pre/post-processing fusion

`qwen35-gdn-prepost-fusion` is experimental and disabled by default. Select it
explicitly with `VLLM_HUST_OPERATOR_OPTIMIZATIONS=qwen35-gdn-prepost-fusion`.

## Scope and mechanism

In `Qwen3.5-35B-A3B` (30 out of 40 decoder layers are Gated DeltaNet
`linear_attention` layers), the non-GEMM pre/post-processing chains around
`npu_causal_conv1d_custom` and `npu_recurrent_gated_delta_rule` /
`chunk_gated_delta_rule` launch 12 separate vector/copy kernels per layer:

1. **Post-conv vertical fusion (`_fused_gdn_post_conv_token_kernel`)**:
   - Eliminates `b.contiguous()` and `a.contiguous()` strided copies in
     `AscendGatedDeltaNetAttention.forward`.
   - Replaces `rearrange_mixed_qkv` (3 strided copies + 1 `torch.cat`),
     `dt_bias.to(float32)` cast, `DeviceOperator.fused_gdn_gating`, and both
     `l2norm_fwd(q)` / `l2norm_fwd(k)` launches (including prefill
     `use_qk_l2norm_in_kernel=False` and mixed decode+prefill) with a single
     single-constexpr token-vectorized Triton Ascend kernel.
2. **Zero-copy strided gated RMSNorm (`torch.ops.vllm.hust_gdn_gated_rmsnorm`)**:
   - Registered via `direct_register_custom_op` (`PrivateUse1`) with `fake_impl`
     for clean `torch.compile` + `FULL_AND_PIECEWISE` ACLGraph capture.
   - Reads the strided `z` view directly from `mixed_qkvz` without an
     intermediate D2D copy, omits unused inference `rstd` allocation/stores, and
     writes `(M, H_v * D_v)` directly for `out_proj`.

## Fail-closed boundaries and rollback

Unsupported shapes, non-power-of-two head dimensions, `310P`, `spec_sequence_masks`,
`pcp_world_size > 1`, `gqa_interleaved_layout=True`, LoRA `in_proj_qkv`, and
non-SiLU / grouped norms fail closed to the unmodified Ascend path. Remove the
ID from `VLLM_HUST_OPERATOR_OPTIMIZATIONS` and restart to roll back.

## Validation methodology

1. Single-operator correctness across BF16/FP16 and aligned/non-aligned token
   counts (`M=1..4096`), verifying finite output, repeat determinism, and
   comparison against native Ascend ops.
2. Synchronized NPU microbenchmarks in **Graph mode (`NPUGraph` replay)** across
   decode capture buckets (`M=1, 2, 4, 8, 16, 32`) and larger shapes (`M=64..2048`),
   plus Eager reference measurements.
3. Matched `B0` (native) vs `B1` (`qwen35-gdn-prepost-fusion`) Graph-mode Small
   MMLU-Pro (`mmlu-fixed200`) quality agreement and closed-loop qualification.
   All raw logs and measured results are stored outside this repository and
   archived to `vllm-hust-benchmark`.
