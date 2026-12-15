# Experiments

The scripts in this directory are reference entry points for reproducing the
benchmark-hosted evidence on a separately prepared Ascend environment. They do not
download models or mutate system packages.

## Persistent MatMul allocation

- `persistent_matmul_empty/correctness.py`: shape/dtype/tail correctness gate.
- `persistent_matmul_empty/run_e2e.sh`: matched model benchmark entry point.
- `persistent_matmul_empty/run_profile.sh`: operator profiling entry point.
- `persistent_matmul_empty/prepare_datasets.py`: deterministic dataset subset.

## Linear + SwiGLU fusion

The fused-kernel implementation and graph matcher live under
`src/vllm_hust_operator_optimizations/optimizations/`. Compact synchronized
operator samples and the matched model-level result are under
[the frozen benchmark directory](https://github.com/vLLM-HUST/vllm-hust-benchmark/tree/819b1975f346dca514f58880ca62518850100b2d/archive/mod-git-20261022/vllm-hust-opset/snapshot/results/linear_swiglu_graph/). The environment-specific service orchestration
is intentionally not embedded because it contained server-local paths; follow
[`docs/benchmark-methodology.md`](../docs/benchmark-methodology.md) and provide
all paths explicitly in your runner.

Every new optimization should add an independent experiment directory, a
portable runner and evidence-boundary documentation. Write outputs outside this
repository and submit measurements to benchmark.

## Qwen3.5 Gated DeltaNet pre/post-processing fusion

- `qwen35_gdn_prepost_fusion/correctness_and_bench.py`: BF16/FP16 shape/dtype
  correctness gate and synchronized `NPUGraph` / Eager microbenchmark.
- `qwen35_gdn_prepost_fusion/profile_ops.py`: `torch_npu.profiler` hardware
  kernel-level profiling proof in `NPUGraph` mode.
- `qwen35_gdn_prepost_fusion/run_small_mmlu200.py`: portable matched `B0`/`B1`
  Graph-mode (`FULL_AND_PIECEWISE`) runner for Small MMLU-Pro and continuous
  qualification (all model, SDK, protocol, and output paths must be passed
  explicitly; write outputs outside this repository).
