# Qwen3.5 MoE gate projection fusion

`qwen35-moe-gate257` is experimental and disabled by default. Select it
explicitly with `VLLM_HUST_OPERATOR_OPTIMIZATIONS`. It combines the router
and shared-expert gate projections on the pinned Ascend Graph source line
for eligible BF16 `M=1/4` inputs. Other shapes keep the native projections.
Remove the ID and restart to roll back.

The prototype methodology compares native and fused projection timing,
Small MMLU output and answer agreement, and closed-loop Graph load.
The observed quality difference has not been attributed to the
optimization; quality equivalence and packaged NPU behavior are not
established. Benchmark custody and immutable evidence links are pending.
Do not enable by default or advance to Medium on this evidence.
