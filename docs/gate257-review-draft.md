# Draft PR: opt-in Qwen3.5 MoE gate projection fusion

Add `qwen35-moe-gate257` as an independently selectable, default-off OPset
optimization. Combine the 256-way router and one shared-expert gate
projection for BF16 M=1/4 on the experimental Ascend Graph line. Other
shapes keep the native projections. Unknown source revisions are rejected
before changing either module.

## Evidence from the prototype, not from this package

| Workload | B0 | B1 | Observed change |
| --- | ---: | ---: | ---: |
| M=1 projection, three rounds | 9.12–9.39 us | 3.81–4.04 us | 56.34–58.28% lower latency |
| M=4 projection, three rounds | 9.05–9.36 us | 5.46–5.93 us | 34.47–41.31% lower latency |
| Small MMLU200 output throughput | 569.64 tok/s | 576.49 tok/s | +1.20%, one run |
| 4K C8 closed-loop, 300 s | 240 completed | 222 completed | −7.50% |
| 16K C8 closed-loop, 300 s | 120 completed | 116 completed | −3.33% |
| MMLU200 correct | 147/200 | 140/200 | −3.5 percentage points |

Both MMLU200 arms completed all requests; 20 vs. 19 responses were
truncated. The quality drop was observed, but attribution and
quality equivalence are unverified. The runs were not a same-device
paired repeat. These data do not support a general end-to-end speedup.
Do not enable by default or advance to Medium.

## Open validation items

- Benchmark archive and immutable evidence links are pending.
- Verify that the packaged plugin actually reaches the fused projection on
  the pinned NPU runtime and keeps the native fallback. The existing prototype
  measurements do not qualify the packaged integration.
