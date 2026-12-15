"""Single-operator correctness and Graph/Eager microbenchmark for qwen35-gdn-prepost-fusion."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import vllm_ascend.ops  # noqa: F401
from vllm.model_executor.layers.fla.ops.l2norm import l2norm_fwd as vllm_l2norm_fwd
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.utils import enable_custom_op

from vllm_hust_operator_optimizations.optimizations.qwen35_gdn_prepost_fusion import (
    _get_kernels,
    _num_vectorcores,
)


def _device_operator():
    enable_custom_op()
    from vllm_ascend.device.device_op import DeviceOperator

    return DeviceOperator


def _make_native_and_fused(
    M: int,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_out: torch.Tensor,
    core_out: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    fused_post_conv,
    fused_norm,
):
    def run_native():
        _, z = qkvz.split([4096, 2048], dim=-1)
        z = z.reshape(M, 16, 128)
        b, a = ba.chunk(2, dim=-1)
        b = b.contiguous()
        a = a.contiguous()
        q0, k0, v0 = torch.split(conv_out, [1024, 1024, 2048], dim=-1)
        cat0 = torch.cat([q0.reshape(-1), k0.reshape(-1), v0.reshape(-1)], dim=0)
        q_sz = M * 1024
        q = vllm_l2norm_fwd(cat0[:q_sz].view(1, M, 8, 128))
        k = vllm_l2norm_fwd(cat0[q_sz : 2 * q_sz].view(1, M, 8, 128))
        v = cat0[2 * q_sz :].view(1, M, 16, 128)
        g, beta = _device_operator().fused_gdn_gating(A_log, a, b, dt_bias)
        y = layer_norm_fwd_npu(
            core_out.reshape(-1, 128),
            norm_w,
            None,
            1e-6,
            z=z.reshape(-1, 128),
            group_size=None,
            norm_before_gate=True,
            is_rms_norm=True,
        )[0].reshape(M, 2048)
        return q, k, v, g, beta, y

    def run_fused():
        _, z = qkvz.split([4096, 2048], dim=-1)
        z = z.reshape(M, 16, 128)
        b, a = ba.chunk(2, dim=-1)
        q, k, v, g, beta = fused_post_conv(
            conv_out, b, a, A_log, dt_bias, 8, 16, 128, 128
        )
        y = fused_norm(core_out, z, norm_w, 1e-6)
        return q, k, v, g, beta, y

    return run_native, run_fused


def _bench_graph(fn, warmup: int = 20, iters: int = 400, rounds: int = 3) -> list[float]:
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(warmup):
            fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out = fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            graph.replay()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6 / iters)
    _ = out
    return samples


def _bench_eager(fn, warmup: int = 20, iters: int = 200, rounds: int = 3) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6 / iters)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--include-eager", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    torch.manual_seed(2026)
    fused_post_conv, fused_norm = _get_kernels()

    correctness_report = []
    shapes = [1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 64, 127, 128, 512, 2048]
    for dt_name, dt in (("bfloat16", torch.bfloat16), ("float16", torch.float16)):
        A_log = torch.randn(16, device=dev, dtype=torch.float32)
        dt_bias = torch.randn(16, device=dev, dtype=dt)
        norm_w = torch.randn(128, device=dev, dtype=dt) + 1.0
        tol = 1e-2 if dt == torch.bfloat16 else 5e-3
        max_diffs = {"q": 0.0, "k": 0.0, "v": 0.0, "g": 0.0, "beta": 0.0, "y": 0.0}
        for M in shapes:
            qkvz = torch.randn(M, 6144, device=dev, dtype=dt)
            ba = torch.randn(M, 32, device=dev, dtype=dt)
            conv_out = torch.randn(M, 4096, device=dev, dtype=dt)
            core_out = torch.randn(M, 16, 128, device=dev, dtype=dt)
            run_native, run_fused = _make_native_and_fused(
                M, qkvz, ba, conv_out, core_out, A_log, dt_bias, norm_w,
                fused_post_conv, fused_norm,
            )
            refs = run_native()
            opts = run_fused()
            opts2 = run_fused()
            for name, ref, opt, opt2 in zip(("q", "k", "v", "g", "beta", "y"), refs, opts, opts2, strict=True):
                assert torch.isfinite(opt).all(), f"non-finite {dt_name} M={M} {name}"
                assert torch.equal(opt, opt2), f"non-deterministic {dt_name} M={M} {name}"
                diff = (ref.float() - opt.float()).abs().max().item()
                max_diffs[name] = max(max_diffs[name], diff)
                bound = 1e-5 if name == "g" else (0.0 if name == "v" else tol)
                assert diff <= bound, f"{dt_name} M={M} {name} diff={diff} > {bound}"
        correctness_report.append({"dtype": dt_name, "shapes": shapes, "max_abs_diff": max_diffs, "passed": True})
        print(f"[PASS] {dt_name} correctness/determinism ({len(shapes)} shapes): {max_diffs}")

    dt = torch.bfloat16
    A_log = torch.randn(16, device=dev, dtype=torch.float32)
    dt_bias = torch.randn(16, device=dev, dtype=dt)
    norm_w = torch.ones(128, device=dev, dtype=dt)
    bench_shapes = [1, 2, 4, 8, 16, 32, 64, 128, 512, 2048]
    graph_rows = []
    eager_rows = []

    print(f"\n=== GRAPH MODE (NPUGraph Replay, {args.rounds} rounds, vector_cores={_num_vectorcores()}) ===")
    for M in bench_shapes:
        qkvz = torch.randn(M, 6144, device=dev, dtype=dt)
        ba = torch.randn(M, 32, device=dev, dtype=dt)
        conv_out = torch.randn(M, 4096, device=dev, dtype=dt)
        core_out = torch.randn(M, 16, 128, device=dev, dtype=dt)
        run_native, run_fused = _make_native_and_fused(
            M, qkvz, ba, conv_out, core_out, A_log, dt_bias, norm_w,
            fused_post_conv, fused_norm,
        )
        nat_s = _bench_graph(run_native, rounds=args.rounds)
        fus_s = _bench_graph(run_fused, rounds=args.rounds)
        nat_mean, fus_mean = statistics.mean(nat_s), statistics.mean(fus_s)
        nat_std = statistics.stdev(nat_s) if len(nat_s) > 1 else 0.0
        fus_std = statistics.stdev(fus_s) if len(fus_s) > 1 else 0.0
        row = {
            "M": M,
            "native_us_mean": nat_mean,
            "native_us_std": nat_std,
            "fused_us_mean": fus_mean,
            "fused_us_std": fus_std,
            "speedup": nat_mean / fus_mean,
            "saved_30_layers_ms": (nat_mean - fus_mean) * 30.0 / 1000.0,
            "native_samples_us": nat_s,
            "fused_samples_us": fus_s,
        }
        graph_rows.append(row)
        print(
            f"Graph M={M:4d} | Native={nat_mean:6.2f}+/-{nat_std:4.2f}us "
            f"| Fused={fus_mean:5.2f}+/-{fus_std:4.2f}us "
            f"| Speedup={row['speedup']:5.2f}x | Saved(30L)={row['saved_30_layers_ms']:5.2f}ms"
        )
        if args.include_eager:
            en = _bench_eager(run_native, rounds=args.rounds)
            ef = _bench_eager(run_fused, rounds=args.rounds)
            en_m, ef_m = statistics.mean(en), statistics.mean(ef)
            eager_rows.append({
                "M": M,
                "native_us_mean": en_m,
                "fused_us_mean": ef_m,
                "speedup": en_m / ef_m,
                "saved_30_layers_ms": (en_m - ef_m) * 30.0 / 1000.0,
            })

    if args.include_eager:
        print("\n=== EAGER MODE REFERENCE ===")
        for r in eager_rows:
            print(
                f"Eager M={r['M']:4d} | Native={r['native_us_mean']:7.1f}us "
                f"| Fused={r['fused_us_mean']:6.1f}us | Speedup={r['speedup']:5.2f}x "
                f"| Saved(30L)={r['saved_30_layers_ms']:5.2f}ms"
            )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "optimization_id": "qwen35-gdn-prepost-fusion",
                    "vector_cores": _num_vectorcores(),
                    "correctness": correctness_report,
                    "graph_mode": graph_rows,
                    "eager_mode": eager_rows,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
