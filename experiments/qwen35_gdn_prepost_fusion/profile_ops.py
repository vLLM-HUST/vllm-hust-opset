"""Operator-level NPU profiling proof (Gate 4) for qwen35-gdn-prepost-fusion in Graph mode."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch_npu
import vllm_ascend.ops  # noqa: F401
from vllm.model_executor.layers.fla.ops.l2norm import l2norm_fwd as vllm_l2norm_fwd
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu
from vllm_ascend.utils import enable_custom_op

from vllm_hust_operator_optimizations.optimizations.qwen35_gdn_prepost_fusion import (
    _get_kernels,
)


def _device_operator():
    enable_custom_op()
    from vllm_ascend.device.device_op import DeviceOperator

    return DeviceOperator


def _profile_arm(name: str, fn, out_dir: Path, iters: int = 20) -> dict:
    arm_dir = out_dir / name
    arm_dir.mkdir(parents=True, exist_ok=True)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(15):
            fn()
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        out = fn()
    torch.npu.synchronize()
    for _ in range(10):
        graph.replay()
    torch.npu.synchronize()

    exp_cfg = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        experimental_config=exp_cfg,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(arm_dir)),
    ) as prof:
        for _ in range(iters):
            graph.replay()
        torch.npu.synchronize()
        prof.step()
    _ = out

    csvs = sorted(arm_dir.rglob("kernel_details.csv"))
    assert csvs, f"kernel_details.csv not found under {arm_dir}"
    by_op = defaultdict(lambda: {"count": 0, "total_us": 0.0, "type": ""})
    total_kernels = 0
    total_us = 0.0
    with csvs[-1].open() as fh:
        for row in csv.DictReader(fh):
            op = row.get("Name") or row.get("Op Name") or "unknown"
            dur = float(row.get("Duration(us)", 0.0) or 0.0)
            ktype = row.get("Type") or row.get("Task Type") or ""
            by_op[op]["count"] += 1
            by_op[op]["total_us"] += dur
            by_op[op]["type"] = ktype
            total_kernels += 1
            total_us += dur

    summary = {
        "arm": name,
        "iters": iters,
        "kernels_per_iter": total_kernels / iters,
        "total_device_us_per_iter": total_us / iters,
        "kernel_details_csv": str(csvs[-1]),
        "ops": [
            {
                "name": op,
                "type": info["type"],
                "calls_per_iter": info["count"] / iters,
                "us_per_iter": info["total_us"] / iters,
            }
            for op, info in sorted(by_op.items(), key=lambda kv: -kv[1]["total_us"])
        ],
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--M", type=int, default=8)
    args = parser.parse_args()

    torch.npu.set_device(0)
    dev = torch.device("npu:0")
    dt = torch.bfloat16
    M = args.M
    torch.manual_seed(2026)

    qkvz = torch.randn(M, 6144, device=dev, dtype=dt)
    ba = torch.randn(M, 32, device=dev, dtype=dt)
    conv_out = torch.randn(M, 4096, device=dev, dtype=dt)
    core_out = torch.randn(M, 16, 128, device=dev, dtype=dt)
    A_log = torch.randn(16, device=dev, dtype=torch.float32)
    dt_bias = torch.randn(16, device=dev, dtype=dt)
    norm_w = torch.ones(128, device=dev, dtype=dt)
    fused_post_conv, fused_norm = _get_kernels()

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

    b0 = _profile_arm(f"B0_native_M{M}", run_native, args.output_dir)
    b1 = _profile_arm(f"B1_fused_M{M}", run_fused, args.output_dir)
    report = {"M": M, "B0": b0, "B1": b1}
    (args.output_dir / f"profile_summary_M{M}.json").write_text(
        json.dumps(report, indent=2)
    )
    for arm_name, arm in (("B0 native", b0), ("B1 fused", b1)):
        print(
            f"\n=== {arm_name} (M={M}, kernels/iter={arm['kernels_per_iter']:.1f}, "
            f"device_us/iter={arm['total_device_us_per_iter']:.2f}us) ==="
        )
        for op in arm["ops"]:
            print(
                f"  calls/iter={op['calls_per_iter']:4.1f}  us/iter={op['us_per_iter']:6.2f}us  "
                f"type={op['type']:16s}  {op['name']}"
            )


if __name__ == "__main__":
    main()
