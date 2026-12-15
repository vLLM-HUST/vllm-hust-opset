"""Matched Small-tier (MMLU-Pro fixed200 + continuous qualification) Graph-mode A/B runner."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path

import aiohttp


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _npu_smi() -> str:
    return subprocess.check_output(["npu-smi", "info"], text=True)


def _git_head(path: str | None) -> str | None:
    if not path:
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _spawn_server(server_argv: list[str], env: dict[str, str], log_file) -> subprocess.Popen:
    return subprocess.Popen(
        server_argv,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


async def run_campaign(args: argparse.Namespace) -> None:
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sdk_root = Path(args.sdk_root).resolve()
    sdk = sdk_root / "sdk-r9-v2"
    mmlu_spec_path = Path(args.mmlu_protocol).resolve()
    physical_cards = tuple(int(c) for c in args.physical_cards.split(","))
    assert len(set(physical_cards)) == len(physical_cards) == 2

    spec = json.loads(mmlu_spec_path.read_bytes())
    for rel, expected_sha in spec["frozen_files_sha256"].items():
        assert _digest(sdk / rel) == expected_sha, f"frozen file mismatch: {rel}"

    url = f"http://127.0.0.1:{args.port}"
    joint = _load_mod("joint_client", sdk / "mods/packed-host/joint_client.py")
    joint.ROOT = sdk / "inputs"
    joint.URL = url
    continuous = _load_mod(
        "continuous_client", sdk / "runtime/entrypoints/continuous_client.py"
    )
    continuous.URL = url

    recipe = _load_mod("continuous_inputs", sdk_root / "source/scripts/continuous_inputs.py")
    qual_dir = out_root / "qualification-inputs"
    if qual_dir.exists():
        shutil.rmtree(qual_dir)
    qual_meta = recipe.prepare(sdk, qual_dir)
    continuous.TASK = qual_dir

    server_argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--served-model-name",
        "qwen3.5-35b",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        "2",
        "--no-enable-expert-parallel",
        "--no-async-scheduling",
        "--enable-chunked-prefill",
        "--no-enable-prefix-caching",
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "32",
        "--max-num-batched-tokens",
        "4096",
        "--gpu-memory-utilization",
        "0.85",
        "--block-size",
        "128",
        "--mamba-cache-mode",
        "none",
        "--seed",
        "20261023",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--compilation-config",
        '{"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32], "cudagraph_num_of_warmups": 1}',
        "--additional-config",
        '{"enable_cpu_binding":false}',
        "--no-enable-log-requests",
        "--cudagraph-metrics",
    ]

    _save_json(
        out_root / "execution-checklist.json",
        {
            "scope": "Small MMLU200 + continuous qualification (Graph mode)",
            "optimization_id": args.opt_id,
            "model": args.model,
            "argv": server_argv,
            "inputs": qual_meta,
            "physical_cards": list(physical_cards),
            "arms": ["B0 native", f"B1 {args.opt_id}"],
            "source_checkouts": {
                "vllm": _git_head(os.environ.get("VLLM_SRC")),
                "vllm-ascend": _git_head(os.environ.get("VLLM_ASCEND_SRC")),
            },
        },
    )

    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    for arm in arms:
        arm_dir = out_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        before = _npu_smi()
        (arm_dir / "before.txt").write_text(before)
        assert all(
            f"No running processes found in NPU {card} " in before
            for card in physical_cards
        ), f"NPU cards {physical_cards} not idle before {arm}"
        assert shutil.disk_usage(out_root).free > 3 * 1024**3
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", args.port))

        env = dict(
            os.environ,
            ASCEND_RT_VISIBLE_DEVICES="0,1",
            OMP_NUM_THREADS="1",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            VLLM_CACHE_ROOT=str(out_root / f"cache-{arm}"),
        )
        if arm == "B0":
            env["VLLM_PLUGINS"] = "ascend"
            env.pop("VLLM_HUST_OPERATOR_OPTIMIZATIONS", None)
        else:
            env["VLLM_PLUGINS"] = "ascend,operator_optimizations"
            env["VLLM_HUST_OPERATOR_OPTIMIZATIONS"] = args.opt_id

        with (arm_dir / "server.log").open("w") as log_file:
            proc = _spawn_server(server_argv, env, log_file)
            try:
                async with aiohttp.ClientSession() as session:
                    for _ in range(360):
                        if proc.poll() is not None:
                            raise RuntimeError(f"{arm} exited early: {proc.returncode}")
                        try:
                            async with session.get(
                                f"{url}/health",
                                timeout=aiohttp.ClientTimeout(total=2),
                            ) as res:
                                if res.status == 200:
                                    break
                        except (aiohttp.ClientError, asyncio.TimeoutError):
                            pass
                        await asyncio.sleep(5)
                    else:
                        raise TimeoutError(f"{arm} startup timeout")

                qual_out = arm_dir / "qualification"
                qual_out.mkdir(exist_ok=True)
                _save_json(qual_out / "plan.json", {"input_sha256": qual_meta["sha256"]})
                await continuous.main(qual_out)

                if not args.skip_mmlu:
                    mmlu_out = arm_dir / "mmlu200"
                    mmlu_out.mkdir(exist_ok=True)
                    _save_json(
                        mmlu_out / "plan.json",
                        {
                            "quality_plan": str(
                                sdk / "inputs/mmlu-quality018-r2/quality-request-plan.json"
                            ),
                            "scorer": str(sdk / "scorers/mmlu_pro_pyramidkv.py"),
                            "role": arm,
                        },
                    )
                    rc = await joint.main(mmlu_out)
                    assert rc == 0, f"{arm} joint_client returned {rc}"
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                await asyncio.sleep(5)
                (arm_dir / "after.txt").write_text(_npu_smi())

    (out_root / "finished").touch()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--opt-id", default="qwen35-gdn-prepost-fusion")
    parser.add_argument("--model", required=True)
    parser.add_argument("--sdk-root", required=True)
    parser.add_argument("--mmlu-protocol", required=True)
    parser.add_argument("--physical-cards", required=True)
    parser.add_argument("--port", type=int, default=18461)
    parser.add_argument("--arms", default="B0,B1")
    parser.add_argument("--skip-mmlu", action="store_true")
    asyncio.run(run_campaign(parser.parse_args()))


if __name__ == "__main__":
    main()
