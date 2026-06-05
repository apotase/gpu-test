#!/usr/bin/env python3
import argparse
import json
import math
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path


DEFAULT_SIZES = (4096, 8192, 12288, 16384)
MODES = ("fp16", "fp32", "tf32")


def positive_int(value):
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be an integer: {value}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_sizes(value):
    sizes = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        sizes.append(positive_int(item))
    if not sizes:
        raise argparse.ArgumentTypeError("must contain at least one matrix size")
    return tuple(sizes)


def run_command(args):
    try:
        return subprocess.run(args, check=False, capture_output=True, text=True)
    except FileNotFoundError:
        return None


def capture_gpu_list(log_root):
    result = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader",
        ]
    )
    output_path = log_root / "nvidia_smi_gpus.txt"
    error_path = log_root / "nvidia_smi_gpus.err"
    if result is None:
        output_path.write_text("", encoding="utf-8")
        error_path.write_text("nvidia-smi not found\n", encoding="utf-8")
        return []

    output_path.write_text(result.stdout, encoding="utf-8")
    error_path.write_text(result.stderr, encoding="utf-8")
    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",", 2)]
        if len(parts) >= 2 and parts[0].isdigit():
            gpus.append({"index": int(parts[0]), "name": parts[1], "memory": parts[2] if len(parts) > 2 else ""})
    return gpus


def set_matmul_mode(torch, mode):
    if mode == "fp16":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        return torch.float16
    if mode == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
        return torch.float32
    if mode == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        return torch.float32
    raise ValueError(f"unknown mode: {mode}")


def benchmark_one_size(torch, device, mode, size, warmup, iters):
    dtype = set_matmul_mode(torch, mode)
    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)

    for _ in range(warmup):
        c = torch.mm(a, b)
    torch.cuda.synchronize(device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        c = torch.mm(a, b)
    end.record()
    torch.cuda.synchronize(device)

    # Keep the last output alive until timing is synchronized.
    _ = c
    elapsed_ms = start.elapsed_time(end)
    avg_ms = elapsed_ms / iters
    tflops = (2.0 * size * size * size * iters) / (elapsed_ms / 1000.0) / 1.0e12
    return {
        "size": size,
        "avg_ms": avg_ms,
        "tflops": tflops,
    }


def benchmark_device(torch, gpu_index, sizes, modes, warmup, iters):
    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    device_result = {
        "gpu_index": gpu_index,
        "name": props.name,
        "total_memory_mib": props.total_memory // (1024 * 1024),
        "modes": {},
    }

    for mode in modes:
        mode_results = []
        for size in sizes:
            torch.cuda.empty_cache()
            try:
                result = benchmark_one_size(torch, device, mode, size, warmup, iters)
                result["status"] = "ok"
            except RuntimeError as exc:
                torch.cuda.empty_cache()
                if "out of memory" not in str(exc).lower():
                    raise
                result = {
                    "size": size,
                    "status": "oom",
                    "avg_ms": None,
                    "tflops": None,
                    "error": str(exc).splitlines()[0],
                }
            mode_results.append(result)

        valid = [item for item in mode_results if item["status"] == "ok"]
        best = max(valid, key=lambda item: item["tflops"]) if valid else None
        device_result["modes"][mode] = {
            "results": mode_results,
            "best": best,
        }

    torch.cuda.empty_cache()
    return device_result


def benchmark_device_worker(gpu_index, sizes, modes, warmup, iters):
    import torch

    return benchmark_device(torch, gpu_index, sizes, modes, warmup, iters)


def format_float(value, digits=2):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def write_markdown_summary(path, payload):
    lines = [
        "# PyTorch Matmul TFLOPS Summary",
        "",
        f"- Status: {payload['status']}",
        f"- Started at: {payload['started_at']}",
        f"- Finished at: {payload['finished_at']}",
        f"- Requested GPUs: {payload['requested_gpus']}",
        f"- CUDA_VISIBLE_DEVICES: {payload['cuda_visible_devices']}",
        f"- PyTorch: {payload.get('torch_version', 'not_available')}",
        f"- PyTorch CUDA: {payload.get('torch_cuda_version', 'not_available')}",
        f"- Matrix sizes: {', '.join(str(size) for size in payload['sizes'])}",
        f"- Warmup iterations: {payload['warmup']}",
        f"- Timed iterations: {payload['iters']}",
        f"- Run mode: {payload['run_mode']}",
        "",
        "## Best TFLOPS",
        "",
        "| GPU | Name | FP16 | FP32 | TF32 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for device in payload["devices"]:
        best = {}
        for mode in MODES:
            item = device["modes"].get(mode, {}).get("best")
            best[mode] = format_float(item["tflops"]) if item else "n/a"
        lines.append(
            f"| {device['gpu_index']} | {device['name']} | {best['fp16']} | {best['fp32']} | {best['tf32']} |"
        )

    lines.extend(["", "## Aggregate Best TFLOPS", "", "| Mode | Sum of per-GPU best |", "| --- | ---: |"])
    for mode in MODES:
        value = payload["aggregate_best_tflops"].get(mode)
        lines.append(f"| {mode.upper()} | {format_float(value)} |")

    lines.extend(["", "## Per-Size Results", ""])
    for device in payload["devices"]:
        lines.extend(
            [
                f"### GPU {device['gpu_index']} - {device['name']}",
                "",
                "| Mode | Size | Avg ms | TFLOPS | Status |",
                "| --- | ---: | ---: | ---: | --- |",
            ]
        )
        for mode in MODES:
            for item in device["modes"].get(mode, {}).get("results", []):
                lines.append(
                    f"| {mode.upper()} | {item['size']} | {format_float(item.get('avg_ms'), 3)} | "
                    f"{format_float(item.get('tflops'))} | {item['status']} |"
                )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_console_summary(payload):
    print()
    print("Best TFLOPS")
    print("GPU  Name                         FP16      FP32      TF32")
    print("---  ---------------------------  --------  --------  --------")
    for device in payload["devices"]:
        best = {}
        for mode in MODES:
            item = device["modes"].get(mode, {}).get("best")
            best[mode] = format_float(item["tflops"]) if item else "n/a"
        print(
            f"{device['gpu_index']:>3}  {device['name'][:27]:<27}  "
            f"{best['fp16']:>8}  {best['fp32']:>8}  {best['tf32']:>8}"
        )
    print()
    print("Aggregate best TFLOPS:")
    for mode in MODES:
        print(f"  {mode.upper()}: {format_float(payload['aggregate_best_tflops'].get(mode))}")
    print()
    print(f"Summary: {payload['summary_md']}")
    print(f"JSON:    {payload['summary_json']}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark per-GPU FP16, FP32, and TF32 PyTorch matmul throughput in TFLOPS."
    )
    parser.add_argument("gpu_count", type=positive_int, help="number of GPUs to test, using GPU IDs 0..N-1")
    parser.add_argument(
        "--sizes",
        type=parse_sizes,
        default=DEFAULT_SIZES,
        help="comma-separated square matrix sizes. Default: 4096,8192,12288,16384",
    )
    parser.add_argument("--warmup", type=positive_int, default=5, help="warmup matmul iterations per size")
    parser.add_argument("--iters", type=positive_int, default=20, help="timed matmul iterations per size")
    parser.add_argument("--log-dir", type=Path, default=None, help="optional output log directory")
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="test GPUs one by one instead of running all selected GPUs together",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_root = args.log_dir or script_dir / f"gpu_check_logs_torch_tflops_{stamp}"
    report_dir = log_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    gpus_from_smi = capture_gpu_list(log_root)

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("ERROR: missing Python package: torch") from exc

    payload = {
        "status": "started",
        "started_at": started_at,
        "finished_at": None,
        "requested_gpus": args.gpu_count,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "not_set"),
        "sizes": list(args.sizes),
        "warmup": args.warmup,
        "iters": args.iters,
        "run_mode": "sequential" if args.sequential else "concurrent",
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "nvidia_smi_gpus": gpus_from_smi,
        "devices": [],
        "aggregate_best_tflops": {},
    }

    if not torch.cuda.is_available():
        payload["status"] = "torch_cuda_unavailable"
        payload["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        summary_json = report_dir / "summary.json"
        summary_md = report_dir / "summary.md"
        payload["summary_json"] = str(summary_json)
        payload["summary_md"] = str(summary_md)
        summary_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        write_markdown_summary(summary_md, payload)
        print(f"ERROR: PyTorch CUDA is unavailable. Summary: {summary_md}", file=sys.stderr)
        print("Check that this Python environment has a CUDA-enabled PyTorch build and can access the GPUs.", file=sys.stderr)
        return 1

    available = torch.cuda.device_count()
    if args.gpu_count > available:
        raise SystemExit(f"ERROR: requested {args.gpu_count} GPUs, but PyTorch sees only {available}")

    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, visible GPUs: {available}")
    print(f"Testing GPU IDs 0..{args.gpu_count - 1}, sizes={','.join(str(size) for size in args.sizes)}")
    print(f"Run mode: {payload['run_mode']}")

    if args.sequential:
        for gpu_index in range(args.gpu_count):
            print(f"\nGPU {gpu_index}: {torch.cuda.get_device_name(gpu_index)}", flush=True)
            device_result = benchmark_device(torch, gpu_index, args.sizes, MODES, args.warmup, args.iters)
            payload["devices"].append(device_result)
            for mode in MODES:
                best = device_result["modes"][mode]["best"]
                if best:
                    print(f"  {mode.upper():<4} best: {best['tflops']:.2f} TFLOPS at size {best['size']}", flush=True)
                else:
                    print(f"  {mode.upper():<4} best: n/a", flush=True)
    else:
        print(f"Launching {args.gpu_count} GPU workers together...", flush=True)
        with ProcessPoolExecutor(
            max_workers=args.gpu_count,
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            futures = {
                executor.submit(benchmark_device_worker, gpu_index, args.sizes, MODES, args.warmup, args.iters): gpu_index
                for gpu_index in range(args.gpu_count)
            }
            for future in as_completed(futures):
                gpu_index = futures[future]
                device_result = future.result()
                payload["devices"].append(device_result)
                print(f"\nGPU {gpu_index}: {device_result['name']}", flush=True)
                for mode in MODES:
                    best = device_result["modes"][mode]["best"]
                    if best:
                        print(
                            f"  {mode.upper():<4} best: {best['tflops']:.2f} TFLOPS at size {best['size']}",
                            flush=True,
                        )
                    else:
                        print(f"  {mode.upper():<4} best: n/a", flush=True)

    payload["devices"].sort(key=lambda item: item["gpu_index"])

    for mode in MODES:
        values = []
        for device in payload["devices"]:
            best = device["modes"][mode]["best"]
            if best:
                values.append(best["tflops"])
        payload["aggregate_best_tflops"][mode] = sum(values) if values else None

    payload["status"] = "success"
    payload["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    summary_json = report_dir / "summary.json"
    summary_md = report_dir / "summary.md"
    payload["summary_json"] = str(summary_json)
    payload["summary_md"] = str(summary_md)
    summary_json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    write_markdown_summary(summary_md, payload)
    print_console_summary(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
