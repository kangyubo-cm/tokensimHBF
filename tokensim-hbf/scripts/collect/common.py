"""Shared helpers for the TokenSim collection scripts (torch is imported lazily)."""

from __future__ import annotations

import platform
import statistics
import sys
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from TokenSim.operator_data.manifest import ShapeManifest  # noqa: E402

TORCH_DTYPES = {
    "fp16": "float16",
    "bf16": "bfloat16",
    "fp32": "float32",
    "int8": "int8",
    "fp8": "float8_e4m3fn",
}


def torch_dtype(name: str):
    import torch

    return getattr(torch, TORCH_DTYPES[name])


def time_kernel(
    fn: Callable[[], Any], *, warmup: int = 5, iters: int = 20, cuda_graph: bool = False, repeat: int = 20
) -> float:
    """Median time of one ``fn`` call in microseconds, measured with CUDA events.

    ``cuda_graph=True`` captures ``repeat`` back-to-back calls in one CUDA graph
    and times its replay (per-call time = replay / repeat), as AIConfigurator's
    collectors do. That is the GPU time of the kernels as a serving engine runs
    them under CUDA graphs; timing single eager launches instead measures the
    host launch path, which dominates kernels of a few microseconds.
    """
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = None
    calls = 1
    if cuda_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeat):
                fn()
        torch.cuda.synchronize()
        calls = repeat
        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        if graph is not None:
            graph.replay()
        else:
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0 / calls)
    return statistics.median(times)


def environment_record() -> dict[str, str]:
    import torch

    record = {
        "device_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "python": platform.python_version(),
    }
    try:
        import subprocess

        record["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,clocks.sm,clocks.mem", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        record["driver"] = "unknown"
    return record


def manifest_keys(manifest_path: str, table: str) -> list[dict[str, Any]]:
    manifest = ShapeManifest.load(manifest_path)
    return list(manifest.keys.get(table, []))
