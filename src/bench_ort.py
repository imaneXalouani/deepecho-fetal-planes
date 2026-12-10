"""Diagnose ONNX Runtime GPU latency at batch 1.

Checks which nodes run on the GPU and how latency changes with the cuDNN
convolution algorithm search mode and with I/O binding (input kept on the GPU,
no host-to-device copy per call).

Usage:
    python src/bench_ort.py --onnx plane_classifier.onnx
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def median_ms(fn, runs: int) -> float:
    for _ in range(20):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def session(onnx_path: str, cuda_options: dict, profile_dir: Path | None = None):
    so = ort.SessionOptions()
    if profile_dir is not None:
        so.enable_profiling = True
        so.profile_file_prefix = str(profile_dir / "ort_profile")
    return ort.InferenceSession(onnx_path, so, providers=[("CUDAExecutionProvider", cuda_options), "CPUExecutionProvider"])


def node_placement(profile_file: str) -> dict:
    """Count executed nodes per execution provider from an ORT profile."""
    events = json.loads(Path(profile_file).read_text())
    counts = {}
    for e in events:
        provider = e.get("args", {}).get("provider")
        if e.get("cat") == "Node" and provider and e["name"].endswith("_kernel_time"):
            counts[provider] = counts.get(provider, 0) + 1
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--onnx", default="plane_classifier.onnx")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--out", type=Path, default=Path("results/ort_latency_diagnosis.json"))
    args = p.parse_args()

    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    results = {}

    # 1. Where do the nodes run? (profile 10 calls with the default settings)
    tmp = Path("/tmp/ort_prof")
    tmp.mkdir(exist_ok=True)
    s = session(args.onnx, {}, tmp)
    for _ in range(10):
        s.run(None, {"image": x})
    results["nodes_per_provider"] = node_placement(s.end_profiling())

    # 2. Latency with each cuDNN algorithm search mode, plain run() (input copied each call)
    for mode in ["EXHAUSTIVE", "HEURISTIC", "DEFAULT"]:
        s = session(args.onnx, {"cudnn_conv_algo_search": mode})
        results[f"run_{mode.lower()}_ms"] = median_ms(lambda: s.run(None, {"image": x}), args.runs)

    # 3. I/O binding: input and output stay on the GPU
    s = session(args.onnx, {"cudnn_conv_algo_search": "HEURISTIC"})
    x_gpu = ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0)
    binding = s.io_binding()
    binding.bind_ortvalue_input("image", x_gpu)
    binding.bind_output("logits", "cuda")
    results["iobinding_heuristic_ms"] = median_ms(lambda: s.run_with_iobinding(binding), args.runs)

    results["onnxruntime"] = ort.__version__
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
