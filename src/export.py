"""Step 4: export to ONNX, build TensorRT engines, compare all runtimes.

The same preprocessed test tensors go through:
    PyTorch (FP32, the reference) -> ONNX Runtime (FP32) -> TensorRT FP32 -> TensorRT FP16
and the outputs are compared: top-1 agreement, probability differences,
macro-F1, and batch-1 latency.

Outputs:
    plane_classifier.onnx              the exported model (repo root, deliverable)
    results/runtime_comparison.csv/.md comparison table
    results/runtime_disagreements.csv  images where a runtime changes the top-1 class
    checkpoints/*.engine               TensorRT engines (GPU-specific, not committed)

Usage:
    python src/export.py --checkpoint checkpoints/effb0/best.pt
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import CLASSES, IMG_SIZE, load_checkpoint, preprocess_batch
from dataset import build_cache, encode_labels
from metrics import compute_metrics, softmax


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export and compare runtimes")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--onnx", type=Path, default=Path("plane_classifier.onnx"))
    p.add_argument("--engine-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--subset", default="test")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--latency-runs", type=int, default=200)
    p.add_argument("--skip-tensorrt", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------- ONNX export

def export_onnx(model: torch.nn.Module, path: Path, opset: int) -> None:
    """Export with a dynamic batch axis so one file serves batch 1 (video) and larger batches."""
    model = model.cpu().eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    kwargs = dict(input_names=["image"], output_names=["logits"], opset_version=opset,
                  dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True)
    try:
        # TorchScript-based exporter: one self-contained file, well supported by TensorRT.
        torch.onnx.export(model, (dummy,), str(path), dynamo=False, **kwargs)
    except TypeError:
        # Older PyTorch versions have no "dynamo" argument and use this exporter by default.
        torch.onnx.export(model, (dummy,), str(path), **kwargs)

    import onnx
    onnx.checker.check_model(onnx.load(str(path)))
    print(f"Exported {path} ({path.stat().st_size / 1e6:.1f} MB), opset {opset}, checker passed")


# ---------------------------------------------------------------- runtimes

class TorchRunner:
    name, precision = "PyTorch", "FP32"

    def __init__(self, model, device):
        self.model, self.device = model.to(device).eval(), device

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = self.model(torch.from_numpy(x).to(self.device)).float().cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return out


class OrtRunner:
    name, precision = "ONNX Runtime", "FP32"

    def __init__(self, onnx_path: Path):
        import onnxruntime as ort
        wanted = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        providers = [p for p in wanted if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.provider = self.session.get_providers()[0]
        self.name = f"ONNX Runtime ({self.provider.replace('ExecutionProvider', '')})"

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(["logits"], {"image": x})[0]


def fp16_onnx_bytes(onnx_path: Path, out_path: Path) -> bytes:
    """FP16 copy of the ONNX model for a strongly typed TensorRT FP16 engine.

    keep_io_types=True keeps the input and output in FP32, so callers do not
    change; only the weights and internal computations become FP16.
    """
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model16 = convert_float_to_float16(onnx.load(str(onnx_path)), keep_io_types=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model16, str(out_path))
    return out_path.read_bytes()


class TrtRunner:
    """Builds a TensorRT engine from the ONNX file and runs it with PyTorch CUDA buffers."""

    logger = None   # one TensorRT logger per process (TensorRT warns when a second one is created)

    def __init__(self, onnx_path: Path, engine_path: Path, fp16: bool, max_batch: int):
        import tensorrt as trt
        self.trt = trt
        self.name, self.precision = "TensorRT", "FP16" if fp16 else "FP32"
        if TrtRunner.logger is None:
            TrtRunner.logger = trt.Logger(trt.Logger.WARNING)
        logger = TrtRunner.logger

        # Older TensorRT: precision is a builder flag ("weakly typed").
        # TensorRT 10+ prefers, and 11 requires, "strongly typed" networks: the
        # precision comes from the ONNX types, so FP16 needs an FP16 ONNX file.
        legacy_fp16_flag = hasattr(trt.BuilderFlag, "FP16")
        model_bytes = onnx_path.read_bytes()
        flags = 0
        major = int(trt.__version__.split(".")[0])
        if major < 10:
            flags |= 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        if fp16 and not legacy_fp16_flag:
            model_bytes = fp16_onnx_bytes(onnx_path, engine_path.with_suffix(".onnx"))
            if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
                flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)

        builder = trt.Builder(logger)
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(model_bytes):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"TensorRT could not parse the ONNX file: {errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
        if fp16 and legacy_fp16_flag:
            config.set_flag(trt.BuilderFlag.FP16)
        # The dynamic batch axis needs a range: min 1, optimized for 1 (live video), max max_batch.
        profile = builder.create_optimization_profile()
        shape = (3, IMG_SIZE, IMG_SIZE)
        profile.set_shape("image", (1, *shape), (1, *shape), (max_batch, *shape))
        config.add_optimization_profile(profile)

        t0 = time.time()
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT engine build failed")
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        engine_path.write_bytes(bytes(serialized))
        print(f"Built {engine_path} ({self.precision}) in {time.time() - t0:.0f} s, TensorRT {trt.__version__}")

        self.engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        inp = torch.from_numpy(x).cuda().contiguous()
        out = torch.empty((x.shape[0], len(CLASSES)), dtype=torch.float32, device="cuda")
        self.context.set_input_shape("image", tuple(inp.shape))
        self.context.set_tensor_address("image", inp.data_ptr())
        self.context.set_tensor_address("logits", out.data_ptr())
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return out.cpu().numpy()


# ---------------------------------------------------------------- comparison

def run_all(runner, x_all: np.ndarray, batch_size: int) -> np.ndarray:
    return np.concatenate([runner(x_all[i:i + batch_size]) for i in range(0, len(x_all), batch_size)])


def latency_ms(runner, x1: np.ndarray, runs: int) -> float:
    """Median batch-1 latency, after warm-up runs."""
    for _ in range(20):
        runner(x1)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        runner(x1)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, "cpu")
    a = ckpt["args"]

    df = pd.read_csv(a["split"])
    labels = encode_labels(df)
    cache = build_cache(df, Path(a["images"]), Path(a["cache"]))
    rows = np.flatnonzero(df["split"] == args.subset)
    x_all = preprocess_batch(cache[rows])          # identical input for every runtime
    y_true = labels[rows]
    print(f"Comparing runtimes on {len(rows)} {args.subset} images, input {x_all.shape}")

    export_onnx(model, args.onnx, args.opset)

    runners = [TorchRunner(model, device), OrtRunner(args.onnx)]
    if not args.skip_tensorrt:
        if device.type != "cuda":
            print("No CUDA GPU: TensorRT skipped")
        else:
            try:
                stem = args.engine_dir / args.onnx.stem
                runners.append(TrtRunner(args.onnx, stem.with_suffix(".fp32.engine"), fp16=False, max_batch=args.batch_size))
                runners.append(TrtRunner(args.onnx, stem.with_suffix(".fp16.engine"), fp16=True, max_batch=args.batch_size))
            except ImportError:
                print("tensorrt is not installed: TensorRT skipped (pip install tensorrt)")

    outputs = {}
    for r in runners:
        outputs[(r.name, r.precision)] = run_all(r, x_all, args.batch_size)

    ref_logits = outputs[("PyTorch", "FP32")]
    ref_probs = softmax(ref_logits)
    ref_pred = ref_probs.argmax(1)
    table, disagreements = [], []
    for r in runners:
        logits = outputs[(r.name, r.precision)]
        probs = softmax(logits)
        pred = probs.argmax(1)
        m = compute_metrics(y_true, probs)
        diff = np.abs(probs - ref_probs)
        table.append({
            "runtime": r.name,
            "precision": r.precision,
            "top1_agreement_vs_pytorch_%": round(100 * float((pred == ref_pred).mean()), 3),
            "n_disagreements": int((pred != ref_pred).sum()),
            "max_abs_diff_probs": float(diff.max()),
            "mean_abs_diff_probs": float(diff.mean()),
            "max_abs_diff_logits": float(np.abs(logits - ref_logits).max()),
            "macro_f1": round(m["macro_f1"], 4),
            "accuracy": round(m["accuracy"], 4),
            "latency_ms_batch1": round(latency_ms(r, x_all[:1], args.latency_runs), 3),
        })
        for i in np.flatnonzero(pred != ref_pred):
            disagreements.append({"runtime": f"{r.name} {r.precision}", "image": df.iloc[rows[i]]["Image_name"],
                                  "pytorch_pred": CLASSES[ref_pred[i]], "runtime_pred": CLASSES[pred[i]],
                                  "pytorch_top1_prob": float(ref_probs[i].max()),
                                  "pytorch_margin_top1_top2": float(np.sort(ref_probs[i])[-1] - np.sort(ref_probs[i])[-2])})

    args.results.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(table)
    out.to_csv(args.results / "runtime_comparison.csv", index=False)
    header = (f"Runtime comparison on {len(rows)} {args.subset} images, reference = PyTorch FP32. "
              f"GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none (CPU)'}\n\n")
    (args.results / "runtime_comparison.md").write_text(header + out.to_markdown(index=False, floatfmt=".3g") + "\n")
    pd.DataFrame(disagreements).to_csv(args.results / "runtime_disagreements.csv", index=False)
    (args.results / "export_info.json").write_text(json.dumps({
        "onnx_file": str(args.onnx), "opset": args.opset, "checkpoint": str(args.checkpoint),
        "arch": a["arch"], "torch": torch.__version__,
        "onnxruntime_provider": runners[1].provider,
        "tensorrt": __import__("tensorrt").__version__ if len(runners) > 2 else None,
    }, indent=2))

    print("\n" + header + out.to_string(index=False))
    print(f"\nDisagreements saved to {args.results / 'runtime_disagreements.csv'} ({len(disagreements)} rows)")


if __name__ == "__main__":
    main()
