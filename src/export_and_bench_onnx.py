# -*- coding: utf-8 -*-
"""Export XFeat to ONNX, verify numerical equivalence with PyTorch,
and benchmark PyTorch CPU vs ONNX Runtime CPU vs PyTorch GPU (RTX 3060).
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import cv2
import psutil
import torch
import onnx
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "third_party" / "accelerated_features"))

from tum_loader import imread_unicode
from xfeat_onnx_wrapper import build_onnx_export_module, XFeatONNXRuntime
from modules.xfeat import XFeat


def benchmark_fn(fn, n_warmup: int = 10, n_runs: int = 60, is_cuda: bool = False):
    proc = psutil.Process(os.getpid())
    for _ in range(n_warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()

    times_ms = []
    proc.cpu_percent(interval=None)
    t_wall0 = time.perf_counter()
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        if is_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    t_wall = time.perf_counter() - t_wall0
    cpu_pct = proc.cpu_percent(interval=None) / max(psutil.cpu_count(logical=True), 1)
    rss_mb = proc.memory_info().rss / (1024 * 1024)

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(float(1000.0 / arr.mean()), 2),
        "cpu_util_pct": round(float(cpu_pct), 1),
        "rss_mb": round(float(rss_mb), 1),
        "wall_s": round(float(t_wall), 2),
    }


def main():
    weights_pt = REPO_ROOT / "third_party" / "accelerated_features" / "weights" / "xfeat.pt"
    out_onnx = REPO_ROOT / "weights" / "xfeat_640x480.onnx"
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Pick a real TUM frame if available, else synthetic textured 640x480
    tum_rgb_dir = REPO_ROOT / "data" / "rgbd_dataset_freiburg1_xyz" / "rgb"
    sample_imgs = sorted(tum_rgb_dir.glob("*.png")) if tum_rgb_dir.exists() else []
    if sample_imgs:
        img_bgr = imread_unicode(sample_imgs[0])
        print(f"[INFO] Using real TUM frame: {sample_imgs[0].name} {img_bgr.shape}")
    else:
        rng = np.random.default_rng(0)
        img_bgr = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        print("[INFO] Using synthetic 640x480 frame")

    # 1. Export ONNX
    export_net = build_onnx_export_module(weights_pt)
    dummy = torch.from_numpy(np.transpose(img_bgr.astype(np.float32) / 255.0, (2, 0, 1))[None, ...])

    print(f"[INFO] Exporting ONNX to {out_onnx} ...")
    torch.onnx.export(
        export_net,
        dummy,
        str(out_onnx),
        input_names=["image"],
        output_names=["feats_norm", "kpt_heatmap", "rel_map"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    model_onnx = onnx.load(str(out_onnx))
    onnx.checker.check_model(model_onnx)
    pt_size_mb = weights_pt.stat().st_size / (1024 * 1024)
    onnx_size_mb = out_onnx.stat().st_size / (1024 * 1024)
    print(f"[OK] ONNX verified! PyTorch weights={pt_size_mb:.2f} MB, ONNX={onnx_size_mb:.2f} MB")

    # 2. Numerical equivalence check (PyTorch vs ONNX Runtime)
    with torch.inference_mode():
        pt_feats, pt_kpt, pt_rel = [t.numpy() for t in export_net(dummy)]

    sess = ort.InferenceSession(out_onnx.read_bytes(), providers=["CPUExecutionProvider"])
    ort_feats, ort_kpt, ort_rel = sess.run(None, {"image": dummy.numpy()})

    diff_report = {
        "feats_max_abs_diff": float(np.max(np.abs(pt_feats - ort_feats))),
        "feats_mean_abs_diff": float(np.mean(np.abs(pt_feats - ort_feats))),
        "kpt_heatmap_max_abs_diff": float(np.max(np.abs(pt_kpt - ort_kpt))),
        "rel_map_max_abs_diff": float(np.max(np.abs(pt_rel - ort_rel))),
    }
    print("[VERIFY] Numerical parity PyTorch vs ONNX Runtime:")
    for k, v in diff_report.items():
        print(f"  {k}: {v:.3e}")

    # 3. Runtime benchmarks (full sparse detectAndCompute @ top_k=2000, 640x480)
    # 3a. PyTorch CPU
    xf_cpu = XFeat(weights=str(weights_pt), top_k=2000)
    xf_cpu.dev = torch.device("cpu")
    xf_cpu.net = xf_cpu.net.to("cpu").eval()
    img_t_cpu = torch.from_numpy(img_bgr).permute(2, 0, 1)[None].float() / 255.0

    print("[BENCH] PyTorch CPU (full detectAndCompute)...")
    bench_pt_cpu = benchmark_fn(lambda: xf_cpu.detectAndCompute(img_t_cpu, top_k=2000), n_warmup=5, n_runs=40, is_cuda=False)
    print("  ->", bench_pt_cpu)

    # 3b. ONNX Runtime CPU (default multi-thread)
    ort_runner = XFeatONNXRuntime(out_onnx, top_k=2000)
    print("[BENCH] ONNX Runtime CPU (default threads, full detectAndCompute)...")
    bench_ort_cpu = benchmark_fn(lambda: ort_runner.detect_and_compute(img_bgr), n_warmup=10, n_runs=60, is_cuda=False)
    print("  ->", bench_ort_cpu)

    # 3c. ONNX Runtime CPU (4-thread edge-budget simulation)
    ort_runner_4t = XFeatONNXRuntime(out_onnx, top_k=2000, num_threads=4)
    print("[BENCH] ONNX Runtime CPU (4 threads, edge simulation)...")
    bench_ort_4t = benchmark_fn(lambda: ort_runner_4t.detect_and_compute(img_bgr), n_warmup=10, n_runs=60, is_cuda=False)
    print("  ->", bench_ort_4t)

    # 3d. PyTorch GPU (if CUDA available)
    bench_pt_gpu = None
    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        xf_gpu = XFeat(weights=str(weights_pt), top_k=2000)
        img_t_gpu = img_t_cpu.to("cuda")
        print(f"[BENCH] PyTorch GPU ({gpu_name}, full detectAndCompute)...")
        bench_pt_gpu = benchmark_fn(lambda: xf_gpu.detectAndCompute(img_t_gpu, top_k=2000), n_warmup=15, n_runs=100, is_cuda=True)
        print("  ->", bench_pt_gpu)

    speedup_ort_vs_pt_cpu = round(bench_pt_cpu["mean_ms"] / bench_ort_cpu["mean_ms"], 2)
    summary = {
        "resolution": "640x480",
        "top_k": 2000,
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "gpu_name": gpu_name,
        "pt_weights_mb": round(pt_size_mb, 2),
        "onnx_model_mb": round(onnx_size_mb, 2),
        "numerical_parity": diff_report,
        "pytorch_cpu": bench_pt_cpu,
        "onnxruntime_cpu": bench_ort_cpu,
        "onnxruntime_cpu_4t": bench_ort_4t,
        "pytorch_gpu": bench_pt_gpu,
        "speedup_ort_vs_pt_cpu": speedup_ort_vs_pt_cpu,
    }
    out_json = results_dir / "onnx_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {out_json} | ONNX CPU speedup vs PyTorch CPU: {speedup_ort_vs_pt_cpu}x")


if __name__ == "__main__":
    main()
