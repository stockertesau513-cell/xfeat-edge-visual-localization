# -*- coding: utf-8 -*-
"""Generate 4 publication-grade engineering benchmark figures from real JSON measurements."""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from tum_loader import imread_unicode
RES_DIR = REPO_ROOT / "results"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_ORB = "#64748B"
C_SIFT = "#D97706"
C_XFEAT = "#0F5E6B"
C_GPU = "#2563EB"
C_LIGHT = "#0284C7"
C_RED = "#DC2626"


def fig1_benchmark_dashboard(loc: dict):
    methods = ["ORB", "SIFT", "XFeat (ONNX-CPU)"]
    short_names = ["ORB\n(传统二进制)", "SIFT\n(传统浮点)", "XFeat\n(ONNX-CPU)"]
    colors = [C_ORB, C_SIFT, C_XFEAT]

    norm = [loc["normal"][m] for m in methods]
    low = [loc["low_light"][m] for m in methods]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=200)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"ORB vs SIFT vs XFeat 视觉定位系统实测对比（{loc['sequence']}，{norm[0]['num_pairs']} 帧对）",
        fontsize=14.5,
        fontweight="bold",
        color="#0F2537",
        y=0.975,
    )

    x = np.arange(len(methods))
    w = 0.34

    # (1) RANSAC Inlier Ratio: Normal vs Low-Light
    ax = axes[0, 0]
    y_n = [r["inlier_ratio_pct"] for r in norm]
    y_l = [r["inlier_ratio_pct"] for r in low]
    b1 = ax.bar(x - w / 2, y_n, w, label="正常光照", color="#0F5E6B", alpha=0.9)
    b2 = ax.bar(x + w / 2, y_l, w, label="弱光+噪声退化", color="#0284C7", alpha=0.85, hatch="//", edgecolor="white")
    ax.set_title("1. RANSAC 内点率对比（越高越稳）", fontsize=11.5, fontweight="bold", pad=10, color="#0F2537")
    ax.set_ylabel("内点率 (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_ylim(0, max(max(y_n), max(y_l)) * 1.25 + 5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # (2) Low-Light Localization Success Rate & Mean Inliers
    ax = axes[0, 1]
    s_n = [r["success_rate_pct"] for r in norm]
    s_l = [r["success_rate_pct"] for r in low]
    b1 = ax.bar(x - w / 2, s_n, w, label="正常光照成功率", color="#10B981", alpha=0.88)
    b2 = ax.bar(x + w / 2, s_l, w, label="弱光定位成功率", color="#F59E0B", alpha=0.90)
    ax.set_title("2. 定位成功率（内点≥15 且 误差<5cm/5°）", fontsize=11.5, fontweight="bold", pad=10, color="#0F2537")
    ax.set_ylabel("成功率 (%)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    # (3) Translation & Rotation RMSE (Normal vs Low-Light)
    ax = axes[1, 0]
    t_n = [r["trans_rmse_cm"] or 0.0 for r in norm]
    t_l = [r["trans_rmse_cm"] or 0.0 for r in low]
    b1 = ax.bar(x - w / 2, t_n, w, label="正常光照平移 RMSE", color="#334155", alpha=0.9)
    b2 = ax.bar(x + w / 2, t_l, w, label="弱光平移 RMSE", color="#DC2626", alpha=0.82)
    ax.set_title("3. 相对平移定位误差 RMSE（越低越准）", fontsize=11.5, fontweight="bold", pad=10, color="#0F2537")
    ax.set_ylabel("平移误差 RMSE (cm)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_ylim(0, max(max(t_n), max(t_l)) * 1.32 + 0.3)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for bar, r_obj in zip(b1, norm):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}cm", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, r_obj in zip(b2, low):
        h = bar.get_height()
        lbl = f"{h:.2f}cm" if r_obj["trans_rmse_cm"] is not None else "失败"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#991B1B")

    # (4) Stacked Per-Frame Runtime Breakdown (Normal, CPU)
    ax = axes[1, 1]
    ext = np.array([r["extract_ms"] for r in norm])
    mat = np.array([r["match_ms"] for r in norm])
    pnp = np.array([r["pnp_opt_ms"] for r in norm])
    ax.bar(x, ext, 0.48, label="特征提取", color="#0F5E6B")
    ax.bar(x, mat, 0.48, bottom=ext, label="特征匹配", color="#0284C7")
    ax.bar(x, pnp, 0.48, bottom=ext + mat, label="PnP-RANSAC + Huber 优化", color="#94A3B8")
    ax.set_title("4. 纯 CPU 单帧定位耗时拆解（ms）", fontsize=11.5, fontweight="bold", pad=10, color="#0F2537")
    ax.set_ylabel("单帧耗时 (ms)", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5)
    totals = ext + mat + pnp
    ax.set_ylim(0, max(totals) * 1.28 + 5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.8, loc="upper right")
    for xi, tot, r_obj in zip(x, totals, norm):
        ax.text(xi, tot + max(totals) * 0.03, f"{tot:.1f} ms\n({r_obj['pipeline_fps']:.1f} FPS)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F2537")

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    out = FIG_DIR / "fig1_benchmark_comparison.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[PLOT] {out}")


def fig2_onnx_deployment(onnx_b: dict):
    labels = ["PyTorch\nCPU", "ONNX Runtime\nCPU (4线程)", "ONNX Runtime\nCPU (全线程)"]
    means = [
        onnx_b["pytorch_cpu"]["mean_ms"],
        onnx_b["onnxruntime_cpu_4t"]["mean_ms"],
        onnx_b["onnxruntime_cpu"]["mean_ms"],
    ]
    fps_vals = [
        onnx_b["pytorch_cpu"]["fps"],
        onnx_b["onnxruntime_cpu_4t"]["fps"],
        onnx_b["onnxruntime_cpu"]["fps"],
    ]
    colors = ["#64748B", "#0284C7", "#0F5E6B"]

    if onnx_b.get("pytorch_gpu"):
        labels.append(f"PyTorch\nGPU (RTX 3060)")
        means.append(onnx_b["pytorch_gpu"]["mean_ms"])
        fps_vals.append(onnx_b["pytorch_gpu"]["fps"])
        colors.append("#2563EB")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=200)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"XFeat 边缘部署加速实测（640×480, top_k={onnx_b['top_k']}）| ONNX 大小 {onnx_b['onnx_model_mb']} MB",
        fontsize=13.5,
        fontweight="bold",
        color="#0F2537",
        y=0.97,
    )

    x = np.arange(len(labels))
    bars1 = ax1.bar(x, means, 0.52, color=colors, alpha=0.92)
    ax1.set_title("单帧特征提取平均耗时（ms，越低越快）", fontsize=11, fontweight="bold", pad=10, color="#0F2537")
    ax1.set_ylabel("延迟 (ms)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.3)
    ax1.set_ylim(0, max(means) * 1.26)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, m in zip(bars1, means):
        ax1.text(b.get_x() + b.get_width() / 2, m + max(means) * 0.025, f"{m:.1f} ms", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    bars2 = ax2.bar(x, fps_vals, 0.52, color=colors, alpha=0.92)
    ax2.set_title(f"推理帧率 FPS（ONNX-CPU 较 PyTorch-CPU 提速 {onnx_b['speedup_ort_vs_pt_cpu']}×）", fontsize=11, fontweight="bold", pad=10, color="#0F2537")
    ax2.set_ylabel("帧率 (FPS)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.3)
    ax2.set_ylim(0, max(fps_vals) * 1.26)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, f in zip(bars2, fps_vals):
        ax2.text(b.get_x() + b.get_width() / 2, f + max(fps_vals) * 0.025, f"{f:.1f} FPS", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    parity = onnx_b["numerical_parity"]
    note = (
        f"ONNX 数值一致性校验（PyTorch vs ORT）："
        f"特征图 max_diff = {parity['feats_max_abs_diff']:.2e}  |  "
        f"关键点热图 max_diff = {parity['kpt_heatmap_max_abs_diff']:.2e}  |  "
        f"置信度图 max_diff = {parity['rel_map_max_abs_diff']:.2e}"
    )
    fig.text(0.5, 0.02, note, ha="center", fontsize=9.0, color="#0F5E6B", fontweight="bold")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0.065, 1, 0.92])
    out = FIG_DIR / "fig2_onnx_edge_deployment.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[PLOT] {out}")


def fig3_lowlight_matching():
    snap_path = RES_DIR / "lowlight_match_snapshot.json"
    img1 = cv2.cvtColor(imread_unicode(RES_DIR / "sample_lowlight_1.png"), cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(imread_unicode(RES_DIR / "sample_lowlight_2.png"), cv2.COLOR_BGR2RGB)
    snap = json.loads(snap_path.read_text(encoding="utf-8"))

    # Brighten slightly ONLY for human viewing in the figure? Show true dark on left label + slight gamma boost for visibility, or true low-light!
    # Keep true low-light raw pixels (slightly stretched 1.8x for print readability, explicitly noted)
    vis1 = np.clip(img1.astype(np.float32) * 2.0, 0, 255).astype(np.uint8)
    vis2 = np.clip(img2.astype(np.float32) * 2.0, 0, 255).astype(np.uint8)
    H, W = vis1.shape[:2]
    pair_canvas = np.hstack([vis1, vis2])

    methods = ["ORB", "SIFT", "XFeat (ONNX-CPU)"]
    fig, axes = plt.subplots(3, 1, figsize=(12.5, 11.2), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"弱光+噪声退化工况特征匹配与 RANSAC 内点对比（TUM fr1/xyz 帧 #{snap['idx1']} → #{snap['idx2']}）",
        fontsize=13.5,
        fontweight="bold",
        color="#0F2537",
        y=0.985,
    )

    for ax, m in zip(axes, methods):
        d = snap["methods"][m]
        ax.imshow(pair_canvas)
        # Draw outliers in red (thin) and inliers in bright green
        p1_out = np.array(d["pts1_outliers"]) if d["pts1_outliers"] else np.zeros((0, 2))
        p2_out = np.array(d["pts2_outliers"]) if d["pts2_outliers"] else np.zeros((0, 2))
        p1_in = np.array(d["pts1_inliers"]) if d["pts1_inliers"] else np.zeros((0, 2))
        p2_in = np.array(d["pts2_inliers"]) if d["pts2_inliers"] else np.zeros((0, 2))

        for a, b in zip(p1_out[::max(1, len(p1_out) // 60)], p2_out[::max(1, len(p2_out) // 60)]):
            ax.plot([a[0], b[0] + W], [a[1], b[1]], color="#EF4444", linewidth=0.55, alpha=0.45)
        for a, b in zip(p1_in[::max(1, len(p1_in) // 160)], p2_in[::max(1, len(p2_in) // 160)]):
            ax.plot([a[0], b[0] + W], [a[1], b[1]], color="#22C55E", linewidth=0.85, alpha=0.82)

        err_str = f"平移误差 {d['trans_err_cm']:.2f} cm | 旋转误差 {d['rot_err_deg']:.2f}°" if d["trans_err_cm"] < 50 else "定位失败"
        ax.set_title(
            f"{m}：匹配 {d['n_matches']} 对  |  RANSAC 内点 {d['n_inliers']} 个（内点率 {d['inlier_ratio_pct']}%）  |  {err_str}",
            fontsize=10.8,
            fontweight="bold",
            color="#0F2537",
            pad=6,
        )
        ax.axis("off")

    fig.text(0.5, 0.01, "注：绿色连线为 PnP-RANSAC 内点，红色连线为外点；背景为弱光图像 2× 亮度拉伸便于目视查看，算法输入为原始暗光图像。", ha="center", fontsize=8.8, color="#475569")
    plt.tight_layout(rect=[0, 0.025, 1, 0.96])
    out = FIG_DIR / "fig3_lowlight_matching_visual.png"
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"[PLOT] {out}")


def fig4_trajectory(loc: dict):
    odo = loc["odometry"]
    gt = np.array(odo["ORB"]["gt_xyz"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=200)
    fig.patch.set_facecolor("white")
    fig.suptitle("TUM fr1/xyz 连续帧链式 RGB-D 视觉里程计轨迹对比（无回环纯前端）", fontsize=13.5, fontweight="bold", color="#0F2537", y=0.97)

    # XY top-down view
    ax1.plot(gt[:, 0], gt[:, 1], "k--", linewidth=2.0, label="Ground Truth 真值")
    styles = [("ORB", C_ORB, "-"), ("SIFT", C_SIFT, "-."), ("XFeat (ONNX-CPU)", C_XFEAT, "-")]
    for m, c, ls in styles:
        est = np.array(odo[m]["est_xyz"])
        ax1.plot(est[:, 0], est[:, 1], color=c, linestyle=ls, linewidth=1.8, label=f"{m} (ATE={odo[m]['ate_rmse_cm']} cm)")
    ax1.set_title("XY 平面轨迹对比（m）", fontsize=11, fontweight="bold", color="#0F2537")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.axis("equal")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.8, loc="best")

    # Frame-wise ATE curve
    steps = np.arange(len(gt))
    for m, c, ls in styles:
        est = np.array(odo[m]["est_xyz"])
        err_cm = np.linalg.norm(est - gt, axis=1) * 100.0
        ax2.plot(steps, err_cm, color=c, linestyle=ls, linewidth=1.8, label=f"{m} (RMSE={odo[m]['ate_rmse_cm']} cm)")
    ax2.set_title("随帧累积绝对位置误差 ATE（cm）", fontsize=11, fontweight="bold", color="#0F2537")
    ax2.set_xlabel("关键帧序号（步长 3 帧）")
    ax2.set_ylabel("位置误差 (cm)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.8, loc="upper left")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG_DIR / "fig4_trajectory_and_errors.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[PLOT] {out}")


def main():
    loc = json.loads((RES_DIR / "localization_benchmark.json").read_text(encoding="utf-8"))
    onnx_b = json.loads((RES_DIR / "onnx_benchmark.json").read_text(encoding="utf-8"))
    fig1_benchmark_dashboard(loc)
    fig2_onnx_deployment(onnx_b)
    fig3_lowlight_matching()
    fig4_trajectory(loc)


if __name__ == "__main__":
    main()
