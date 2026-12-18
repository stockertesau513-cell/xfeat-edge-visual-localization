# -*- coding: utf-8 -*-
"""Unified RGB-D Visual Localization Benchmark: ORB vs SIFT vs XFeat (ONNX Runtime CPU).
Evaluates normal & low-light localization accuracy (translation/rotation error vs TUM GT),
RANSAC inlier rate, per-stage runtime, CPU utilization, FPS, and chained trajectory error.
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import cv2
import psutil
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tum_loader import (
    TUM_FR1_K,
    TUM_FR1_DIST,
    TUM_DEPTH_SCALE,
    imread_unicode,
    imwrite_unicode,
    load_tum_sequence,
    simulate_low_light,
    relative_pose_error,
)
from xfeat_onnx_wrapper import XFeatONNXRuntime


class ORBBackend:
    name = "ORB"

    def __init__(self, nfeatures: int = 2000):
        self.det = cv2.ORB_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def extract(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = self.det.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            return np.zeros((0, 2), dtype=np.float32), None
        pts = np.array([k.pt for k in kps], dtype=np.float32)
        return pts, desc

    def match(self, desc1, desc2) -> Tuple[np.ndarray, np.ndarray]:
        if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
        knn = self.matcher.knnMatch(desc1, desc2, k=2)
        i1, i2 = [], []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                i1.append(pair[0].queryIdx)
                i2.append(pair[0].trainIdx)
        return np.array(i1, dtype=np.int64), np.array(i2, dtype=np.int64)


class SIFTBackend:
    name = "SIFT"

    def __init__(self, nfeatures: int = 2000):
        self.det = cv2.SIFT_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def extract(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = self.det.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            return np.zeros((0, 2), dtype=np.float32), None
        pts = np.array([k.pt for k in kps], dtype=np.float32)
        return pts, desc

    def match(self, desc1, desc2) -> Tuple[np.ndarray, np.ndarray]:
        if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
        knn = self.matcher.knnMatch(desc1, desc2, k=2)
        i1, i2 = [], []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                i1.append(pair[0].queryIdx)
                i2.append(pair[0].trainIdx)
        return np.array(i1, dtype=np.int64), np.array(i2, dtype=np.int64)


class XFeatORTBackend:
    name = "XFeat (ONNX-CPU)"

    def __init__(self, onnx_path: Path, top_k: int = 2000):
        self.engine = XFeatONNXRuntime(onnx_path, top_k=top_k)

    def extract(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self.engine.detect_and_compute(img_bgr)

    def match(self, desc1, desc2) -> Tuple[np.ndarray, np.ndarray]:
        return self.engine.match_mnn(desc1, desc2, min_cossim=0.82)


def backproject_depth_undistorted(pts1_raw: np.ndarray, pts1_undist: np.ndarray, depth_u16: np.ndarray, K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Look up depth at raw pixels and backproject using undistorted pixel coordinates."""
    H, W = depth_u16.shape
    u = np.round(pts1_raw[:, 0]).astype(np.int32)
    v = np.round(pts1_raw[:, 1]).astype(np.int32)
    in_b = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    z = np.zeros(len(pts1_raw), dtype=np.float64)
    z[in_b] = depth_u16[v[in_b], u[in_b]].astype(np.float64) / TUM_DEPTH_SCALE
    valid = in_b & (z > 0.25) & (z < 5.0)

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x3 = (pts1_undist[valid, 0] - cx) * z[valid] / fx
    y3 = (pts1_undist[valid, 1] - cy) * z[valid] / fy
    pts3d = np.stack([x3, y3, z[valid]], axis=1).astype(np.float64)
    return pts3d, valid


def refine_pose_huber(rvec_init: np.ndarray, tvec_init: np.ndarray, pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray):
    """Nonlinear Huber-loss reprojection refinement on undistorted observations."""
    zero_dist = np.zeros(5, dtype=np.float64)
    x0 = np.concatenate([rvec_init.reshape(3), tvec_init.reshape(3)])

    def residuals(params):
        proj, _ = cv2.projectPoints(pts3d, params[:3], params[3:], K, zero_dist)
        return (proj.reshape(-1, 2) - pts2d).ravel()

    res = least_squares(residuals, x0, method="trf", loss="huber", f_scale=1.5, max_nfev=25)
    rvec = res.x[:3].reshape(3, 1)
    tvec = res.x[3:].reshape(3, 1)
    return rvec, tvec


def estimate_relative_pose(
    pts1: np.ndarray,
    pts2: np.ndarray,
    depth1: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    do_refine: bool = True,
) -> Dict:
    """Estimate T_21 (camera1 -> camera2) from matched 2D points and frame-1 depth (symmetrically undistorted)."""
    n_matches = len(pts1)
    if n_matches < 8:
        return {"ok": False, "n_matches": n_matches, "n_valid_3d": 0, "n_inliers": 0, "inlier_ratio": 0.0, "T_21": np.eye(4)}

    # Undistort BOTH frames consistently using calibrated camera intrinsics & distortion
    u1 = cv2.undistortPoints(pts1.astype(np.float64).reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    u2 = cv2.undistortPoints(pts2.astype(np.float64).reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)

    pts3d, valid = backproject_depth_undistorted(pts1, u1, depth1, K)
    pts2_v = u2[valid].astype(np.float64)
    n_valid = len(pts3d)
    if n_valid < 8:
        return {"ok": False, "n_matches": n_matches, "n_valid_3d": n_valid, "n_inliers": 0, "inlier_ratio": 0.0, "T_21": np.eye(4)}

    zero_dist = np.zeros(5, dtype=np.float64)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d,
        pts2_v,
        K,
        zero_dist,
        iterationsCount=300,
        reprojectionError=2.5,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 6:
        return {"ok": False, "n_matches": n_matches, "n_valid_3d": n_valid, "n_inliers": 0, "inlier_ratio": 0.0, "T_21": np.eye(4)}

    inl_idx = inliers.ravel()
    if do_refine and len(inl_idx) >= 8:
        rvec, tvec = refine_pose_huber(rvec, tvec, pts3d[inl_idx], pts2_v[inl_idx], K)

    R, _ = cv2.Rodrigues(rvec)
    T_21 = np.eye(4, dtype=np.float64)
    T_21[:3, :3] = R
    T_21[:3, 3] = tvec.ravel()

    valid_indices = np.nonzero(valid)[0]
    inlier_mask_full = np.zeros(n_matches, dtype=bool)
    inlier_mask_full[valid_indices[inl_idx]] = True

    return {
        "ok": True,
        "n_matches": n_matches,
        "n_valid_3d": n_valid,
        "n_inliers": int(len(inl_idx)),
        "inlier_ratio": float(len(inl_idx) / max(n_valid, 1)),
        "T_21": T_21,
        "inlier_mask": inlier_mask_full,
    }


def run_pairwise_eval(backend, frames: List[Dict], pair_indices: List[Tuple[int, int]], low_light: bool = False) -> Dict:
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(interval=None)

    extract_ms_list = []
    match_ms_list = []
    pnp_ms_list = []
    inlier_ratios = []
    inlier_counts = []
    trans_errs = []
    rot_errs = []
    successes = []
    n_kpts_list = []

    # Cache features per unique frame index in pairs so we measure realistic per-frame extraction
    unique_idx = sorted(set([i for i, _ in pair_indices] + [j for _, j in pair_indices]))
    feat_cache = {}
    img_cache = {}
    for idx in unique_idx:
        img = imread_unicode(frames[idx]["rgb_path"])
        if low_light:
            img = simulate_low_light(img, gamma=2.6, gain=0.22, noise_std=6.0, seed=1000 + idx)
        img_cache[idx] = img

    # Warmup 3 frames
    for idx in unique_idx[:3]:
        backend.extract(img_cache[idx])

    proc.cpu_percent(interval=None)
    for idx in unique_idx:
        t0 = time.perf_counter()
        kpts, desc = backend.extract(img_cache[idx])
        extract_ms_list.append((time.perf_counter() - t0) * 1000.0)
        n_kpts_list.append(len(kpts))
        feat_cache[idx] = (kpts, desc)

    for i, j in pair_indices:
        kpts1, desc1 = feat_cache[i]
        kpts2, desc2 = feat_cache[j]
        depth1 = imread_unicode(frames[i]["depth_path"], cv2.IMREAD_UNCHANGED)

        t0 = time.perf_counter()
        idx1, idx2 = backend.match(desc1, desc2)
        match_ms_list.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        res = estimate_relative_pose(kpts1[idx1], kpts2[idx2], depth1, TUM_FR1_K, TUM_FR1_DIST, do_refine=True)
        pnp_ms_list.append((time.perf_counter() - t0) * 1000.0)

        T_gt_21 = np.linalg.inv(frames[j]["T_wc"]) @ frames[i]["T_wc"]
        if res["ok"]:
            t_err, r_err = relative_pose_error(res["T_21"], T_gt_21)
            ok_succ = (res["n_inliers"] >= 15) and (t_err < 5.0) and (r_err < 5.0)
        else:
            t_err, r_err = 999.0, 180.0
            ok_succ = False

        inlier_ratios.append(res["inlier_ratio"] * 100.0)
        inlier_counts.append(res["n_inliers"])
        successes.append(ok_succ)
        if ok_succ:
            trans_errs.append(t_err)
            rot_errs.append(r_err)

    cpu_pct = proc.cpu_percent(interval=None) / max(psutil.cpu_count(logical=True), 1)
    ext_mean = float(np.mean(extract_ms_list))
    mat_mean = float(np.mean(match_ms_list))
    pnp_mean = float(np.mean(pnp_ms_list))
    total_ms = ext_mean + mat_mean + pnp_mean

    return {
        "backend": backend.name,
        "mode": "low_light" if low_light else "normal",
        "num_pairs": len(pair_indices),
        "mean_kpts": round(float(np.mean(n_kpts_list)), 1),
        "extract_ms": round(ext_mean, 2),
        "match_ms": round(mat_mean, 2),
        "pnp_opt_ms": round(pnp_mean, 2),
        "total_ms": round(total_ms, 2),
        "pipeline_fps": round(1000.0 / total_ms, 2),
        "inlier_ratio_pct": round(float(np.mean(inlier_ratios)), 2),
        "mean_inliers": round(float(np.mean(inlier_counts)), 1),
        "success_rate_pct": round(float(np.mean(successes) * 100.0), 2),
        "trans_rmse_cm": round(float(np.sqrt(np.mean(np.square(trans_errs)))), 3) if trans_errs else None,
        "trans_mean_cm": round(float(np.mean(trans_errs)), 3) if trans_errs else None,
        "rot_rmse_deg": round(float(np.sqrt(np.mean(np.square(rot_errs)))), 3) if rot_errs else None,
        "rot_mean_deg": round(float(np.mean(rot_errs)), 3) if rot_errs else None,
        "cpu_util_pct": round(float(cpu_pct), 1),
        "per_pair_trans_cm": [round(x, 3) for x in trans_errs],
    }


def run_chained_odometry(backend, frames: List[Dict], step: int = 3, max_steps: int = 180) -> Dict:
    """Chained RGB-D visual odometry over consecutive frames to compare trajectory drift."""
    idxs = list(range(0, min(len(frames), step * max_steps + 1), step))
    T_est_curr = frames[idxs[0]]["T_wc"].copy()
    est_xyz = [T_est_curr[:3, 3].copy()]
    gt_xyz = [frames[idxs[0]]["T_wc"][:3, 3].copy()]

    img_prev = imread_unicode(frames[idxs[0]]["rgb_path"])
    depth_prev = imread_unicode(frames[idxs[0]]["depth_path"], cv2.IMREAD_UNCHANGED)
    kpts_prev, desc_prev = backend.extract(img_prev)

    for k in range(1, len(idxs)):
        idx = idxs[k]
        img_cur = imread_unicode(frames[idx]["rgb_path"])
        depth_cur = imread_unicode(frames[idx]["depth_path"], cv2.IMREAD_UNCHANGED)
        kpts_cur, desc_cur = backend.extract(img_cur)

        i1, i2 = backend.match(desc_prev, desc_cur)
        res = estimate_relative_pose(kpts_prev[i1], kpts_cur[i2], depth_prev, TUM_FR1_K, TUM_FR1_DIST, do_refine=True)
        if res["ok"] and res["n_inliers"] >= 12:
            # T_wc2 = T_wc1 @ inv(T_21)
            T_est_curr = T_est_curr @ np.linalg.inv(res["T_21"])

        est_xyz.append(T_est_curr[:3, 3].copy())
        gt_xyz.append(frames[idx]["T_wc"][:3, 3].copy())

        depth_prev = depth_cur
        kpts_prev, desc_prev = kpts_cur, desc_cur

    est_arr = np.array(est_xyz)
    gt_arr = np.array(gt_xyz)
    ate_errs_cm = np.linalg.norm(est_arr - gt_arr, axis=1) * 100.0
    return {
        "ate_rmse_cm": round(float(np.sqrt(np.mean(ate_errs_cm ** 2))), 2),
        "ate_mean_cm": round(float(np.mean(ate_errs_cm)), 2),
        "est_xyz": est_arr.tolist(),
        "gt_xyz": gt_arr.tolist(),
    }


def save_lowlight_match_sample(backends, frames: List[Dict], idx1: int, idx2: int, out_dir: Path):
    """Save raw low-light pair and per-backend inlier/outlier match arrays for plotting."""
    img1 = simulate_low_light(imread_unicode(frames[idx1]["rgb_path"]), gamma=2.6, gain=0.22, noise_std=6.0, seed=1000 + idx1)
    img2 = simulate_low_light(imread_unicode(frames[idx2]["rgb_path"]), gamma=2.6, gain=0.22, noise_std=6.0, seed=1000 + idx2)
    depth1 = imread_unicode(frames[idx1]["depth_path"], cv2.IMREAD_UNCHANGED)
    T_gt_21 = np.linalg.inv(frames[idx2]["T_wc"]) @ frames[idx1]["T_wc"]

    imwrite_unicode(out_dir / "sample_lowlight_1.png", img1)
    imwrite_unicode(out_dir / "sample_lowlight_2.png", img2)

    snap = {"idx1": idx1, "idx2": idx2, "methods": {}}
    for be in backends:
        k1, d1 = be.extract(img1)
        k2, d2 = be.extract(img2)
        m1, m2 = be.match(d1, d2)
        res = estimate_relative_pose(k1[m1], k2[m2], depth1, TUM_FR1_K, TUM_FR1_DIST, do_refine=True)
        t_err, r_err = relative_pose_error(res["T_21"], T_gt_21) if res["ok"] else (999.0, 180.0)
        inl_mask = res.get("inlier_mask", np.zeros(len(m1), dtype=bool))
        snap["methods"][be.name] = {
            "n_matches": int(len(m1)),
            "n_inliers": int(res["n_inliers"]),
            "inlier_ratio_pct": round(res["inlier_ratio"] * 100.0, 1),
            "trans_err_cm": round(t_err, 2),
            "rot_err_deg": round(r_err, 2),
            "pts1_inliers": k1[m1][inl_mask].tolist() if len(m1) else [],
            "pts2_inliers": k2[m2][inl_mask].tolist() if len(m1) else [],
            "pts1_outliers": k1[m1][~inl_mask].tolist() if len(m1) else [],
            "pts2_outliers": k2[m2][~inl_mask].tolist() if len(m1) else [],
        }
    (out_dir / "lowlight_match_snapshot.json").write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    seq_dir = REPO_ROOT / "data" / "rgbd_dataset_freiburg1_xyz"
    onnx_path = REPO_ROOT / "weights" / "xfeat_640x480.onnx"
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    frames = load_tum_sequence(seq_dir, max_diff=0.02)
    print(f"[DATA] Loaded {len(frames)} synchronized TUM fr1/xyz RGB-D frames with GT.")

    # Select 120 nontrivial baseline pairs (stride = 5 frames -> ~0.17 s motion)
    stride = 5
    pair_indices = [(i, i + stride) for i in range(0, len(frames) - stride, 6)][:120]
    print(f"[EVAL] Running {len(pair_indices)} pairs (stride={stride}) under Normal & Low-Light...")

    backends = [
        ORBBackend(nfeatures=1000),
        SIFTBackend(nfeatures=1000),
        XFeatORTBackend(onnx_path, top_k=1000),
    ]

    all_results = {"sequence": "TUM rgbd_dataset_freiburg1_xyz", "total_synced_frames": len(frames), "stride": stride, "normal": {}, "low_light": {}, "odometry": {}}

    for be in backends:
        print(f"\n--- Evaluating {be.name} [Normal] ---")
        r_norm = run_pairwise_eval(be, frames, pair_indices, low_light=False)
        all_results["normal"][be.name] = r_norm
        print(
            f"  ext={r_norm['extract_ms']}ms mat={r_norm['match_ms']}ms pnp={r_norm['pnp_opt_ms']}ms "
            f"| FPS={r_norm['pipeline_fps']} | inlier={r_norm['inlier_ratio_pct']}% | succ={r_norm['success_rate_pct']}% "
            f"| t_RMSE={r_norm['trans_rmse_cm']}cm r_RMSE={r_norm['rot_rmse_deg']}deg"
        )

        print(f"--- Evaluating {be.name} [Low-Light] ---")
        r_low = run_pairwise_eval(be, frames, pair_indices, low_light=True)
        all_results["low_light"][be.name] = r_low
        print(
            f"  ext={r_low['extract_ms']}ms mat={r_low['match_ms']}ms pnp={r_low['pnp_opt_ms']}ms "
            f"| FPS={r_low['pipeline_fps']} | inlier={r_low['inlier_ratio_pct']}% | succ={r_low['success_rate_pct']}% "
            f"| t_RMSE={r_low['trans_rmse_cm']}cm r_RMSE={r_low['rot_rmse_deg']}deg"
        )

        print(f"--- Running Chained Odometry ({be.name}) ---")
        odo = run_chained_odometry(be, frames, step=3, max_steps=160)
        all_results["odometry"][be.name] = odo
        print(f"  Chained ATE RMSE={odo['ate_rmse_cm']} cm (mean={odo['ate_mean_cm']} cm)")

    # Save visual snapshot on a challenging mid-sequence pair
    save_lowlight_match_sample(backends, frames, idx1=180, idx2=188, out_dir=results_dir)

    out_json = results_dir / "localization_benchmark.json"
    out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] {out_json}")


if __name__ == "__main__":
    main()
