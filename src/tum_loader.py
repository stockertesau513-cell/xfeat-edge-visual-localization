# -*- coding: utf-8 -*-
"""TUM RGB-D dataset loader, timestamp associator, SE(3) ground-truth parser,
and realistic low-light camera degradation simulator.
"""
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import cv2


# Official TUM Freiburg 1 camera intrinsics (640x480)
TUM_FR1_K = np.array(
    [
        [517.306408, 0.0, 318.643040],
        [0.0, 516.469215, 255.313989],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
TUM_FR1_DIST = np.array([0.262383, -0.953104, -0.005358, 0.002628, 1.163314], dtype=np.float64)
TUM_DEPTH_SCALE = 5000.0


def imread_unicode(path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    """Windows-safe image reader supporting non-ASCII/Chinese file paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"Failed to decode image: {path}")
    return img


def imwrite_unicode(path, img: np.ndarray) -> None:
    """Windows-safe image writer supporting non-ASCII/Chinese file paths."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(p))


def _read_file_list(filepath: Path) -> Dict[float, List[str]]:
    data = {}
    with filepath.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            data[float(parts[0])] = parts[1:]
    return data


def _associate(first_dict: Dict[float, List[str]], second_dict: Dict[float, List[str]], max_diff: float = 0.02) -> List[Tuple[float, float]]:
    first_keys = sorted(first_dict.keys())
    second_keys = sorted(second_dict.keys())
    second_arr = np.array(second_keys)
    matches = []
    used_second = set()
    for t1 in first_keys:
        idx = int(np.argmin(np.abs(second_arr - t1)))
        t2 = second_keys[idx]
        if abs(t1 - t2) < max_diff and t2 not in used_second:
            matches.append((t1, t2))
            used_second.add(t2)
    return matches


def quat_to_rotmat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (qx, qy, qz, qw) to 3x3 rotation matrix."""
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(vals: List[str]) -> np.ndarray:
    tx, ty, tz, qx, qy, qz, qw = [float(v) for v in vals[:7]]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_to_rotmat(qx, qy, qz, qw)
    T[:3, 3] = [tx, ty, tz]
    return T


def load_tum_sequence(seq_dir: Path, max_diff: float = 0.02) -> List[Dict]:
    """Load synchronized (rgb_path, depth_path, T_wc) frames from a TUM RGB-D folder."""
    seq_dir = Path(seq_dir)
    rgb_dict = _read_file_list(seq_dir / "rgb.txt")
    depth_dict = _read_file_list(seq_dir / "depth.txt")
    gt_dict = _read_file_list(seq_dir / "groundtruth.txt")

    rgb_depth = _associate(rgb_dict, depth_dict, max_diff=max_diff)
    gt_keys = np.array(sorted(gt_dict.keys()))

    frames = []
    for t_rgb, t_depth in rgb_depth:
        idx = int(np.argmin(np.abs(gt_keys - t_rgb)))
        t_gt = float(gt_keys[idx])
        if abs(t_gt - t_rgb) > max_diff:
            continue
        frames.append(
            {
                "timestamp": t_rgb,
                "rgb_path": str(seq_dir / rgb_dict[t_rgb][0]),
                "depth_path": str(seq_dir / depth_dict[t_depth][0]),
                "T_wc": pose_to_matrix(gt_dict[t_gt]),
            }
        )
    return frames


def simulate_low_light(img_bgr: np.ndarray, gamma: float = 2.6, gain: float = 0.22, noise_std: float = 6.0, seed: int = 42) -> np.ndarray:
    """Physically motivated low-light camera degradation:
    dark exposure gain + nonlinear gamma darkening + sensor read/shot noise.
    """
    rng = np.random.default_rng(seed)
    img_f = img_bgr.astype(np.float32) / 255.0
    dark = np.power(np.clip(img_f, 0.0, 1.0), gamma) * gain
    dark_u8 = dark * 255.0
    noise = rng.normal(0.0, noise_std, size=dark_u8.shape).astype(np.float32)
    out = np.clip(dark_u8 + noise, 0.0, 255.0).astype(np.uint8)
    return out


def relative_pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> Tuple[float, float]:
    """Return (translation_error_cm, rotation_error_deg) between T_est and T_gt."""
    T_err = np.linalg.inv(T_gt) @ T_est
    trans_cm = float(np.linalg.norm(T_err[:3, 3]) * 100.0)
    tr = float(np.trace(T_err[:3, :3]))
    cos_ang = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    rot_deg = float(np.degrees(np.arccos(cos_ang)))
    return trans_cm, rot_deg
