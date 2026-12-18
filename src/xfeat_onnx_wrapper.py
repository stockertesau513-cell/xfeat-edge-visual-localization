# -*- coding: utf-8 -*-
"""ONNX-clean XFeat export wrapper and pure-NumPy/OpenCV ONNX Runtime inference engine.
No PyTorch dependency is needed at ONNX Runtime inference time.
"""
from pathlib import Path
from typing import Tuple
import sys
import numpy as np
import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
XFEAT_DIR = REPO_ROOT / "third_party" / "accelerated_features"


def _ensure_xfeat_path():
    p = str(XFEAT_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def build_onnx_export_module(weights_path: Path):
    """Build an ONNX-friendly wrapper around official XFeatModel (no Tensor.unfold)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _ensure_xfeat_path()
    from modules.model import XFeatModel

    class XFeatONNXNet(nn.Module):
        def __init__(self, core: XFeatModel):
            super().__init__()
            self.core = core

        @staticmethod
        def _unfold8_onnx(x: torch.Tensor) -> torch.Tensor:
            B, C, H, W = x.shape
            # Exact algebraic equivalent of XFeatModel._unfold2d(x, ws=8) using pure Reshape+Transpose
            x = x.reshape(B, C, H // 8, 8, W // 8, 8)
            x = x.permute(0, 1, 3, 5, 2, 4).reshape(B, C * 64, H // 8, W // 8)
            return x

        def forward(self, x: torch.Tensor):
            # x: (1, 3, H, W) float32 in [0, 1], H & W divisible by 32
            xg = x.mean(dim=1, keepdim=True)
            xg = self.core.norm(xg)

            x1 = self.core.block1(xg)
            x2 = self.core.block2(x1 + self.core.skip1(xg))
            x3 = self.core.block3(x2)
            x4 = self.core.block4(x3)
            x5 = self.core.block5(x4)

            h3, w3 = x3.shape[-2], x3.shape[-1]
            x4_up = F.interpolate(x4, size=(h3, w3), mode="bilinear", align_corners=False)
            x5_up = F.interpolate(x5, size=(h3, w3), mode="bilinear", align_corners=False)
            feats = self.core.block_fusion(x3 + x4_up + x5_up)

            rel_map = self.core.heatmap_head(feats)                    # (B, 1, H/8, W/8)
            kpt_logits = self.core.keypoint_head(self._unfold8_onnx(xg))  # (B, 65, H/8, W/8)

            # L2-normalize dense descriptors & convert keypoint logits to (B, 1, H, W) heatmap
            feats_norm = F.normalize(feats, dim=1)
            scores = F.softmax(kpt_logits, dim=1)[:, :64, :, :]
            B, _, H8, W8 = scores.shape
            kpt_heatmap = (
                scores.permute(0, 2, 3, 1)
                .reshape(B, H8, W8, 8, 8)
                .permute(0, 1, 3, 2, 4)
                .reshape(B, 1, H8 * 8, W8 * 8)
            )
            return feats_norm, kpt_heatmap, rel_map

    core = XFeatModel().eval()
    state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    core.load_state_dict(state)
    return XFeatONNXNet(core).eval()


class XFeatONNXRuntime:
    """Pure ONNX Runtime + OpenCV/NumPy XFeat sparse extractor & MNN matcher."""

    def __init__(self, onnx_path: Path, top_k: int = 2000, detection_threshold: float = 0.05, num_threads: int = 0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads > 0:
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(Path(onnx_path).read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.top_k = top_k
        self.det_thresh = detection_threshold
        self._nms_kernel = np.ones((5, 5), dtype=np.uint8)

    @staticmethod
    def _preprocess(img_bgr: np.ndarray) -> Tuple[np.ndarray, float, float]:
        H, W = img_bgr.shape[:2]
        _H, _W = (H // 32) * 32, (W // 32) * 32
        rh, rw = H / _H, W / _W
        if (_H, _W) != (H, W):
            img_bgr = cv2.resize(img_bgr, (_W, _H), interpolation=cv2.INTER_LINEAR)
        # Note: official XFeatModel takes mean across channels, so RGB/BGR channel order is invariant.
        arr = img_bgr.astype(np.float32) * (1.0 / 255.0)
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, _H, _W)
        return np.ascontiguousarray(tensor), rh, rw

    def detect_and_compute(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (keypoints [N, 2] float32 (x,y), descriptors [N, 64] float32 L2-normalized)."""
        inp, rh, rw = self._preprocess(img_bgr)
        feats_norm, kpt_hm, rel_map = self.sess.run(None, {self.input_name: inp})

        hm = kpt_hm[0, 0]       # (H, W)
        rel = rel_map[0, 0]     # (H/8, W/8)
        fmap = feats_norm[0]    # (64, H/8, W/8)
        H, W = hm.shape
        H8, W8 = rel.shape

        # Fast 5x5 NMS via OpenCV dilate
        dilated = cv2.dilate(hm, self._nms_kernel)
        mask = (hm == dilated) & (hm > self.det_thresh)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0, 64), dtype=np.float32)

        # Bilinear sample reliability map at (xs, ys) -> map to (H8, W8)
        fx = (xs.astype(np.float32) / float(W)) * (W8 - 1)
        fy = (ys.astype(np.float32) / float(H)) * (H8 - 1)
        x0 = np.clip(np.floor(fx).astype(np.int32), 0, W8 - 1)
        y0 = np.clip(np.floor(fy).astype(np.int32), 0, H8 - 1)
        x1 = np.clip(x0 + 1, 0, W8 - 1)
        y1 = np.clip(y0 + 1, 0, H8 - 1)
        wx = fx - x0
        wy = fy - y0
        rel_val = (
            rel[y0, x0] * (1 - wx) * (1 - wy)
            + rel[y0, x1] * wx * (1 - wy)
            + rel[y1, x0] * (1 - wx) * wy
            + rel[y1, x1] * wx * wy
        )
        scores = hm[ys, xs] * rel_val

        # Select top_k
        if len(scores) > self.top_k:
            top_idx = np.argpartition(-scores, self.top_k)[: self.top_k]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
        else:
            top_idx = np.argsort(-scores)

        xs = xs[top_idx]
        ys = ys[top_idx]
        x0, y0, x1, y1 = x0[top_idx], y0[top_idx], x1[top_idx], y1[top_idx]
        wx = wx[top_idx][None, :]
        wy = wy[top_idx][None, :]

        # Vectorized bilinear descriptor interpolation (64, N) -> (N, 64)
        desc = (
            fmap[:, y0, x0] * (1 - wx) * (1 - wy)
            + fmap[:, y0, x1] * wx * (1 - wy)
            + fmap[:, y1, x0] * (1 - wx) * wy
            + fmap[:, y1, x1] * wx * wy
        ).T
        norms = np.linalg.norm(desc, axis=1, keepdims=True) + 1e-8
        desc = (desc / norms).astype(np.float32)

        kpts = np.stack([xs.astype(np.float32) * rw, ys.astype(np.float32) * rh], axis=1)
        return kpts, desc

    @staticmethod
    def match_mnn(desc1: np.ndarray, desc2: np.ndarray, min_cossim: float = 0.82) -> Tuple[np.ndarray, np.ndarray]:
        """Mutual Nearest Neighbor cosine-similarity matcher."""
        if len(desc1) == 0 or len(desc2) == 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
        sim = desc1 @ desc2.T
        m12 = np.argmax(sim, axis=1)
        m21 = np.argmax(sim, axis=0)
        idx0 = np.arange(len(m12))
        mutual = m21[m12] == idx0
        if min_cossim > 0:
            best_sim = sim[idx0, m12]
            good = mutual & (best_sim > min_cossim)
        else:
            good = mutual
        return idx0[good], m12[good]
