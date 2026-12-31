"""
Multi-Task Training & Clamped-STE XINT8 QAT Pipeline for XDNA-Omni v1
(Single-Pass Fused 720p->1080p Temporal SR + 2x/3x/4x Optical-Flow VFI + HUD Lock).

Reuses the existing packed datasets on KonradPC (zero re-download):
  - SR lossless pools:  reds_train/val (120fps PNG), games_train/val (PC game PNG), lsdir_train (2K PNG)
  - VFI video pools:    seq7_train/val (7-frame 2x/3x/4x clips), triplets_train/val (Vimeo-90K)

Training geometry: 480x288 HR <-> 320x192 LR <-> 160x96 S2D(2) <-> 80x48 flow
  * Fits 1:1 inside ALL 5 datasets without resampling blur
  * Exact physical-pixel scale invariance (1 S2D px == 3 HR px == 0.8 units in 512x288 flow coords)
  * Unrolled 3-frame causal recurrent pass (F_m1 -> F_0 -> F_1) + intermediate GT F_t at alpha in (0,1)
  * Joint SR (Charbonnier + EdgeLaplacian + VGG16 + Temporal Stability)
    + VFI (Charbonnier + Census + Laplacian + VGG16 + Edge-Aware Flow TV + Curvature Reg + HUD BCE + Zero-Flow HUD)
  * Proven 2-Phase XDNA 2 Schedule:
      Phase 1: BF16 FP convergence (default 42 epochs)
      Calibration: Clean unseen val 95th-percentile frozen power-of-two XINT8 scales (1/128 locked I/O)
      Phase 2: Clamped-STE Frozen-Scale XINT8 QAT (default 14 epochs) -> automatic ONNX export + parity check!
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

from model_omni import (
    XDNAOmni,
    P2ActQuant,
    QConv2d,
    nearest_pow2_scale,
    catmull_rom_5tap_torch,
    synthesize_vfi_crop_exact,
)
from export_xdna_omni import export_xdna_omni_onnx, verify_parity

TRAIN_HR_W, TRAIN_HR_H = 480, 288
TRAIN_LR_W, TRAIN_LR_H = 320, 192
VAL_SR_W, VAL_SR_H = 576, 288
VAL_SR_LR_W, VAL_SR_LR_H = 384, 192


# =============================================================================
# Synthetic Crisp Static Game HUD (identically pasted on F_m1, F_0, F_t, F_1!)
# =============================================================================
def draw_synthetic_hud(img_h: int, img_w: int, rng: np.random.Generator):
    rgb = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    alpha = np.zeros((img_h, img_w), dtype=np.float32)

    def paint_rect(x0, y0, x1, y1, color, op=0.85, thickness=-1):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(img_w - 1, int(x1)), min(img_h - 1, int(y1))
        if x1 <= x0 or y1 <= y0:
            return
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness)
        sel = mask > 0
        rgb[sel] = color
        alpha[sel] = np.maximum(alpha[sel], op)

    if rng.random() < 0.65:
        cx, cy = img_w // 2 + int(rng.integers(-6, 7)), img_h // 2 + int(rng.integers(-4, 5))
        arm = int(rng.integers(5, 13))
        gap = int(rng.integers(2, 5))
        col = tuple(int(c) for c in rng.choice([[255, 255, 255], [0, 255, 120], [255, 60, 60], [255, 230, 80]]))
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.line(mask, (cx - arm, cy), (cx - gap, cy), 255, 1)
        cv2.line(mask, (cx + gap, cy), (cx + arm, cy), 255, 1)
        cv2.line(mask, (cx, cy - arm), (cx, cy - gap), 255, 1)
        cv2.line(mask, (cx, cy + gap), (cx, cy + arm), 255, 1)
        sel = mask > 0
        rgb[sel] = col
        alpha[sel] = 0.95

    if rng.random() < 0.75:
        bottom = rng.random() < 0.65
        left = rng.random() < 0.65
        bw = int(rng.integers(72, 145))
        bh = int(rng.integers(8, 16))
        x0 = int(rng.integers(10, 28)) if left else img_w - bw - int(rng.integers(10, 28))
        y0 = img_h - bh - int(rng.integers(12, 30)) if bottom else int(rng.integers(10, 24))
        paint_rect(x0 - 2, y0 - 2, x0 + bw + 2, y0 + bh + 2, (18, 22, 28), op=float(rng.uniform(0.55, 0.85)))
        fill_w = int(bw * rng.uniform(0.35, 0.98))
        bar_col = tuple(int(c) for c in rng.choice([[220, 45, 55], [45, 210, 110], [65, 160, 250], [240, 190, 40]]))
        paint_rect(x0, y0, x0 + fill_w, y0 + bh, bar_col, op=0.95)
        paint_rect(x0 - 2, y0 - 2, x0 + bw + 2, y0 + bh + 2, (230, 235, 240), op=0.9, thickness=1)

    if rng.random() < 0.70:
        tx = int(rng.integers(14, max(15, img_w - 110)))
        ty = int(rng.choice([rng.integers(20, 42), rng.integers(img_h - 32, img_h - 10)]))
        txt = str(rng.choice(["HP 100/100", "30 / 120", "LVL 42", "FPS 120", "01:45", "OBJ 3/5", "98%"]))
        scale = float(rng.uniform(0.38, 0.60))
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.putText(mask, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 1, cv2.LINE_AA)
        smask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.putText(smask, txt, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 1, cv2.LINE_AA)
        s_sel = (smask > 0) & (mask == 0)
        rgb[s_sel] = (10, 10, 10)
        alpha[s_sel] = np.maximum(alpha[s_sel], 0.75)
        t_sel = mask > 0
        rgb[t_sel] = (245, 245, 245)
        alpha[t_sel] = np.maximum(alpha[t_sel], mask[t_sel].astype(np.float32) / 255.0)

    if rng.random() < 0.35:
        sz = int(rng.integers(44, 68))
        x0 = img_w - sz - int(rng.integers(10, 22)) if rng.random() < 0.7 else int(rng.integers(10, 22))
        y0 = int(rng.integers(10, 22))
        paint_rect(x0, y0, x0 + sz, y0 + sz, (24, 32, 42), op=float(rng.uniform(0.50, 0.75)))
        paint_rect(x0, y0, x0 + sz, y0 + sz, (190, 210, 225), op=0.90, thickness=1)
        cv2.circle(rgb, (x0 + sz // 2, y0 + sz // 2), 2, (255, 230, 50), -1)
        cv2.circle(alpha, (x0 + sz // 2, y0 + sz // 2), 2, 1.0, -1)

    return rgb, alpha


# =============================================================================
# Fast pread Multi-Task Dataset (SR Lossless + VFI 7-Frame / Triplets)
# =============================================================================
class _BinPool:
    def __init__(self, bin_path: str, idx_path: str):
        self.bin_path = bin_path
        self.idx = np.load(idx_path) if os.path.exists(idx_path) else None
        self._fd = None

    def __len__(self):
        return 0 if self.idx is None else len(self.idx)

    def _fd_open(self):
        if self._fd is None:
            self._fd = os.open(self.bin_path, os.O_RDONLY)
        return self._fd

    def read_img(self, off: int, ln: int) -> np.ndarray:
        buf = os.pread(self._fd_open(), int(ln), int(off))
        bgr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _crop_480x288(imgs: List[np.ndarray], rng: np.random.Generator, center: bool = False) -> List[np.ndarray]:
    H, W = imgs[0].shape[:2]
    if H == TRAIN_HR_H and W == TRAIN_HR_W:
        return imgs
    if H < TRAIN_HR_H or W < TRAIN_HR_W:
        return [cv2.resize(im, (TRAIN_HR_W, TRAIN_HR_H), interpolation=cv2.INTER_CUBIC) for im in imgs]
    if center:
        y0 = (H - TRAIN_HR_H) // 2
        x0 = (W - TRAIN_HR_W) // 2
    else:
        y0 = int(rng.integers(0, H - TRAIN_HR_H + 1))
        x0 = int(rng.integers(0, W - TRAIN_HR_W + 1))
    return [im[y0 : y0 + TRAIN_HR_H, x0 : x0 + TRAIN_HR_W] for im in imgs]


def _pan_still_quad(rgb_u8: np.ndarray, rng: np.random.Generator):
    """Synthesize smooth curved 4-frame trajectory (F_m1, F_0, F_t, F_1) from lossless 648x372 crop."""
    H, W = rgb_u8.shape[:2]
    mode = rng.random()
    if mode < 0.25:
        vx, vy = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-1.5, 1.5))
        ax, ay = float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.3, 0.3))
        zoom_step = float(rng.uniform(-0.002, 0.002))
    elif mode < 0.85:
        vx, vy = float(rng.uniform(-28.0, 28.0)), float(rng.uniform(-14.0, 14.0))
        ax, ay = float(rng.uniform(-6.0, 6.0)), float(rng.uniform(-3.0, 3.0))
        zoom_step = float(rng.uniform(-0.008, 0.008))
    else:
        vx = vy = ax = ay = zoom_step = 0.0

    alpha = float(rng.choice([0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75]))
    # Keyframe times: t = -1 (F_m1), 0 (F_0), alpha (F_t), 1 (F_1)
    ts = [-1.0, 0.0, alpha, 1.0]

    # Clamp trajectory inside valid crop margins
    max_x = max(abs(vx * t + 0.5 * ax * t * t) for t in ts) + 6.0
    max_y = max(abs(vy * t + 0.5 * ay * t * t) for t in ts) + 6.0
    lim_x = max(1.0, (W - TRAIN_HR_W) * 0.5 - 4.0)
    lim_y = max(1.0, (H - TRAIN_HR_H) * 0.5 - 4.0)
    if max_x > lim_x:
        sc = lim_x / max_x
        vx *= sc
        ax *= sc
    if max_y > lim_y:
        sc = lim_y / max_y
        vy *= sc
        ay *= sc

    cx0 = (W - TRAIN_HR_W) * 0.5
    cy0 = (H - TRAIN_HR_H) * 0.5
    out = []
    for t in ts:
        s = 1.0 + zoom_step * t
        tx = cx0 + vx * t + 0.5 * ax * t * t
        ty = cy0 + vy * t + 0.5 * ay * t * t
        M = np.array([[1.0 / s, 0.0, -tx / s], [0.0, 1.0 / s, -ty / s]], dtype=np.float32)
        f = cv2.warpAffine(rgb_u8, M, (TRAIN_HR_W, TRAIN_HR_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        out.append(f)
    return out[0], out[1], out[2], out[3], alpha


class MixedOmniTrainDataset(Dataset):
    """Balanced joint SR + VFI training mixture:
      40% seq7_train (real 1080p 7-frame 2x/3x/4x video)
      10% triplets_train (Vimeo-90K diverse real motion)
      22% reds_train (lossless 120fps PNG video -> crisp temporal SR + VFI)
      18% games_train (lossless PC video game PNG renders -> sharp game SR + curved pan VFI)
      10% lsdir_train (lossless 2K high-detail PNG renders)
    Returns:
      (fm1, f0, f1, ft, alpha, ui_gt_u8, sr_weight, is_3frame)
      all frames uint8 [3, 288, 480], ui_gt_u8 [1, 288, 480].
    """

    def __init__(self, sr_data_dir: str, vfi_data_dir: str, epoch_samples: int = 24000, hud_prob: float = 0.35):
        self.epoch_samples = epoch_samples
        self.hud_prob = hud_prob
        self.seq7 = _BinPool(os.path.join(vfi_data_dir, "seq7_train.bin"), os.path.join(vfi_data_dir, "seq7_train.idx.npy"))
        self.tri = _BinPool(os.path.join(vfi_data_dir, "triplets_train.bin"), os.path.join(vfi_data_dir, "triplets_train.idx.npy"))
        self.reds = _BinPool(os.path.join(sr_data_dir, "reds_train.bin"), os.path.join(sr_data_dir, "reds_train.idx.npy"))
        self.games = _BinPool(os.path.join(sr_data_dir, "games_train.bin"), os.path.join(sr_data_dir, "games_train.idx.npy"))
        self.lsdir = _BinPool(os.path.join(sr_data_dir, "lsdir_train.bin"), os.path.join(sr_data_dir, "lsdir_train.idx.npy"))
        print(
            f"[data:omni] seq7={len(self.seq7):,} | tri={len(self.tri):,} | "
            f"reds={len(self.reds):,} | games={len(self.games):,} | lsdir={len(self.lsdir):,} "
            f"({epoch_samples:,} samples/ep)",
            flush=True,
        )
        assert len(self.seq7) > 0 and len(self.reds) > 0 and len(self.games) > 0, "Missing required packed pools!"

    def __len__(self):
        return self.epoch_samples

    def __getitem__(self, idx: int):
        rng = np.random.default_rng()
        u = rng.random()

        if u < 0.40:
            # seq7_train: true 3-frame 2x/3x/4x motion + mild SR weight (0.25, JPEG q=95)
            i = int(rng.integers(0, len(self.seq7)))
            row = self.seq7.idx[i]
            mode = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.35, 0.25, 0.10]))
            if mode == 0:
                base = int(rng.choice([0, 1, 2]))
                i_m1, i_0, i_t, i_1 = base, base + 2, base + 3, base + 4
                alpha = 0.5
            elif mode == 1:
                i_m1, i_0, i_1 = 0, 3, 6
                i_t, alpha = (4, 1.0 / 3.0) if rng.random() < 0.5 else (5, 2.0 / 3.0)
            elif mode == 2:
                i_m1, i_0, i_1 = 0, 2, 6
                i_t, alpha = [(3, 0.25), (4, 0.50), (5, 0.75)][int(rng.integers(0, 3))]
            else:
                i_m1, i_0, i_1 = 0, 0, 6
                i_t = int(rng.integers(1, 6))
                alpha = float(i_t) / 6.0
            fm1 = self.seq7.read_img(row[i_m1, 0], row[i_m1, 1])
            f0 = self.seq7.read_img(row[i_0, 0], row[i_0, 1])
            ft = self.seq7.read_img(row[i_t, 0], row[i_t, 1])
            f1 = self.seq7.read_img(row[i_1, 0], row[i_1, 1])
            fm1, f0, ft, f1 = _crop_480x288([fm1, f0, ft, f1], rng)
            is_3frame = 1.0 if i_m1 != i_0 else 0.0
            sr_w = 0.25
        elif u < 0.50 and len(self.tri) > 0:
            # Vimeo-90K triplet: 2-frame diverse motion
            i = int(rng.integers(0, len(self.tri)))
            row = self.tri.idx[i]
            f0 = self.tri.read_img(row[0, 0], row[0, 1])
            ft = self.tri.read_img(row[1, 0], row[1, 1])
            f1 = self.tri.read_img(row[2, 0], row[2, 1])
            f0, ft, f1 = _crop_480x288([f0, ft, f1], rng)
            fm1 = f0
            alpha = 0.5
            is_3frame = 0.0
            sr_w = 0.20
        elif u < 0.72:
            # REDS 120fps lossless 4-frame clip: crisp temporal SR (w=1.0) + real 2x/3x VFI!
            i = int(rng.integers(0, len(self.reds)))
            row = self.reds.idx[i]
            fs = [self.reds.read_img(row[k, 0], row[k, 1]) for k in range(4)]
            if rng.random() < 0.5:
                fs = fs[::-1]
            fs = _crop_480x288(fs, rng)
            if rng.random() < 0.5:
                # 3-frame: (fs[0], fs[1], fs[3]) with intermediate fs[2] at alpha=0.5!
                fm1, f0, ft, f1 = fs[0], fs[1], fs[2], fs[3]
                alpha = 0.5
                is_3frame = 1.0
            else:
                # 2-frame 3x span: (fs[0], fs[3]) with fs[1] (1/3) or fs[2] (2/3)
                fm1, f0, f1 = fs[0], fs[0], fs[3]
                ft, alpha = (fs[1], 1.0 / 3.0) if rng.random() < 0.5 else (fs[2], 2.0 / 3.0)
                is_3frame = 0.0
            sr_w = 1.0
        elif u < 0.90:
            # PC Video Game lossless render: sharp game SR (w=1.15) + curved pan VFI!
            i = int(rng.integers(0, len(self.games)))
            img = self.games.read_img(self.games.idx[i, 0], self.games.idx[i, 1])
            fm1, f0, ft, f1, alpha = _pan_still_quad(img, rng)
            is_3frame = 1.0
            sr_w = 1.15
        else:
            # LSDIR 2K lossless render: ultra-fine texture SR (w=1.0) + curved pan VFI!
            i = int(rng.integers(0, len(self.lsdir)))
            img = self.lsdir.read_img(self.lsdir.idx[i, 0], self.lsdir.idx[i, 1])
            fm1, f0, ft, f1, alpha = _pan_still_quad(img, rng)
            is_3frame = 1.0
            sr_w = 1.0

        # Random spatial/temporal flips
        if rng.random() < 0.5:
            fm1, f0, ft, f1 = fm1[:, ::-1], f0[:, ::-1], ft[:, ::-1], f1[:, ::-1]
        if rng.random() < 0.25:
            fm1, f0, ft, f1 = fm1[::-1, :], f0[::-1, :], ft[::-1, :], f1[::-1, :]
        if rng.random() < 0.30:
            f0, f1 = f1, f0
            fm1 = f0
            alpha = 1.0 - alpha
            is_3frame = 0.0
        if is_3frame > 0.5 and rng.random() < 0.20:
            fm1 = f0
            is_3frame = 0.0

        # Synthetic static HUD overlay (teaches BOTH crisp HUD upscaling AND ch14 HUD VFI lock!)
        if self.hud_prob > 0.0 and rng.random() < self.hud_prob:
            hud_u8, hud_a = draw_synthetic_hud(TRAIN_HR_H, TRAIN_HR_W, rng)
            sel = hud_a > 0.05
            if np.any(sel):
                a_s = hud_a[sel, None]
                om_s = 1.0 - a_s
                h_s = hud_u8[sel].astype(np.float32) * a_s

                def blend_hud(im):
                    out = im.copy()
                    out[sel] = np.clip(im[sel].astype(np.float32) * om_s + h_s, 0.0, 255.0).astype(np.uint8)
                    return out

                f0 = blend_hud(f0)
                ft = blend_hud(ft)
                f1 = blend_hud(f1)
                fm1 = f0 if (fm1 is f0) else blend_hud(fm1)
            ui_gt_u8 = (hud_a > 0.25).astype(np.uint8) * 255
        else:
            ui_gt_u8 = np.zeros((TRAIN_HR_H, TRAIN_HR_W), dtype=np.uint8)

        def to_t(im: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))

        return (
            to_t(fm1),
            to_t(f0),
            to_t(f1),
            to_t(ft),
            torch.tensor(alpha, dtype=torch.float32),
            torch.from_numpy(ui_gt_u8).unsqueeze(0),
            torch.tensor(sr_w, dtype=torch.float32),
            torch.tensor(is_3frame, dtype=torch.float32),
        )


class ValSRClipDataset(Dataset):
    """Unseen REDS 4-frame clips cropped cleanly to 576x288 (exact H%24==0, W%16==0 @ S2D!)."""

    def __init__(self, bin_path: str, idx_path: str):
        self.pool = _BinPool(bin_path, idx_path)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i):
        row = self.pool.idx[i]
        frames = []
        for k in range(4):
            im = self.pool.read_img(row[k, 0], row[k, 1])
            y0 = (im.shape[0] - VAL_SR_H) // 2
            x0 = (im.shape[1] - VAL_SR_W) // 2
            frames.append(im[y0 : y0 + VAL_SR_H, x0 : x0 + VAL_SR_W])
        return torch.from_numpy(np.stack(frames, axis=0)).permute(0, 3, 1, 2).contiguous()


class ValSRGamesDataset(Dataset):
    """Deterministic 4-frame sub-pixel panned clips (576x288) from unseen lossless PC game frames."""

    def __init__(self, bin_path: str, idx_path: str):
        self.pool = _BinPool(bin_path, idx_path)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i):
        img = self.pool.read_img(self.pool.idx[i, 0], self.pool.idx[i, 1])
        H, W = img.shape[:2]
        rng = np.random.default_rng(10000 + i)
        vx = float(rng.uniform(-3.0, 3.0))
        vy = float(rng.uniform(-2.0, 2.0))
        cx0 = (W - VAL_SR_W) * 0.5
        cy0 = (H - VAL_SR_H) * 0.5
        frames = []
        for k in range(4):
            dt = k - 1.5
            M = np.array([[1.0, 0.0, -(cx0 + vx * dt)], [0.0, 1.0, -(cy0 + vy * dt)]], dtype=np.float32)
            f = cv2.warpAffine(img, M, (VAL_SR_W, VAL_SR_H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
            frames.append(f)
        return torch.from_numpy(np.stack(frames, axis=0)).permute(0, 3, 1, 2).contiguous()


class ValVFIDataset(Dataset):
    """Deterministic unseen 2x/3x/4x VFI validation set from seq7_val (cropped 480x288)."""

    def __init__(self, bin_path: str, idx_path: str):
        self.pool = _BinPool(bin_path, idx_path)

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, idx):
        row = self.pool.idx[idx]
        mode = idx % 3
        if mode == 0:
            i_m1, i_0, i_t, i_1, alpha = 0, 2, 3, 4, 0.5
        elif mode == 1:
            i_m1, i_0, i_1 = 0, 3, 6
            i_t, alpha = (4, 1.0 / 3.0) if ((idx // 3) % 2 == 0) else (5, 2.0 / 3.0)
        else:
            i_m1, i_0, i_1 = 0, 2, 6
            i_t, alpha = [(3, 0.25), (4, 0.50), (5, 0.75)][(idx // 3) % 3]
        fs = [self.pool.read_img(row[k, 0], row[k, 1]) for k in (i_m1, i_0, i_1, i_t)]
        fs = _crop_480x288(fs, np.random.default_rng(idx), center=True)
        return (
            *(torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))) for im in fs),
            torch.tensor(alpha, dtype=torch.float32),
        )


# =============================================================================
# Realistic Game 720p Degradation + Color Aug + Multi-Task Losses
# =============================================================================
def _gaussian_blur_3x3(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = torch.tensor([math.exp(-0.5 / (sigma * sigma)), 1.0, math.exp(-0.5 / (sigma * sigma))], device=x.device, dtype=x.dtype)
    k = k / k.sum()
    k2d = (k[:, None] * k[None, :]).view(1, 1, 3, 3).expand(3, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k2d, groups=3)


def degrade_hr_to_lr(hr_seq: torch.Tensor, lr_h: int, lr_w: int, deterministic: bool = False) -> torch.Tensor:
    B, T, C, H, W = hr_seq.shape
    if deterministic:
        return F.interpolate(hr_seq.reshape(B * T, C, H, W), size=(lr_h, lr_w), mode="area").view(B, T, C, lr_h, lr_w).clamp(0.0, 1.0)
    out = torch.empty((B, T, C, lr_h, lr_w), device=hr_seq.device, dtype=hr_seq.dtype)
    for b in range(B):
        clip = hr_seq[b]
        u = torch.rand(1).item()
        if u < 0.30:
            out[b] = F.interpolate(clip, size=(lr_h, lr_w), mode="area")
        elif u < 0.60:
            a = float(torch.empty(1).uniform_(0.35, 0.85).item())
            out[b] = a * F.interpolate(clip, size=(lr_h, lr_w), mode="nearest") + (1.0 - a) * F.interpolate(clip, size=(lr_h, lr_w), mode="area")
        elif u < 0.85:
            soft = _gaussian_blur_3x3(clip, float(torch.empty(1).uniform_(0.35, 0.70).item()))
            out[b] = F.interpolate(soft, size=(lr_h, lr_w), mode="bicubic", align_corners=False)
        else:
            base_lr = F.interpolate(clip, size=(lr_h, lr_w), mode="bicubic", align_corners=False)
            blur_lr = _gaussian_blur_3x3(base_lr, 0.65)
            out[b] = base_lr + float(torch.empty(1).uniform_(0.15, 0.45).item()) * (base_lr - blur_lr)
    if torch.rand(1).item() < 0.15:
        out = out + torch.randn_like(out) * 0.004
    return out.clamp(0.0, 1.0)


def augment_color_seq(hr_seq: torch.Tensor) -> torch.Tensor:
    B = hr_seq.shape[0]
    device = hr_seq.device
    if torch.rand(1).item() < 0.15:
        hr_seq = hr_seq[:, :, torch.randperm(3, device=device)]
    gain = torch.empty((B, 1, 1, 1, 1), device=device, dtype=hr_seq.dtype).uniform_(0.88, 1.12)
    gamma = torch.empty((B, 1, 1, 1, 1), device=device, dtype=hr_seq.dtype).uniform_(0.90, 1.10)
    return torch.pow((hr_seq * gain).clamp(1e-5, 1.0), gamma).clamp(0.0, 1.0)


def charbonnier(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3, weights: torch.Tensor = None) -> torch.Tensor:
    d = torch.sqrt((a - b).pow(2) + eps * eps)
    if weights is not None:
        return (d.mean(dim=(1, 2, 3)) * weights).sum() / weights.sum().clamp(min=1e-4)
    return d.mean()


class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1).features
        self.s1 = nn.Sequential(*list(vgg[:4])).eval()
        self.s2 = nn.Sequential(*list(vgg[4:9])).eval()
        self.s3 = nn.Sequential(*list(vgg[9:16])).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = (pred - self.mean) / self.std
        y = (target - self.mean) / self.std
        x1, y1 = self.s1(x), self.s1(y)
        x2, y2 = self.s2(x1), self.s2(y1)
        x3, y3 = self.s3(x2), self.s3(y2)
        return F.l1_loss(x1, y1) * 0.25 + F.l1_loss(x2, y2) * 0.35 + F.l1_loss(x3, y3) * 0.40


class EdgeLaplacianLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = kx.transpose(2, 3).contiguous()
        lap = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("kx", kx.expand(3, 1, 3, 3).contiguous())
        self.register_buffer("ky", ky.expand(3, 1, 3, 3).contiguous())
        self.register_buffer("lap", lap.expand(3, 1, 3, 3).contiguous())

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        px, tx = F.conv2d(pred, self.kx, padding=1, groups=3), F.conv2d(target, self.kx, padding=1, groups=3)
        py, ty = F.conv2d(pred, self.ky, padding=1, groups=3), F.conv2d(target, self.ky, padding=1, groups=3)
        pl, tl = F.conv2d(pred, self.lap, padding=1, groups=3), F.conv2d(target, self.lap, padding=1, groups=3)
        return (F.l1_loss(px, tx) + F.l1_loss(py, ty)) * 0.5 + F.l1_loss(pl, tl) * 0.5


class CensusLoss(nn.Module):
    def __init__(self, patch: int = 5):
        super().__init__()
        self.pad = patch // 2
        n = patch * patch
        self.register_buffer("w", torch.eye(n).view(n, 1, patch, patch))
        self.register_buffer("rgb2gray", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))

    def _census(self, x: torch.Tensor) -> torch.Tensor:
        g = (x * self.rgb2gray).sum(dim=1, keepdim=True) * 255.0
        patches = F.conv2d(F.pad(g, (self.pad, self.pad, self.pad, self.pad), mode="reflect"), self.w)
        diff = patches - g
        return diff * torch.rsqrt(0.81 + diff * diff)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        d = (self._census(pred) - self._census(target)).pow(2)
        return (d / (0.1 + d)).mean()


def edge_aware_flow_tv(flow: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    im = F.interpolate(img, size=flow.shape[2:], mode="bilinear", align_corners=False)
    gx = (im[:, :, :, 1:] - im[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    gy = (im[:, :, 1:, :] - im[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
    fx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs()
    fy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs()
    return (fx * torch.exp(-10.0 * gx)).mean() + (fy * torch.exp(-10.0 * gy)).mean()


def batch_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = ((pred.float() - target.float()) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return float((10.0 * torch.log10(1.0 / mse)).mean().item())


def batch_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    p, t = pred.float(), target.float()
    c1, c2 = 0.01**2, 0.03**2
    mu_p = F.avg_pool2d(p, 7, stride=1, padding=3)
    mu_t = F.avg_pool2d(t, 7, stride=1, padding=3)
    sig_p = F.avg_pool2d(p * p, 7, stride=1, padding=3) - mu_p * mu_p
    sig_t = F.avg_pool2d(t * t, 7, stride=1, padding=3) - mu_t * mu_t
    sig_pt = F.avg_pool2d(p * t, 7, stride=1, padding=3) - mu_p * mu_t
    return float((((2 * mu_p * mu_t + c1) * (2 * sig_pt + c2)) / ((mu_p**2 + mu_t**2 + c1) * (sig_p + sig_t + c2))).mean().item())


# =============================================================================
# Evaluation on ALL 3 Benchmarks (Games SR, REDS SR, 1080p 2x/3x/4x VFI)
# =============================================================================
@torch.no_grad()
def evaluate_sr(model: XDNAOmni, loader: DataLoader, device: torch.device, max_batches: int = 40) -> Dict[str, float]:
    model.eval()
    psnr_m, ssim_m, psnr_b, temp_m, temp_b = [], [], [], [], []
    for bi, clip_u8 in enumerate(loader):
        if bi >= max_batches:
            break
        hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
        lr_seq = degrade_hr_to_lr(hr_seq, VAL_SR_LR_H, VAL_SR_LR_W, deterministic=True)
        state, prev_p, prev_b, prev_g = None, None, None, None
        for t in range(hr_seq.shape[1]):
            lr_c = lr_seq[:, t]
            lr_p = lr_seq[:, t - 1] if t > 0 else lr_c
            gt = hr_seq[:, t]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, state, _, _, _ = model.forward_step(lr_c, lr_p, state)
                base = catmull_rom_5tap_torch(lr_c, VAL_SR_H, VAL_SR_W)
            if t >= 1:
                psnr_m.append(batch_psnr(pred, gt))
                ssim_m.append(batch_ssim(pred, gt))
                psnr_b.append(batch_psnr(base, gt))
                if prev_p is not None:
                    dg = gt.float() - prev_g.float()
                    temp_m.append(float((pred.float() - prev_p.float() - dg).abs().mean().item()))
                    temp_b.append(float((base.float() - prev_b.float() - dg).abs().mean().item()))
            prev_p, prev_b, prev_g = pred, base, gt
    return {
        "psnr": float(np.mean(psnr_m)),
        "ssim": float(np.mean(ssim_m)),
        "gain_db": float(np.mean(psnr_m) - np.mean(psnr_b)),
        "shimmer_pct": float(100.0 * (np.mean(temp_m) / max(1e-6, np.mean(temp_b)) - 1.0)) if temp_m else 0.0,
    }


@torch.no_grad()
def evaluate_vfi(model: XDNAOmni, loader: DataLoader, device: torch.device, max_batches: int = 50) -> Dict[str, float]:
    model.eval()
    psnr_gt_warp, ssim_gt_warp, psnr_sr_warp = [], [], []
    for bi, (fm1_u8, f0_u8, f1_u8, ft_u8, alpha) in enumerate(loader):
        if bi >= max_batches:
            break
        seq = torch.stack([fm1_u8, f0_u8, f1_u8], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
        ft = ft_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
        alpha = alpha.to(device, non_blocking=True)
        lr_seq = degrade_hr_to_lr(seq, TRAIN_LR_H, TRAIN_LR_W, deterministic=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, st0, _, _, _ = model.forward_step(lr_seq[:, 0], lr_seq[:, 0], None)
            hr0, st1, _, _, _ = model.forward_step(lr_seq[:, 1], lr_seq[:, 0], st0)
            hr1, _, _, out_flow, _ = model.forward_step(lr_seq[:, 2], lr_seq[:, 1], st1)
            syn_gt = synthesize_vfi_crop_exact(seq[:, 1], seq[:, 2], out_flow, alpha, use_ui_lock=True)
            syn_sr = synthesize_vfi_crop_exact(hr0, hr1, out_flow, alpha, use_ui_lock=True)
        psnr_gt_warp.append(batch_psnr(syn_gt["pred"], ft))
        ssim_gt_warp.append(batch_ssim(syn_gt["pred"], ft))
        psnr_sr_warp.append(batch_psnr(syn_sr["pred"], ft))
    return {
        "vfi_psnr": float(np.mean(psnr_gt_warp)),
        "vfi_ssim": float(np.mean(ssim_gt_warp)),
        "vfi_on_sr_psnr": float(np.mean(psnr_sr_warp)),
    }


@torch.no_grad()
def calibrate_qat_scales(
    model: XDNAOmni,
    val_reds_loader: DataLoader,
    val_games_loader: DataLoader,
    val_vfi_loader: DataLoader,
    device: torch.device,
):
    """Calibrate frozen power-of-two XINT8 scales on clean unseen SR + VFI batches before QAT step 0."""
    model.eval()
    model.set_qat(False)
    model.freeze_scales(False)

    for name in ("in_q_curr", "in_q_prev", "in_q_state", "in_cat_q", "out_q_res", "out_q_state", "out_q_flow"):
        mod = getattr(model, name)
        mod.scale.fill_(1.0 / 128.0)
        mod.ema_max.fill_(127.0 / 128.0)
        mod.fixed = True
        mod._orig_fixed = True

    act_maxes: Dict[str, List[float]] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, P2ActQuant) and not mod.fixed:
            act_maxes[name] = []

            def _mk(n: str):
                def _hook(_m, inp, _out):
                    x = inp[0].detach().abs().float().reshape(-1)
                    if x.numel() > 200000:
                        x = x[torch.randint(0, x.numel(), (200000,), device=x.device)]
                    act_maxes[n].append(float(x.max().item()))
                return _hook

            hooks.append(mod.register_forward_hook(_mk(name)))

    for loader in (val_reds_loader, val_games_loader):
        for bi, clip_u8 in enumerate(loader):
            if bi >= 8:
                break
            hr_seq = clip_u8.to(device, non_blocking=True).float() * (1.0 / 255.0)
            lr_seq = degrade_hr_to_lr(hr_seq, VAL_SR_LR_H, VAL_SR_LR_W, deterministic=True)
            st = None
            for t in range(hr_seq.shape[1]):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, st, _, _, _ = model.forward_step(lr_seq[:, t], lr_seq[:, max(0, t - 1)], st)

    for bi, (fm1, f0, f1, _ft, _a) in enumerate(val_vfi_loader):
        if bi >= 8:
            break
        seq = torch.stack([fm1, f0, f1], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
        lr_seq = degrade_hr_to_lr(seq, TRAIN_LR_H, TRAIN_LR_W, deterministic=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, st0, _, _, _ = model.forward_step(lr_seq[:, 0], lr_seq[:, 0], None)
            _, st1, _, _, _ = model.forward_step(lr_seq[:, 1], lr_seq[:, 0], st0)
            _, _, _, _, _ = model.forward_step(lr_seq[:, 2], lr_seq[:, 1], st1)

    for h in hooks:
        h.remove()

    for name, mod in model.named_modules():
        if isinstance(mod, P2ActQuant) and not mod.fixed and act_maxes.get(name):
            v = float(np.percentile(act_maxes[name], 95))
            mod.scale.copy_(nearest_pow2_scale(torch.tensor(max(v, 1e-5), device=device)))
            mod.ema_max.fill_(v)
        elif isinstance(mod, QConv2d):
            ws = nearest_pow2_scale(mod.conv.weight.detach().abs().amax().float().clamp(min=1e-5), 127.0, -10, 2)
            bs = nearest_pow2_scale(mod.conv.bias.detach().abs().amax().float().clamp(min=1e-5), 127.0, -14, 2)
            mod.w_scale.copy_(ws)
            mod.b_scale.copy_(bs)

    model.set_qat(True)
    model.freeze_scales(True)
    ev_g = evaluate_sr(model, val_games_loader, device)
    ev_r = evaluate_sr(model, val_reds_loader, device)
    ev_v = evaluate_vfi(model, val_vfi_loader, device)
    print(
        f"[cal] Zero-shot XINT8 PTQ: GAMES={ev_g['psnr']:.2f}dB (+{ev_g['gain_db']:.2f}) | "
        f"REDS={ev_r['psnr']:.2f}dB (+{ev_r['gain_db']:.2f}) | "
        f"VFI={ev_v['vfi_psnr']:.2f}dB (onSR {ev_v['vfi_on_sr_psnr']:.2f}dB, SSIM {ev_v['vfi_ssim']:.4f})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr-data-dir", required=True)
    ap.add_argument("--vfi-data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--epoch-samples", type=int, default=24000)
    ap.add_argument("--fp-epochs", type=int, default=42)
    ap.add_argument("--qat-epochs", type=int, default=14)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--qat-lr", type=float, default=4e-5)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    train_ds = MixedOmniTrainDataset(args.sr_data_dir, args.vfi_data_dir, epoch_samples=args.epoch_samples)
    val_reds_ds = ValSRClipDataset(os.path.join(args.sr_data_dir, "reds_val.bin"), os.path.join(args.sr_data_dir, "reds_val.idx.npy"))
    val_games_ds = ValSRGamesDataset(os.path.join(args.sr_data_dir, "games_val.bin"), os.path.join(args.sr_data_dir, "games_val.idx.npy"))
    val_vfi_ds = ValVFIDataset(os.path.join(args.vfi_data_dir, "seq7_val.bin"), os.path.join(args.vfi_data_dir, "seq7_val.idx.npy"))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        pin_memory=True, prefetch_factor=2, persistent_workers=True, drop_last=True,
    )
    val_reds_loader = DataLoader(val_reds_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    val_games_loader = DataLoader(val_games_ds, batch_size=8, shuffle=False, num_workers=2, pin_memory=True)
    val_vfi_loader = DataLoader(val_vfi_ds, batch_size=12, shuffle=False, num_workers=2, pin_memory=True)

    model = XDNAOmni().to(device=device, memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] XDNAOmni v1 params={n_params:,} | RTX 5090 BF16 channels_last", flush=True)

    vgg_loss = VGGPerceptualLoss().to(device=device, memory_format=torch.channels_last)
    edge_loss = EdgeLaplacianLoss().to(device)
    census_loss = CensusLoss().to(device)

    total_epochs = args.fp_epochs + args.qat_epochs
    start_ep = 0
    best_fp_score = -1e9
    best_qat_score = -1e9
    history: List[Dict] = []

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def _reset_opt(lr_val: float):
        nonlocal optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=1e-4)

    def _set_lr(lr_val: float):
        for pg in optimizer.param_groups:
            pg["lr"] = lr_val

    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        start_ep = int(ck.get("epoch", 0)) + 1
        best_fp_score = float(ck.get("best_fp_score", -1e9))
        best_qat_score = float(ck.get("best_qat_score", -1e9))
        if start_ep >= args.fp_epochs:
            model.set_qat(True)
            model.freeze_scales(True)
            _reset_opt(args.qat_lr)
        print(f"[resume] Loaded {args.resume} at epoch {start_ep}", flush=True)

    t_global = time.time()
    for ep in range(start_ep, total_epochs):
        is_qat = ep >= args.fp_epochs
        if ep == args.fp_epochs:
            best_fp_path = os.path.join(args.out_dir, "best_fp.pt")
            if os.path.exists(best_fp_path):
                ck = torch.load(best_fp_path, map_location="cpu", weights_only=False)
                model.load_state_dict(ck["model"])
                print(f"[phase2] Loaded best FP checkpoint from epoch {ck.get('epoch')}", flush=True)
            calibrate_qat_scales(model, val_reds_loader, val_games_loader, val_vfi_loader, device)
            _reset_opt(args.qat_lr)

        if not is_qat:
            model.set_qat(False)
            model.freeze_scales(False)
            prog = ep / max(1, args.fp_epochs - 1)
            lr_now = args.lr * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            if ep < 2:
                lr_now *= (ep + 1) / 2.0
        else:
            model.set_qat(True)
            model.freeze_scales(True)
            q_ep = ep - args.fp_epochs
            prog = q_ep / max(1, args.qat_epochs - 1)
            lr_now = args.qat_lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        _set_lr(lr_now)

        model.train()
        t0 = time.time()
        sum_sr, sum_vfi, n_steps = 0.0, 0.0, 0
        use_vgg = (ep >= 4)

        for fm1_u8, f0_u8, f1_u8, ft_u8, alpha, ui_gt_u8, sr_w, is_3f in train_loader:
            # Stack [fm1, f0, f1, ft] -> color aug identically across all 4 frames!
            seq4 = torch.stack([fm1_u8, f0_u8, f1_u8, ft_u8], dim=1).to(device, non_blocking=True).float() * (1.0 / 255.0)
            seq4 = augment_color_seq(seq4)
            hr_m1, hr_0, hr_1, hr_t = seq4[:, 0], seq4[:, 1], seq4[:, 2], seq4[:, 3]
            alpha = alpha.to(device, non_blocking=True)
            ui_gt = (ui_gt_u8.to(device, non_blocking=True).float() > 127.0).float()
            sr_w = sr_w.to(device, non_blocking=True)
            is_3f = is_3f.to(device, non_blocking=True)

            # Degrade only the 3 input keyframes (fm1, f0, f1) to realistic 720p-density LR!
            lr_3 = degrade_hr_to_lr(seq4[:, :3], TRAIN_LR_H, TRAIN_LR_W, deterministic=False)
            lr_m1, lr_0, lr_1 = lr_3[:, 0], lr_3[:, 1], lr_3[:, 2]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Step 0 (t=-1, cold state): F_m1
                pred_m1, st0, _, _, _ = model.forward_step(lr_m1, lr_m1, None)

                # Step 1 (t=0): F_m1 -> F_0
                pred_0, st1, _, _, _ = model.forward_step(lr_0, lr_m1, st0)

                # 20% hard scene-cut / 2-frame cold-start state reset before F_1 (prevents ghosting!)
                cut_mask = (torch.rand((seq4.shape[0], 1, 1, 1), device=device) > 0.20).to(st1.dtype)
                # Also zero state when sample is explicitly 2-frame (is_3f == 0)
                st1_in = st1 * cut_mask * is_3f.view(-1, 1, 1, 1).to(st1.dtype)

                # Step 2 (t=1): F_0 -> F_1 (emits BOTH HR SR pred_1 AND 320x180 VFI out_flow!)
                pred_1, _, _, out_flow, raw_flow = model.forward_step(lr_1, lr_0, st1_in)

                # ---- SR Multi-Term Loss ----
                l_sr_pix = (
                    0.30 * charbonnier(pred_m1, hr_m1, weights=sr_w)
                    + 0.70 * charbonnier(pred_0, hr_0, weights=sr_w)
                    + 1.00 * charbonnier(pred_1, hr_1, weights=sr_w)
                )
                l_sr_edge = 0.20 * edge_loss(pred_1, hr_1) + 0.10 * edge_loss(pred_0, hr_0)
                # Temporal stability loss (prevents SR shimmer!)
                l_sr_temp = 0.25 * F.l1_loss(pred_1 - pred_0, hr_1 - hr_0)
                l_sr = l_sr_pix + l_sr_edge + l_sr_temp
                if use_vgg:
                    l_sr = l_sr + 0.035 * vgg_loss(pred_1, hr_1)

                # ---- VFI Multi-Term Loss (exact XDNA-VFI v1 formulation on out_flow!) ----
                # Alternate warping clean HR (50%) and SR-predicted HR (50%, detached) so VFI is calibrated to SR output!
                if (n_steps % 2) == 0:
                    w_i0, w_i1 = hr_0, hr_1
                else:
                    w_i0, w_i1 = pred_0.detach(), pred_1.detach()

                syn = synthesize_vfi_crop_exact(w_i0, w_i1, out_flow, alpha, use_ui_lock=True)
                vfi_pred = syn["pred"]
                l_vfi_pix = charbonnier(vfi_pred, hr_t) + 0.25 * charbonnier(syn["warped"], hr_t)
                l_vfi_cen = 0.12 * census_loss(vfi_pred.float(), hr_t.float())
                l_vfi_edge = 0.18 * edge_loss(vfi_pred, hr_t)
                l_vfi_tv = 0.002 * (
                    edge_aware_flow_tv(syn["flA_0"], hr_0)
                    + edge_aware_flow_tv(syn["flA_1"], hr_1)
                    + 0.5 * edge_aware_flow_tv(syn["flB_0"], hr_0)
                    + 0.5 * edge_aware_flow_tv(syn["flB_1"], hr_1)
                )
                # Quadratic curvature regularization (zero when 2-frame, gentle smoothness when 3-frame)
                acc_mag = syn["acc"].abs().mean(dim=(1, 2, 3))
                l_acc = 0.004 * (acc_mag * (1.0 - is_3f)).mean() + 0.0005 * (acc_mag * is_3f).mean()

                # Static HUD UI mask BCE + zero-flow HUD lock!
                ui_logit = syn["ui_logit"]
                l_ui = 0.08 * F.binary_cross_entropy_with_logits(ui_logit.float(), ui_gt.float())
                has_hud = ui_gt.sum(dim=(1, 2, 3)) > 10.0
                if has_hud.any():
                    m_hud = ui_gt[has_hud]
                    fl_hud = (syn["flA_0"][has_hud].abs().mean(1, keepdim=True) + syn["flA_1"][has_hud].abs().mean(1, keepdim=True))
                    l_ui = l_ui + 0.015 * (fl_hud * m_hud).sum() / m_hud.sum().clamp(min=1.0)

                # Keep raw pre-clamped flow softly inside [-1, 1] during FP so QAT transition is lossless
                l_sat = 0.02 * F.relu(raw_flow.abs() - 0.98).mean()

                l_vfi = l_vfi_pix + l_vfi_cen + l_vfi_edge + l_vfi_tv + l_acc + l_ui + l_sat
                if use_vgg:
                    l_vfi = l_vfi + 0.035 * vgg_loss(vfi_pred, hr_t)

                loss = l_sr + 1.15 * l_vfi

            if not torch.isfinite(loss):
                print(f"[warn] Non-finite loss at ep={ep} step={n_steps}; skipping step", flush=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            sum_sr += float(l_sr.item())
            sum_vfi += float(l_vfi.item())
            n_steps += 1

        dt = time.time() - t0
        ev_g = evaluate_sr(model, val_games_loader, device)
        ev_r = evaluate_sr(model, val_reds_loader, device)
        ev_v = evaluate_vfi(model, val_vfi_loader, device)

        # Balanced multi-task selection score: SR gain (+dB) + VFI PSNR
        score = 0.5 * (ev_g["psnr"] + ev_r["psnr"]) + 1.0 * ev_v["vfi_psnr"]
        phase_tag = "QAT" if is_qat else "FP "
        print(
            f"[{phase_tag} {ep+1:02d}/{total_epochs:02d}] lr={lr_now:.2e} {dt:.1f}s | "
            f"loss SR={sum_sr/max(1,n_steps):.4f} VFI={sum_vfi/max(1,n_steps):.4f} | "
            f"GAMES={ev_g['psnr']:.2f}dB(+{ev_g['gain_db']:.2f},sh={ev_g['shimmer_pct']:+.1f}%) | "
            f"REDS={ev_r['psnr']:.2f}dB(+{ev_r['gain_db']:.2f}) | "
            f"VFI={ev_v['vfi_psnr']:.2f}dB(onSR={ev_v['vfi_on_sr_psnr']:.2f},SSIM={ev_v['vfi_ssim']:.4f})",
            flush=True,
        )

        rec = {
            "epoch": ep,
            "phase": "qat" if is_qat else "fp",
            "lr": lr_now,
            "sec": round(dt, 2),
            "games": ev_g,
            "reds": ev_r,
            "vfi": ev_v,
            "score": score,
        }
        history.append(rec)
        with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        ck_obj = {
            "epoch": ep,
            "model": model.state_dict(),
            "best_fp_score": best_fp_score,
            "best_qat_score": best_qat_score,
            "metrics": rec,
        }
        torch.save(ck_obj, os.path.join(args.out_dir, "latest.pt"))

        if not is_qat and score > best_fp_score:
            best_fp_score = score
            ck_obj["best_fp_score"] = best_fp_score
            torch.save(ck_obj, os.path.join(args.out_dir, "best_fp.pt"))
        elif is_qat and score > best_qat_score:
            best_qat_score = score
            ck_obj["best_qat_score"] = best_qat_score
            torch.save(ck_obj, os.path.join(args.out_dir, "best_qat.pt"))

    # Export final best QAT checkpoint -> AMD XDNA 2 INT8 ONNX (640x360) + verify parity!
    best_q = os.path.join(args.out_dir, "best_qat.pt")
    if os.path.exists(best_q):
        ck = torch.load(best_q, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        model.set_qat(True)
        onnx_out = os.path.join(args.out_dir, "xdna_omni_v1_640x360_int8.onnx")
        export_xdna_omni_onnx(model.cpu(), onnx_out, H=360, W=640)
        verify_parity(model.cpu(), onnx_out, H=360, W=640)
    print(f"[done] XDNA-Omni v1 complete in {(time.time() - t_global)/60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
