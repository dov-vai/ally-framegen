"""
XDNA-VFI Overnight RTX 5090 Training & Power-of-Two XINT8 QAT Pipeline (MIT License)

Features:
- Dual-dataset mixture:
    * Vimeo-90K triplets (51K diverse real-world clips, 2-frame fallback mode, alpha=0.5)
    * Vimeo-1080p 7-frame sequences (~45K sharp 16:9 clips + 1:1 1080p large-motion crops,
      true 3-frame temporal context (I_{t-1}, I_t, I_{t+1}) + exact 2x/3x/4x alpha supervision!)
- On-the-fly gaming augmentations:
    * Synthetic static HUD / crosshair / health-bar / minimap / text overlays (30% of samples)
      with exact ground-truth UI mask supervision (ch 14) + zero-flow locking!
    * Random temporal reversal, H/V flips, color/gamma jitter, random 25% 2-frame scene-cut fallback
- High-sharpness multi-component loss:
    * Charbonnier L1 + Illumination-invariant Census Loss + Multi-Scale Laplacian Pyramid Loss
    * Pretrained VGG16 perceptual feature loss (sharp textures, zero ghosting)
    * Edge-aware flow smoothness TV + acceleration regularization
    * UI mask BCE + zero-flow HUD loss + confidence calibration
- Automatic 2-phase overnight schedule:
    * Phase 1: BF16 + torch.compile full convergence (cosine LR)
    * Phase 2: Exact AMD XDNA 2 Power-of-Two Signed INT8 QAT fine-tuning + automatic ONNX export!
- Auto-releases wakeproxy hold cleanly on exit if WAKEPROXY_RELEASE_URL is set.
"""

import argparse
import json
import math
import os
import random
import signal
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as tv_models

from model import XDNAVFI, synthesize_frame
from export_xdna import export_xdna_vfi_onnx


# =============================================================================
# Synthetic Gaming HUD / Crosshair / Minimap / Text Generator (Zero-storage!)
# =============================================================================
def draw_synthetic_hud(img_h: int, img_w: int, rng: np.random.Generator):
    """
    Generate a sharp, game-like static HUD overlay (RGBA uint8: rgb [H,W,3], alpha [H,W,1] in [0,1]).
    Includes thin 1-2px crosshairs, corner minimap boxes, health/stamina bars, and crisp bitmap text!
    """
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

    # 1. Center 1-2px crosshair (60% chance)
    if rng.random() < 0.60:
        cx, cy = img_w // 2 + int(rng.integers(-6, 7)), img_h // 2 + int(rng.integers(-4, 5))
        arm = int(rng.integers(4, 12))
        gap = int(rng.integers(1, 4))
        col = tuple(int(c) for c in rng.choice([[255, 255, 255], [0, 255, 120], [255, 60, 60], [255, 230, 80]]))
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.line(mask, (cx - arm, cy), (cx - gap, cy), 255, 1)
        cv2.line(mask, (cx + gap, cy), (cx + arm, cy), 255, 1)
        cv2.line(mask, (cx, cy - arm), (cx, cy - gap), 255, 1)
        cv2.line(mask, (cx, cy + gap), (cx, cy + arm), 255, 1)
        sel = mask > 0
        rgb[sel] = col
        alpha[sel] = 0.95

    # 2. Corner health/stamina/ammo bars (75% chance)
    if rng.random() < 0.75:
        bottom = rng.random() < 0.65
        left = rng.random() < 0.65
        bw = int(rng.integers(70, 145))
        bh = int(rng.integers(8, 16))
        x0 = int(rng.integers(10, 28)) if left else img_w - bw - int(rng.integers(10, 28))
        y0 = img_h - bh - int(rng.integers(12, 30)) if bottom else int(rng.integers(10, 24))
        # Dark backing box + colored fill + 1px border
        paint_rect(x0 - 2, y0 - 2, x0 + bw + 2, y0 + bh + 2, (18, 22, 28), op=float(rng.uniform(0.55, 0.85)))
        fill_w = int(bw * rng.uniform(0.35, 0.98))
        bar_col = tuple(int(c) for c in rng.choice([[220, 45, 55], [45, 210, 110], [65, 160, 250], [240, 190, 40]]))
        paint_rect(x0, y0, x0 + fill_w, y0 + bh, bar_col, op=0.95)
        paint_rect(x0 - 2, y0 - 2, x0 + bw + 2, y0 + bh + 2, (230, 235, 240), op=0.9, thickness=1)

    # 3. Crisp HUD numeric/text counter (70% chance)
    if rng.random() < 0.70:
        tx = int(rng.integers(14, img_w - 110))
        ty = int(rng.choice([rng.integers(20, 42), rng.integers(img_h - 32, img_h - 10)]))
        txt = str(rng.choice(["HP 100/100", "30 / 120", "LVL 42", "FPS 120", "01:45", "OBJ 3/5", "98%"]))
        scale = float(rng.uniform(0.38, 0.60))
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.putText(mask, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 1, cv2.LINE_AA)
        # Drop shadow
        smask = np.zeros((img_h, img_w), dtype=np.uint8)
        cv2.putText(smask, txt, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 1, cv2.LINE_AA)
        s_sel = (smask > 0) & (mask == 0)
        rgb[s_sel] = (10, 10, 10)
        alpha[s_sel] = np.maximum(alpha[s_sel], 0.75)
        t_sel = mask > 0
        rgb[t_sel] = (245, 245, 245)
        alpha[t_sel] = np.maximum(alpha[t_sel], mask[t_sel].astype(np.float32) / 255.0)

    # 4. Corner minimap frame (35% chance)
    if rng.random() < 0.35:
        sz = int(rng.integers(44, 72))
        x0 = img_w - sz - int(rng.integers(10, 22)) if rng.random() < 0.7 else int(rng.integers(10, 22))
        y0 = int(rng.integers(10, 22))
        paint_rect(x0, y0, x0 + sz, y0 + sz, (24, 32, 42), op=float(rng.uniform(0.50, 0.75)))
        paint_rect(x0, y0, x0 + sz, y0 + sz, (190, 210, 225), op=0.90, thickness=1)
        # Little player dot
        cv2.circle(rgb, (x0 + sz // 2, y0 + sz // 2), 2, (255, 230, 50), -1)
        cv2.circle(alpha, (x0 + sz // 2, y0 + sz // 2), 2, 1.0, -1)

    return rgb.astype(np.float32) / 255.0, alpha[..., None]


# =============================================================================
# Fast pread-backed Packed Dataset (Triplets + 7-Frame 1080p Sequences!)
# =============================================================================
class PackedVFIDataset(Dataset):
    """
    Combines packed Vimeo-90K triplets (3 frames) and Vimeo-1080p sequences (7 frames).
    Uses os.pread for zero-copy, multi-worker safe reads straight from OS page cache!
    """

    def __init__(self, packed_dir: str, split: str = "train", hud_prob: float = 0.30, seq7_weight: float = 1.0, mode: str = "both"):
        self.split = split
        self.is_train = split == "train"
        self.hud_prob = hud_prob if self.is_train else 0.0

        self.tri_bin = os.path.join(packed_dir, f"triplets_{split}.bin")
        self.tri_idx_path = os.path.join(packed_dir, f"triplets_{split}.idx.npy")
        self.s7_bin = os.path.join(packed_dir, f"seq7_{split}.bin")
        self.s7_idx_path = os.path.join(packed_dir, f"seq7_{split}.idx.npy")

        self.tri_idx = (
            np.load(self.tri_idx_path)
            if (mode in ("both", "triplets") and os.path.exists(self.tri_idx_path))
            else np.zeros((0, 3, 2), dtype=np.uint64)
        )
        self.s7_idx = (
            np.load(self.s7_idx_path)
            if (mode in ("both", "seq7") and os.path.exists(self.s7_idx_path))
            else np.zeros((0, 7, 2), dtype=np.uint64)
        )

        self.n_tri = len(self.tri_idx)
        self.n_s7 = len(self.s7_idx)
        # Repeat seq7 slightly if needed so 3-frame multi-alpha sequences are well-represented (~50% of train batches!)
        self.s7_mult = max(1, int(round(seq7_weight))) if (self.is_train and self.n_s7 > 0) else 1
        self.total = self.n_tri + self.n_s7 * self.s7_mult

        self._tri_fd = None
        self._s7_fd = None
        print(
            f"[data:{split}:{mode}] triplets={self.n_tri:,}, seq7={self.n_s7:,} (x{self.s7_mult}) -> total={self.total:,}",
            flush=True,
        )

    def _get_fd(self, is_s7: bool) -> int:
        if is_s7:
            if self._s7_fd is None:
                self._s7_fd = os.open(self.s7_bin, os.O_RDONLY)
            return self._s7_fd
        else:
            if self._tri_fd is None:
                self._tri_fd = os.open(self.tri_bin, os.O_RDONLY)
            return self._tri_fd

    def _read_frame_u8(self, fd: int, off: int, length: int) -> np.ndarray:
        buf = os.pread(fd, int(length), int(off))
        arr = np.frombuffer(buf, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # uint8 [H, W, 3]

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int):
        rng = np.random.default_rng() if self.is_train else np.random.default_rng(idx + 12345)

        if idx < self.n_tri:
            # Vimeo-90K triplet: (im0, im1_gt, im2), alpha=0.5, 2-frame mode (img_m1 = img_0)
            fd = self._get_fd(False)
            row = self.tri_idx[idx]
            f0 = self._read_frame_u8(fd, row[0, 0], row[0, 1])
            ft = self._read_frame_u8(fd, row[1, 0], row[1, 1])
            f1 = self._read_frame_u8(fd, row[2, 0], row[2, 1])
            fm1 = f0
            alpha = 0.5
            is_3frame = 0.0
        else:
            # Vimeo-1080p 7-frame sequence: f[0..6]
            sidx = (idx - self.n_tri) % self.n_s7
            fd = self._get_fd(True)
            row = self.s7_idx[sidx]

            # Choose exact equal-spacing 2x, 3x, or 4x temporal pattern!
            if self.is_train:
                mode = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.35, 0.25, 0.10]))
            else:
                mode = idx % 3  # deterministic mix of 2x, 3x, 4x on validation!

            if mode == 0:
                base = int(rng.choice([0, 1, 2])) if self.is_train else 0
                i_m1, i_0, i_t, i_1 = base, base + 2, base + 3, base + 4
                alpha = 0.5
            elif mode == 1:
                i_m1, i_0, i_1 = 0, 3, 6
                if (rng.random() < 0.5) if self.is_train else ((idx // 3) % 2 == 0):
                    i_t, alpha = 4, 1.0 / 3.0
                else:
                    i_t, alpha = 5, 2.0 / 3.0
            elif mode == 2:
                i_m1, i_0, i_1 = 0, 2, 6
                pick = int(rng.choice([0, 1, 2])) if self.is_train else ((idx // 3) % 3)
                i_t, alpha = [(3, 0.25), (4, 0.50), (5, 0.75)][pick]
            else:
                i_m1, i_0, i_1 = 0, 0, 6
                i_t = int(rng.integers(1, 6))
                alpha = float(i_t) / 6.0

            fm1 = self._read_frame_u8(fd, row[i_m1, 0], row[i_m1, 1])
            f0 = self._read_frame_u8(fd, row[i_0, 0], row[i_0, 1])
            ft = self._read_frame_u8(fd, row[i_t, 0], row[i_t, 1])
            f1 = self._read_frame_u8(fd, row[i_1, 0], row[i_1, 1])
            is_3frame = 1.0 if i_m1 != i_0 else 0.0

        # --- Fast uint8 spatial/temporal augmentations (color/gamma runs on GPU!) ---
        if self.is_train:
            if rng.random() < 0.5:
                fm1, f0, ft, f1 = fm1[:, ::-1], f0[:, ::-1], ft[:, ::-1], f1[:, ::-1]
            if rng.random() < 0.25:
                fm1, f0, ft, f1 = fm1[::-1, :], f0[::-1, :], ft[::-1, :], f1[::-1, :]
            if rng.random() < 0.35:
                f0, f1 = f1, f0
                fm1 = f0
                alpha = 1.0 - alpha
                is_3frame = 0.0
            if is_3frame > 0.5 and rng.random() < 0.20:
                fm1 = f0
                is_3frame = 0.0

        # Synthetic static HUD overlay (fast uint8 blend, pasted identically onto fm1, f0, ft, f1!)
        H, W = f0.shape[:2]
        if self.hud_prob > 0.0 and rng.random() < self.hud_prob:
            hud_rgb, hud_a = draw_synthetic_hud(H, W, rng)
            hud_u8 = (hud_rgb * 255.0).astype(np.uint8)
            sel = hud_a[..., 0] > 0.05
            if np.any(sel):
                a_s = hud_a[sel]
                om_s = 1.0 - a_s
                h_s = hud_u8[sel].astype(np.float32) * a_s
                def blend_hud(img):
                    out = img.copy()
                    out[sel] = np.clip(img[sel].astype(np.float32) * om_s + h_s, 0.0, 255.0).astype(np.uint8)
                    return out
                f0 = blend_hud(f0)
                ft = blend_hud(ft)
                f1 = blend_hud(f1)
                fm1 = f0 if (fm1 is f0) else blend_hud(fm1)
            ui_gt_u8 = (hud_a[..., 0] > 0.25).astype(np.uint8) * 255
        else:
            ui_gt_u8 = np.zeros((H, W), dtype=np.uint8)

        def to_chw_u8(im: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))

        return (
            to_chw_u8(fm1),
            to_chw_u8(f0),
            to_chw_u8(f1),
            to_chw_u8(ft),
            torch.tensor(alpha, dtype=torch.float32),
            torch.from_numpy(ui_gt_u8).unsqueeze(0),
            torch.tensor(is_3frame, dtype=torch.float32),
        )


# =============================================================================
# High-Sharpness Losses (Charbonnier + Census + Laplacian + VGG16 + Smoothness)
# =============================================================================
def charbonnier(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((a - b).pow(2) + eps * eps).mean()


class CensusLoss(nn.Module):
    """Differentiable 5x5 Ternary Census Transform loss (fast BF16-safe structure loss)."""

    def __init__(self, patch: int = 5):
        super().__init__()
        self.pad = patch // 2
        n = patch * patch
        w = torch.eye(n).view(n, 1, patch, patch)
        self.register_buffer("w", w)
        self.register_buffer("rgb2gray", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))

    def _census(self, x: torch.Tensor) -> torch.Tensor:
        g = (x * self.rgb2gray).sum(dim=1, keepdim=True) * 255.0
        patches = F.conv2d(F.pad(g, (self.pad, self.pad, self.pad, self.pad), mode="reflect"), self.w)
        diff = patches - g
        return diff * torch.rsqrt(0.81 + diff * diff)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cp = self._census(pred)
        ct = self._census(target)
        d = (cp - ct).pow(2)
        return (d / (0.1 + d)).mean()


class LaplacianPyramidLoss(nn.Module):
    """Multi-scale Laplacian pyramid L1 loss for crisp high-frequency textures."""

    def __init__(self, levels: int = 3):
        super().__init__()
        self.levels = levels
        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
        k2d = (k[:, None] * k[None, :]).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
        self.register_buffer("k", k2d)

    def _pyr(self, x: torch.Tensor):
        out = []
        cur = x
        for _ in range(self.levels):
            blur = F.conv2d(F.pad(cur, (2, 2, 2, 2), mode="reflect"), self.k, groups=3)
            out.append(cur - blur)
            cur = blur[:, :, ::2, ::2]
        out.append(cur)
        return out

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p_pyr = self._pyr(pred)
        t_pyr = self._pyr(target)
        loss = 0.0
        for i, (a, b) in enumerate(zip(p_pyr, t_pyr)):
            loss = loss + (2.0 ** i) * (a - b).abs().mean()
        return loss / (2.0 ** self.levels)


class VGGPerceptualLoss(nn.Module):
    """Frozen pretrained VGG16 relu2_2 + relu3_3 feature loss."""

    def __init__(self):
        super().__init__()
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features
        self.s1 = nn.Sequential(*list(vgg[:9])).eval()
        self.s2 = nn.Sequential(*list(vgg[9:16])).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Downsample 2x to 256x144 (matches ImageNet VGG16 224x224 native receptive field + 4x faster!)
        p = (F.avg_pool2d(pred, 2) - self.mean) / self.std
        t = (F.avg_pool2d(target, 2) - self.mean) / self.std
        p1, t1 = self.s1(p), self.s1(t)
        p2, t2 = self.s2(p1), self.s2(t1)
        return F.l1_loss(p1, t1) + 0.5 * F.l1_loss(p2, t2)


def edge_aware_smoothness(flow: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
    """First-order edge-weighted TV smoothness on flow (preserves sharp object silhouettes!)."""
    df_dx = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    df_dy = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
    di_dx = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean(dim=1, keepdim=True)
    di_dy = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean(dim=1, keepdim=True)
    wx = torch.exp(-12.0 * di_dx)
    wy = torch.exp(-12.0 * di_dy)
    return (df_dx * wx).mean() + (df_dy * wy).mean()


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = (pred.clamp(0, 1) - target.clamp(0, 1)).pow(2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return float((-10.0 * torch.log10(mse)).mean().item())


def compute_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    p = pred.clamp(0, 1)
    t = target.clamp(0, 1)
    mu_p = F.avg_pool2d(p, 11, 1, 5)
    mu_t = F.avg_pool2d(t, 11, 1, 5)
    sig_p = F.avg_pool2d(p * p, 11, 1, 5) - mu_p * mu_p
    sig_t = F.avg_pool2d(t * t, 11, 1, 5) - mu_t * mu_t
    sig_pt = F.avg_pool2d(p * t, 11, 1, 5) - mu_p * mu_t
    ssim_map = ((2 * mu_p * mu_t + c1) * (2 * sig_pt + c2)) / ((mu_p * mu_p + mu_t * mu_t + c1) * (sig_p + sig_t + c2))
    return float(ssim_map.mean().item())


# =============================================================================
# Training & Evaluation Loops
# =============================================================================
@torch.no_grad()
def evaluate(model: nn.Module, val_loader: DataLoader, device: torch.device, max_batches: int = 80):
    model.eval()
    psnrs, ssims = [], []
    for i, (fm1, f0, f1, ft, alpha, ui_gt, _) in enumerate(val_loader):
        if i >= max_batches:
            break
        fm1 = fm1.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        f0 = f0.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        f1 = f1.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        ft = ft.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        alpha = alpha.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            raw_q, _ = model(
                (fm1 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                (f0 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                (f1 * 2.0 - 1.0).to(memory_format=torch.channels_last),
            )
            out = synthesize_frame(f0, f1, raw_q.float(), alpha)
        psnrs.append(compute_psnr(out["pred"], ft))
        ssims.append(compute_ssim(out["pred"], ft))
    return float(np.mean(psnrs)) if psnrs else 0.0, float(np.mean(ssims)) if ssims else 0.0


def save_ckpt(path: str, model: XDNAVFI, opt, epoch: int, phase: str, best_psnr: float):
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "epoch": epoch,
            "phase": phase,
            "best_psnr": best_psnr,
        },
        path,
    )


def release_wakeproxy(url: str):
    if not url:
        return
    try:
        req = urllib.request.Request(url, method="DELETE")
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"[wakeproxy] Released hold -> HTTP {resp.status}", flush=True)
    except Exception as e:
        print(f"[wakeproxy] Release warning: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/workspace/data/packed")
    ap.add_argument("--out-dir", default="/workspace/runs/xdna_vfi_v1")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--fp-epochs", type=int, default=180)
    ap.add_argument("--qat-epochs", type=int, default=35)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--qat-lr", type=float, default=1.2e-4)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help=">0 for quick smoke test")
    ap.add_argument("--no-vgg", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--resume", default="")
    ap.add_argument("--polish-qat", default="", help="Path to best_qat.pt for frozen-scale low-LR QAT polish")
    ap.add_argument("--polish-epochs", type=int, default=8)
    ap.add_argument("--polish-lr", type=float, default=3.5e-5)
    ap.add_argument("--polish-min-lr", type=float, default=1.0e-6)
    ap.add_argument("--wakeproxy-release-url", default="")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    stop_flag = [False]

    def _sig_handler(signum, frame):
        print(f"[train] Caught signal {signum}, saving cleanly after current step...", flush=True)
        stop_flag[0] = True

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        train_ds = PackedVFIDataset(args.data_dir, split="train", hud_prob=0.30, seq7_weight=1.0, mode="both")
        val_tri_ds = PackedVFIDataset(args.data_dir, split="val", hud_prob=0.0, mode="triplets")
        val_s7_ds = PackedVFIDataset(args.data_dir, split="val", hud_prob=0.0, mode="seq7")
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.workers > 0 and args.max_steps_per_epoch == 0),
            prefetch_factor=2 if args.workers > 0 else None,
        )
        val_tri_loader = (
            DataLoader(val_tri_ds, batch_size=args.batch_size, shuffle=False, num_workers=min(4, args.workers), pin_memory=True)
            if len(val_tri_ds) > 0
            else None
        )
        val_s7_loader = (
            DataLoader(val_s7_ds, batch_size=args.batch_size, shuffle=False, num_workers=min(4, args.workers), pin_memory=True)
            if len(val_s7_ds) > 0
            else None
        )

        model = XDNAVFI(out_ch=16).to(device=device, memory_format=torch.channels_last)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[train] XDNAVFI initialized: {n_params:,} params on {torch.cuda.get_device_name(0)} (channels_last)", flush=True)

        census_loss = CensusLoss().to(device)
        lap_loss = LaplacianPyramidLoss().to(device)
        vgg_loss = None
        if not args.no_vgg:
            try:
                vgg_loss = VGGPerceptualLoss().to(device)
                print("[train] Pretrained VGG16 perceptual loss enabled.", flush=True)
            except Exception as e:
                print(f"[train] VGG16 unavailable ({e}), continuing with Charbonnier+Census+Laplacian.", flush=True)

        start_epoch = 0
        best_fp_psnr = 0.0
        best_qat_psnr = 0.0
        total_epochs = args.fp_epochs + args.qat_epochs
        is_polish = bool(args.polish_qat)
        metrics_path = os.path.join(args.out_dir, "metrics.jsonl")

        if is_polish:
            assert os.path.exists(args.polish_qat), f"Missing polish checkpoint: {args.polish_qat}"
            ck = torch.load(args.polish_qat, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            model.set_qat(True)
            model.freeze_scales(True)
            compiled_model = model
            phase = "qat_polish"

            # Determine next epoch index from existing metrics.jsonl so graphs stay continuous
            last_ep = ck.get("epoch", 79)
            if os.path.exists(metrics_path):
                with open(metrics_path) as mf:
                    for line in mf:
                        line = line.strip()
                        if line:
                            try:
                                last_ep = max(last_ep, int(json.loads(line)["epoch"]))
                            except Exception:
                                pass
            start_epoch = last_ep + 1
            total_epochs = start_epoch + args.polish_epochs

            # Back up pre-polish best checkpoint & ONNX before polishing
            for fn in ("best_qat.pt", "xdna_vfi_v1_int8.onnx"):
                src_p = os.path.join(args.out_dir, fn)
                dst_p = os.path.join(args.out_dir, fn.replace(".", "_pre_polish.", 1))
                if os.path.exists(src_p) and not os.path.exists(dst_p):
                    import shutil
                    shutil.copy2(src_p, dst_p)
                    print(f"[polish] Backed up {fn} -> {os.path.basename(dst_p)}", flush=True)

            max_vb = 80 if args.max_steps_per_epoch == 0 else 4
            b_tri_p, b_tri_s = evaluate(model, val_tri_loader, device, max_batches=max_vb) if val_tri_loader else (0.0, 0.0)
            b_s7_p, b_s7_s = evaluate(model, val_s7_loader, device, max_batches=max_vb) if val_s7_loader else (0.0, 0.0)
            best_qat_psnr = 0.5 * (b_tri_p + b_s7_p) if (val_tri_loader and val_s7_loader) else (b_tri_p or b_s7_p)
            print("\n" + "=" * 70, flush=True)
            print(
                f"[polish] FROZEN-SCALE XINT8 QAT POLISH ({args.polish_epochs} epochs, "
                f"ep {start_epoch}..{total_epochs - 1}, lr={args.polish_lr:.1e}->{args.polish_min_lr:.1e})",
                flush=True,
            )
            print(
                f"[polish] Baseline {os.path.basename(args.polish_qat)}: "
                f"tri={b_tri_p:.3f}dB/{b_tri_s:.5f} seq7={b_s7_p:.3f}dB/{b_s7_s:.5f} val={best_qat_psnr:.3f}dB",
                flush=True,
            )
            print("=" * 70, flush=True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.polish_lr, weight_decay=1e-6, betas=(0.9, 0.99))
        else:
            if args.resume and os.path.exists(args.resume):
                ck = torch.load(args.resume, map_location=device, weights_only=False)
                model.load_state_dict(ck["model"])
                start_epoch = ck.get("epoch", 0) + 1
                best_fp_psnr = ck.get("best_psnr", 0.0)
                print(f"[train] Resumed from {args.resume} at epoch {start_epoch}", flush=True)

            # Use clean eager channels_last BF16 by default (rock-solid, ~2x faster convs on Blackwell, zero compile stalls)
            compiled_model = model if args.no_compile else torch.compile(model)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.99))
            phase = "fp"

        for epoch in range(start_epoch, total_epochs):
            if stop_flag[0]:
                break

            # Automatic Phase 1 -> Phase 2 (Power-of-Two XINT8 QAT) transition!
            if (not is_polish) and epoch == args.fp_epochs:
                phase = "qat"
                print("\n" + "=" * 70, flush=True)
                print(f"[train] ENTERING PHASE 2: AMD XDNA 2 Power-of-Two XINT8 QAT ({args.qat_epochs} epochs)", flush=True)
                print("=" * 70, flush=True)
                # Load best FP weights before QAT so we quantize the sharpest checkpoint
                best_fp_path = os.path.join(args.out_dir, "best_fp.pt")
                if os.path.exists(best_fp_path):
                    ck = torch.load(best_fp_path, map_location=device, weights_only=False)
                    model.load_state_dict(ck["model"])
                    print(f"[train] Loaded best_fp.pt (PSNR={ck.get('best_psnr', 0):.2f} dB) for QAT", flush=True)

                # Calibrate EMA power-of-two scales over 30 real batches before QAT updates
                model.set_qat(True)
                model.train()
                with torch.no_grad():
                    for ci, (fm1, f0, f1, _, _, _, _) in enumerate(train_loader):
                        if ci >= 30:
                            break
                        model(
                            (fm1.to(device).float().mul_(2.0 / 255.0).sub_(1.0)).to(memory_format=torch.channels_last),
                            (f0.to(device).float().mul_(2.0 / 255.0).sub_(1.0)).to(memory_format=torch.channels_last),
                            (f1.to(device).float().mul_(2.0 / 255.0).sub_(1.0)).to(memory_format=torch.channels_last),
                        )
                cal_psnr, cal_ssim = evaluate(model, val_s7_loader or val_tri_loader, device, max_batches=50)
                print(f"[qat] Post-calibration zero-shot INT8 PSNR={cal_psnr:.2f} dB, SSIM={cal_ssim:.4f}", flush=True)
                compiled_model = model  # eager mode for clean QAT EMA scale tracking
                opt = torch.optim.AdamW(model.parameters(), lr=args.qat_lr, weight_decay=1e-5, betas=(0.9, 0.99))

            # Cosine LR schedule per phase
            if phase == "fp":
                prog = epoch / max(1, args.fp_epochs)
                lr = 3e-5 + 0.5 * (args.lr - 3e-5) * (1.0 + math.cos(math.pi * prog))
                if epoch < 3:
                    lr = args.lr * float(epoch + 1) / 3.0
            elif phase == "qat_polish":
                p_ep = epoch - start_epoch
                prog = p_ep / max(1, args.polish_epochs - 1) if args.polish_epochs > 1 else 1.0
                lr = args.polish_min_lr + 0.5 * (args.polish_lr - args.polish_min_lr) * (1.0 + math.cos(math.pi * prog))
            else:
                q_ep = epoch - args.fp_epochs
                prog = q_ep / max(1, args.qat_epochs)
                lr = 5e-6 + 0.5 * (args.qat_lr - 5e-6) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            model.train()
            t_ep = time.time()
            loss_sum = 0.0
            n_steps = 0
            vgg_w = 0.04 if (vgg_loss is not None and (epoch >= 5 or phase in ("qat", "qat_polish"))) else 0.0

            for step, (fm1, f0, f1, ft, alpha, ui_gt, is_3f) in enumerate(train_loader):
                if stop_flag[0]:
                    break
                if args.max_steps_per_epoch > 0 and step >= args.max_steps_per_epoch:
                    break

                fm1 = fm1.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                f0 = f0.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                f1 = f1.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                ft = ft.to(device, non_blocking=True).float().mul_(1.0 / 255.0)
                alpha = alpha.to(device, non_blocking=True)
                ui_gt = ui_gt.to(device, non_blocking=True).float().mul_(1.0 / 255.0)

                # Ultra-fast GPU color/gamma jitter (40% of batch, <0.05 ms on RTX 5090!)
                if random.random() < 0.40:
                    B = f0.shape[0]
                    gamma = torch.empty((B, 1, 1, 1), device=device).uniform_(0.85, 1.18)
                    gain = torch.empty((B, 3, 1, 1), device=device).uniform_(0.90, 1.10)
                    fm1 = (fm1.clamp(min=1e-4).pow(gamma) * gain).clamp_(0.0, 1.0)
                    f0 = (f0.clamp(min=1e-4).pow(gamma) * gain).clamp_(0.0, 1.0)
                    f1 = (f1.clamp(min=1e-4).pow(gamma) * gain).clamp_(0.0, 1.0)
                    ft = (ft.clamp(min=1e-4).pow(gamma) * gain).clamp_(0.0, 1.0)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    raw_q, raw_pre = compiled_model(
                        (fm1 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                        (f0 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                        (f1 * 2.0 - 1.0).to(memory_format=torch.channels_last),
                    )
                    out = synthesize_frame(f0, f1, raw_q.float(), alpha, use_ui_lock=True)

                    pred = out["pred"]
                    warped = out["warped"]

                    l_charb = charbonnier(pred, ft) + 0.35 * charbonnier(warped, ft)
                    l_census = census_loss(pred, ft)
                    l_lap = lap_loss(pred, ft)
                    l_vgg = vgg_loss(pred, ft) if vgg_w > 0.0 else 0.0

                    # Edge-aware flow smoothness (normalized by 64px scale)
                    l_smooth = (
                        edge_aware_smoothness(out["flA_0"] / 64.0, f0)
                        + edge_aware_smoothness(out["flA_1"] / 64.0, f1)
                        + 0.5 * edge_aware_smoothness(out["flB_0"] / 64.0, f0)
                        + 0.5 * edge_aware_smoothness(out["flB_1"] / 64.0, f1)
                    )
                    # Gentle acceleration regularization (keeps acc focused on genuine curvature!)
                    l_acc = (out["acc"] / 32.0).abs().mean() * 0.015

                    # UI mask BCE + zero-flow locking on synthetic static HUD pixels
                    l_ui_bce = F.binary_cross_entropy_with_logits(out["ui_logit"], ui_gt)
                    hud_mask_sum = ui_gt.sum().clamp(min=1.0)
                    l_ui_flow = (
                        ((out["flA_0"].abs() + out["flA_1"].abs()) / 64.0) * ui_gt
                    ).sum() / hud_mask_sum

                    # Confidence calibration: target=1 where warp error is small, 0 on disocclusions/errors
                    with torch.no_grad():
                        err_map = (warped.detach() - ft).abs().mean(dim=1, keepdim=True)
                        conf_tgt = torch.exp(-15.0 * err_map)
                    l_conf = F.binary_cross_entropy_with_logits(out["conf_logit"], conf_tgt)

                    # Gentle range regularization so pre-clamp head stays smoothly within [-1, 1]
                    l_range = F.relu(raw_pre.abs() - 0.98).pow(2).mean() * 0.05

                    loss = (
                        1.00 * l_charb
                        + 0.15 * l_census
                        + 0.25 * l_lap
                        + vgg_w * l_vgg
                        + 0.012 * l_smooth
                        + l_acc
                        + 0.08 * l_ui_bce
                        + 0.05 * l_ui_flow
                        + 0.02 * l_conf
                        + l_range
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0 if phase == "qat_polish" else 2.0)
                opt.step()

                loss_sum += float(loss.item())
                n_steps += 1

            dt = time.time() - t_ep
            sps = (n_steps * args.batch_size) / max(dt, 1e-3)
            max_vb = 80 if args.max_steps_per_epoch == 0 else 4
            tri_psnr, tri_ssim = evaluate(model, val_tri_loader, device, max_batches=max_vb) if val_tri_loader else (0.0, 0.0)
            s7_psnr, s7_ssim = evaluate(model, val_s7_loader, device, max_batches=max_vb) if val_s7_loader else (0.0, 0.0)
            if val_tri_loader and val_s7_loader:
                val_psnr = 0.5 * (tri_psnr + s7_psnr)
                val_ssim = 0.5 * (tri_ssim + s7_ssim)
            else:
                val_psnr = tri_psnr or s7_psnr
                val_ssim = tri_ssim or s7_ssim
            avg_loss = loss_sum / max(1, n_steps)

            print(
                f"[ep {epoch:03d}/{total_epochs-1:03d} | {phase:3s}] "
                f"loss={avg_loss:.4f} tri={tri_psnr:.2f}dB/{tri_ssim:.4f} "
                f"seq7={s7_psnr:.2f}dB/{s7_ssim:.4f} "
                f"lr={lr:.2e} {sps:.0f} samp/s ({dt:.1f}s)",
                flush=True,
            )
            with open(metrics_path, "a") as mf:
                mf.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "phase": phase,
                            "loss": round(avg_loss, 5),
                            "tri_psnr": round(tri_psnr, 3),
                            "tri_ssim": round(tri_ssim, 5),
                            "seq7_psnr": round(s7_psnr, 3),
                            "seq7_ssim": round(s7_ssim, 5),
                            "val_psnr": round(val_psnr, 3),
                            "val_ssim": round(val_ssim, 5),
                            "lr": lr,
                            "samples_per_sec": round(sps, 1),
                            "sec": round(dt, 1),
                        }
                    )
                    + "\n"
                )

            save_ckpt(os.path.join(args.out_dir, "latest.pt"), model, opt, epoch, phase, max(best_fp_psnr, best_qat_psnr))
            if phase == "fp" and val_psnr > best_fp_psnr:
                best_fp_psnr = val_psnr
                save_ckpt(os.path.join(args.out_dir, "best_fp.pt"), model, opt, epoch, phase, best_fp_psnr)
            elif phase in ("qat", "qat_polish") and val_psnr > best_qat_psnr:
                best_qat_psnr = val_psnr
                save_ckpt(os.path.join(args.out_dir, "best_qat.pt"), model, opt, epoch, phase, best_qat_psnr)
                export_xdna_vfi_onnx(model, os.path.join(args.out_dir, "xdna_vfi_v1_int8.onnx"))
                model.to(device)

        # Final export from best_qat (or best_fp calibrated if stopped early)
        final_onnx = os.path.join(args.out_dir, "xdna_vfi_v1_int8.onnx")
        best_qat_path = os.path.join(args.out_dir, "best_qat.pt")
        if os.path.exists(best_qat_path):
            ck = torch.load(best_qat_path, map_location="cpu", weights_only=False)
            model.cpu().load_state_dict(ck["model"])
            model.set_qat(True)
            if is_polish:
                model.freeze_scales(True)
            export_xdna_vfi_onnx(model, final_onnx)
        elif not os.path.exists(final_onnx):
            model.cpu()
            model.set_qat(True)
            export_xdna_vfi_onnx(model, final_onnx)
        print(f"[train] DONE! best_fp={best_fp_psnr:.2f} dB, best_qat={best_qat_psnr:.2f} dB -> {final_onnx}", flush=True)
    finally:
        release_wakeproxy(args.wakeproxy_release_url)


if __name__ == "__main__":
    main()
