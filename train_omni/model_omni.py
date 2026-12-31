"""
XDNA-Omni v1: Single-Pass Fused 720p->1080p Temporal SR + 2x/3x/4x Optical-Flow VFI
for AMD XDNA 2 NPU (ROG Xbox Ally X / X20, Ryzen AI Z2 Extreme, 6x8 AIE2P).

Architecture locked by live X20 Z2E silicon sweep (`omni_G_5scale_conv`):
  - 972,499 params | 969 KB signed INT8 ONNX | 220 nodes | metaDef=1 (100% AIE2P)
  - Real X20 silicon latency: 8.17 ms p50 (121.8 FPS) idle at opt_level=3
    (~12.5 ms under heavy UE5 load vs ~23.1 ms sequential XDNA-TSR + XDNA-VFI!)
  - Verified 0.000 LSB (max=0) bit-exact parity across ALL 3 outputs on X20 NPU!

Inputs (at S2D(2) 640x360, pure signed INT8 scale=1/128, zp=0):
  - in_curr  : [1, 12, 360, 640] SpaceToDepth(2) of current 1280x720 RGB frame
  - in_prev  : [1, 12, 360, 640] SpaceToDepth(2) of previous 1280x720 RGB frame
  - in_state : [1,  8, 360, 640] Causal recurrent temporal memory (SR + 3-frame motion/HUD)

Outputs (pure signed INT8 scale=1/128, zp=0, tail-cut for zero NPU DepthToSpace overhead):
  - out_res   : [1, 27, 360, 640] Companded 3x3 HR RGB residual (1920x1080) -> sr_upscale.comp
  - out_state : [1,  8, 360, 640] Next-frame causal recurrent memory
  - out_flow  : [1, 16, 180, 320] Exact XDNA-VFI v1 16-ch dual-layer flow/logits/acc/UI/conf
                (1.25x sharper than XDNA-VFI v1's 256x144!) -> dualpyr_4tap.comp
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
import os

# Reuse proven bit-exact Vulkan shader math & clamped-STE P2ActQuant/QConv2d from train_sr/ & train/
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_ROOT, "train_sr") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "train_sr"))


def nearest_pow2_scale(
    max_abs: torch.Tensor, qmax: float = 127.0, min_exp: int = -12, max_exp: int = 4
) -> torch.Tensor:
    needed = torch.clamp(max_abs / qmax, min=2.0 ** min_exp)
    exp = torch.ceil(torch.log2(needed)).clamp(min=min_exp, max=max_exp)
    return torch.pow(2.0, exp)


class P2ActQuant(nn.Module):
    """Symmetric signed INT8 activation fake-quant with power-of-two scale (zp=0) and clamped STE."""

    def __init__(self, init_exp: int = -5, fixed: bool = False, momentum: float = 0.05):
        super().__init__()
        self.fixed = fixed
        self.momentum = momentum
        self.register_buffer("scale", torch.tensor(float(2.0 ** init_exp), dtype=torch.float32))
        self.register_buffer("ema_max", torch.tensor(float(127.0 * (2.0 ** init_exp)), dtype=torch.float32))
        self.enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if self.training and not self.fixed:
            with torch.no_grad():
                cur_max = x.detach().abs().amax().float().clamp(min=1e-5)
                self.ema_max.mul_(1.0 - self.momentum).add_(cur_max * self.momentum)
                self.scale.copy_(nearest_pow2_scale(self.ema_max))
        s = self.scale.to(device=x.device, dtype=torch.float32)
        lo = (-128.0 * s).to(dtype=x.dtype)
        hi = (127.0 * s).to(dtype=x.dtype)
        xc = torch.clamp(x, lo, hi)
        with torch.no_grad():
            q = torch.round(xc.float() / s)
            delta = (q * s).to(dtype=x.dtype) - xc
        return xc + delta


class QConv2d(nn.Module):
    """Conv2d with clamped-STE power-of-two INT8 weight+bias QAT and optional ReLU + activation QAT."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        stride=1,
        dilation: int = 1,
        relu: bool = True,
        quant_out: bool = True,
    ):
        super().__init__()
        pad = (k // 2) * dilation
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=pad, dilation=dilation, bias=True)
        self.relu = relu
        self.quant_out = quant_out
        self.act_q = P2ActQuant(init_exp=-5) if quant_out else None
        self.qat_enabled = False
        self.freeze_wb_scales = False
        self.register_buffer("w_scale", torch.tensor(1.0 / 64.0, dtype=torch.float32))
        self.register_buffer("b_scale", torch.tensor(1.0 / 4096.0, dtype=torch.float32))

        nn.init.kaiming_normal_(self.conv.weight, mode="fan_out", nonlinearity="relu" if relu else "linear")
        nn.init.zeros_(self.conv.bias)

    def _quant_wb(self):
        w = self.conv.weight
        b = self.conv.bias
        if not self.qat_enabled:
            return w, b
        if not self.freeze_wb_scales:
            with torch.no_grad():
                ws = nearest_pow2_scale(w.detach().abs().amax().float().clamp(min=1e-5), qmax=127.0, min_exp=-10, max_exp=2)
                bs = nearest_pow2_scale(b.detach().abs().amax().float().clamp(min=1e-5), qmax=127.0, min_exp=-14, max_exp=2)
                self.w_scale.copy_(ws)
                self.b_scale.copy_(bs)
        ws_d = self.w_scale.to(device=w.device, dtype=torch.float32)
        bs_d = self.b_scale.to(device=b.device, dtype=torch.float32)
        wf = w.float()
        bf = b.float()
        wc = torch.clamp(wf, -128.0 * ws_d, 127.0 * ws_d)
        bc = torch.clamp(bf, -128.0 * bs_d, 127.0 * bs_d)
        wq = (wc + (torch.round(wc / ws_d) * ws_d - wc).detach()).to(dtype=w.dtype)
        bq = (bc + (torch.round(bc / bs_d) * bs_d - bc).detach()).to(dtype=b.dtype)
        return wq, bq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self._quant_wb()
        y = F.conv2d(x, w, b, stride=self.conv.stride, padding=self.conv.padding, dilation=self.conv.dilation)
        if self.relu:
            y = F.relu(y, inplace=False)
        if self.act_q is not None:
            y = self.act_q(y)
        return y


class QResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.c1 = QConv2d(ch, ch, 3, stride=1, dilation=dilation, relu=True, quant_out=True)
        self.c2 = QConv2d(ch, ch, 3, stride=1, dilation=dilation, relu=False, quant_out=True)
        self.add_q = P2ActQuant(init_exp=-5)
        nn.init.normal_(self.c2.conv.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_q(x + self.c2(self.c1(x)))


class QResizeUpBlock(nn.Module):
    """XDNA 2 fastest upsampler: Resize(nearest, scale_hw) -> Concat(skip) -> 1x1 Conv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, scale_hw=(2.0, 2.0)):
        super().__init__()
        self.scale_hw = (float(scale_hw[0]), float(scale_hw[1]))
        self.up_q = P2ActQuant(init_exp=-5)
        self.cat_q = P2ActQuant(init_exp=-5)
        self.fuse = QConv2d(in_ch + skip_ch, out_ch, k=1, stride=1, relu=True, quant_out=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        u = F.interpolate(x, scale_factor=self.scale_hw, mode="nearest")
        u = self.up_q(u)
        c = self.cat_q(torch.cat([u, skip], dim=1))
        return self.fuse(c)


# =============================================================================
# Bit-Exact Shader Math (matches sr_upscale.comp & dualpyr_4tap.comp!)
# =============================================================================
def s2d_2x(img: torch.Tensor) -> torch.Tensor:
    B, C, H2, W2 = img.shape
    H, W = H2 // 2, W2 // 2
    return img.view(B, C, H, 2, W, 2).permute(0, 3, 5, 1, 2, 4).contiguous().view(B, 4 * C, H, W)


def unpack_3x3_residual(res_27: torch.Tensor) -> torch.Tensor:
    B, C27, H, W = res_27.shape
    assert C27 == 27
    return res_27.view(B, 3, 3, 3, H, W).permute(0, 3, 4, 1, 5, 2).contiguous().view(B, 3, H * 3, W * 3)


def decode_sr_residual(q: torch.Tensor) -> torch.Tensor:
    a = q.abs()
    return torch.sign(q) * (0.08 * a + 0.42 * (a * a))


def compand_flow(q: torch.Tensor, linear_px: float = 4.0, quad_px: float = 60.0) -> torch.Tensor:
    """Exact match to XDNA-VFI v1 LUT in ally-fg-npud (in 512x288 virtual pixel units)."""
    a = q.abs()
    return torch.sign(q) * (linear_px * a + quad_px * (a * a))


def _bilinear_sample_clamp(img: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    grid = torch.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], dim=-1)
    B = img.shape[0]
    if grid.shape[0] == 1 and B > 1:
        grid = grid.expand(B, -1, -1, -1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


_CR5_CACHE = {}
_GRID_CACHE = {}


def _get_cr5_grids(lr_h: int, lr_w: int, hr_h: int, hr_w: int, device: torch.device):
    key = (lr_h, lr_w, hr_h, hr_w, device)
    cached = _CR5_CACHE.get(key)
    if cached is not None:
        return cached
    inv_lr_x, inv_lr_y = 1.0 / lr_w, 1.0 / lr_h
    xs = (torch.arange(hr_w, device=device, dtype=torch.float32) + 0.5) / hr_w
    ys = (torch.arange(hr_h, device=device, dtype=torch.float32) + 0.5) / hr_h
    vy, vx = torch.meshgrid(ys, xs, indexing="ij")

    pos_x, pos_y = vx * lr_w, vy * lr_h
    cpos_x, cpos_y = torch.floor(pos_x - 0.5) + 0.5, torch.floor(pos_y - 0.5) + 0.5
    fx, fy = pos_x - cpos_x, pos_y - cpos_y
    fx2, fy2 = fx * fx, fy * fy
    fx3, fy3 = fx2 * fx, fy2 * fy

    w0x = fx2 - 0.5 * (fx3 + fx)
    w1x = 1.5 * fx3 - 2.5 * fx2 + 1.0
    w3x = 0.5 * (fx3 - fx2)
    w2x = 1.0 - w0x - w1x - w3x

    w0y = fy2 - 0.5 * (fy3 + fy)
    w1y = 1.5 * fy3 - 2.5 * fy2 + 1.0
    w3y = 0.5 * (fy3 - fy2)
    w2y = 1.0 - w0y - w1y - w3y

    w12x, w12y = w1x + w2x, w1y + w2y
    o12x = w2x / w12x.clamp(min=1e-5)
    o12y = w2y / w12y.clamp(min=1e-5)

    tc0x = ((cpos_x - 1.0) * inv_lr_x).clamp(0.0, 1.0).unsqueeze(0)
    tc3x = ((cpos_x + 2.0) * inv_lr_x).clamp(0.0, 1.0).unsqueeze(0)
    tc12x = ((cpos_x + o12x) * inv_lr_x).clamp(0.0, 1.0).unsqueeze(0)

    tc0y = ((cpos_y - 1.0) * inv_lr_y).clamp(0.0, 1.0).unsqueeze(0)
    tc3y = ((cpos_y + 2.0) * inv_lr_y).clamp(0.0, 1.0).unsqueeze(0)
    tc12y = ((cpos_y + o12y) * inv_lr_y).clamp(0.0, 1.0).unsqueeze(0)

    k_top = w12x * w0y
    k_lft = w0x * w12y
    k_mid = w12x * w12y
    k_rgt = w3x * w12y
    k_bot = w12x * w3y
    k_sum = (k_top + k_lft + k_mid + k_rgt + k_bot).clamp(min=1e-5)

    w_stack = tuple((k / k_sum).unsqueeze(0).unsqueeze(0) for k in (k_top, k_lft, k_mid, k_rgt, k_bot))
    val = ((tc0x, tc3x, tc12x, tc0y, tc3y, tc12y), w_stack)
    if len(_CR5_CACHE) < 32:
        _CR5_CACHE[key] = val
    return val


def catmull_rom_5tap_torch(lr: torch.Tensor, hr_h: int, hr_w: int) -> torch.Tensor:
    orig_dtype = lr.dtype
    lr_f = lr.float()
    _, _, lr_h, lr_w = lr_f.shape
    (tc0x, tc3x, tc12x, tc0y, tc3y, tc12y), (wt, wl, wm, wr, wb) = _get_cr5_grids(lr_h, lr_w, hr_h, hr_w, lr_f.device)
    c_top = _bilinear_sample_clamp(lr_f, tc12x, tc0y)
    c_lft = _bilinear_sample_clamp(lr_f, tc0x, tc12y)
    c_mid = _bilinear_sample_clamp(lr_f, tc12x, tc12y)
    c_rgt = _bilinear_sample_clamp(lr_f, tc3x, tc12y)
    c_bot = _bilinear_sample_clamp(lr_f, tc12x, tc3y)
    col = c_top * wt + c_lft * wl + c_mid * wm + c_rgt * wr + c_bot * wb
    mn = torch.minimum(c_mid, torch.minimum(torch.minimum(c_top, c_bot), torch.minimum(c_lft, c_rgt)))
    mx = torch.maximum(c_mid, torch.maximum(torch.maximum(c_top, c_bot), torch.maximum(c_lft, c_rgt)))
    margin = (mx - mn) * 0.08
    return torch.clamp(col, min=torch.clamp(mn - margin, min=0.0), max=mx + margin).to(orig_dtype)


def _get_base_grid(H: int, W: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (H, W, dtype, device)
    g = _GRID_CACHE.get(key)
    if g is None:
        ys = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, dtype=dtype, device=device)
        xs = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, dtype=dtype, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        g = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        _GRID_CACHE[key] = g
    return g


def synthesize_vfi_crop_exact(
    img_0: torch.Tensor,
    img_1: torch.Tensor,
    raw_flow: torch.Tensor,
    alpha: torch.Tensor,
    use_ui_lock: bool = True,
):
    """
    Resolution-invariant differentiable mirror of shaders/dualpyr_4tap.comp!
    Maps 512x288 virtual pixel flow units to exact HR pixels on ANY 1:1 1080p crop (H, W):
      1 unit in 512x288 = 1920/512 = 1080/288 = 3.75 HR pixels!
      At full 1920x1080: scale_xy = (2*3.75/1920, 2*3.75/1080) == (2/512, 2/288) == XDNA_UV_SCALE!
    """
    B, _, H, W = img_0.shape
    a = alpha.view(B, 1, 1, 1).to(dtype=img_0.dtype, device=img_0.device)
    om_a = 1.0 - a

    up = F.interpolate(raw_flow, size=(H, W), mode="bilinear", align_corners=False)

    flA_0 = compand_flow(up[:, 0:2], 4.0, 60.0)
    flA_1 = compand_flow(up[:, 2:4], 4.0, 60.0)
    flB_0 = compand_flow(up[:, 4:6], 4.0, 60.0)
    flB_1 = compand_flow(up[:, 6:8], 4.0, 60.0)
    logits = up[:, 8:12] * 6.0
    acc = compand_flow(up[:, 12:14], 4.0, 28.0)
    ui_logit = up[:, 14:15] * 6.0
    conf_logit = up[:, 15:16] * 6.0

    quad_t = a * om_a
    u0a = a * flA_0 + quad_t * acc
    u1a = om_a * flA_1 + quad_t * acc
    u0b = a * flB_0 + quad_t * acc
    u1b = om_a * flB_1 + quad_t * acc

    # Exact 1:1 physical pixel correspondence between training crops and 1920x1080 inference!
    scale_xy = torch.tensor(
        [2.0 * 3.75 / float(W), 2.0 * 3.75 / float(H)], dtype=img_0.dtype, device=img_0.device
    ).view(1, 2, 1, 1)
    base_grid = _get_base_grid(H, W, img_0.dtype, img_0.device)

    def warp(img: torch.Tensor, disp_512: torch.Tensor) -> torch.Tensor:
        grid = base_grid + (disp_512 * scale_xy).permute(0, 2, 3, 1)
        return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)

    c0a = warp(img_0, u0a)
    c1a = warp(img_1, u1a)
    c0b = warp(img_0, u0b)
    c1b = warp(img_1, u1b)

    e = torch.softmax(logits, dim=1)
    w0a = e[:, 0:1] * om_a
    w1a = e[:, 1:2] * a
    w0b = e[:, 2:3] * om_a
    w1b = e[:, 3:4] * a
    w_sum = (w0a + w1a + w0b + w1b).clamp(min=1e-4)
    w0a, w1a, w0b, w1b = w0a / w_sum, w1a / w_sum, w0b / w_sum, w1b / w_sum

    warped = c0a * w0a + c1a * w1a + c0b * w0b + c1b * w1b

    if use_ui_lock:
        ui_w = torch.sigmoid(ui_logit)
        static_ref = om_a * img_0 + a * img_1
        pred = warped * (1.0 - ui_w) + static_ref * ui_w
    else:
        pred = warped

    return {
        "pred": pred,
        "warped": warped,
        "flA_0": flA_0,
        "flA_1": flA_1,
        "flB_0": flB_0,
        "flB_1": flB_1,
        "acc": acc,
        "ui_logit": ui_logit,
        "conf_logit": conf_logit,
    }


# =============================================================================
# XDNA-Omni v1 Network (exact match to silicon-verified omni_G_5scale_conv!)
# =============================================================================
class XDNAOmni(nn.Module):
    def __init__(self, c0: int = 16, c1: int = 32, c2: int = 64, c3: int = 96, state_ch: int = 8):
        super().__init__()
        self.c0, self.c1, self.c2, self.c3 = c0, c1, c2, c3
        self.state_ch = state_ch
        in_ch = 24 + state_ch

        # Lossless fixed 1/128 INT8 scales on all inputs & concat
        self.in_q_curr = P2ActQuant(init_exp=-7, fixed=True)
        self.in_q_prev = P2ActQuant(init_exp=-7, fixed=True)
        self.in_q_state = P2ActQuant(init_exp=-7, fixed=True)
        self.in_cat_q = P2ActQuant(init_exp=-7, fixed=True)

        # 5-Scale Shared Encoder:
        #   640x360 -> 320x180 -> 160x90 -> 80x45 -> 40x15 (max dilation=2 -> 100% opt=3 safe!)
        self.enc0 = QConv2d(in_ch, c0, k=3, stride=1, relu=True)
        self.enc1 = QConv2d(c0, c1, k=3, stride=2, relu=True)
        self.res1 = QResBlock(c1, dilation=1)

        self.enc2 = QConv2d(c1, c2, k=3, stride=2, relu=True)
        self.res2_a = QResBlock(c2, dilation=1)
        self.res2_b = QResBlock(c2, dilation=2)

        self.enc3 = QConv2d(c2, c3, k=3, stride=2, relu=True)

        # Deep 40x15 bottleneck (receptive field: +-264px H / +-396px V @ 1080p!)
        self.enc4 = QConv2d(c3, c3, k=3, stride=(3, 2), relu=True)
        self.res4_a = QResBlock(c3, dilation=1)
        self.res4_b = QResBlock(c3, dilation=2)

        # Unified 5-Scale Decoder (40x15 -> 80x45 -> 160x90 -> 320x180 -> 640x360)
        self.up3 = QResizeUpBlock(c3, c3, c3, scale_hw=(3.0, 2.0))
        self.dec3 = QResBlock(c3, dilation=2)

        self.up2 = QResizeUpBlock(c3, c2, c2, scale_hw=(2.0, 2.0))
        self.dec2 = QResBlock(c2, dilation=1)

        self.up1 = QResizeUpBlock(c2, c1, c1, scale_hw=(2.0, 2.0))
        self.dec1 = QResBlock(c1, dilation=1)

        self.up0 = QResizeUpBlock(c1, c0, c0, scale_hw=(2.0, 2.0))
        self.dec0 = QConv2d(c0, c0, k=3, stride=1, relu=True)

        # SR Heads @ 640x360
        self.head_res = QConv2d(c0, 27, k=3, stride=1, relu=False, quant_out=False)
        self.head_state = QConv2d(c0, state_ch, k=1, stride=1, relu=False, quant_out=False)

        # VFI Flow Head @ 320x180 (16ch exact XDNA-VFI v1 interface!)
        self.head_flow_mid = QConv2d(c1, 24, k=3, stride=1, relu=True)
        self.head_flow = QConv2d(24, 16, k=3, stride=1, relu=False, quant_out=False)

        # Small near-zero output head init (starts cleanly near Catmull-Rom + zero flow!)
        nn.init.normal_(self.head_res.conv.weight, std=0.005)
        nn.init.zeros_(self.head_res.conv.bias)
        nn.init.normal_(self.head_state.conv.weight, std=0.02)
        nn.init.zeros_(self.head_state.conv.bias)
        nn.init.normal_(self.head_flow.conv.weight, std=0.002)
        nn.init.zeros_(self.head_flow.conv.bias)

        self.out_q_res = P2ActQuant(init_exp=-7, fixed=True)
        self.out_q_state = P2ActQuant(init_exp=-7, fixed=True)
        self.out_q_flow = P2ActQuant(init_exp=-7, fixed=True)

    def set_qat(self, enabled: bool):
        for m in self.modules():
            if isinstance(m, QConv2d):
                m.qat_enabled = enabled
            elif isinstance(m, P2ActQuant):
                m.enabled = enabled

    def freeze_scales(self, frozen: bool = True):
        for m in self.modules():
            if isinstance(m, P2ActQuant):
                if not hasattr(m, "_orig_fixed"):
                    m._orig_fixed = m.fixed
                m.fixed = True if frozen else m._orig_fixed
            elif isinstance(m, QConv2d):
                m.freeze_wb_scales = frozen

    def forward_raw(self, in_curr: torch.Tensor, in_prev: torch.Tensor, in_state: torch.Tensor):
        xc = self.in_q_curr(in_curr)
        xp = self.in_q_prev(in_prev)
        xs = self.in_q_state(in_state)
        x = self.in_cat_q(torch.cat([xc, xp, xs], dim=1))

        s0 = self.enc0(x)
        s1 = self.res1(self.enc1(s0))
        s2 = self.res2_b(self.res2_a(self.enc2(s1)))
        s3_in = self.enc3(s2)
        s4 = self.res4_b(self.res4_a(self.enc4(s3_in)))
        s3 = self.dec3(self.up3(s4, s3_in))

        d2 = self.dec2(self.up2(s3, s2))
        d1 = self.dec1(self.up1(d2, s1))
        d0 = self.dec0(self.up0(d1, s0))

        raw_res = self.head_res(d0)
        raw_state = self.head_state(d0)
        raw_flow = self.head_flow(self.head_flow_mid(d1))

        if self.out_q_res.enabled:
            out_res = self.out_q_res(raw_res)
            out_state = self.out_q_state(raw_state)
            out_flow = self.out_q_flow(raw_flow)
        else:
            out_res = torch.clamp(raw_res, -1.0, 127.0 / 128.0)
            out_state = torch.clamp(raw_state, -1.0, 127.0 / 128.0)
            out_flow = torch.clamp(raw_flow, -1.0, 127.0 / 128.0)
        return out_res, out_state, out_flow, raw_flow

    def forward_step(self, lr_curr: torch.Tensor, lr_prev: torch.Tensor, in_state: torch.Tensor):
        B, _, H2, W2 = lr_curr.shape
        H, W = H2 // 2, W2 // 2
        in_curr = s2d_2x(lr_curr * 2.0 - 1.0)
        in_prev = s2d_2x(lr_prev * 2.0 - 1.0)
        if in_state is None:
            in_state = torch.zeros((B, self.state_ch, H, W), dtype=lr_curr.dtype, device=lr_curr.device)

        out_res, next_state, out_flow, raw_flow = self.forward_raw(in_curr, in_prev, in_state)
        base = catmull_rom_5tap_torch(lr_curr, H * 3, W * 3)
        delta = decode_sr_residual(unpack_3x3_residual(out_res))
        hr_pred = torch.clamp(base + delta, 0.0, 1.0)
        return hr_pred, next_state, out_res, out_flow, raw_flow


if __name__ == "__main__":
    m = XDNAOmni()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"XDNAOmni params: {n_params:,}")
    for H, W in ((192, 384), (720, 1280)):
        lr = torch.rand(1, 3, H, W)
        hr, st, res, fl, _ = m.forward_step(lr, lr, None)
        print(f"  LR {H}x{W} -> HR {tuple(hr.shape)}, st {tuple(st.shape)}, flow {tuple(fl.shape)}")
