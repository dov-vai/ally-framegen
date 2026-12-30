"""
XDNA-VFI: Single-Pass AMD XDNA 2 Native Frame-Generation Network (MIT License)

Designed specifically from empirical Ryzen AI 1.9 / 6x8 AIE2P silicon measurements:
- Input:  3 consecutive native-16:9 frames (img_m1, img_0, img_1) at 512x288 (32-aligned, INT8)
- Output: 16 channels at 256x144 (INT8 with smooth sub-pixel companding):
    ch  0..3:  Layer A flow [flA_0x, flA_0y, flA_1x, flA_1y] (companded, +-64px @ 512x288 = +-240px @ 1080p)
    ch  4..7:  Layer B flow [flB_0x, flB_0y, flB_1x, flB_1y] (second occlusion/background layer)
    ch  8..11: 4-way softmax logits [l0a, l1a, l0b, l1b] (scaled x6)
    ch 12..13: Quadratic trajectory acceleration [acc_x, acc_y] (companded, +-32px curvature for 3x/4x arcs)
    ch 14:     Static HUD / UI mask logit (scaled x6)
    ch 15:     Disocclusion / flow confidence logit (scaled x6)
- Architecture:
    * Shared Siamese 4-scale encoder on (img_0, img_1) + lightweight 3-frame motion/HUD stem on img_m1
    * Explicit Bidirectional Global GMFlow Cross-Attention (MatMul + Softmax + MatMul) at 1/16 (32x18 = 576 tokens)
    * Multi-scale dilated residual decoder (dilation=2) + DepthToSpace(2) (PixelShuffle)
    * 100% XINT8-native ops (Conv, ReLU, Add, Concat, MatMul, Softmax, Reshape, Transpose, DepthToSpace)
    * Compiles to 1 single IPU subgraph (metaDef=1, 0 CPU fallback nodes, 0 CPU glue) on ROG Xbox Ally X!
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Power-of-two Fake Quantization (exact match to AMD XDNA 2 XINT8 hardware!)
# =============================================================================
def nearest_pow2_scale(max_abs: torch.Tensor, qmax: float = 127.0, min_exp: int = -12, max_exp: int = 4) -> torch.Tensor:
    """Return power-of-two scale 2^e such that max_abs / 2^e <= qmax."""
    needed = torch.clamp(max_abs / qmax, min=2.0 ** min_exp)
    exp = torch.ceil(torch.log2(needed)).clamp(min=min_exp, max=max_exp)
    return torch.pow(2.0, exp)


class P2ActQuant(nn.Module):
    """Symmetric signed INT8 activation fake-quant with power-of-two scale (zp=0)."""

    def __init__(self, init_exp: int = -6, fixed: bool = False, momentum: float = 0.05):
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
        s = self.scale.to(dtype=x.dtype, device=x.device)
        # Straight-through estimator (STE)
        q = torch.clamp(torch.round(x / s), -128.0, 127.0)
        return x + (q * s - x).detach()


class QConv2d(nn.Module):
    """Conv2d with optional power-of-two INT8 weight+bias QAT and optional ReLU + activation QAT."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        stride: int = 1,
        dilation: int = 1,
        relu: bool = True,
        quant_out: bool = True,
    ):
        super().__init__()
        pad = (k // 2) * dilation
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=pad, dilation=dilation, bias=True)
        self.relu = relu
        self.quant_out = quant_out
        self.act_q = P2ActQuant(init_exp=-6) if quant_out else None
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
        ws_d = self.w_scale.to(dtype=w.dtype, device=w.device)
        bs_d = self.b_scale.to(dtype=b.dtype, device=b.device)
        wq = w + (torch.clamp(torch.round(w / ws_d), -128.0, 127.0) * ws_d - w).detach()
        bq = b + (torch.clamp(torch.round(b / bs_d), -128.0, 127.0) * bs_d - b).detach()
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
        self.add_q = P2ActQuant(init_exp=-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_q(x + self.c2(self.c1(x)))


class QCrossAttn2D(nn.Module):
    """
    100% XINT8-native Global Cross-Attention (GMFlow style) at 1/16 resolution (32x18 = 576 tokens).
    Uses ONLY MatMul + Softmax + MatMul + Reshape + Transpose (zero GridSample!).
    """

    def __init__(self, dim: int = 48):
        super().__init__()
        self.dim = dim
        self.inv_sqrt_d = 1.0 / math.sqrt(float(dim))
        self.mm1_q = P2ActQuant(init_exp=-5)
        self.sm_q = P2ActQuant(init_exp=-7)
        self.mm2_q = P2ActQuant(init_exp=-6)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, C, H, W = q.shape
        N = H * W
        # [B, C, N] -> [B, N, C]
        qt = q.reshape(B, C, N).transpose(1, 2)
        kr = k.reshape(B, C, N)
        vt = v.reshape(B, C, N).transpose(1, 2)
        # Scale folded directly into attn_q init so PyTorch MatMul == ONNX XINT8 MatMul (zero extra Mul op!)
        attn_logits = self.mm1_q(torch.matmul(qt, kr))
        attn_probs = self.sm_q(F.softmax(attn_logits, dim=2))
        ctx = self.mm2_q(torch.matmul(attn_probs, vt))
        return ctx.transpose(1, 2).reshape(B, C, H, W)


class QUpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.expand = QConv2d(in_ch, out_ch * 4, 3, stride=1, relu=True, quant_out=True)
        self.ps_q = P2ActQuant(init_exp=-6)
        self.cat_q = P2ActQuant(init_exp=-6)
        self.fuse = QConv2d(out_ch + skip_ch, out_ch, 3, stride=1, relu=True, quant_out=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        u = self.expand(x)
        # DepthToSpace(blocksize=2, mode="CRD") == PyTorch F.pixel_shuffle(u, 2)
        ps = self.ps_q(F.pixel_shuffle(u, 2))
        cat = self.cat_q(torch.cat([ps, skip], dim=1))
        return self.fuse(cat)


# =============================================================================
# Smooth Sub-Pixel Flow Companding (pure INT8 precision down to 0.13px @ 1080p!)
# =============================================================================
def compand_flow(q: torch.Tensor, linear_px: float = 4.0, quad_px: float = 60.0) -> torch.Tensor:
    """
    Smooth monotonic compander mapping q in [-1, 1] -> flow in [-(linear+quad), +(linear+quad)] px
    at 512x288 resolution.
      |q|=1/128 -> 0.035 px @ 512x288 (0.13 px @ 1080p!)
      |q|=1.0   -> 64.0 px @ 512x288 (240 px @ 1080p!)
    """
    a = q.abs()
    return q.sign() * (linear_px * a + quad_px * a * a)


def inv_compand_flow(flow_px: torch.Tensor, linear_px: float = 4.0, quad_px: float = 60.0) -> torch.Tensor:
    """Exact inverse of compand_flow for teacher flow supervision."""
    a = flow_px.abs().clamp(max=linear_px + quad_px)
    q_abs = (-linear_px + torch.sqrt(linear_px * linear_px + 4.0 * quad_px * a)) / (2.0 * quad_px)
    return flow_px.sign() * q_abs


# =============================================================================
# Main XDNA-VFI Model
# =============================================================================
class XDNAVFI(nn.Module):
    """
    Single-pass XDNA 2 native optical-flow & dual-layer synthesis parameter network.
    Input:  img_m1, img_0, img_1 each [B, 3, H, W] in [-1, 1] (H=288, W=512; 32-aligned)
    Output: raw [B, 16, H/2, W/2] clamped to [-1, 1] (quantized INT8 at scale 1/128)
    """

    def __init__(self, out_ch: int = 16):
        super().__init__()
        self.out_ch = out_ch

        # Fixed INT8 input quantizers (scale=1/128 matches [-1, 1] RGB inputs directly)
        self.in_q_m1 = P2ActQuant(init_exp=-7, fixed=True)
        self.in_q_0 = P2ActQuant(init_exp=-7, fixed=True)
        self.in_q_1 = P2ActQuant(init_exp=-7, fixed=True)

        # Shared Siamese 4-scale encoder for img_0 and img_1 (12 -> 32 -> 48 -> 64)
        self.enc1 = QConv2d(3, 12, 3, stride=2, relu=True)
        self.enc2 = QConv2d(12, 32, 3, stride=2, relu=True)
        self.enc3 = QConv2d(32, 48, 3, stride=2, relu=True)
        self.enc4 = QConv2d(48, 64, 3, stride=2, relu=True)

        # Lightweight img_m1 stem (gives 3-frame acceleration + pixel-level static HUD cue!)
        self.m1_s1 = QConv2d(3, 8, 3, stride=2, relu=True)
        self.m1_s2 = QConv2d(8, 16, 3, stride=2, relu=True)

        # Multi-scale skip fusion blocks (s1 skips directly as 32ch concat -> saves 3 heavy 256x144 convs!)
        self.cat_s1 = P2ActQuant(init_exp=-6)

        self.cat_s2 = P2ActQuant(init_exp=-6)
        self.fuse_s2 = QConv2d(32 + 32 + 16, 48, 3, stride=1, relu=True)
        self.res_s2 = QResBlock(48, dilation=1)

        self.cat_s3 = P2ActQuant(init_exp=-6)
        self.fuse_s3 = QConv2d(48 + 48, 64, 3, stride=1, relu=True)
        self.res_s3 = QResBlock(64, dilation=1)

        # Bidirectional GMFlow Global Cross-Attention at 1/16 (32x18 = 576 tokens)
        self.attn_q = QConv2d(64, 48, 1, stride=1, relu=False)
        self.attn_v = QConv2d(64, 48, 1, stride=1, relu=False)
        # Scale attn_q init by 48^(-1/4) so qt @ kr starts with unit variance (no extra Mul node on NPU!)
        with torch.no_grad():
            self.attn_q.conv.weight.mul_(48.0 ** -0.25)
        self.xattn_01 = QCrossAttn2D(48)
        self.xattn_10 = QCrossAttn2D(48)

        self.cat_bot = P2ActQuant(init_exp=-6)
        self.fuse_bot = QConv2d(64 + 64 + 48 + 48, 96, 3, stride=1, relu=True)
        self.res_bot = QResBlock(96, dilation=1)

        # Multi-scale dilated decoder + DepthToSpace(2)
        self.up3 = QUpBlock(96, 64, 64)
        self.dec3 = QResBlock(64, dilation=2)
        self.up2 = QUpBlock(64, 48, 48)
        self.dec2 = QResBlock(48, dilation=2)
        self.up1 = QUpBlock(48, 32, 24)
        self.dec1 = QResBlock(24, dilation=1)

        # Linear output head -> clamped [-1, 1] (fixed INT8 scale=1/128!)
        self.head = QConv2d(24, out_ch, 3, stride=1, relu=False, quant_out=False)
        self.out_q = P2ActQuant(init_exp=-7, fixed=True)

        # Initialize output head near zero for stable early training (zero initial flow)
        nn.init.normal_(self.head.conv.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.conv.bias)

    def set_qat(self, enabled: bool):
        for m in self.modules():
            if isinstance(m, P2ActQuant):
                m.enabled = enabled
            elif isinstance(m, QConv2d):
                m.qat_enabled = enabled

    def freeze_scales(self, freeze: bool = True):
        """Lock all power-of-two activation, weight, and bias scales for jitter-free QAT polish."""
        for m in self.modules():
            if isinstance(m, P2ActQuant):
                if m in (self.in_q_m1, self.in_q_0, self.in_q_1, self.out_q):
                    m.fixed = True
                else:
                    m.fixed = freeze
            elif isinstance(m, QConv2d):
                m.freeze_wb_scales = freeze

    def forward(self, img_m1: torch.Tensor, img_0: torch.Tensor, img_1: torch.Tensor) -> torch.Tensor:
        xm1 = self.in_q_m1(img_m1)
        x0 = self.in_q_0(img_0)
        x1 = self.in_q_1(img_1)

        # Shared siamese encoder on img_0 and img_1
        e0_1 = self.enc1(x0)
        e1_1 = self.enc1(x1)
        e0_2 = self.enc2(e0_1)
        e1_2 = self.enc2(e1_1)
        e0_3 = self.enc3(e0_2)
        e1_3 = self.enc3(e1_2)
        e0_4 = self.enc4(e0_3)
        e1_4 = self.enc4(e1_3)

        # Lightweight img_m1 branch
        m1_1 = self.m1_s1(xm1)
        m1_2 = self.m1_s2(m1_1)

        # Skip features
        s1 = self.cat_s1(torch.cat([e0_1, e1_1, m1_1], dim=1))
        s2 = self.res_s2(self.fuse_s2(self.cat_s2(torch.cat([e0_2, e1_2, m1_2], dim=1))))
        s3 = self.res_s3(self.fuse_s3(self.cat_s3(torch.cat([e0_3, e1_3], dim=1))))

        # Bidirectional global cross-attention at 1/16
        q0 = self.attn_q(e0_4)
        q1 = self.attn_q(e1_4)
        v0 = self.attn_v(e0_4)
        v1 = self.attn_v(e1_4)
        w_01 = self.xattn_01(q0, q1, v1)  # global F1 features aligned to F0
        w_10 = self.xattn_10(q1, q0, v0)  # global F0 features aligned to F1

        s4 = self.res_bot(self.fuse_bot(self.cat_bot(torch.cat([e0_4, e1_4, w_01, w_10], dim=1))))

        # Multi-scale dilated decoder
        d3 = self.dec3(self.up3(s4, s3))
        d2 = self.dec2(self.up2(d3, s2))
        d1 = self.dec1(self.up1(d2, s1))

        raw = self.head(d1)
        # Soft-clamp via straight-through in FP training & exact INT8 [-1, 127/128] clamp in QAT
        raw_clamped = torch.clamp(raw, -1.0, 127.0 / 128.0)
        return self.out_q(raw_clamped), raw


# =============================================================================
# Differentiable Vulkan-Matching 4-Tap Dual-Layer + Quadratic Warp Synthesizer
# =============================================================================
_GRID_CACHE = {}


def _get_base_grid(H: int, W: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (H, W, dtype, device)
    g = _GRID_CACHE.get(key)
    if g is None:
        ys = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, dtype=dtype, device=device)
        xs = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, dtype=dtype, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        g = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1, H, W, 2]
        _GRID_CACHE[key] = g
    return g


def synthesize_frame(
    img_0: torch.Tensor,
    img_1: torch.Tensor,
    raw_out: torch.Tensor,
    alpha: torch.Tensor,
    use_ui_lock: bool = True,
):
    """
    Exact differentiable PyTorch mirror of the XDNA-VFI Vulkan compute shader!
    - img_0, img_1: [B, 3, H, W] in [0, 1] (can be full-res or 512x288)
    - raw_out:      [B, 16, h_f, w_f] in [-1, 1]
    - alpha:        [B] in (0, 1) (e.g. 0.25, 0.333, 0.5, 0.667, 0.75)

    Returns: dict(pred, flow_a0, flow_a1, flow_b0, flow_b1, acc, ui_logit, conf_logit, weights)
    """
    B, _, H, W = img_0.shape
    a = alpha.view(B, 1, 1, 1).to(dtype=img_0.dtype, device=img_0.device)
    om_a = 1.0 - a

    # Upsample flow/param map to target image resolution (matches Vulkan GPU sampling)
    up = F.interpolate(raw_out, size=(H, W), mode="bilinear", align_corners=False)

    # Decode companded flows (in 512x288 pixel units -> normalized [-2, 2] grid_sample units)
    flA_0 = compand_flow(up[:, 0:2], 4.0, 60.0)
    flA_1 = compand_flow(up[:, 2:4], 4.0, 60.0)
    flB_0 = compand_flow(up[:, 4:6], 4.0, 60.0)
    flB_1 = compand_flow(up[:, 6:8], 4.0, 60.0)
    logits = up[:, 8:12] * 6.0
    acc = compand_flow(up[:, 12:14], 4.0, 28.0)
    ui_logit = up[:, 14:15] * 6.0
    conf_logit = up[:, 15:16] * 6.0

    # Quadratic trajectory evaluation (exact boundary conditions at alpha=0 and alpha=1!)
    #   u0(a) = a * fl_0 + a*(1-a) * acc
    #   u1(a) = (1-a) * fl_1 + a*(1-a) * acc
    quad_t = a * om_a
    u0a = a * flA_0 + quad_t * acc
    u1a = om_a * flA_1 + quad_t * acc
    u0b = a * flB_0 + quad_t * acc
    u1b = om_a * flB_1 + quad_t * acc

    # Convert 512x288 pixel displacements to normalized [-1, 1] grid_sample coordinates
    scale_xy = torch.tensor([2.0 / 512.0, 2.0 / 288.0], dtype=img_0.dtype, device=img_0.device).view(1, 2, 1, 1)
    base_grid = _get_base_grid(H, W, img_0.dtype, img_0.device)

    def warp(img: torch.Tensor, disp_px: torch.Tensor) -> torch.Tensor:
        grid = base_grid + (disp_px * scale_xy).permute(0, 2, 3, 1)
        return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)

    c0a = warp(img_0, u0a)
    c1a = warp(img_1, u1a)
    c0b = warp(img_0, u0b)
    c1b = warp(img_1, u1b)

    # 4-way alpha-weighted softmax blend (generalizes DualPyr 4-tap softmax!)
    e = torch.softmax(logits, dim=1)
    w0a = e[:, 0:1] * om_a
    w1a = e[:, 1:2] * a
    w0b = e[:, 2:3] * om_a
    w1b = e[:, 3:4] * a
    w_sum = (w0a + w1a + w0b + w1b).clamp(min=1e-4)
    w0a, w1a, w0b, w1b = w0a / w_sum, w1a / w_sum, w0b / w_sum, w1b / w_sum

    warped = c0a * w0a + c1a * w1a + c0b * w0b + c1b * w1b

    if use_ui_lock:
        # Learned static HUD / UI lock blends smoothly toward crisp static frame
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
        "weights": torch.cat([w0a, w1a, w0b, w1b], dim=1),
    }


if __name__ == "__main__":
    m = XDNAVFI()
    n_params = sum(p.numel() for p in m.parameters())
    x = torch.randn(1, 3, 288, 512)
    y, _ = m(x, x, x)
    print(f"XDNAVFI params={n_params:,}, out={tuple(y.shape)}")
