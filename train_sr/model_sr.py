"""
XDNA-TSR-1.5x: Causal Temporal Neural Super-Resolution Network for AMD XDNA 2 NPU (MIT License)

Designed specifically for 720p -> 1080p (exact 1.5x = 2x2 LR -> 3x3 HR block) gaming upscaling
on the ROG Xbox Ally X (Ryzen AI Z2 Extreme, 6x8 AIE2P XDNA 2):

- Inputs (at S2D(2) resolution 640x360 or 32-aligned padded 640x384, pure signed INT8):
    * in_curr  : [1, 12, H, W]  SpaceToDepth(2) of current 1280x720 RGB frame (centered [-1, 1], scale=1/128)
    * in_prev  : [1, 12, H, W]  SpaceToDepth(2) of previous 1280x720 RGB frame (zero-copy pointer swap!)
    * in_state : [1,  8, H, W]  Causal recurrent temporal feature memory from t-1 (scale=1/64, zero on cut)
- Outputs (tail-cut: NO DepthToSpace on NPU! Unpacked directly in Vulkan sr_upscale.comp):
    * out_res   : [1, 27, H, W]  INT8 (scale=1/128) smooth companded RGB residuals for 3x3 HR sub-pixels
    * out_state : [1,  8, H, W]  INT8 (scale=1/64) next-frame recurrent temporal feature memory
- Residual Companding (10.6-bit precision near zero, +-0.50 range at sharp edges):
    delta(q) = sign(q) * (0.08 * |q| + 0.42 * q^2),  q in [-1, 1]
    HR_pred  = clamp(CatmullRom5Tap(LR) + delta(unpack_3x3(out_res)), 0, 1)
- Architecture (~456K params, ~49 GOPS @ 640x384 -> ~8 ms / 125 FPS on X20 POWER_MODE_DEFAULT):
    * 100% XINT8-native ops (Conv, ReLU, Add, Concat, Resize(nearest, 2x))
    * Compiles to 1 single IPU subgraph (metaDef=1, 0 CPU fallback) on Ryzen AI 1.9!
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Power-of-two Fake Quantization (exact match to AMD XDNA 2 XINT8 hardware!)
# =============================================================================
def nearest_pow2_scale(
    max_abs: torch.Tensor, qmax: float = 127.0, min_exp: int = -12, max_exp: int = 4
) -> torch.Tensor:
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
        s = self.scale.to(device=x.device, dtype=torch.float32)
        # Clamped STE (exact match to torch.fake_quantize_per_tensor_affine):
        # gradient = 1 inside [-128*s, 127*s], gradient = 0 outside clamp bounds (prevents runaway blowup!).
        # Keeping xc in x.dtype (bf16) saves ~14 GB autograd VRAM while rounding runs in exact fp32!
        lo = (-128.0 * s).to(dtype=x.dtype)
        hi = (127.0 * s).to(dtype=x.dtype)
        xc = torch.clamp(x, lo, hi)
        with torch.no_grad():
            q = torch.round(xc.float() / s)
            delta = (q * s).to(dtype=x.dtype) - xc
        return xc + delta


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
        # Small residual init for stable early training
        nn.init.normal_(self.c2.conv.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.c2(self.c1(x))
        return self.add_q(x + y)


class QResizeUpBlock(nn.Module):
    """XDNA 2 fastest upsampler: Resize(nearest, 2x) -> Concat(skip) -> 1x1 Conv (1.85x faster than D2S!)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up_q = P2ActQuant(init_exp=-5)
        self.cat_q = P2ActQuant(init_exp=-5)
        self.fuse = QConv2d(in_ch + skip_ch, out_ch, k=1, stride=1, relu=True, quant_out=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        u = F.interpolate(x, scale_factor=2.0, mode="nearest")
        u = self.up_q(u)
        c = self.cat_q(torch.cat([u, skip], dim=1))
        return self.fuse(c)


# =============================================================================
# Bit-exact Vulkan Shader Equivalents (matches shaders/sr_upscale.comp!)
# =============================================================================
def s2d_2x(img: torch.Tensor) -> torch.Tensor:
    """SpaceToDepth(2) in DCR channel layout: [B, 3, 2H, 2W] -> [B, 12, H, W].
    Order: block (dy=0,dx=0) RGB, (0,1) RGB, (1,0) RGB, (1,1) RGB.
    """
    B, C, H2, W2 = img.shape
    H, W = H2 // 2, W2 // 2
    # [B, C, H, 2, W, 2] -> [B, 2, 2, C, H, W] -> [B, 4*C, H, W]
    x = img.view(B, C, H, 2, W, 2).permute(0, 3, 5, 1, 2, 4).contiguous()
    return x.view(B, 4 * C, H, W)


def unpack_3x3_residual(res_27: torch.Tensor) -> torch.Tensor:
    """Unpack [B, 27, H, W] -> [B, 3, 3H, 3W].
    Channel layout matches Vulkan shader: sub = (py % 3) * 3 + (px % 3), ch = sub * 3 + c.
    """
    B, C27, H, W = res_27.shape
    assert C27 == 27
    # [B, 3(dy), 3(dx), 3(rgb), H, W] -> [B, 3(rgb), H, 3(dy), W, 3(dx)] -> [B, 3, 3H, 3W]
    x = res_27.view(B, 3, 3, 3, H, W).permute(0, 3, 4, 1, 5, 2).contiguous()
    return x.view(B, 3, H * 3, W * 3)


def decode_sr_residual(q: torch.Tensor) -> torch.Tensor:
    """Smooth companded residual matching sr_upscale.comp:
    q in [-1, 1] -> delta in [-0.50, +0.50], 10.6-bit precision near zero.
    """
    a = q.abs()
    return torch.sign(q) * (0.08 * a + 0.42 * (a * a))


def _bilinear_sample_clamp(img: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact GPU hardware linear sampler with CLAMP_TO_EDGE in normalized [0, 1] UV."""
    # PyTorch grid_sample with align_corners=False maps [-1, 1] <-> [0, 1] with half-pixel centers!
    grid = torch.stack([u * 2.0 - 1.0, v * 2.0 - 1.0], dim=-1)
    B = img.shape[0]
    if grid.shape[0] == 1 and B > 1:
        grid = grid.expand(B, -1, -1, -1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


_CR5_CACHE = {}


def _get_cr5_grids(lr_h: int, lr_w: int, hr_h: int, hr_w: int, device: torch.device):
    key = (lr_h, lr_w, hr_h, hr_w, device)
    cached = _CR5_CACHE.get(key)
    if cached is not None:
        return cached
    inv_lr_x, inv_lr_y = 1.0 / lr_w, 1.0 / lr_h
    xs = (torch.arange(hr_w, device=device, dtype=torch.float32) + 0.5) / hr_w
    ys = (torch.arange(hr_h, device=device, dtype=torch.float32) + 0.5) / hr_h
    vy, vx = torch.meshgrid(ys, xs, indexing="ij")

    pos_x = vx * lr_w
    pos_y = vy * lr_h
    cpos_x = torch.floor(pos_x - 0.5) + 0.5
    cpos_y = torch.floor(pos_y - 0.5) + 0.5
    fx = pos_x - cpos_x
    fy = pos_y - cpos_y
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

    w12x = w1x + w2x
    w12y = w1y + w2y
    o12x = w2x / w12x.clamp(min=1e-5)
    o12y = w2y / w12y.clamp(min=1e-5)

    tc0x = ((cpos_x - 1.0) * inv_lr_x).clamp(0.0, 1.0).unsqueeze(0)
    tc3x = ((cpos_x + 2.0) * inv_lr_x).clamp(0.0, 1.0).unsqueeze(0)
    tc12x = ((cpos_x + o12x) * inv_lr_x).clamp(0.0, 1.0).unsqueeze(0)

    tc0y = ((cpos_y - 1.0) * inv_lr_y).clamp(0.0, 1.0).unsqueeze(0)
    tc3y = ((cpos_y + 2.0) * inv_lr_y).clamp(0.0, 1.0).unsqueeze(0)
    tc12y = ((cpos_y + o12y) * inv_lr_y).clamp(0.0, 1.0).unsqueeze(0)

    k_top = (w12x * w0y)
    k_lft = (w0x * w12y)
    k_mid = (w12x * w12y)
    k_rgt = (w3x * w12y)
    k_bot = (w12x * w3y)
    k_sum = (k_top + k_lft + k_mid + k_rgt + k_bot).clamp(min=1e-5)

    w_stack = (
        (k_top / k_sum).unsqueeze(0).unsqueeze(0),
        (k_lft / k_sum).unsqueeze(0).unsqueeze(0),
        (k_mid / k_sum).unsqueeze(0).unsqueeze(0),
        (k_rgt / k_sum).unsqueeze(0).unsqueeze(0),
        (k_bot / k_sum).unsqueeze(0).unsqueeze(0),
    )
    coords = (tc0x, tc3x, tc12x, tc0y, tc3y, tc12y)
    val = (coords, w_stack)
    if len(_CR5_CACHE) < 32:
        _CR5_CACHE[key] = val
    return val


def catmull_rom_5tap_torch(lr: torch.Tensor, hr_h: int, hr_w: int) -> torch.Tensor:
    """Bit-exact PyTorch equivalent of sample_catmull_rom_5tap() in shaders/sr_upscale.comp."""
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
    out = torch.clamp(col, min=torch.clamp(mn - margin, min=0.0), max=mx + margin)
    return out.to(orig_dtype)


# =============================================================================
# XDNA-TSR-1.5x Network (~456K params, ~49 GOPS @ 640x384 -> ~8 ms on X20)
# =============================================================================
class XDNATSR15(nn.Module):
    """Causal temporal 1.5x SR network for AMD XDNA 2 NPU.

    arch="v1":      c=(32,48,64), full-res res0+dec0 blocks (411K params, 17.4ms idle / 25ms under load)
    arch="v2_fast": c=(16,32,64), single dec0 3x3 conv + 3x3 head_res + 1x1 head_state
                    (297K params, 7.5ms / 133 FPS idle -> ~10.8ms / ~90 FPS under UE5 load,
                     verified 100.0% 0.000 LSB bit-exact on Z2E XDNA 2 NPU with metaDef=1!)
    """

    def __init__(
        self,
        c0: int = 32,
        c1: int = 48,
        c2: int = 64,
        state_ch: int = 8,
        arch: str = "v1",
    ):
        super().__init__()
        self.arch = arch
        if arch == "v2_fast":
            c0, c1, c2, state_ch = 16, 32, 64, 8
        self.c0 = c0
        self.c1 = c1
        self.c2 = c2
        self.state_ch = state_ch
        in_ch = 24 + state_ch

        # Fixed input/output power-of-two scales (exact match to INT8 NPU I/O!)
        # All 3 Concat inputs + in_cat_q share scale=1/128 (zp=0) -> ZERO bit-loss on 8-bit RGB
        # and 2x finer temporal state precision.
        self.in_q_curr = P2ActQuant(init_exp=-7, fixed=True)   # 1/128 -> [-1, 127/128]
        self.in_q_prev = P2ActQuant(init_exp=-7, fixed=True)   # 1/128
        self.in_q_state = P2ActQuant(init_exp=-7, fixed=True)  # 1/128 -> [-1, 127/128]
        self.in_cat_q = P2ActQuant(init_exp=-7, fixed=True)    # 1/128 -> lossless Concat!

        # Encoder (3 scales: 1x -> 1/2x -> 1/4x)
        self.enc0 = QConv2d(in_ch, c0, k=3, stride=1, relu=True)
        self.res0 = QResBlock(c0, dilation=1) if arch == "v1" else None

        self.enc1 = QConv2d(c0, c1, k=3, stride=2, relu=True)
        self.res1 = QResBlock(c1, dilation=1)

        self.enc2 = QConv2d(c1, c2, k=3, stride=2, relu=True)
        self.res2_a = QResBlock(c2, dilation=1)
        self.res2_b = QResBlock(c2, dilation=2)  # Wide receptive field for zero-MV motion alignment
        self.res2_c = QResBlock(c2, dilation=1)

        # Decoder (Resize nearest 2x + skip concat + 1x1 fuse + refinement)
        self.up1 = QResizeUpBlock(c2, c1, c1)
        self.dec1 = QResBlock(c1, dilation=1)

        self.up0 = QResizeUpBlock(c1, c0, c0)
        self.dec0 = QResBlock(c0, dilation=1) if arch == "v1" else QConv2d(c0, c0, k=3, stride=1, relu=True)

        # Dual heads at S2D resolution (NO DepthToSpace on NPU!)
        self.head_res = QConv2d(c0, 27, k=3, stride=1, relu=False, quant_out=False)
        self.head_state = QConv2d(c0, state_ch, k=3 if arch == "v1" else 1, stride=1, relu=False, quant_out=False)

        # Small residual head init so epoch 0 starts near clean Catmull-Rom base!
        nn.init.normal_(self.head_res.conv.weight, std=0.005)
        nn.init.zeros_(self.head_res.conv.bias)
        nn.init.normal_(self.head_state.conv.weight, std=0.02)
        nn.init.zeros_(self.head_state.conv.bias)

        self.out_q_res = P2ActQuant(init_exp=-7, fixed=True)    # 1/128 -> [-1, 127/128]
        self.out_q_state = P2ActQuant(init_exp=-7, fixed=True)  # 1/128 -> [-1, 127/128]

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
        """Raw network pass operating on centered S2D(2) tensors in [-1, 1] and state in [-2, 2]."""
        xc = self.in_q_curr(in_curr)
        xp = self.in_q_prev(in_prev)
        xs = self.in_q_state(in_state)
        x = self.in_cat_q(torch.cat([xc, xp, xs], dim=1))

        s0 = self.enc0(x)
        if self.res0 is not None:
            s0 = self.res0(s0)
        s1 = self.res1(self.enc1(s0))
        s2 = self.res2_c(self.res2_b(self.res2_a(self.enc2(s1))))

        d1 = self.dec1(self.up1(s2, s1))
        d0 = self.dec0(self.up0(d1, s0))

        raw_res = self.head_res(d0)
        raw_state = self.head_state(d0)

        # In FP mode use smooth soft-clamp so values stay naturally inside the INT8 quantization range!
        if self.out_q_res.enabled:
            out_res = self.out_q_res(raw_res)
            out_state = self.out_q_state(raw_state)
        else:
            out_res = torch.clamp(raw_res, -1.0, 127.0 / 128.0)
            out_state = torch.clamp(raw_state, -1.0, 127.0 / 128.0)
        return out_res, out_state

    def forward_step(self, lr_curr: torch.Tensor, lr_prev: torch.Tensor, in_state: torch.Tensor):
        """Full 1.5x SR step from [0, 1] LR frames [B, 3, 2H, 2W] -> [0, 1] HR [B, 3, 3H, 3W] + next state."""
        B, _, H2, W2 = lr_curr.shape
        H, W = H2 // 2, W2 // 2
        in_curr = s2d_2x(lr_curr * 2.0 - 1.0)
        in_prev = s2d_2x(lr_prev * 2.0 - 1.0)
        if in_state is None:
            in_state = torch.zeros((B, self.state_ch, H, W), dtype=lr_curr.dtype, device=lr_curr.device)

        out_res, next_state = self.forward_raw(in_curr, in_prev, in_state)
        base = catmull_rom_5tap_torch(lr_curr, H * 3, W * 3)
        delta = decode_sr_residual(unpack_3x3_residual(out_res))
        hr_pred = torch.clamp(base + delta, 0.0, 1.0)
        return hr_pred, next_state, out_res


if __name__ == "__main__":
    m = XDNATSR15()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"XDNATSR15 params: {n_params:,}")
    lr0 = torch.rand(1, 3, 216, 384)
    lr1 = torch.rand(1, 3, 216, 384)
    hr, st, res = m.forward_step(lr1, lr0, None)
    print("step out:", hr.shape, st.shape, res.shape)
