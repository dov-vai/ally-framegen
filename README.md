# Ally FrameGen

AMD XDNA 2 NPU-powered **720p → 1080p temporal neural upscaling**, **2× / 3× / 4× frame generation**, and **single-pass fused SR + FG (`XDNA-Omni v1`)** Decky Loader plugin for Linux handhelds (tested on the **ROG Xbox Ally X / X20** running CachyOS Handheld Edition / Gamescope Game Mode, plus Bazzite & official SteamOS 3.8 / 3.9+).

Offloads both super-resolution and optical-flow frame generation onto the dedicated AMD XDNA 2 NPU instead of the iGPU, leaving the Radeon 890M free to render the game while lightweight Vulkan compute shaders composite upscaled & interpolated frames directly into the swapchain. Both Upscaling and Frame Generation can be toggled **independently or combined** live mid-game — and when both are enabled, the daemon automatically switches to **`XDNA-Omni v1`** to run 720p→1080p neural SR + 320×180 optical-flow VFI in a **single NPU call**.

## Highlights

- **`XDNA-Omni v1` fused single-pass SR + FG (bundled, MIT):** 972K-param, `969 KB` pure power-of-two `XINT8` model (`640×360` S2D input → `1080p` temporal SR residual + `320×180` 16-ch optical-flow 2×/3×/4× VFI + learned HUD lock) in **1 single AIE2P subgraph (220 nodes, 0 CPU fallback)** at `8.55 ms` NPU (`14.4 ms` in-game @ 21 W APU — ~38% faster than sequential SR+FG with +56% more flow pixels).
- **`XDNA-TSR-1.5x v2 Fast` standalone NPU upscaler (bundled, MIT):** `308 KB` pure `XINT8` temporal super-resolution model (`720p → 1080p` with zero-drain async readback ring and live split-screen compare) when Upscaling is enabled without Frame Gen, plus a fast GPU Catmull-Rom + RCAS fallback.
- **`XDNA-VFI v1` standalone NPU frame-gen model (bundled, MIT):** 1.25M-param, `1.24 MB` pure `XINT8` model (`512×288 → 256×144` native 16:9, 16 channels) with shared Siamese encoder, bidirectional GMFlow cross-attention (`32×18` tokens), quadratic 3×/4× motion curvature, learned static HUD/UI mask, and smooth sub-pixel flow companding (`5.80 ms` NPU). Also includes optional Linux support for [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) v0.5.0 (**DualPyr v4-Fast**) for live A/B comparison.
- **4-tap Joint Bilateral Edge-Aware Flow Upsampling:** Sharpens moving foreground silhouettes against full-resolution luminance edges in the Vulkan compute shader (toggleable live mid-game on all FG models).
- **Zero Steam launch options:** `libally_fg_vk.so` registers as a user-local Vulkan implicit layer, automatically detects Steam games (`SteamAppId` / `SteamGameId`), and passes through cleanly for Gamescope, Steam UI, desktop apps, media players, and games using `lsfg-vk`.
- **Live per-game controls in Decky QAM:** Independently toggle **Upscaling** (`NPU AI` vs `GPU Bicubic`, target `Auto`/`1080p`/`1440p`), **Frame Generation** (`2×` / `3×` / `4×`), **Split-Screen Compare**, `XDNA-VFI` vs `DualPyr`, `Edge-Aware Flow Upscale`, `Async NPU Pipeline`, `HUD / Crosshair Lock`, or `Force VSync (FIFO)` live mid-game with zero restart.
- **No root or DKMS needed for the NPU:** Uses the upstream in-tree Linux `amdxdna` driver (`/dev/accel/accel0`), running `ally-fg-npud` as a user systemd service (`ally-fg-npud.service`) with 30 s idle NPU session unload to `D3hot`.
- **One-click runtime setup:** Pure-Python `.deb` extraction (no `binutils`/`ar` needed on immutable Bazzite/SteamOS) pulls only the 7 required AMD XRT 2.26 + Ryzen AI 1.9 `.so` libraries (~873 MB total) and auto-links `libncurses.so.6` across Arch (`/usr/lib`) and Fedora/Bazzite (`/usr/lib64`).
- **HDR10 & SDR support:** Precompiled SPIR-V compute shaders for both `RGBA8` (`UNORM`/`SRGB`) and `RGBA16F` (`A2B10G10R10` HDR10 / `R16G16B16A16_SFLOAT`) swapchains.

## Live X20 Silicon Benchmarks

Measured on **ROG Xbox Ally X / X20** (Ryzen AI Z2 Extreme, `6×8` AIE2P, Linux `amdxdna` + Ryzen AI 1.9, unprivileged `POWER_MODE_DEFAULT`):

| Mode / Model | Flow / SR Output | `--bench` NPU / Total | Live In-Game NPU | Throughput Ceiling |
|---|---|---:|---:|---:|
| `DualPyr v4-Fast` (`sdil87`, FG-only) | `192×128` (12ch) | `12.51` / `14.17 ms` (`70.6 FPS`) | `21.9 – 24.6 ms` (17 W) | `~40 base FPS` |
| **`XDNA-VFI v1` (FG-only)** | `256×144` (16ch) | **`5.80` / `6.65 ms`** (`150.3 FPS`) | **`9.1 – 9.9 ms`** (17 W) | **`~90 base FPS`** |
| **`XDNA-TSR-1.5x v2` (SR-only)** | `720p → 1080p` | **`~7.4 – 8.0 ms`** (`~110 FPS`) | **`~12.4 ms`** (21 W) | **`~70+ FPS`** |
| Sequential `XDNA-TSR + XDNA-VFI` | `720p→1080p` + `256×144` | `~13.8` / `~15.9 ms` (`~63 FPS`) | `~23.1 ms` (`26.6 ms` tot.) | `~38 base FPS` |
| **`XDNA-Omni v1` (Fused SR + FG)** | **`720p→1080p` + `320×180`** | **`8.55` / `9.88 ms` (`101.2 FPS`)** | **`14.4 ms`** (`17.0 ms` tot., 21 W) | **`~59 base / 118 FPS 2×`** |

*In-game fused `XDNA-Omni v1` tested live in **Abiotic Factor** (UE5 DX12, `1280×720 → 1920×1080`, `21 W` APU): **`38.5–40.3 → 77–81 FPS`** (`2.00×` pacing, `14.4 ms` single-pass NPU, warm load `237 ms`).*

Validation accuracy of the bundled pure `XINT8` models (full reproducible training code in [`train/`](train/README.md), [`train_sr/`](train_sr/), and [`train_omni/`](train_omni/)):
- **`XDNA-Omni v1`** (`xdna_omni_v1_640x360_int8.onnx`, 42 BF16 FP + 14 XINT8 QAT epochs): **PC Games SR** `38.09 dB` (`+1.90 dB` vs bicubic, shimmer `-13.5%`), **REDS SR** `34.34 dB` (`+1.88 dB`), **1080p 2×/3×/4× VFI** `30.13 dB` / `0.8832` SSIM (`-0.02 dB` vs FP).
- **`XDNA-VFI v1`** (`xdna_vfi_v1_int8.onnx`, 65 FP + 23 QAT epochs): **Vimeo-90K (2×)** `34.77 dB` / `0.9635` SSIM, **1080p 7-frame (2×/3×/4×)** `31.07 dB` / `0.9016` SSIM.

## Requirements

- **Hardware:** AMD Ryzen AI Z2 Extreme / Strix Point / Strix Halo with AMD XDNA 2 NPU (`/dev/accel/accel0`, PCI `1022:17f0`)
- **OS:** Linux kernel ≥6.14 with in-tree `amdxdna` driver, `amdnpu` firmware, and AMD IOMMU enabled (tested on CachyOS Handheld Edition; supports Bazzite & official SteamOS 3.8 / 3.9+ — see SteamOS note below)
- **UI:** [Decky Loader](https://decky.xyz/) in Steam Game Mode (Gamescope)
- **Games:** Vulkan or DirectX (via DXVK / vkd3d-proton)

### Official SteamOS Note (3.8 / 3.9+)

- **SteamOS 3.7** ships kernel 6.11 (`linux-neptune-611`), which does **not** include `amdxdna`. Update to **SteamOS 3.8 / 3.9 Stable** first (`Settings → System → Update`).
- **SteamOS 3.8 / 3.9+** already ships `amdxdna.ko` and `amdnpu` firmware, **but** Valve's `jupiter-hw-support` package hardcodes `amd_iommu=off` in `/etc/default/grub-steamos`, which prevents `amdxdna` from binding (`/dev/accel/accel0` is never created).
- Run the helper script once from Desktop Mode Konsole (works with `steamos-readonly` left **enabled**, swaps `amd_iommu=off` → `iommu=pt`, removes any `amdxdna` blacklist, raises `memlock`, and runs `update-grub`):

```bash
curl -fsSL https://raw.githubusercontent.com/kdryja/ally-framegen/main/tools/enable-steamos-npu.sh | sudo bash
```

Reboot afterwards and verify `/dev/accel/accel0` appears. To revert at any time:

```bash
curl -fsSL https://raw.githubusercontent.com/kdryja/ally-framegen/main/tools/enable-steamos-npu.sh | sudo bash -s -- --revert
```

## Install

### Option 1: Decky Loader (recommended)

1. In Decky, enable **Settings → General → Developer mode**.
2. In **Settings → Developer**, either:
   - Use **Install Plugin from URL** with:
     ```
     https://github.com/kdryja/ally-framegen/releases/latest/download/ally-framegen.zip
     ```
   - Or download `ally-framegen.zip` from the [Releases](https://github.com/kdryja/ally-framegen/releases) page and use **Install Plugin from ZIP File**.
3. Open **Ally FrameGen** in the Quick Access Menu and tap **Install NPU Runtime & Models**.

### Option 2: Manual install from a release ZIP

```bash
unzip ally-framegen.zip
cd ally-framegen
sudo ./install.sh
```

## Usage

1. Launch any Steam game — no launch options required.
2. Open the Quick Access Menu → **Decky** → **Ally FrameGen**.
3. Toggle **Upscaling** (set game resolution to `1280×720` for `720p → 1080p` NPU AI upscaling), **Frame Generation** (`2×` / `3×` / `4×`), or **both** (automatically engages single-pass **`XDNA-Omni v1`**).
4. Settings are saved per game in `~/.config/ally-fg/config.ini` under `[app:<appid>]` and reloaded live.

### Environment overrides

- `DISABLE_ALLY_FG=1` — completely bypasses the Vulkan layer for a game.
- `ALLY_FG=1` — forces activation on non-Steam desktop Vulkan applications.
- `ALLY_FG_MODEL=xdna_vfi|dualpyr` — override NPU model selection.
- `ALLY_FG_BILATERAL=1|0` — override 4-tap joint bilateral edge-aware flow upsampling.

## Architecture

```
Steam Game (Vulkan / DXVK / vkd3d-proton inside pressure-vessel)
  └─ libally_fg_vk.so  (zero-dep C++17 Vulkan implicit layer: libc + libm only)
       ├─ Virtual SR swapchain (720p -> 1080p/1440p) + zero-drain async readback ring
       ├─ Unix socket IPC (~/.local/share/ally-fg/ally-fg.sock, pressure-vessel safe)
       └─ SR composite (sr_upscale.comp) + 4-tap softmax/quadratic/bilateral FG shader (RGBA8 & RGBA16F)
            ▲
            │ 1080p SR residual + 320×180 FP16 flow/aux (Omni) or 256×144 (VFI) / 192×128 (DualPyr)
            ▼
ally-fg-npud  (host systemd --user daemon, inherits PAM RLIMIT_MEMLOCK)
  └─ AMD XRT 2.26 + Ryzen AI 1.9 VitisAIExecutionProvider (/dev/accel/accel0)
       ├─ XDNA-Omni v1 (xdna_omni_v1_640x360_int8.onnx — fused SR+FG, 1 IPU subgraph, opt_level=3)
       ├─ XDNA-TSR-1.5x v2 (xdna_tsr_15x_640x360_int8.onnx — standalone SR, 1 IPU subgraph, opt_level=3)
       ├─ XDNA-VFI v1 (xdna_vfi_v1_int8.onnx — standalone FG, 1 IPU subgraph, opt_level=2)
       └─ DualPyr v4-Fast (v4_enc_ctx / v4_coarse_ctx / v4_ref4_ctx.onnx — fallback)
```

### Notable Linux porting fixes

- **Zero-host-QDQ `XINT8` compilation:** `XDNA-VFI v1` takes signed `INT8` RGB inputs and outputs signed `INT8` companded flows directly, avoiding the ~5.7 ms host CPU FP32↔INT8 QDQ bottleneck. Compiled on first load with VAIP `target=X2, opt_level=2` and content-hashed `cache_key` (`~3.7 s` cold compile, `~0.5 s` warm load).
- **Windows → Linux `.onnx` xclbin patch (`plugin/bin/patch_xclbin.py`):** Windows Ryzen AI 1.8.0.89 serialized each embedded `xclbin2` protobuf field inside `DualPyr`'s `.xmodel` with one extra trailing `\x00` byte (`180,890` vs `axlf.m_header.m_length = 180,889`), causing Linux XRT to reject it with `xclbin: m_length does not match buffer size`. Stripping that single trailing NUL byte makes all three fallback models load natively as `SUPPORTED_OPTIMAL`.
- **`pressure-vessel` compatibility:** Steam's container runtime mounts a private `tmpfs` over `/run/user/$UID`, so IPC sockets and telemetry live in `~/.local/share/ally-fg/` (bind-mounted read-write) and `libally_fg_vk.so` statically links `libstdc++`/`libgcc` to avoid container C++ runtime conflicts.
- **DMA `RLIMIT_MEMLOCK`:** Decky's `plugin_loader.service` runs with systemd's 8 MB default memlock limit, which breaks `amdxdna`'s 64 MB locked DMA `mmap`. Running `ally-fg-npud` via `systemd --user` inherits PAM's memlock limit cleanly.

## Building from Source

Requirements: `g++` (C++17), `python3`, `glslangValidator` (or `glslc`), and ONNX Runtime 1.30.0 headers/library (`ORT_DIR`).

```bash
# Download ONNX Runtime 1.30.0 (exact ABI match for AMD Ryzen AI 1.9)
mkdir -p /tmp/ort
curl -fsSL https://github.com/microsoft/onnxruntime/releases/download/v1.30.0/onnxruntime-linux-x64-1.30.0.tgz \
  | tar -xz --strip-components=1 -C /tmp/ort

# Build SPIR-V headers, Vulkan layer, NPU daemon, run tests, and package Decky ZIP
make shaders
make all ORT_DIR=/tmp/ort
make test
make zip ORT_DIR=/tmp/ort
```

The Decky ZIP and checksum are written to `build/ally-framegen.zip` and `build/ally-framegen.zip.sha256`.

See [`train/README.md`](train/README.md) to retrain or customize `XDNA-VFI v1` from scratch on any CUDA GPU.

## Credits & Licenses

- Plugin, Vulkan implicit layer, Linux NPU daemon, **`XDNA-Omni v1` / `XDNA-TSR-1.5x` / `XDNA-VFI v1` architectures, training code, and bundled `.onnx` weights**: **MIT License** ([LICENSE](LICENSE)).
- DualPyr v4-Fast pipeline and 4-tap composite shader adapted from [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) (MIT License).
- Optional pretrained DualPyr v4-Fast v0.5.0 `.onnx` weights downloaded by the runtime installer are distributed by [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) under **CC BY-NC 4.0**.
- AMD XRT and Ryzen AI 1.9 runtime libraries are downloaded directly from AMD for personal use on AMD XDNA 2 hardware.
- Khronos Vulkan headers in `third_party/include/` are licensed under Apache-2.0 / MIT.
