# Ally FrameGen

AMD XDNA 2 NPU-powered **2× / 3× / 4× frame generation** Decky Loader plugin for Linux handhelds (tested on the **ROG Xbox Ally X / X20** running CachyOS Handheld Edition / Gamescope Game Mode).

Runs optical-flow frame generation on the dedicated AMD XDNA 2 NPU instead of the iGPU, leaving the Radeon 890M free to render the game while a lightweight Vulkan compute shader composites interpolated frames directly into the game's swapchain. Ships with our custom single-pass **`XDNA-VFI v1`** NPU model (MIT licensed, bundled in the plugin ZIP) alongside a clean-room Linux port of [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) v0.5.0 (**DualPyr v4-Fast**) for live mid-game A/B comparison.

## Highlights

- **Custom `XDNA-VFI v1` single-pass XDNA 2 model (default):** 1.25M-param, 1.24 MB pure power-of-two `XINT8` model (`512×288 → 256×144` native 16:9, 16 channels) with shared Siamese encoder, bidirectional global GMFlow cross-attention (`32×18` tokens), quadratic 3×/4× motion curvature, learned static HUD/UI mask, and smooth sub-pixel flow companding (`0.13 px` precision up to `±240 px` at 1080p). Compiles to **1 single IPU subgraph (334 nodes, 0 CPU fallback)** across all 8 AIE2P columns.
- **4-tap Joint Bilateral Edge-Aware Flow Upsampling:** Sharpens moving foreground silhouettes against full-resolution luminance edges in the Vulkan compute shader (toggleable live mid-game on both models).
- **Zero Steam launch options:** `libally_fg_vk.so` registers as a user-local Vulkan implicit layer, automatically detects Steam games (`SteamAppId` / `SteamGameId`), and passes through cleanly for Gamescope, Steam UI, desktop apps, media players, and games using `lsfg-vk`.
- **Live per-game controls in Decky QAM:** Toggle frame generation on/off, adjust multiplier (`2×` / `3×` / `4×`), switch `XDNA-VFI v1 Model` vs `DualPyr v4-Fast`, toggle `Edge-Aware Flow Upscale`, `Async NPU Pipeline`, `HUD / Crosshair Lock`, or `Force VSync (FIFO)` live mid-game with zero restart.
- **No root or DKMS needed for the NPU:** Uses the upstream in-tree Linux `amdxdna` driver (`/dev/accel/accel0`), running `ally-fg-npud` as a user systemd service (`ally-fg-npud.service`) with 30 s idle NPU session unload to `D3hot`.
- **One-click runtime & fallback setup:** Downloads only the 7 required AMD XRT 2.26 + Ryzen AI 1.9 `.so` libraries (~873 MB total) and optionally fetches & patches `sdil87/ally-fg` v0.5.0's `DualPyr v4-Fast` `.onnx` models.
- **HDR10 & SDR support:** Precompiled SPIR-V compute shaders for both `RGBA8` (`UNORM`/`SRGB`) and `RGBA16F` (`A2B10G10R10` HDR10 / `R16G16B16A16_SFLOAT`) swapchains.

## Live X20 Silicon Benchmarks

Measured on **ROG Xbox Ally X / X20** (Ryzen AI Z2 Extreme, `6×8` AIE2P, Linux `amdxdna` + Ryzen AI 1.9, unprivileged `POWER_MODE_DEFAULT`):

| Metric | `DualPyr v4-Fast` (`sdil87`) | **`XDNA-VFI v1` (ours)** | Delta |
|---|---:|---:|---:|
| **Flow output resolution** | `192×128` (3:2, 12ch) | **`256×144` (16:9, 16ch)** | **+78% pixels** |
| **Model compute** | `2.79 GOPS` (3 sessions) | **`8.60 GOPS` (1 IPU subgraph)** | **3.08× compute** |
| **`--bench` NPU / total** | `12.51 ms` / `14.17 ms` (`70.6 FPS`) | **`5.89 ms` / `6.62 ms` (`151.1 FPS`)** | **2.14× faster** |
| **Live in-game NPU (17 W APU)** | `21.9 – 24.6 ms` (+`2.3 ms` CPU) | **`9.1 – 9.9 ms` (+`1.3 ms` CPU)** | **~2.4× faster** |
| **Effective NPU throughput** | `121 GOPS/s` in-game (`223` bench) | **`~890 GOPS/s` in-game (`1,476` bench)** | **~7.3× higher** |
| **NPU power draw (in-game)** | `~202 mW` (`4%` col util) | **`330 – 345 mW`** (`8/8` cols @ `24%` @ 28 FPS) | **~0.34 W** (2% of APU) |

Validation accuracy of the bundled pure `INT8` `xdna_vfi_v1_int8.onnx` (trained 65 FP BF16 + 15 XINT8 QAT + 8 frozen-scale QAT polish epochs on Vimeo-90K + 1080p 7-frame sequences + synthetic HUD overlays; full reproducible training code in [`train/`](train/README.md)):
- **Vimeo-90K (2×):** `34.77 dB` PSNR / `0.9635` SSIM (`-0.31 dB` vs FP32)
- **1080p 7-frame (2×/3×/4×):** `31.07 dB` PSNR / `0.9016` SSIM (`-0.12 dB` vs FP32)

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
3. Flip **Frame Generation** on and pick **2×**, **3×**, or **4×**.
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
       ├─ Downscales real frames to 512×288 (XDNA-VFI) or 384×256 (DualPyr) in shared memfd
       ├─ Unix socket IPC (~/.local/share/ally-fg/ally-fg.sock, pressure-vessel safe)
       └─ Unified 4-tap softmax + quadratic warp + joint-bilateral shader (RGBA8 & RGBA16F SPIR-V)
            ▲
            │ 256×144 4-plane FP16 flow/logits/accel/HUD (XDNA-VFI) or 192×128 3-plane (DualPyr)
            ▼
ally-fg-npud  (host systemd --user daemon, inherits PAM RLIMIT_MEMLOCK)
  └─ AMD XRT 2.26 + Ryzen AI 1.9 VitisAIExecutionProvider (/dev/accel/accel0)
       ├─ XDNA-VFI v1 (xdna_vfi_v1_int8.onnx — 1 IPU subgraph, VAIP opt_level=2, cached)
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

- Plugin, Vulkan implicit layer, Linux NPU daemon, **`XDNA-VFI v1` architecture, training code, and bundled `xdna_vfi_v1_int8.onnx` weights**: **MIT License** ([LICENSE](LICENSE)).
- DualPyr v4-Fast pipeline and 4-tap composite shader adapted from [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) (MIT License).
- Optional pretrained DualPyr v4-Fast v0.5.0 `.onnx` weights downloaded by the runtime installer are distributed by [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) under **CC BY-NC 4.0**.
- AMD XRT and Ryzen AI 1.9 runtime libraries are downloaded directly from AMD for personal use on AMD XDNA 2 hardware.
- Khronos Vulkan headers in `third_party/include/` are licensed under Apache-2.0 / MIT.
