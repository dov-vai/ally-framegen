# Ally FrameGen

AMD XDNA 2 NPU-powered **2× / 3× / 4× frame generation** Decky Loader plugin for Linux handhelds (tested on the **ROG Xbox Ally X / X20** running CachyOS Handheld Edition / Gamescope Game Mode).

Clean-room Linux port of [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) v0.5.0 (**DualPyr v4-Fast**): runs optical flow on the AMD XDNA 2 NPU instead of the iGPU, leaving the GPU free to render the game while a lightweight Vulkan compute shader composites interpolated frames directly into the game's swapchain.

## Highlights

- **Zero Steam launch options:** `libally_fg_vk.so` registers as a user-local Vulkan implicit layer, automatically detects Steam games (`SteamAppId` / `SteamGameId`), and passes through cleanly for Gamescope, Steam UI, desktop apps, media players, and games using `lsfg-vk`.
- **Live per-game controls in Decky QAM:** Toggle frame generation on/off, adjust multiplier (`2×` / `3×` / `4×`), switch `Async NPU Pipeline` (`Max FPS` vs `Low-latency sync`), toggle `HUD / Crosshair Lock`, or change `Force VSync (FIFO)` live mid-game without restarting.
- **No root or DKMS needed for the NPU:** Uses the upstream in-tree Linux `amdxdna` driver (`/dev/accel/accel0`), running `ally-fg-npud` as a user systemd service (`ally-fg-npud.service`) with 30 s idle NPU session unload to `D3hot`.
- **One-click runtime & model setup:** Downloads only the 7 required AMD XRT 2.26 + Ryzen AI 1.9 `.so` libraries (~873 MB total) and automatically patches `sdil87/ally-fg` v0.5.0's precompiled Windows DualPyr v4-Fast `.onnx` models for Linux XRT.
- **HDR10 & SDR support:** Precompiled SPIR-V compute shaders for both `RGBA8` (`UNORM`/`SRGB`) and `RGBA16F` (`A2B10G10R10` HDR10 / `R16G16B16A16_SFLOAT`) swapchains.

## Requirements

- **Hardware:** AMD Ryzen AI Z2 Extreme / Strix Point / Strix Halo with AMD XDNA 2 NPU (`/dev/accel/accel0`, PCI `1022:17f0`)
- **OS:** Linux kernel with in-tree `amdxdna` driver and NPU firmware (tested on CachyOS Handheld Edition / `linux-ogc` 7.3+)
- **UI:** [Decky Loader](https://decky.xyz/) in Steam Game Mode (Gamescope)
- **Games:** Vulkan or DirectX (via DXVK / vkd3d-proton)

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

## Architecture

```
Steam Game (Vulkan / DXVK / vkd3d-proton inside pressure-vessel)
  └─ libally_fg_vk.so  (zero-dep C++17 Vulkan implicit layer: libc + libm only)
       ├─ Downscales real frames to 384×256 RGB in shared memfd
       ├─ Unix socket IPC (~/.local/share/ally-fg/ally-fg.sock, pressure-vessel safe)
       └─ DualPyr 4-tap softmax compute shader (RGBA8 + RGBA16F SPIR-V)
            ▲
            │ 192×128 DualPyr Layer A/B flow + softmax logits (FP16)
            ▼
ally-fg-npud  (host systemd --user daemon, inherits PAM RLIMIT_MEMLOCK)
  └─ AMD XRT 2.26 + Ryzen AI 1.9 VitisAIExecutionProvider (/dev/accel/accel0)
       └─ DualPyr v4-Fast (v4_enc_ctx / v4_coarse_ctx / v4_ref4_ctx.onnx)
```

### Notable Linux porting fixes

- **Windows → Linux `.onnx` xclbin patch (`plugin/bin/patch_xclbin.py`):** Windows Ryzen AI 1.8.0.89 serialized each embedded `xclbin2` protobuf field inside `.xmodel` with one extra trailing `\x00` byte (`180,890` vs `axlf.m_header.m_length = 180,889`), causing Linux XRT to reject it with `xclbin: m_length does not match buffer size`. Stripping that single trailing NUL byte makes all three models load natively as `SUPPORTED_OPTIMAL`.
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

## Credits & Licenses

- Plugin, Vulkan implicit layer, and Linux NPU daemon: **MIT License** ([LICENSE](LICENSE)).
- DualPyr v4-Fast pipeline and 4-tap composite shader adapted from [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) (MIT License).
- Pretrained DualPyr v4-Fast v0.5.0 `.onnx` weights downloaded by the runtime installer are distributed by [`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) under **CC BY-NC 4.0**.
- AMD XRT and Ryzen AI 1.9 runtime libraries are downloaded directly from AMD for personal use on AMD XDNA 2 hardware.
- Khronos Vulkan headers in `third_party/include/` are licensed under Apache-2.0 / MIT.
