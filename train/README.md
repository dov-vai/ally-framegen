# XDNA-VFI — Custom AMD XDNA 2 Native Optical-Flow Frame Generation Model

Single-pass optical-flow & dual-layer frame-synthesis network architected specifically for AMD XDNA 2 (`6×8 AIE2P`, Ryzen AI Z2 Extreme / ROG Xbox Ally X).

## Verified X20 Silicon Performance (`POWER_MODE_DEFAULT`, unprivileged)
- **Model size:** `1,248,680` params (`1.24 MB` quantized INT8 ONNX)
- **Input:** 3 consecutive 16:9 frames `(img_m1, img_0, img_1)` at `512×288` (`INT8`, scale `1/128`)
- **Output:** `[1, 16, 144, 256]` (`INT8`, scale `1/128`, smooth sub-pixel companded flows)
  - Ch `0..3`: Layer A flow `[flA_0x, flA_0y, flA_1x, flA_1y]` (`±64 px @ 512×288 = ±240 px @ 1080p`, `0.13 px` finest step at 1080p)
  - Ch `4..7`: Layer B flow `[flB_0x, flB_0y, flB_1x, flB_1y]` (second occlusion/background layer)
  - Ch `8..11`: 4-way softmax blend logits (`×6`)
  - Ch `12..13`: Quadratic trajectory curvature `(ax, ay)` (`±32 px` for smooth 3×/4× curved motion)
  - Ch `14`: Learned static HUD / UI mask logit (`×6`)
  - Ch `15`: Per-pixel warp confidence / disocclusion logit (`×6`)
- **Compiled graph:** `1` single IPU subgraph (`metaDef=1`, `334/334` nodes on NPU, `0` CPU fallback, `0` CPU glue)
- **Latency:** **`6.62 ms` (`151.1 FPS`)** vs DualPyr v4-Fast's `13.36 ms` bench / `~24.2 ms` live in-game
- **Numerical parity:** **`0.0000 LSB` MAE (`corr = 1.000000`)** between PyTorch QAT, ORT-CPU, and live X20 NPU silicon

## Files
- [model.py](model.py) — `XDNAVFI` PyTorch architecture, power-of-two `XINT8` QAT layers, sub-pixel flow compander, and differentiable Vulkan-matching synthesizer
- [export_xdna.py](export_xdna.py) — Deterministic PyTorch → XDNA 2 `XINT8` QDQ ONNX exporter
- [pack_data.py](pack_data.py) — Multi-threaded dataset packer for `danjacobellis/vimeo90k_triplet` and `danjacobellis/vimeo1080p`
- [train.py](train.py) — 2-phase BF16 + Power-of-Two `XINT8` QAT training script (Charbonnier + Census + Laplacian + VGG16 + edge-aware flow TV + synthetic HUD supervision)
