#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace allyfg {

static constexpr uint32_t IPC_MAGIC   = 0x41464732u; // "AFG2"
static constexpr uint32_t IPC_VERSION = 2u;

// Model IDs (matches ModelCfg in config.hpp)
static constexpr uint32_t MODEL_XDNA_VFI = 0u;
static constexpr uint32_t MODEL_DUALPYR  = 1u;

// DualPyr v4-Fast geometry (3:2, 3 RGBA16F output planes)
static constexpr uint32_t DP_ENC_W   = 384u;
static constexpr uint32_t DP_ENC_H   = 256u;
static constexpr uint32_t DP_OUT_W   = 192u;
static constexpr uint32_t DP_OUT_H   = 128u;
static constexpr uint32_t DP_OUT_HW  = DP_OUT_W * DP_OUT_H; // 24,576
static constexpr uint32_t DP_PLANES  = 3u;                  // flowA, flowB, c_logits

// XDNA-VFI v1 geometry (native 16:9, 4 RGBA16F output planes)
static constexpr uint32_t XV_ENC_W   = 512u;
static constexpr uint32_t XV_ENC_H   = 288u;
static constexpr uint32_t XV_OUT_W   = 256u;
static constexpr uint32_t XV_OUT_H   = 144u;
static constexpr uint32_t XV_OUT_HW  = XV_OUT_W * XV_OUT_H; // 36,864
static constexpr uint32_t XV_PLANES  = 4u;                  // flowA, flowB, c_logits, aux(acc_x,acc_y,ui_prob,conf)

// Max buffer sizes shared across both models
static constexpr uint32_t MAX_ENC_W         = XV_ENC_W;
static constexpr uint32_t MAX_ENC_H         = XV_ENC_H;
static constexpr uint32_t MAX_IN_BYTES      = MAX_ENC_W * MAX_ENC_H * 4u;              // 589,824 bytes (RGBA8/BGRA8)
static constexpr uint32_t MAX_OUT_F16_COUNT = XV_PLANES * XV_OUT_HW * 4u;              // 589,824 u16 = 1,179,648 bytes
static constexpr uint32_t SHM_SLOTS         = 2u;

// Legacy aliases kept for compatibility
static constexpr uint32_t ENC_W  = DP_ENC_W;
static constexpr uint32_t ENC_H  = DP_ENC_H;
static constexpr uint32_t OUT_W  = DP_OUT_W;
static constexpr uint32_t OUT_H  = DP_OUT_H;
static constexpr uint32_t OUT_HW = DP_OUT_HW;

// ShmSlot::flags bits
static constexpr uint32_t FLAG_INPUT_BGRA  = 1u << 0;
static constexpr uint32_t FLAG_SKIP_STATIC = 1u << 1;

// IpcReq::op values
static constexpr uint32_t OP_PROCESS = 1u;
static constexpr uint32_t OP_RESET   = 2u;
static constexpr uint32_t OP_PING    = 3u;

struct ShmSlot {
    // Request (written by Vulkan layer before OP_PROCESS)
    uint64_t seq;
    uint64_t gen;
    uint32_t flags;
    uint32_t model_id; // MODEL_XDNA_VFI or MODEL_DUALPYR
    uint32_t in_w;     // 512 (XDNA-VFI) or 384 (DualPyr)
    uint32_t in_h;     // 288 (XDNA-VFI) or 256 (DualPyr)
    uint8_t  in_pixels[MAX_IN_BYTES];

    // Response (written by ally-fg-npud before sending IpcResp)
    uint64_t resp_seq;
    uint64_t pair_a;
    uint64_t pair_b;
    uint32_t ready;
    uint32_t scene_cut;
    uint32_t is_static;
    uint32_t status;       // 0 = OK, non-zero = error
    uint32_t out_model_id; // Actual model executed (may fall back to DualPyr if XDNA-VFI ONNX absent)
    uint32_t out_w;        // 256 (XDNA-VFI) or 192 (DualPyr)
    uint32_t out_h;        // 144 (XDNA-VFI) or 128 (DualPyr)
    uint32_t out_planes;   // 4 (XDNA-VFI) or 3 (DualPyr)
    float    mean_diff;
    float    npu_ms;
    float    cpu_glue_ms;
    float    _pad1;
    // Tightly packed planes of size (out_w * out_h * 4) uint16_t each:
    //   Plane 0: flowA    [a0x, a0y, a1x, a1y]
    //   Plane 1: flowB    [b0x, b0y, b1x, b1y]
    //   Plane 2: c_logits [l0a, l1a, l0b, l1b]
    //   Plane 3 (XDNA-VFI only): aux [acc_x, acc_y, ui_prob, conf]
    uint16_t out_pack_f16[MAX_OUT_F16_COUNT];
};

struct ShmRegion {
    uint32_t magic;
    uint32_t version;
    uint32_t num_slots;
    uint32_t client_pid;
    char     app_name[128];
    ShmSlot  slots[SHM_SLOTS];
};

struct IpcReq {
    uint32_t op;
    uint32_t slot;
    float    real_fps;
    float    out_fps;
    uint32_t mult;
    uint32_t active;
};

struct IpcResp {
    uint32_t status; // 0 = OK
    uint32_t slot;
};

inline std::string default_runtime_dir() {
    // Must live inside $HOME/.local/share/ally-fg so Steam pressure-vessel (srt-bwrap)
    // containers can reach the host daemon socket (srt-bwrap isolates /run/user/<uid>).
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::string(home) + "/.local/share/ally-fg";
    }
    if (const char* xdg = std::getenv("XDG_RUNTIME_DIR"); xdg && xdg[0] != '\0') {
        return std::string(xdg);
    }
    return "/tmp";
}

inline std::string default_socket_path() {
    if (const char* env = std::getenv("ALLY_FG_SOCKET"); env && env[0] != '\0') {
        return std::string(env);
    }
    return default_runtime_dir() + "/ally-fg.sock";
}

inline std::string default_stats_path() {
    return default_runtime_dir() + "/stats.json";
}

} // namespace allyfg
