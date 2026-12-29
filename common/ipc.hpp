#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace allyfg {

static constexpr uint32_t IPC_MAGIC   = 0x41464731u; // "AFG1"
static constexpr uint32_t IPC_VERSION = 1u;

static constexpr uint32_t ENC_W  = 384u;
static constexpr uint32_t ENC_H  = 256u;
static constexpr uint32_t OUT_W  = 192u;
static constexpr uint32_t OUT_H  = 128u;
static constexpr uint32_t OUT_HW = OUT_W * OUT_H; // 24,576

static constexpr uint32_t IN_BYTES      = ENC_W * ENC_H * 4u;       // 393,216 bytes (RGBA8/BGRA8)
static constexpr uint32_t OUT_F16_COUNT = 3u * OUT_HW * 4u;         // 294,912 u16 = 589,824 bytes
static constexpr uint32_t SHM_SLOTS     = 2u;

// ShmSlot::flags bits
static constexpr uint32_t FLAG_INPUT_BGRA       = 1u << 0;
static constexpr uint32_t FLAG_SKIP_STATIC      = 1u << 1;

// IpcReq::op values
static constexpr uint32_t OP_PROCESS = 1u;
static constexpr uint32_t OP_RESET   = 2u;
static constexpr uint32_t OP_PING    = 3u;

struct ShmSlot {
    // Request (written by Vulkan layer before OP_PROCESS)
    uint64_t seq;
    uint64_t gen;
    uint32_t flags;
    uint32_t _pad0;
    uint8_t  in_pixels[IN_BYTES];

    // Response (written by ally-fg-npud before sending IpcResp)
    uint64_t resp_seq;
    uint64_t pair_a;
    uint64_t pair_b;
    uint32_t ready;
    uint32_t scene_cut;
    uint32_t is_static;
    uint32_t status; // 0 = OK, non-zero = error
    float    mean_diff;
    float    npu_ms;
    float    cpu_glue_ms;
    float    _pad1;
    uint16_t out_pack_f16[OUT_F16_COUNT]; // [flowA(RGBA16F), flowB(RGBA16F), c_logits(RGBA16F)]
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
