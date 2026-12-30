// libally_fg_vk.so — Zero-dependency Vulkan implicit layer for Ally FrameGen (AMD XDNA 2 NPU)
// Clean-room C++17 implementation (MIT License)

#define VK_NO_PROTOTYPES
#include "../third_party/include/vulkan/vk_layer.h"
#include "../third_party/include/vulkan/vulkan.h"

#include "../common/config.hpp"
#include "../common/ipc.hpp"
#include "dualpyr_4tap_spv.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <poll.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#ifndef VK_LAYER_EXPORT
#define VK_LAYER_EXPORT __attribute__((visibility("default")))
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct ProcessIdentity {
    std::string display_name;            // shown in Decky telemetry
    std::vector<std::string> match_keys; // SteamAppId, SteamGameId, shortcut appid, exe name
    bool should_hook = false;            // true only for Steam games / opted-in apps / ALLY_FG=1
};

bool is_blocked_helper_exe(const std::string& lower_name) {
    static const char* const kBlocked[] = {
        "gamescope", "steam", "steamwebhelper", "steam-runtime", "fossilize_replay",
        "kwin_wayland", "kwin_x11", "plasmashell", "xwayland", "pipewire", "mangoapp",
        "vulkaninfo", "plex", "plezy", "moonlight", "mpv", "firefox", "chromium", "chrome",
        "steam.exe", "explorer.exe", "tabtip.exe", "xalia.exe", "services.exe", "winedevice.exe",
        "plugplay.exe", "svchost.exe", "rpcss.exe", "conhost.exe", "start.exe",
        "rundll32.exe", "msiexec.exe", "wineboot.exe", "wineserver", "proton",
        "crashhandler.exe", "unitycrashhandler64.exe", "unitycrashhandler32.exe",
        "unrealcefsubprocess.exe", "epicwebhelper.exe", "eadesktop.exe", "eabackgroundservice.exe",
        "ubisoftconnect.exe", "upc.exe", "battle.net.exe", "launcher.exe", "socialclubhelper.exe",
    };
    for (const char* b : kBlocked) {
        if (lower_name == b) return true;
    }
    if (lower_name.find("crashhandler") != std::string::npos) return true;
    if (lower_name.find("cefsubprocess") != std::string::npos) return true;
    if (lower_name.find("webhelper") != std::string::npos) return true;
    return false;
}

ProcessIdentity identify_process() {
    ProcessIdentity id;

    char buf[512] = {};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    std::string exe = (n > 0) ? std::string(buf, static_cast<size_t>(n)) : "unknown";
    auto slash = exe.rfind('/');
    if (slash != std::string::npos) exe = exe.substr(slash + 1);
    std::string wine_exe;

    // Extract .exe name from /proc/self/cmdline or /proc/self/maps under Wine/Proton
    std::ifstream cf("/proc/self/cmdline", std::ios::binary);
    if (cf.is_open()) {
        std::string arg0;
        std::getline(cf, arg0, '\0');
        auto pos = arg0.find_last_of("/\\");
        std::string base = (pos != std::string::npos) ? arg0.substr(pos + 1) : arg0;
        if (base.size() > 4 && allyfg::lower_str(base.substr(base.size() - 4)) == ".exe") {
            wine_exe = base;
        }
    }
    if (wine_exe.empty() && (allyfg::lower_str(exe).find("wine") != std::string::npos ||
                             allyfg::lower_str(exe).find("proton") != std::string::npos)) {
        std::ifstream mf("/proc/self/maps");
        std::string line;
        while (mf.is_open() && std::getline(mf, line)) {
            if (line.size() > 4 && allyfg::lower_str(line.substr(line.size() - 4)) == ".exe") {
                auto pos = line.find_last_of("/\\");
                if (pos != std::string::npos) {
                    std::string base = line.substr(pos + 1);
                    if (!is_blocked_helper_exe(allyfg::lower_str(base))) {
                        wine_exe = base;
                        break;
                    }
                }
            }
        }
    }

    id.display_name = !wine_exe.empty() ? wine_exe : exe;
    const std::string lower_name = allyfg::lower_str(id.display_name);

    // Collect match keys: SteamAppId, SteamGameId, shortcut 32-bit appid, and exe name
    std::string steam_app_id;
    if (const char* s = std::getenv("SteamAppId"); s && s[0] != '\0' && std::string(s) != "0") {
        steam_app_id = s;
        id.match_keys.push_back(steam_app_id);
    } else if (const char* s2 = std::getenv("STEAM_COMPAT_APP_ID"); s2 && s2[0] != '\0' && std::string(s2) != "0") {
        steam_app_id = s2;
        id.match_keys.push_back(steam_app_id);
    }
    std::string steam_game_id;
    if (const char* sg = std::getenv("SteamGameId"); sg && sg[0] != '\0' && std::string(sg) != "0") {
        steam_game_id = sg;
        id.match_keys.push_back(steam_game_id);
        // Non-Steam shortcuts encode Decky's 32-bit appid in upper 32 bits of SteamGameId
        uint64_t gid = std::strtoull(sg, nullptr, 10);
        if (gid > 0xFFFFFFFFULL) {
            uint32_t shortcut_id = static_cast<uint32_t>(gid >> 32);
            if (shortcut_id != 0) id.match_keys.push_back(std::to_string(shortcut_id));
        }
    }
    id.match_keys.push_back(id.display_name);

    // Hard opt-outs: explicit disable or active LSFG-VK env
    if (const char* dis = std::getenv("DISABLE_ALLY_FG"); dis && std::string(dis) == "1") {
        id.should_hook = false;
        return id;
    }
    if (std::getenv("LSFGVK_ENV") != nullptr || std::getenv("LSFGVK_PROFILE") != nullptr) {
        id.should_hook = false;
        return id;
    }

    // Explicit ALLY_FG=1 always hooks (for desktop tests like vkcube or standalone emulators)
    if (const char* en = std::getenv("ALLY_FG"); en && std::string(en) == "1") {
        id.should_hook = true;
        return id;
    }

    // Skip system compositors, Steam UI, Wine helper processes, and media apps unless explicitly profiled
    if (is_blocked_helper_exe(lower_name)) {
        id.should_hook = allyfg::has_explicit_app_profile(id.match_keys);
        return id;
    }

    // Auto-arm for any Steam game or Steam shortcut (zero overhead while disabled; allows live Decky toggle!)
    if (!steam_app_id.empty() || !steam_game_id.empty()) {
        id.should_hook = true;
        return id;
    }

    // Non-Steam standalone apps only hook if explicitly listed in config.ini
    id.should_hook = allyfg::has_explicit_app_profile(id.match_keys);
    return id;
}

bool is_srgb_format(VkFormat fmt) {
    return fmt == VK_FORMAT_B8G8R8A8_SRGB
        || fmt == VK_FORMAT_R8G8B8A8_SRGB
        || fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

bool is_wide_or_hdr_format(VkFormat fmt) {
    return fmt == VK_FORMAT_R16G16B16A16_SFLOAT
        || fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32
        || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32
        || fmt == VK_FORMAT_R16G16B16A16_UNORM;
}

// =========================================================================
// IPC Client to host ally-fg-npud (Unix socket + memfd SCM_RIGHTS)
// =========================================================================
class NpuIpcClient {
public:
    explicit NpuIpcClient(std::string app_name) : app_name_(std::move(app_name)) {}
    ~NpuIpcClient() { disconnect(); }

    bool ensure_connected() {
        if (sock_fd_ >= 0 && shm_) return true;
        auto now = Clock::now();
        if (has_tried_ && std::chrono::duration_cast<std::chrono::milliseconds>(now - last_try_).count() < 5000) {
            return false;
        }
        has_tried_ = true;
        last_try_ = now;

        int sfd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (sfd < 0) return false;
        std::string spath = allyfg::default_socket_path();
        struct sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, spath.c_str(), sizeof(addr.sun_path) - 1);
        if (connect(sfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            bool connected = false;
            if (errno == EINPROGRESS || errno == EAGAIN) {
                struct pollfd pfd{sfd, POLLOUT, 0};
                if (poll(&pfd, 1, 150) > 0 && (pfd.revents & POLLOUT)) {
                    int so_err = 0;
                    socklen_t slen = sizeof(so_err);
                    if (getsockopt(sfd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
                        connected = true;
                    }
                }
            }
            if (!connected) {
                if (!logged_conn_err_) {
                    logged_conn_err_ = true;
                    std::fprintf(stderr, "[ally-fg-vk] Cannot connect to %s (daemon offline/busy)\n", spath.c_str());
                }
                close(sfd);
                return false;
            }
        }
        // Switch back to blocking mode with short timeouts handled via poll()
        int fl = fcntl(sfd, F_GETFL, 0);
        if (fl >= 0) fcntl(sfd, F_SETFL, fl & ~O_NONBLOCK);
        logged_conn_err_ = false;

        int mfd = memfd_create("ally-fg-shm", MFD_CLOEXEC);
        if (mfd < 0) { close(sfd); return false; }
        if (ftruncate(mfd, static_cast<off_t>(sizeof(allyfg::ShmRegion))) != 0) {
            close(mfd); close(sfd); return false;
        }
        void* ptr = mmap(nullptr, sizeof(allyfg::ShmRegion), PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
        if (ptr == MAP_FAILED) {
            close(mfd); close(sfd); return false;
        }
        auto* reg = static_cast<allyfg::ShmRegion*>(ptr);
        std::memset(reg, 0, sizeof(*reg));
        reg->magic = allyfg::IPC_MAGIC;
        reg->version = allyfg::IPC_VERSION;
        reg->num_slots = allyfg::SHM_SLOTS;
        reg->client_pid = static_cast<uint32_t>(getpid());
        std::strncpy(reg->app_name, app_name_.c_str(), sizeof(reg->app_name) - 1);

        // Send 'H' + memfd via SCM_RIGHTS
        char hello = 'H';
        struct iovec iov{};
        iov.iov_base = &hello;
        iov.iov_len = 1;
        alignas(struct cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
        struct msghdr msg{};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        struct cmsghdr* c = CMSG_FIRSTHDR(&msg);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(c), &mfd, sizeof(int));

        if (sendmsg(sfd, &msg, MSG_NOSIGNAL) <= 0) {
            close(sfd);
            munmap(ptr, sizeof(allyfg::ShmRegion));
            close(mfd);
            return false;
        }

        char ack = 0;
        if (!recv_exact_timeout(sfd, &ack, 1, 300) || ack != 'K') {
            close(sfd);
            munmap(ptr, sizeof(allyfg::ShmRegion));
            close(mfd);
            return false;
        }

        sock_fd_ = sfd;
        shm_fd_ = mfd;
        shm_ = reg;
        in_flight_ = false;
        std::fprintf(stderr, "[ally-fg-vk] Connected to ally-fg-npud (%s) for '%s'\n", spath.c_str(), app_name_.c_str());
        return true;
    }

    void disconnect() {
        in_flight_ = false;
        if (shm_ && shm_ != MAP_FAILED) munmap(shm_, sizeof(allyfg::ShmRegion));
        shm_ = nullptr;
        if (shm_fd_ >= 0) close(shm_fd_);
        shm_fd_ = -1;
        if (sock_fd_ >= 0) close(sock_fd_);
        sock_fd_ = -1;
    }

    allyfg::ShmRegion* shm() { return shm_; }
    bool has_in_flight() const { return in_flight_; }
    uint32_t in_flight_slot() const { return in_flight_slot_; }

    bool send_req(const allyfg::IpcReq& req) {
        if (sock_fd_ < 0) return false;
        const auto* p = reinterpret_cast<const uint8_t*>(&req);
        size_t sent = 0;
        while (sent < sizeof(req)) {
            ssize_t r = send(sock_fd_, p + sent, sizeof(req) - sent, MSG_NOSIGNAL);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                disconnect();
                return false;
            }
            sent += static_cast<size_t>(r);
        }
        if (req.op == allyfg::OP_PROCESS) {
            in_flight_ = true;
            in_flight_slot_ = req.slot;
        }
        return true;
    }

    bool wait_resp(allyfg::IpcResp& resp, int timeout_ms = 350) {
        if (sock_fd_ < 0) return false;
        if (!recv_exact_timeout(sock_fd_, &resp, sizeof(resp), timeout_ms)) {
            std::fprintf(stderr, "[ally-fg-vk] NPU daemon response timeout/error; disconnecting\n");
            disconnect();
            return false;
        }
        in_flight_ = false;
        return resp.status == 0;
    }

    bool send_reset(float real_fps, float out_fps, uint32_t mult, bool active) {
        if (sock_fd_ < 0) return false;
        if (in_flight_) {
            allyfg::IpcResp dummy{};
            if (!wait_resp(dummy, 350)) return false;
        }
        allyfg::IpcReq req{allyfg::OP_RESET, 0, real_fps, out_fps, mult, active ? 1u : 0u};
        if (!send_req(req)) return false;
        allyfg::IpcResp resp{};
        return wait_resp(resp, 350);
    }

private:
    static bool recv_exact_timeout(int fd, void* dst, size_t n, int timeout_ms) {
        auto* p = static_cast<uint8_t*>(dst);
        size_t got = 0;
        auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        while (got < n) {
            auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            if (rem <= 0) return false;
            struct pollfd pfd{fd, POLLIN, 0};
            int pr = poll(&pfd, 1, static_cast<int>(rem));
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) return false;
            ssize_t r = recv(fd, p + got, n - got, 0);
            if (r == 0) return false;
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            got += static_cast<size_t>(r);
        }
        return true;
    }

    std::string app_name_;
    int sock_fd_ = -1;
    int shm_fd_ = -1;
    allyfg::ShmRegion* shm_ = nullptr;
    bool in_flight_ = false;
    uint32_t in_flight_slot_ = 0;
    bool has_tried_ = false;
    bool logged_conn_err_ = false;
    Clock::time_point last_try_{};
};

// =========================================================================
// Vulkan Dispatch Tables
// =========================================================================
struct InstanceData {
    VkInstance instance = VK_NULL_HANDLE;
    bool active = false;
    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR GetPhysicalDeviceSurfaceCapabilitiesKHR = nullptr;
};

struct DeviceData {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physdev = VK_NULL_HANDLE;
    bool active = false;
    InstanceData* inst = nullptr;
    PFN_vkGetDeviceProcAddr nextGDPA = nullptr;
    PFN_vkSetDeviceLoaderData setLoaderData = nullptr;

    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2 GetDeviceQueue2 = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR = nullptr;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR = nullptr;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR = nullptr;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR = nullptr;

    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkCreateSampler CreateSampler = nullptr;
    PFN_vkDestroySampler DestroySampler = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdBlitImage CmdBlitImage = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkResetFences ResetFences = nullptr;

    VkPhysicalDeviceMemoryProperties memProps{};

    uint32_t find_mem_type(uint32_t type_bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & req) == req) {
                return i;
            }
        }
        return UINT32_MAX;
    }
};

struct GpuImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;

    bool create(DeviceData& d, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
        width = w; height = h; format = fmt;
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = {w, h, 1};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (d.CreateImage(d.device, &ici, nullptr, &image) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        d.GetImageMemoryRequirements(d.device, image, &mr);
        uint32_t mt = d.find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) return false;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (d.AllocateMemory(d.device, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        if (d.BindImageMemory(d.device, image, mem, 0) != VK_SUCCESS) return false;

        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (d.CreateImageView(d.device, &vci, nullptr, &view) != VK_SUCCESS) return false;
        return true;
    }

    void destroy(DeviceData& d) {
        if (view) d.DestroyImageView(d.device, view, nullptr);
        if (image) d.DestroyImage(d.device, image, nullptr);
        if (mem) d.FreeMemory(d.device, mem, nullptr);
        view = VK_NULL_HANDLE; image = VK_NULL_HANDLE; mem = VK_NULL_HANDLE;
    }
};

struct HostBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;

    bool create(DeviceData& d, VkDeviceSize sz, VkBufferUsageFlags usage, bool prefer_cached) {
        size = sz;
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sz;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (d.CreateBuffer(d.device, &bci, nullptr, &buf) != VK_SUCCESS) return false;

        VkMemoryRequirements mr{};
        d.GetBufferMemoryRequirements(d.device, buf, &mr);
        uint32_t mt = UINT32_MAX;
        if (prefer_cached) {
            mt = d.find_mem_type(mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        }
        if (mt == UINT32_MAX) {
            mt = d.find_mem_type(mr.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
        if (mt == UINT32_MAX) return false;

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        if (d.AllocateMemory(d.device, &mai, nullptr, &mem) != VK_SUCCESS) return false;
        if (d.BindBufferMemory(d.device, buf, mem, 0) != VK_SUCCESS) return false;
        if (d.MapMemory(d.device, mem, 0, sz, 0, &mapped) != VK_SUCCESS) return false;
        return true;
    }

    void destroy(DeviceData& d) {
        if (mapped && mem) d.UnmapMemory(d.device, mem);
        if (buf) d.DestroyBuffer(d.device, buf, nullptr);
        if (mem) d.FreeMemory(d.device, mem, nullptr);
        mapped = nullptr; buf = VK_NULL_HANDLE; mem = VK_NULL_HANDLE;
    }
};

VkImageMemoryBarrier mk_barrier(VkImage img, VkAccessFlags srcA, VkAccessFlags dstA,
                                VkImageLayout oldL, VkImageLayout newL) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = srcA;
    b.dstAccessMask = dstA;
    b.oldLayout = oldL;
    b.newLayout = newL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return b;
}

struct PushConstants {
    float res_x;
    float res_y;
    float alpha;
    uint32_t flags;
};

// =========================================================================
// Swapchain FrameGen Context
// =========================================================================
static std::atomic<uint64_t> g_swapchain_gen_counter{1};

struct SwapchainState {
    std::mutex mu;
    DeviceData* dev = nullptr;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    std::vector<VkImage> sc_images;
    VkFormat sc_format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    bool usable = false;

    uint64_t gen_id = 0;
    bool gpu_init_attempted = false;
    bool gpu_ready = false;
    uint32_t queue_family = 0;

    // 3-frame ring for full-res & downscaled frames (both XDNA-VFI 512x288 and DualPyr 384x256 for zero-stall live switching)
    std::array<GpuImage, 3> src_imgs;
    std::array<GpuImage, 3> down_imgs_xv; // 512x288
    std::array<GpuImage, 3> down_imgs_dp; // 384x256
    GpuImage out_img;
    // XDNA-VFI v1 flow/aux textures (256x144, 4 planes)
    GpuImage flow_a_xv, flow_b_xv, c_logits_xv, aux_xv;
    // DualPyr v4-Fast flow textures (192x128, 3 planes)
    GpuImage flow_a_dp, flow_b_dp, c_logits_dp;
    HostBuffer down_stage;
    HostBuffer flow_stage;

    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkShaderModule shader_mod = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_capture = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, 3> cmd_interp{}; // up to 4x -> 3 interpolated frames
    VkCommandBuffer cmd_real = VK_NULL_HANDLE;

    VkFence fence_capture = VK_NULL_HANDLE;
    VkFence fence_present = VK_NULL_HANDLE;
    bool present_fence_submitted = false;

    std::array<VkSemaphore, 3> sem_acquire{};
    std::array<VkSemaphore, 3> sem_chain{};
    static constexpr size_t PSEM_RING = 16;
    std::array<VkSemaphore, PSEM_RING> sem_present{};
    size_t psem_cursor = 0;

    std::unique_ptr<NpuIpcClient> ipc;
    allyfg::ConfigWatcher cfg_watch;
    bool prev_enabled = true;
    bool prev_async = true;
    allyfg::ModelCfg prev_model = allyfg::ModelCfg::XdnaVfi;

    uint64_t frame_seq = 0;
    // Cached ring index of last NPU submission (for async pipelining)
    bool has_prev_frame = false;
    uint64_t last_presented_count = 0;

    // FPS tracking
    Clock::time_point fps_t0 = Clock::now();
    uint32_t fps_real_cnt = 0;
    uint32_t fps_out_cnt = 0;
    float est_real_fps = 0.0f;
    float est_out_fps = 0.0f;

    SwapchainState(DeviceData* d, VkSwapchainKHR sc, VkFormat fmt, VkExtent2D ext,
                   std::vector<VkImage> imgs, const ProcessIdentity& proc)
        : dev(d), swapchain(sc), sc_images(std::move(imgs)), sc_format(fmt), extent(ext),
          gen_id(g_swapchain_gen_counter.fetch_add(1)),
          ipc(std::make_unique<NpuIpcClient>(proc.display_name)),
          cfg_watch(proc.match_keys) {
        usable = (extent.width >= allyfg::MAX_ENC_W && extent.height >= allyfg::MAX_ENC_H && sc_images.size() >= 2);
        prev_enabled = cfg_watch.get().enabled;
        prev_async = cfg_watch.get().async_npu;
        prev_model = cfg_watch.get().model;
    }

    ~SwapchainState() { destroy_gpu(); }

    bool init_gpu(uint32_t qf) {
        if (gpu_init_attempted) return gpu_ready;
        gpu_init_attempted = true;
        queue_family = qf;

        auto& d = *dev;
        const bool srgb = is_srgb_format(sc_format);
        const bool wide = is_wide_or_hdr_format(sc_format);
        const bool use_fp16 = srgb || wide;
        const VkFormat work_fmt = use_fp16 ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        const VkFormat down_fmt = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;

        for (int i = 0; i < 3; ++i) {
            if (!src_imgs[i].create(d, extent.width, extent.height, work_fmt,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
                return false;
            if (!down_imgs_xv[i].create(d, allyfg::XV_ENC_W, allyfg::XV_ENC_H, down_fmt,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
                return false;
            if (!down_imgs_dp[i].create(d, allyfg::DP_ENC_W, allyfg::DP_ENC_H, down_fmt,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
                return false;
        }
        if (!out_img.create(d, extent.width, extent.height, work_fmt,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return false;
        if (!flow_a_xv.create(d, allyfg::XV_OUT_W, allyfg::XV_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;
        if (!flow_b_xv.create(d, allyfg::XV_OUT_W, allyfg::XV_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;
        if (!c_logits_xv.create(d, allyfg::XV_OUT_W, allyfg::XV_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;
        if (!aux_xv.create(d, allyfg::XV_OUT_W, allyfg::XV_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;
        if (!flow_a_dp.create(d, allyfg::DP_OUT_W, allyfg::DP_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;
        if (!flow_b_dp.create(d, allyfg::DP_OUT_W, allyfg::DP_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;
        if (!c_logits_dp.create(d, allyfg::DP_OUT_W, allyfg::DP_OUT_H, VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
            return false;

        if (!down_stage.create(d, allyfg::MAX_IN_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true))
            return false;
        if (!flow_stage.create(d, allyfg::MAX_OUT_F16_COUNT * sizeof(uint16_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, false))
            return false;

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (d.CreateSampler(d.device, &sci, nullptr, &linear_sampler) != VK_SUCCESS) return false;

        VkDescriptorSetLayoutBinding bindings[9] = {};
        for (uint32_t i = 0; i < 9; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = (i == 7) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 9;
        dslci.pBindings = bindings;
        if (d.CreateDescriptorSetLayout(d.device, &dslci, nullptr, &desc_layout) != VK_SUCCESS) return false;

        VkDescriptorPoolSize psizes[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = psizes;
        if (d.CreateDescriptorPool(d.device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) return false;

        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &desc_layout;
        if (d.AllocateDescriptorSets(d.device, &dsai, &desc_set) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConstants);

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &desc_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (d.CreatePipelineLayout(d.device, &plci, nullptr, &pipe_layout) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        if (use_fp16) {
            smci.codeSize = sizeof(allyfg::kDualpyrRgba16fSpv);
            smci.pCode = allyfg::kDualpyrRgba16fSpv;
        } else {
            smci.codeSize = sizeof(allyfg::kDualpyrRgba8Spv);
            smci.pCode = allyfg::kDualpyrRgba8Spv;
        }
        if (d.CreateShaderModule(d.device, &smci, nullptr, &shader_mod) != VK_SUCCESS) return false;

        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = shader_mod;
        cpci.stage.pName = "main";
        cpci.layout = pipe_layout;
        if (d.CreateComputePipelines(d.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) != VK_SUCCESS) return false;

        VkCommandPoolCreateInfo cmdpci{};
        cmdpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cmdpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cmdpci.queueFamilyIndex = queue_family;
        if (d.CreateCommandPool(d.device, &cmdpci, nullptr, &cmd_pool) != VK_SUCCESS) return false;

        VkCommandBuffer cbs[5] = {};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 5;
        if (d.AllocateCommandBuffers(d.device, &cbai, cbs) != VK_SUCCESS) return false;
        for (VkCommandBuffer cb : cbs) {
            if (d.setLoaderData) d.setLoaderData(d.device, cb);
        }
        cmd_capture = cbs[0];
        cmd_interp[0] = cbs[1];
        cmd_interp[1] = cbs[2];
        cmd_interp[2] = cbs[3];
        cmd_real = cbs[4];

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (d.CreateFence(d.device, &fci, nullptr, &fence_capture) != VK_SUCCESS) return false;
        if (d.CreateFence(d.device, &fci, nullptr, &fence_present) != VK_SUCCESS) return false;

        VkSemaphoreCreateInfo semci{};
        semci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (auto& s : sem_acquire) if (d.CreateSemaphore(d.device, &semci, nullptr, &s) != VK_SUCCESS) return false;
        for (auto& s : sem_chain)   if (d.CreateSemaphore(d.device, &semci, nullptr, &s) != VK_SUCCESS) return false;
        for (auto& s : sem_present) if (d.CreateSemaphore(d.device, &semci, nullptr, &s) != VK_SUCCESS) return false;

        gpu_ready = true;
        std::fprintf(stderr, "[ally-fg-vk] Swapchain %ux%u fmt=%d (%s) sc_imgs=%zu ready\n",
                     extent.width, extent.height, static_cast<int>(sc_format),
                     use_fp16 ? "RGBA16F" : "RGBA8", sc_images.size());
        return true;
    }

    void destroy_gpu() {
        if (!dev || !gpu_init_attempted) return;
        auto& d = *dev;
        if (d.DeviceWaitIdle) d.DeviceWaitIdle(d.device);

        for (auto& s : sem_present) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        for (auto& s : sem_chain)   if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        for (auto& s : sem_acquire) if (s) { d.DestroySemaphore(d.device, s, nullptr); s = VK_NULL_HANDLE; }
        if (fence_present) { d.DestroyFence(d.device, fence_present, nullptr); fence_present = VK_NULL_HANDLE; }
        if (fence_capture) { d.DestroyFence(d.device, fence_capture, nullptr); fence_capture = VK_NULL_HANDLE; }
        if (cmd_pool)      { d.DestroyCommandPool(d.device, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
        if (pipeline)      { d.DestroyPipeline(d.device, pipeline, nullptr); pipeline = VK_NULL_HANDLE; }
        if (shader_mod)    { d.DestroyShaderModule(d.device, shader_mod, nullptr); shader_mod = VK_NULL_HANDLE; }
        if (pipe_layout)   { d.DestroyPipelineLayout(d.device, pipe_layout, nullptr); pipe_layout = VK_NULL_HANDLE; }
        if (desc_pool)     { d.DestroyDescriptorPool(d.device, desc_pool, nullptr); desc_pool = VK_NULL_HANDLE; }
        if (desc_layout)   { d.DestroyDescriptorSetLayout(d.device, desc_layout, nullptr); desc_layout = VK_NULL_HANDLE; }
        if (linear_sampler){ d.DestroySampler(d.device, linear_sampler, nullptr); linear_sampler = VK_NULL_HANDLE; }

        flow_stage.destroy(d);
        down_stage.destroy(d);
        c_logits_dp.destroy(d);
        flow_b_dp.destroy(d);
        flow_a_dp.destroy(d);
        aux_xv.destroy(d);
        c_logits_xv.destroy(d);
        flow_b_xv.destroy(d);
        flow_a_xv.destroy(d);
        out_img.destroy(d);
        for (auto& img : down_imgs_dp) img.destroy(d);
        for (auto& img : down_imgs_xv) img.destroy(d);
        for (auto& img : src_imgs)  img.destroy(d);

        gpu_ready = false;
        gpu_init_attempted = false;
        if (ipc) ipc->disconnect();
    }

    VkSemaphore next_present_sem() {
        VkSemaphore s = sem_present[psem_cursor];
        psem_cursor = (psem_cursor + 1) % PSEM_RING;
        return s;
    }

    void update_descriptors(size_t slot_a, size_t slot_b, bool is_xdna, bool down_was_xv) {
        auto& d = *dev;
        auto& down_ring = down_was_xv ? down_imgs_xv : down_imgs_dp;
        VkDescriptorImageInfo imgs[9] = {};
        imgs[0] = {linear_sampler, src_imgs[slot_a].view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[1] = {linear_sampler, src_imgs[slot_b].view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[2] = {linear_sampler, is_xdna ? flow_a_xv.view   : flow_a_dp.view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[3] = {linear_sampler, is_xdna ? flow_b_xv.view   : flow_b_dp.view,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[4] = {linear_sampler, is_xdna ? c_logits_xv.view : c_logits_dp.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[5] = {linear_sampler, down_ring[slot_b].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[6] = {linear_sampler, down_ring[slot_a].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        imgs[7] = {VK_NULL_HANDLE, out_img.view,           VK_IMAGE_LAYOUT_GENERAL};
        imgs[8] = {linear_sampler, is_xdna ? aux_xv.view      : c_logits_dp.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

        VkWriteDescriptorSet writes[9] = {};
        for (uint32_t i = 0; i < 9; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i == 7) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[i].pImageInfo = &imgs[i];
        }
        d.UpdateDescriptorSets(d.device, 9, writes, 0, nullptr);
    }

    VkResult present(VkQueue queue, uint32_t qf, const VkPresentInfoKHR* orig_info, uint32_t image_idx) {
        std::lock_guard<std::mutex> slk(mu);
        auto& d = *dev;
        if (!usable || image_idx >= sc_images.size()) {
            return d.QueuePresentKHR(queue, orig_info);
        }

        // Poll config live (every frame: ~200ns stat())
        bool cfg_changed = cfg_watch.poll_reload();
        const allyfg::Config cfg = cfg_watch.get();

        // Update FPS counters
        fps_real_cnt++;
        auto now = Clock::now();
        double dt = std::chrono::duration<double>(now - fps_t0).count();
        if (dt >= 0.5) {
            est_real_fps = static_cast<float>(fps_real_cnt / dt);
            est_out_fps  = static_cast<float>(fps_out_cnt / dt);
            fps_real_cnt = 0;
            fps_out_cnt = 0;
            fps_t0 = now;
        }

        // If disabled live: drain any in-flight NPU req once, then zero-overhead passthrough
        if (!cfg.enabled) {
            if (prev_enabled) {
                if (ipc && ipc->has_in_flight()) {
                    allyfg::IpcResp dummy{};
                    (void)ipc->wait_resp(dummy, 350);
                }
                if (ipc) (void)ipc->send_reset(est_real_fps, est_real_fps, cfg.multiplier, false);
                frame_seq = 0;
                has_prev_frame = false;
                prev_enabled = false;
            }
            fps_out_cnt++;
            return d.QueuePresentKHR(queue, orig_info);
        }

        // Lazy init GPU + NPU daemon connection
        if (!init_gpu(qf) || !ipc->ensure_connected()) {
            fps_out_cnt++;
            return d.QueuePresentKHR(queue, orig_info);
        }

        if (!prev_enabled || (cfg_changed && (cfg.async_npu != prev_async || cfg.model != prev_model))) {
            (void)ipc->send_reset(est_real_fps, est_out_fps, cfg.multiplier, true);
            frame_seq = 0;
            has_prev_frame = false;
            prev_enabled = true;
            prev_async = cfg.async_npu;
            prev_model = cfg.model;
        }

        // Patch VkSwapchainPresentModeInfoEXT to FIFO if configured
        if (cfg.present_mode == allyfg::PresentModeCfg::Fifo) {
            auto* p = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(orig_info->pNext));
            while (p) {
                if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT) {
                    auto* pm = reinterpret_cast<VkSwapchainPresentModeInfoEXT*>(p);
                    for (uint32_t j = 0; j < pm->swapchainCount; ++j) {
                        const_cast<VkPresentModeKHR*>(pm->pPresentModes)[j] = VK_PRESENT_MODE_FIFO_KHR;
                    }
                }
                p = p->pNext;
            }
        }

        // Wait on previous frame's composite/present GPU work before reusing cmd buffers / images
        if (present_fence_submitted) {
            d.WaitForFences(d.device, 1, &fence_present, VK_TRUE, 500ULL * 1000 * 1000);
            d.ResetFences(d.device, 1, &fence_present);
            present_fence_submitted = false;
        }

        const uint64_t k = frame_seq;
        const size_t curr_ring = static_cast<size_t>(k % 3);
        const uint32_t curr_shm = static_cast<uint32_t>(k % allyfg::SHM_SLOTS);
        const VkImage sc_img = sc_images[image_idx];

        const bool req_xdna = (cfg.model == allyfg::ModelCfg::XdnaVfi);
        const uint32_t req_in_w = req_xdna ? allyfg::XV_ENC_W : allyfg::DP_ENC_W;
        const uint32_t req_in_h = req_xdna ? allyfg::XV_ENC_H : allyfg::DP_ENC_H;
        const size_t req_in_bytes = static_cast<size_t>(req_in_w) * req_in_h * 4u;
        GpuImage& curr_down = req_xdna ? down_imgs_xv[curr_ring] : down_imgs_dp[curr_ring];

        // ---- Step A: Blit game frame -> src[curr_ring] + down[curr_ring] -> host down_stage ----
        d.ResetCommandBuffer(cmd_capture, 0);
        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        d.BeginCommandBuffer(cmd_capture, &cbi);

        VkImageMemoryBarrier b_pre[3] = {
            mk_barrier(sc_img, VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            mk_barrier(src_imgs[curr_ring].image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            mk_barrier(curr_down.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
        };
        d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 3, b_pre);

        VkImageBlit full_blit{};
        full_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        full_blit.srcOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
        full_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        full_blit.dstOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
        d.CmdBlitImage(cmd_capture, sc_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       src_imgs[curr_ring].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &full_blit, VK_FILTER_NEAREST);

        VkImageBlit down_blit{};
        down_blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        down_blit.srcOffsets[1] = {static_cast<int32_t>(extent.width), static_cast<int32_t>(extent.height), 1};
        down_blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        down_blit.dstOffsets[1] = {static_cast<int32_t>(req_in_w), static_cast<int32_t>(req_in_h), 1};
        d.CmdBlitImage(cmd_capture, sc_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       1, &down_blit, VK_FILTER_LINEAR);

        VkImageMemoryBarrier b_mid[3] = {
            mk_barrier(curr_down.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
            mk_barrier(src_imgs[curr_ring].image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
            mk_barrier(sc_img, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
                       VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
        };
        d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, 3, b_mid);

        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {req_in_w, req_in_h, 1};
        d.CmdCopyImageToBuffer(cmd_capture, curr_down.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               down_stage.buf, 1, &bic);

        VkImageMemoryBarrier b_down_ro = mk_barrier(
            curr_down.image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        d.CmdPipelineBarrier(cmd_capture, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_down_ro);

        d.EndCommandBuffer(cmd_capture);

        std::vector<VkPipelineStageFlags> wait_stages(orig_info->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSubmitInfo sub_cap{};
        sub_cap.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sub_cap.waitSemaphoreCount = orig_info->waitSemaphoreCount;
        sub_cap.pWaitSemaphores = orig_info->pWaitSemaphores;
        sub_cap.pWaitDstStageMask = wait_stages.data();
        sub_cap.commandBufferCount = 1;
        sub_cap.pCommandBuffers = &cmd_capture;
        if (d.QueueSubmit(queue, 1, &sub_cap, fence_capture) != VK_SUCCESS) {
            fps_out_cnt++;
            return d.QueuePresentKHR(queue, orig_info);
        }
        d.WaitForFences(d.device, 1, &fence_capture, VK_TRUE, 500ULL * 1000 * 1000);
        d.ResetFences(d.device, 1, &fence_capture);

        // ---- Step B: Dispatch NPU via shared memfd & collect ready flow ----
        auto* shm = ipc->shm();
        bool have_flow = false;
        uint32_t flow_shm_slot = 0;
        size_t pair_slot_a = 0, pair_slot_b = 0;
        bool present_prev_as_real = false;

        if (shm) {
            auto& req_slot = shm->slots[curr_shm];
            req_slot.seq = k + 1;
            req_slot.gen = gen_id;
            req_slot.flags = 0; // RGBA8
            req_slot.model_id = req_xdna ? allyfg::MODEL_XDNA_VFI : allyfg::MODEL_DUALPYR;
            req_slot.in_w = req_in_w;
            req_slot.in_h = req_in_h;
            std::memcpy(req_slot.in_pixels, down_stage.mapped, req_in_bytes);

            allyfg::IpcReq req{allyfg::OP_PROCESS, curr_shm, est_real_fps, est_out_fps, cfg.multiplier, 1u};

            if (cfg.async_npu) {
                // Collect previous frame's in-flight NPU flow (already computed while game rendered frame k!)
                if (ipc->has_in_flight()) {
                    allyfg::IpcResp resp{};
                    uint32_t prev_slot = ipc->in_flight_slot();
                    if (ipc->wait_resp(resp, 350)) {
                        const auto& s = shm->slots[prev_slot];
                        if (k >= 2 && s.ready && !s.scene_cut && !s.is_static && s.status == 0) {
                            have_flow = true;
                            flow_shm_slot = prev_slot;
                            pair_slot_a = static_cast<size_t>((k - 2) % 3);
                            pair_slot_b = static_cast<size_t>((k - 1) % 3);
                        }
                    }
                }
                // Fire frame k asynchronously right now (runs in parallel with composite + game frame k+1!)
                (void)ipc->send_req(req);

                if (k >= 1) {
                    present_prev_as_real = true;
                    pair_slot_b = static_cast<size_t>((k - 1) % 3);
                }
            } else {
                // Sync low-latency mode: wait immediately for (k-1 -> k)
                if (ipc->send_req(req)) {
                    allyfg::IpcResp resp{};
                    if (ipc->wait_resp(resp, 350)) {
                        const auto& s = shm->slots[curr_shm];
                        if (k >= 1 && s.ready && !s.scene_cut && !s.is_static && s.status == 0) {
                            have_flow = true;
                            flow_shm_slot = curr_shm;
                            pair_slot_a = static_cast<size_t>((k - 1) % 3);
                            pair_slot_b = curr_ring;
                        }
                    }
                }
            }
        }

        frame_seq++;

        // ---- Step C: Emit (mult - 1) interpolated frames + 1 real frame ----
        uint32_t mult = std::clamp(cfg.multiplier, 2u, 4u);
        uint32_t n_interp = have_flow ? (mult - 1u) : 0u;
        // Clamp to available extra swapchain images so AcquireNextImageKHR never deadlocks
        if (sc_images.size() <= 2) {
            n_interp = std::min(n_interp, 1u);
        } else {
            n_interp = std::min(n_interp, static_cast<uint32_t>(sc_images.size() - 2));
        }

        VkSemaphore last_chain_sem = VK_NULL_HANDLE;

        if (n_interp > 0 && shm) {
            const auto& fslot = shm->slots[flow_shm_slot];
            const bool out_is_xdna = (fslot.out_model_id == allyfg::MODEL_XDNA_VFI && fslot.out_planes >= 4u);
            const uint32_t fw = out_is_xdna ? allyfg::XV_OUT_W : allyfg::DP_OUT_W;
            const uint32_t fh = out_is_xdna ? allyfg::XV_OUT_H : allyfg::DP_OUT_H;
            const uint32_t fplanes = out_is_xdna ? allyfg::XV_PLANES : allyfg::DP_PLANES;
            const VkDeviceSize plane_bytes = static_cast<VkDeviceSize>(fw) * fh * 4u * sizeof(uint16_t);
            const size_t total_f16_bytes = static_cast<size_t>(plane_bytes) * fplanes;

            std::memcpy(flow_stage.mapped, fslot.out_pack_f16, total_f16_bytes);
            update_descriptors(pair_slot_a, pair_slot_b, out_is_xdna, req_xdna);

            uint32_t pc_flags = 1u
                              | (cfg.hud_lock ? 2u : 0u)
                              | (cfg.split_screen ? 4u : 0u)
                              | (out_is_xdna ? 8u : 0u)
                              | (cfg.edge_bilateral ? 16u : 0u);

            GpuImage& fa = out_is_xdna ? flow_a_xv   : flow_a_dp;
            GpuImage& fb = out_is_xdna ? flow_b_xv   : flow_b_dp;
            GpuImage& fc = out_is_xdna ? c_logits_xv : c_logits_dp;

            for (uint32_t i = 0; i < n_interp; ++i) {
                uint32_t aq_idx = 0;
                VkResult aqr = d.AcquireNextImageKHR(d.device, swapchain, 100ULL * 1000 * 1000,
                                                     sem_acquire[i], VK_NULL_HANDLE, &aq_idx);
                if (aqr != VK_SUCCESS && aqr != VK_SUBOPTIMAL_KHR) {
                    if (last_chain_sem) {
                        d.QueueWaitIdle(queue);
                        last_chain_sem = VK_NULL_HANDLE;
                    }
                    break;
                }
                VkImage dst_sc = sc_images[aq_idx];
                VkCommandBuffer cb = cmd_interp[i];
                d.ResetCommandBuffer(cb, 0);
                d.BeginCommandBuffer(cb, &cbi);

                if (i == 0) {
                    // Upload 3 (DualPyr 192x128) or 4 (XDNA-VFI 256x144) RGBA16F flow/logit/aux textures
                    VkImageMemoryBarrier fb_pre[4] = {
                        mk_barrier(fa.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                        mk_barrier(fb.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                        mk_barrier(fc.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                        mk_barrier(aux_xv.image, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                    };
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, 0, nullptr, out_is_xdna ? 4u : 3u, fb_pre);

                    VkBufferImageCopy c0{}, c1{}, c2{}, c3{};
                    c0.bufferOffset = 0;               c0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c0.imageExtent = {fw, fh, 1};
                    c1.bufferOffset = plane_bytes;     c1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c1.imageExtent = {fw, fh, 1};
                    c2.bufferOffset = plane_bytes * 2; c2.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c2.imageExtent = {fw, fh, 1};
                    d.CmdCopyBufferToImage(cb, flow_stage.buf, fa.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c0);
                    d.CmdCopyBufferToImage(cb, flow_stage.buf, fb.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c1);
                    d.CmdCopyBufferToImage(cb, flow_stage.buf, fc.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c2);
                    if (out_is_xdna) {
                        c3.bufferOffset = plane_bytes * 3; c3.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}; c3.imageExtent = {fw, fh, 1};
                        d.CmdCopyBufferToImage(cb, flow_stage.buf, aux_xv.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c3);
                    }

                    VkImageMemoryBarrier fb_post[5] = {
                        mk_barrier(fa.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                        mk_barrier(fb.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                        mk_barrier(fc.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                        mk_barrier(out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL),
                        mk_barrier(aux_xv.image, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                    };
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, out_is_xdna ? 5u : 4u, fb_post);
                } else {
                    VkImageMemoryBarrier ob = mk_barrier(out_img.image, 0, VK_ACCESS_SHADER_WRITE_BIT,
                                                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                    d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &ob);
                }

                d.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                d.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &desc_set, 0, nullptr);
                PushConstants pc{
                    static_cast<float>(extent.width),
                    static_cast<float>(extent.height),
                    static_cast<float>(i + 1) / static_cast<float>(n_interp + 1),
                    pc_flags,
                };
                d.CmdPushConstants(cb, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                d.CmdDispatch(cb, (extent.width + 15) / 16, (extent.height + 15) / 16, 1);

                VkImageMemoryBarrier b_to_sc[2] = {
                    mk_barrier(out_img.image, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                    mk_barrier(dst_sc, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
                };
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, b_to_sc);

                d.CmdBlitImage(cb, out_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst_sc, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &full_blit, VK_FILTER_NEAREST);

                VkImageMemoryBarrier b_pres = mk_barrier(
                    dst_sc, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
                d.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_pres);
                d.EndCommandBuffer(cb);

                VkSemaphore wait_sems[2] = {sem_acquire[i], last_chain_sem};
                VkPipelineStageFlags wstages[2] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT};
                uint32_t wcnt = last_chain_sem ? 2u : 1u;

                VkSemaphore psem = next_present_sem();
                VkSemaphore sig_sems[2] = {psem, sem_chain[i]};
                bool signal_fence = (!present_prev_as_real && i == n_interp - 1);

                VkSubmitInfo sub{};
                sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                sub.waitSemaphoreCount = wcnt;
                sub.pWaitSemaphores = wait_sems;
                sub.pWaitDstStageMask = wstages;
                sub.commandBufferCount = 1;
                sub.pCommandBuffers = &cb;
                sub.signalSemaphoreCount = 2;
                sub.pSignalSemaphores = sig_sems;
                if (d.QueueSubmit(queue, 1, &sub, signal_fence ? fence_present : VK_NULL_HANDLE) != VK_SUCCESS) {
                    d.QueueWaitIdle(queue);
                    last_chain_sem = VK_NULL_HANDLE;
                    break;
                }
                if (signal_fence) present_fence_submitted = true;
                last_chain_sem = sem_chain[i];

                VkPresentInfoKHR pi{};
                pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
                pi.waitSemaphoreCount = 1;
                pi.pWaitSemaphores = &psem;
                pi.swapchainCount = 1;
                pi.pSwapchains = &swapchain;
                pi.pImageIndices = &aq_idx;
                VkResult pr = d.QueuePresentKHR(queue, &pi);
                if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) {
                    fps_out_cnt++;
                } else {
                    d.QueueWaitIdle(queue);
                    last_chain_sem = VK_NULL_HANDLE;
                    break;
                }
            }
        }

        // ---- Step D: Present Real Frame (image_idx) ----
        VkSemaphore real_wait_sem = last_chain_sem;

        if (present_prev_as_real) {
            // Async mode: blit buffered real frame (k-1) into sc_img
            d.ResetCommandBuffer(cmd_real, 0);
            d.BeginCommandBuffer(cmd_real, &cbi);
            VkImageMemoryBarrier br_pre[2] = {
                mk_barrier(src_imgs[pair_slot_b].image, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                mk_barrier(sc_img, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL),
            };
            d.CmdPipelineBarrier(cmd_real, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, br_pre);

            d.CmdBlitImage(cmd_real, src_imgs[pair_slot_b].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           sc_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &full_blit, VK_FILTER_NEAREST);

            VkImageMemoryBarrier br_post[2] = {
                mk_barrier(src_imgs[pair_slot_b].image, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
                mk_barrier(sc_img, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
            };
            d.CmdPipelineBarrier(cmd_real, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 2, br_post);
            d.EndCommandBuffer(cmd_real);

            VkSemaphore psem = next_present_sem();
            VkPipelineStageFlags wstage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo sub{};
            sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            sub.waitSemaphoreCount = last_chain_sem ? 1u : 0u;
            sub.pWaitSemaphores = last_chain_sem ? &last_chain_sem : nullptr;
            sub.pWaitDstStageMask = last_chain_sem ? &wstage : nullptr;
            sub.commandBufferCount = 1;
            sub.pCommandBuffers = &cmd_real;
            sub.signalSemaphoreCount = 1;
            sub.pSignalSemaphores = &psem;
            if (d.QueueSubmit(queue, 1, &sub, fence_present) == VK_SUCCESS) {
                present_fence_submitted = true;
                real_wait_sem = psem;
            }
        }

        VkPresentInfoKHR final_pi{};
        final_pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        final_pi.pNext = orig_info->pNext;
        final_pi.waitSemaphoreCount = real_wait_sem ? 1u : 0u;
        final_pi.pWaitSemaphores = real_wait_sem ? &real_wait_sem : nullptr;
        final_pi.swapchainCount = 1;
        final_pi.pSwapchains = &swapchain;
        final_pi.pImageIndices = &image_idx;
        VkResult final_res = d.QueuePresentKHR(queue, &final_pi);
        if (final_res == VK_SUCCESS || final_res == VK_SUBOPTIMAL_KHR) {
            fps_out_cnt++;
        }
        return final_res;
    }
};

// =========================================================================
// Global Layer State & Hooks
// =========================================================================
std::mutex g_mu;
std::unordered_map<void*, std::unique_ptr<InstanceData>> g_instances;
std::unordered_map<void*, std::unique_ptr<DeviceData>> g_devices;
std::unordered_map<VkQueue, uint32_t> g_queue_families;
std::unordered_map<VkSwapchainKHR, std::shared_ptr<SwapchainState>> g_swapchains;
bool g_proc_init = false;
ProcessIdentity g_proc;

inline void* dispatch_key(void* handle) {
    return *reinterpret_cast<void**>(handle);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateInstance(
        const VkInstanceCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkInstance* pInstance) {
    auto* layerInfo = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(pCreateInfo->pNext));
    while (layerInfo && (layerInfo->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO
            || layerInfo->function != VK_LAYER_LINK_INFO)) {
        layerInfo = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(layerInfo->pNext));
    }
    if (!layerInfo || !layerInfo->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr nextGIPA = layerInfo->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    layerInfo->u.pLayerInfo = layerInfo->u.pLayerInfo->pNext;

    auto nextCreate = reinterpret_cast<PFN_vkCreateInstance>(nextGIPA(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = nextCreate(pCreateInfo, pAllocator, pInstance);
    if (res != VK_SUCCESS) return res;

    auto inst = std::make_unique<InstanceData>();
    inst->instance = *pInstance;
    inst->nextGIPA = nextGIPA;
    inst->DestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(nextGIPA(*pInstance, "vkDestroyInstance"));
    inst->CreateDevice = reinterpret_cast<PFN_vkCreateDevice>(nextGIPA(*pInstance, "vkCreateDevice"));
    inst->GetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(nextGIPA(*pInstance, "vkGetPhysicalDeviceMemoryProperties"));
    inst->GetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(nextGIPA(*pInstance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    inst->GetPhysicalDeviceSurfaceCapabilitiesKHR = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(nextGIPA(*pInstance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));

    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_proc_init) {
        g_proc = identify_process();
        g_proc_init = true;
    }
    inst->active = g_proc.should_hook;
    g_instances[dispatch_key(*pInstance)] = std::move(inst);
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ally_vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks* pAllocator) {
    PFN_vkDestroyInstance nextDestroy = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_instances.find(dispatch_key(instance));
        if (it != g_instances.end()) {
            nextDestroy = it->second->DestroyInstance;
            g_instances.erase(it);
        }
    }
    if (nextDestroy) nextDestroy(instance, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateDevice(
        VkPhysicalDevice physicalDevice,
        const VkDeviceCreateInfo* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkDevice* pDevice) {
    auto* linkNode = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(pCreateInfo->pNext));
    while (linkNode && (linkNode->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO
            || linkNode->function != VK_LAYER_LINK_INFO)) {
        linkNode = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(linkNode->pNext));
    }
    if (!linkNode || !linkNode->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;

    PFN_vkGetInstanceProcAddr nextGIPA = linkNode->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr nextGDPA = linkNode->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    linkNode->u.pLayerInfo = linkNode->u.pLayerInfo->pNext;

    PFN_vkSetDeviceLoaderData setLoaderData = nullptr;
    auto* cbNode = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(pCreateInfo->pNext));
    while (cbNode) {
        if (cbNode->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO
                && cbNode->function == VK_LOADER_DATA_CALLBACK) {
            setLoaderData = cbNode->u.pfnSetDeviceLoaderData;
            break;
        }
        cbNode = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(cbNode->pNext));
    }

    auto nextCreate = reinterpret_cast<PFN_vkCreateDevice>(nextGIPA(VK_NULL_HANDLE, "vkCreateDevice"));
    if (!nextCreate) return VK_ERROR_INITIALIZATION_FAILED;

    VkResult res = nextCreate(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (res != VK_SUCCESS) return res;

    auto dev = std::make_unique<DeviceData>();
    dev->device = *pDevice;
    dev->physdev = physicalDevice;
    dev->nextGDPA = nextGDPA;
    dev->setLoaderData = setLoaderData;

#define LOAD_DEV(fn) dev->fn = reinterpret_cast<PFN_vk##fn>(nextGDPA(*pDevice, "vk" #fn))
    LOAD_DEV(DestroyDevice);
    LOAD_DEV(GetDeviceQueue);
    LOAD_DEV(GetDeviceQueue2);
    LOAD_DEV(DeviceWaitIdle);
    LOAD_DEV(QueueWaitIdle);
    LOAD_DEV(QueueSubmit);
    LOAD_DEV(QueuePresentKHR);
    LOAD_DEV(CreateSwapchainKHR);
    LOAD_DEV(DestroySwapchainKHR);
    LOAD_DEV(GetSwapchainImagesKHR);
    LOAD_DEV(AcquireNextImageKHR);
    LOAD_DEV(CreateImage);
    LOAD_DEV(DestroyImage);
    LOAD_DEV(GetImageMemoryRequirements);
    LOAD_DEV(BindImageMemory);
    LOAD_DEV(CreateImageView);
    LOAD_DEV(DestroyImageView);
    LOAD_DEV(CreateBuffer);
    LOAD_DEV(DestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements);
    LOAD_DEV(BindBufferMemory);
    LOAD_DEV(AllocateMemory);
    LOAD_DEV(FreeMemory);
    LOAD_DEV(MapMemory);
    LOAD_DEV(UnmapMemory);
    LOAD_DEV(CreateSampler);
    LOAD_DEV(DestroySampler);
    LOAD_DEV(CreateDescriptorSetLayout);
    LOAD_DEV(DestroyDescriptorSetLayout);
    LOAD_DEV(CreateDescriptorPool);
    LOAD_DEV(DestroyDescriptorPool);
    LOAD_DEV(AllocateDescriptorSets);
    LOAD_DEV(UpdateDescriptorSets);
    LOAD_DEV(CreatePipelineLayout);
    LOAD_DEV(DestroyPipelineLayout);
    LOAD_DEV(CreateShaderModule);
    LOAD_DEV(DestroyShaderModule);
    LOAD_DEV(CreateComputePipelines);
    LOAD_DEV(DestroyPipeline);
    LOAD_DEV(CreateCommandPool);
    LOAD_DEV(DestroyCommandPool);
    LOAD_DEV(AllocateCommandBuffers);
    LOAD_DEV(ResetCommandBuffer);
    LOAD_DEV(BeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer);
    LOAD_DEV(CmdPipelineBarrier);
    LOAD_DEV(CmdBlitImage);
    LOAD_DEV(CmdCopyImageToBuffer);
    LOAD_DEV(CmdCopyBufferToImage);
    LOAD_DEV(CmdBindPipeline);
    LOAD_DEV(CmdBindDescriptorSets);
    LOAD_DEV(CmdPushConstants);
    LOAD_DEV(CmdDispatch);
    LOAD_DEV(CreateSemaphore);
    LOAD_DEV(DestroySemaphore);
    LOAD_DEV(CreateFence);
    LOAD_DEV(DestroyFence);
    LOAD_DEV(WaitForFences);
    LOAD_DEV(ResetFences);
#undef LOAD_DEV

    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_instances.find(dispatch_key(physicalDevice));
        if (it != g_instances.end()) {
            dev->inst = it->second.get();
            dev->active = it->second->active;
            if (dev->active && dev->inst->GetPhysicalDeviceMemoryProperties) {
                dev->inst->GetPhysicalDeviceMemoryProperties(physicalDevice, &dev->memProps);
            }
        }
        g_devices[dispatch_key(*pDevice)] = std::move(dev);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ally_vkDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
    PFN_vkDestroyDevice nextDestroy = nullptr;
    std::vector<std::shared_ptr<SwapchainState>> dead_scs;
    std::unique_ptr<DeviceData> dead_dev;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (auto it = g_swapchains.begin(); it != g_swapchains.end(); ) {
            if (it->second->dev && it->second->dev->device == device) {
                dead_scs.push_back(std::move(it->second));
                it = g_swapchains.erase(it);
            } else {
                ++it;
            }
        }
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            nextDestroy = it->second->DestroyDevice;
            dead_dev = std::move(it->second);
            g_devices.erase(it);
        }
    }
    dead_scs.clear();
    dead_dev.reset();
    if (nextDestroy) nextDestroy(device, pAllocator);
}

VKAPI_ATTR void VKAPI_CALL ally_vkGetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    DeviceData* d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) d = it->second.get();
    }
    if (d && d->GetDeviceQueue) {
        d->GetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
        if (pQueue && *pQueue) {
            std::lock_guard<std::mutex> lk(g_mu);
            g_queue_families[*pQueue] = queueFamilyIndex;
        }
    }
}

VKAPI_ATTR void VKAPI_CALL ally_vkGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* pQueueInfo, VkQueue* pQueue) {
    DeviceData* d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) d = it->second.get();
    }
    if (d && d->GetDeviceQueue2) {
        d->GetDeviceQueue2(device, pQueueInfo, pQueue);
        if (pQueue && *pQueue && pQueueInfo) {
            std::lock_guard<std::mutex> lk(g_mu);
            g_queue_families[*pQueue] = pQueueInfo->queueFamilyIndex;
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkCreateSwapchainKHR(
        VkDevice device,
        const VkSwapchainCreateInfoKHR* pCreateInfo,
        const VkAllocationCallbacks* pAllocator,
        VkSwapchainKHR* pSwapchain) {
    DeviceData* d = nullptr;
    ProcessIdentity proc;
    std::shared_ptr<SwapchainState> dead_old;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it == g_devices.end()) return VK_ERROR_INITIALIZATION_FAILED;
        d = it->second.get();
        proc = g_proc;
        if (pCreateInfo->oldSwapchain != VK_NULL_HANDLE) {
            auto oit = g_swapchains.find(pCreateInfo->oldSwapchain);
            if (oit != g_swapchains.end()) {
                dead_old = std::move(oit->second);
                g_swapchains.erase(oit);
            }
        }
    }
    dead_old.reset();

    if (!d->active) {
        return d->CreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
    }

    VkSwapchainCreateInfoKHR mod = *pCreateInfo;
    allyfg::Config cfg = allyfg::load_config(proc.match_keys);

    bool can_hook = (mod.imageExtent.width >= allyfg::MAX_ENC_W && mod.imageExtent.height >= allyfg::MAX_ENC_H);
    if (can_hook && d->inst && d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR) {
        VkSurfaceCapabilitiesKHR caps{};
        if (d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR(d->physdev, mod.surface, &caps) == VK_SUCCESS) {
            VkImageUsageFlags req = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            if ((caps.supportedUsageFlags & req) == req) {
                mod.imageUsage |= req;
                // Reserve up to +3 extra images so live 2x/3x/4x switching (even when enabled mid-game!) never deadlocks
                uint32_t want = mod.minImageCount + 3u;
                if (caps.maxImageCount > 0 && want > caps.maxImageCount) want = caps.maxImageCount;
                mod.minImageCount = std::max(mod.minImageCount, want);
                // Only force FIFO at swapchain creation if FG is enabled for this game; otherwise leave native presentMode untouched!
                if (cfg.enabled && cfg.present_mode == allyfg::PresentModeCfg::Fifo) {
                    mod.presentMode = VK_PRESENT_MODE_FIFO_KHR;
                }
            } else {
                can_hook = false;
            }
        }
    }

    VkResult res = d->CreateSwapchainKHR(device, &mod, pAllocator, pSwapchain);
    if (res != VK_SUCCESS) {
        // Fallback: retry unmodified createInfo if our bumped imageCount/usage was rejected
        res = d->CreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
        if (res != VK_SUCCESS) return res;
        can_hook = false;
    }

    if (can_hook) {
        uint32_t cnt = 0;
        if (d->GetSwapchainImagesKHR(device, *pSwapchain, &cnt, nullptr) == VK_SUCCESS && cnt > 0) {
            std::vector<VkImage> imgs(cnt);
            if (d->GetSwapchainImagesKHR(device, *pSwapchain, &cnt, imgs.data()) == VK_SUCCESS) {
                auto st = std::make_shared<SwapchainState>(d, *pSwapchain, mod.imageFormat, mod.imageExtent, std::move(imgs), proc);
                std::lock_guard<std::mutex> lk(g_mu);
                g_swapchains[*pSwapchain] = std::move(st);
            }
        }
    }
    return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL ally_vkDestroySwapchainKHR(
        VkDevice device,
        VkSwapchainKHR swapchain,
        const VkAllocationCallbacks* pAllocator) {
    DeviceData* d = nullptr;
    std::shared_ptr<SwapchainState> dead;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) d = it->second.get();
        auto sit = g_swapchains.find(swapchain);
        if (sit != g_swapchains.end()) {
            dead = std::move(sit->second);
            g_swapchains.erase(sit);
        }
    }
    dead.reset();
    if (d && d->DestroySwapchainKHR) d->DestroySwapchainKHR(device, swapchain, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL ally_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* pPresentInfo) {
    if (!pPresentInfo || pPresentInfo->swapchainCount == 0) return VK_SUCCESS;
    if (pPresentInfo->swapchainCount == 1) {
        std::shared_ptr<SwapchainState> st;
        uint32_t qf = 0;
        {
            std::lock_guard<std::mutex> lk(g_mu);
            auto sit = g_swapchains.find(pPresentInfo->pSwapchains[0]);
            if (sit != g_swapchains.end()) st = sit->second;
            auto qit = g_queue_families.find(queue);
            if (qit != g_queue_families.end()) qf = qit->second;
        }
        if (st) {
            VkResult r = st->present(queue, qf, pPresentInfo, pPresentInfo->pImageIndices[0]);
            if (pPresentInfo->pResults) pPresentInfo->pResults[0] = r;
            return r;
        }
    }
    DeviceData* d = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_devices.find(dispatch_key(queue));
        if (it != g_devices.end()) d = it->second.get();
    }
    if (d && d->QueuePresentKHR) return d->QueuePresentKHR(queue, pPresentInfo);
    return VK_ERROR_INITIALIZATION_FAILED;
}

} // namespace

extern "C" {

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ally_vkGetDeviceProcAddr(VkDevice device, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyDevice") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroyDevice);

    PFN_vkGetDeviceProcAddr nextGDPA = nullptr;
    bool dev_active = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_devices.find(dispatch_key(device));
        if (it != g_devices.end()) {
            nextGDPA = it->second->nextGDPA;
            dev_active = it->second->active;
        }
    }
    if (dev_active) {
        if (std::strcmp(pName, "vkGetDeviceQueue") == 0)      return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceQueue);
        if (std::strcmp(pName, "vkGetDeviceQueue2") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceQueue2);
        if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)  return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateSwapchainKHR);
        if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroySwapchainKHR);
        if (std::strcmp(pName, "vkQueuePresentKHR") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(ally_vkQueuePresentKHR);
    }
    return nextGDPA ? nextGDPA(device, pName) : nullptr;
}

VK_LAYER_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ally_vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
    if (!pName) return nullptr;
    if (std::strcmp(pName, "vkGetInstanceProcAddr") == 0) return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetInstanceProcAddr);
    if (std::strcmp(pName, "vkCreateInstance") == 0)      return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateInstance);
    if (std::strcmp(pName, "vkDestroyInstance") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroyInstance);
    if (std::strcmp(pName, "vkCreateDevice") == 0)        return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateDevice);
    // Also expose device hooks via GIPA (required by some loaders/apps)
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)   return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceProcAddr);
    if (std::strcmp(pName, "vkDestroyDevice") == 0)       return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroyDevice);
    if (std::strcmp(pName, "vkGetDeviceQueue") == 0)      return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceQueue);
    if (std::strcmp(pName, "vkGetDeviceQueue2") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(ally_vkGetDeviceQueue2);
    if (std::strcmp(pName, "vkCreateSwapchainKHR") == 0)  return reinterpret_cast<PFN_vkVoidFunction>(ally_vkCreateSwapchainKHR);
    if (std::strcmp(pName, "vkDestroySwapchainKHR") == 0) return reinterpret_cast<PFN_vkVoidFunction>(ally_vkDestroySwapchainKHR);
    if (std::strcmp(pName, "vkQueuePresentKHR") == 0)     return reinterpret_cast<PFN_vkVoidFunction>(ally_vkQueuePresentKHR);

    PFN_vkGetInstanceProcAddr nextGIPA = nullptr;
    if (instance != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_instances.find(dispatch_key(instance));
        if (it != g_instances.end()) nextGIPA = it->second->nextGIPA;
    }
    return nextGIPA ? nextGIPA(instance, pName) : nullptr;
}

VK_LAYER_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVersionStruct) {
    if (!pVersionStruct || pVersionStruct->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pVersionStruct->loaderLayerInterfaceVersion >= 2) {
        pVersionStruct->loaderLayerInterfaceVersion = 2;
        pVersionStruct->pfnGetInstanceProcAddr = ally_vkGetInstanceProcAddr;
        pVersionStruct->pfnGetDeviceProcAddr = ally_vkGetDeviceProcAddr;
        pVersionStruct->pfnGetPhysicalDeviceProcAddr = nullptr;
    }
    return VK_SUCCESS;
}

} // extern "C"
