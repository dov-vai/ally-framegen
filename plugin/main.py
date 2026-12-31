"""Ally FrameGen Decky Plugin backend.

Zero launch options required:
- Installs user-local Vulkan implicit layer (~/.local/share/vulkan/implicit_layer.d/
  VkLayer_ALLYFG_frame_generation.json + ~/.local/lib/libally_fg_vk.so)
- libally_fg_vk.so automatically arms for Steam games (via SteamAppId/SteamGameId) while
  staying completely transparent for Gamescope, Steam UI, desktop apps, and LSFG-VK games
- Writes per-game [app:<appid>] and [global] config to ~/.config/ally-fg/config.ini,
  reloaded live mid-game with no restart
- Manages host AMD XDNA 2 NPU daemon (ally-fg-npud) with 30s idle unload to D3hot
"""
import asyncio
import glob
import grp
import json
import os
import pwd
import shutil
import signal
import stat
import subprocess
import tempfile
import time

import decky

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
BIN_DIR = os.path.join(PLUGIN_DIR, "bin")

USER_HOME = getattr(decky, "DECKY_USER_HOME", os.path.expanduser("~"))
SETTINGS_DIR = getattr(
    decky,
    "DECKY_PLUGIN_SETTINGS_DIR",
    os.path.join(USER_HOME, "homebrew", "settings", "ally-framegen"),
)
SETTINGS_PATH = os.path.join(SETTINGS_DIR, "settings.json")

SHARE_DIR = os.path.join(USER_HOME, ".local", "share", "ally-fg")
RUNTIME_LIB_DIR = os.path.join(SHARE_DIR, "runtime", "lib")
MODELS_DIR = os.path.join(SHARE_DIR, "models")
DAEMON_BIN = os.path.join(SHARE_DIR, "bin", "ally-fg-npud")

LOCAL_LIB_DIR = os.path.join(USER_HOME, ".local", "lib")
LAYER_SO_DST = os.path.join(LOCAL_LIB_DIR, "libally_fg_vk.so")
LAYER_JSON_DIR = os.path.join(USER_HOME, ".local", "share", "vulkan", "implicit_layer.d")
LAYER_JSON_DST = os.path.join(LAYER_JSON_DIR, "VkLayer_ALLYFG_frame_generation.json")

CONFIG_DIR = os.path.join(USER_HOME, ".config", "ally-fg")
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.ini")

UID = os.getuid()
RUN_DIR = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{UID}"
if not os.path.isdir(RUN_DIR):
    RUN_DIR = "/tmp"
# Socket + stats live in ~/.local/share/ally-fg so Steam pressure-vessel containers can connect
SOCK_PATH = os.path.join(SHARE_DIR, "ally-fg.sock")
STATS_PATH = os.path.join(SHARE_DIR, "stats.json")
LAYER_STATS_PATH = os.path.join(SHARE_DIR, "layer_stats.json")
DAEMON_LOG = os.path.join(SHARE_DIR, "ally-fg-npud.log")
SYSTEMD_USER_DIR = os.path.join(USER_HOME, ".config", "systemd", "user")
SERVICE_NAME = "ally-fg-npud.service"
SERVICE_PATH = os.path.join(SYSTEMD_USER_DIR, SERVICE_NAME)

XRT_URL = "https://download.amd.com/opendownload/RyzenAI/1.9.0/RAI_1.9_Linux_NPU_XRT.zip"
RAI_DEB_URL = "https://download.amd.com/opendownload/RyzenAI/1.9.0/ryzen-ai-runtime_1.9.0-1_amd64.deb"
MODELS_URL = "https://github.com/sdil87/ally-fg/releases/download/runtime-v2/Ally-FrameGen-Runtime-XDNA2-v2-win-x64.zip"

MODEL_FILES = ("v4_enc_ctx.onnx", "v4_coarse_ctx.onnx", "v4_ref4_ctx.onnx")
XDNA_MODEL_FILE = "xdna_vfi_v1_int8.onnx"
SR_MODEL_FILES = ("xdna_tsr_15x_640x360_int8.onnx", "xdna_tsr_15x_640x384_int8.onnx", "xdna_tsr_15x_int8.onnx")
OMNI_MODEL_FILE = "xdna_omni_v1_640x360_int8.onnx"
XCLBIN_REL = os.path.join("runtime", "xclbin", "AMD_AIE2P_4x8_CMC_Overlay.xclbin")
REQUIRED_LIBS = (
    "libonnxruntime.so.1.30.0",
    "libonnxruntime_providers_shared.so",
    "libonnxruntime_vitisai_ep.so",
    "libdyn_dispatch_core.so",
    "libxrt_core.so.2.26.89",
    "libxrt_coreutil.so.2.26.89",
    "libxrt_driver_xdna.so.2.26.260102.59.release",
)

DEFAULT_GLOBAL = {
    "enabled": False,
    "multiplier": 2,
    "async_npu": True,
    "hud_lock": True,
    "present_mode": "fifo",
    "model": "xdna_vfi",
    "edge_bilateral": True,
    "upscale_enabled": False,
    "upscale_npu": True,
    "upscale_target": "auto",
    "upscale_sharpness": 0.35,
    "split_screen": False,
}

DEFAULT_SETTINGS = {
    "autostart": True,
    "idle_unload_sec": 30,
}


def _clean_env():
    env = dict(os.environ)
    for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"):
        env.pop(k, None)
    env["HOME"] = USER_HOME
    env["XDG_RUNTIME_DIR"] = RUN_DIR
    bus = os.path.join(RUN_DIR, "bus")
    if os.path.exists(bus):
        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    return env


def _load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            merged = dict(default)
            merged.update(data)
            return merged
    except Exception:
        pass
    return dict(default)


def _save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _parse_val(k, v):
    kl = k.lower()
    vl = str(v).strip().lower()
    if kl in ("enabled", "default_enabled"):
        return "enabled", vl in ("1", "true", "yes", "on")
    if kl in ("multiplier", "mult"):
        return "multiplier", max(2, min(4, int(v)))
    if kl in ("async_npu", "async"):
        return "async_npu", vl in ("1", "true", "yes", "on")
    if kl == "hud_lock":
        return "hud_lock", vl in ("1", "true", "yes", "on")
    if kl == "present_mode":
        return "present_mode", "game" if vl in ("game", "default", "passthrough") else "fifo"
    if kl == "model":
        return "model", "dualpyr" if vl in ("dualpyr", "v4", "dualpyr_v4") else "xdna_vfi"
    if kl in ("edge_bilateral", "bilateral"):
        return "edge_bilateral", vl in ("1", "true", "yes", "on")
    if kl in ("upscale_enabled", "upscale", "sr_enabled"):
        return "upscale_enabled", vl in ("1", "true", "yes", "on")
    if kl in ("upscale_npu", "sr_npu"):
        return "upscale_npu", vl in ("1", "true", "yes", "on")
    if kl in ("upscale_target", "sr_target"):
        if vl in ("1440", "1440p", "qhd"):
            return "upscale_target", "1440p"
        if vl in ("1080", "1080p", "fhd"):
            return "upscale_target", "1080p"
        return "upscale_target", "auto"
    if kl in ("upscale_sharpness", "sr_sharpness"):
        try:
            sv = float(v)
        except ValueError:
            sv = 0.35
        if sv > 1.0:
            sv *= 0.01
        return "upscale_sharpness", round(max(0.0, min(1.0, sv)), 3)
    if kl in ("split_screen", "split"):
        return "split_screen", vl in ("1", "true", "yes", "on")
    return None, None


def _read_all_configs():
    """Returns (global_cfg, apps_dict) where apps_dict maps game_id -> partial/full cfg dict."""
    gcfg = dict(DEFAULT_GLOBAL)
    apps = {}
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            sec = "global"
            for raw in f:
                line = raw.split("#", 1)[0].split(";", 1)[0].strip()
                if not line:
                    continue
                if line.startswith("[") and line.endswith("]"):
                    sec = line[1:-1].strip()
                    continue
                if "=" not in line:
                    continue
                k, v = [x.strip() for x in line.split("=", 1)]
                nk, nv = _parse_val(k, v)
                if nk is None:
                    continue
                if sec.lower() == "global":
                    gcfg[nk] = nv
                else:
                    gid = sec[4:] if sec.lower().startswith("app:") else sec
                    apps.setdefault(gid, {})[nk] = nv
    except Exception:
        pass
    return gcfg, apps


def _write_all_configs(gcfg, apps):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    tmp = CONFIG_PATH + ".tmp"
    lines = [
        "[global]",
        f"enabled = {1 if gcfg['enabled'] else 0}",
        f"multiplier = {int(gcfg['multiplier'])}",
        f"async_npu = {1 if gcfg['async_npu'] else 0}",
        f"hud_lock = {1 if gcfg['hud_lock'] else 0}",
        f"present_mode = {gcfg['present_mode']}",
        f"model = {gcfg.get('model', 'xdna_vfi')}",
        f"edge_bilateral = {1 if gcfg.get('edge_bilateral', True) else 0}",
        f"upscale_enabled = {1 if gcfg.get('upscale_enabled', False) else 0}",
        f"upscale_npu = {1 if gcfg.get('upscale_npu', True) else 0}",
        f"upscale_target = {gcfg.get('upscale_target', 'auto')}",
        f"upscale_sharpness = {float(gcfg.get('upscale_sharpness', 0.35)):.3f}",
        f"split_screen = {1 if gcfg.get('split_screen', False) else 0}",
        "",
    ]
    for gid in sorted(apps.keys()):
        acfg = apps[gid]
        if not acfg:
            continue
        lines.append(f"[app:{gid}]")
        for key in (
            "enabled", "multiplier", "async_npu", "hud_lock", "present_mode", "model", "edge_bilateral",
            "upscale_enabled", "upscale_npu", "upscale_target", "upscale_sharpness", "split_screen",
        ):
            if key not in acfg:
                continue
            val = acfg[key]
            if isinstance(val, bool):
                lines.append(f"{key} = {1 if val else 0}")
            elif isinstance(val, float):
                lines.append(f"{key} = {val:.3f}")
            else:
                lines.append(f"{key} = {val}")
        lines.append("")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    os.replace(tmp, CONFIG_PATH)


def _apply_patch(target, patch):
    if not isinstance(patch, dict):
        return
    if "enabled" in patch:
        target["enabled"] = bool(patch["enabled"])
    if "multiplier" in patch:
        target["multiplier"] = max(2, min(4, int(patch["multiplier"])))
    if "async_npu" in patch:
        target["async_npu"] = bool(patch["async_npu"])
    if "hud_lock" in patch:
        target["hud_lock"] = bool(patch["hud_lock"])
    if "present_mode" in patch:
        target["present_mode"] = "game" if patch["present_mode"] == "game" else "fifo"
    if "model" in patch:
        target["model"] = "dualpyr" if patch["model"] == "dualpyr" else "xdna_vfi"
    if "edge_bilateral" in patch:
        target["edge_bilateral"] = bool(patch["edge_bilateral"])
    if "upscale_enabled" in patch:
        target["upscale_enabled"] = bool(patch["upscale_enabled"])
    if "upscale_npu" in patch:
        target["upscale_npu"] = bool(patch["upscale_npu"])
    if "upscale_target" in patch:
        tv = str(patch["upscale_target"]).strip().lower()
        target["upscale_target"] = "1440p" if tv in ("1440", "1440p", "qhd") else ("1080p" if tv in ("1080", "1080p", "fhd") else "auto")
    if "upscale_sharpness" in patch:
        try:
            sv = float(patch["upscale_sharpness"])
        except (TypeError, ValueError):
            sv = 0.35
        if sv > 1.0:
            sv *= 0.01
        target["upscale_sharpness"] = round(max(0.0, min(1.0, sv)), 3)
    if "split_screen" in patch:
        target["split_screen"] = bool(patch["split_screen"])


def _copy_if_newer(src, dst, mode):
    if not os.path.isfile(src):
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    need = True
    if os.path.isfile(dst):
        try:
            s1, s2 = os.stat(src), os.stat(dst)
            if s1.st_size == s2.st_size and int(s1.st_mtime) <= int(s2.st_mtime):
                need = False
        except OSError:
            pass
    if need:
        tmp = dst + ".tmp"
        shutil.copy2(src, tmp)
        os.chmod(tmp, mode)
        os.replace(tmp, dst)
    return True


def _clean_game_id(game_id):
    if not game_id or game_id in ("default", "global", "0"):
        return None
    return str(game_id).strip()


def _find_system_lib(names, search_dirs=("/usr/lib64", "/usr/lib", "/usr/lib/x86_64-linux-gnu", "/lib64", "/lib")):
    """Locate a shared library across Arch/CachyOS, Fedora/Bazzite, SteamOS, and Debian/Ubuntu."""
    for d in search_dirs:
        for name in names:
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    return None


def _extract_deb_data_tar(deb_path, dst_dir):
    """Pure-Python Debian .deb (ar) extractor — avoids depending on `ar` (binutils) on Bazzite/SteamOS."""
    with open(deb_path, "rb") as f:
        magic = f.read(8)
        if magic != b"!<arch>\n":
            raise RuntimeError(f"Invalid .deb archive header in {os.path.basename(deb_path)}")
        while True:
            hdr = f.read(60)
            if not hdr:
                break
            if len(hdr) < 60 or hdr[58:60] != b"`\n":
                raise RuntimeError(f"Corrupt ar member header in {os.path.basename(deb_path)}")
            raw_name = hdr[:16].decode("ascii", "replace").strip().rstrip("/")
            size = int(hdr[48:58].decode("ascii", "replace").strip())
            if raw_name.startswith("data.tar"):
                out_path = os.path.join(dst_dir, raw_name)
                remaining = size
                with open(out_path, "wb") as out_f:
                    while remaining > 0:
                        chunk = f.read(min(remaining, 1024 * 1024))
                        if not chunk:
                            raise RuntimeError(f"Truncated {raw_name} in {os.path.basename(deb_path)}")
                        out_f.write(chunk)
                        remaining -= len(chunk)
                return out_path
            f.seek(size + (size & 1), os.SEEK_CUR)
    raise RuntimeError(f"No data.tar.* member found in {os.path.basename(deb_path)}")


def _user_can_rw_device(dev_path, uid=None):
    """Check whether the non-root user running the NPU daemon can open dev_path read/write."""
    try:
        st = os.stat(dev_path)
    except OSError:
        return False
    mode = stat.S_IMODE(st.st_mode)
    if (mode & 0o006) == 0o006:
        return True
    if uid is None:
        uid = os.getuid()
        if uid == 0:
            try:
                uid = os.stat(USER_HOME).st_uid
            except OSError:
                return True
    if uid == 0:
        return True
    if st.st_uid == uid and (mode & 0o600) == 0o600:
        return True
    if (mode & 0o060) == 0o060:
        try:
            pw = pwd.getpwuid(uid)
            if pw.pw_gid == st.st_gid:
                return True
            gr = grp.getgrgid(st.st_gid)
            if pw.pw_name in gr.gr_mem:
                return True
        except KeyError:
            pass
    return False


def _find_amdxdna_blacklist(modprobe_dirs=("/etc/modprobe.d", "/usr/lib/modprobe.d", "/lib/modprobe.d")):
    """Detect common SteamOS/handheld tweaks that blacklist amdxdna (e.g. /etc/modprobe.d/amdxdna.conf)."""
    for mdir in modprobe_dirs:
        if not os.path.isdir(mdir):
            continue
        try:
            entries = sorted(os.listdir(mdir))
        except OSError:
            continue
        for fn in entries:
            if not fn.endswith(".conf"):
                continue
            path = os.path.join(mdir, fn)
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    for raw in f:
                        line = raw.split("#", 1)[0].strip()
                        if not line:
                            continue
                        toks = line.split()
                        if len(toks) >= 2 and toks[0] == "blacklist" and toks[1] == "amdxdna":
                            return path
                        if len(toks) >= 3 and toks[0] == "install" and toks[1] == "amdxdna" and ("false" in toks[2] or "true" in toks[2]):
                            return path
            except OSError:
                continue
    return None


def _cmdline_disables_iommu(cmdline_path="/proc/cmdline"):
    """Return the offending boot token if the kernel cmdline disables AMD IOMMU (e.g. SteamOS default amd_iommu=off)."""
    try:
        with open(cmdline_path, "r", encoding="utf-8", errors="ignore") as f:
            toks = f.read().split()
    except OSError:
        return None
    for tok in toks:
        tl = tok.lower()
        if tl in ("amd_iommu=off", "iommu=off"):
            return tok
        if tl.startswith("amd_iommu=") and "off" in tl.split("=", 1)[1].split(","):
            return tok
    return None


def _has_amdxdna_module(modules_dir=None, sys_module_dir="/sys/module/amdxdna"):
    """Return True if amdxdna is loaded or available in the running kernel's module tree."""
    if sys_module_dir and os.path.isdir(sys_module_dir):
        return True
    if modules_dir is None:
        try:
            rel = os.uname().release
        except AttributeError:
            rel = ""
        modules_dir = os.path.join("/lib/modules", rel) if rel else "/lib/modules"
    if not os.path.isdir(modules_dir):
        return False
    for pat in (
        os.path.join(modules_dir, "kernel", "drivers", "accel", "amdxdna", "amdxdna.ko*"),
        os.path.join(modules_dir, "extra", "*amdxdna*.ko*"),
        os.path.join(modules_dir, "updates", "**", "amdxdna.ko*"),
    ):
        if glob.glob(pat, recursive="**" in pat):
            return True
    for meta in ("modules.builtin", "modules.dep"):
        mp = os.path.join(modules_dir, meta)
        try:
            with open(mp, "r", encoding="utf-8", errors="ignore") as f:
                if "amdxdna" in f.read():
                    return True
        except OSError:
            pass
    return False


def _has_amdnpu_firmware(fw_dir="/usr/lib/firmware/amdnpu"):
    """Return True if XDNA 2 NPU firmware (17f0_11 / 17f0_10) is installed."""
    if not os.path.isdir(fw_dir):
        return False
    for sub in ("17f0_11", "17f0_10"):
        if glob.glob(os.path.join(fw_dir, sub, "npu*.sbin*")):
            return True
    return False


def _detect_npu(
    accel_dir="/dev/accel",
    pci_dir="/sys/bus/pci/devices",
    modprobe_dirs=("/etc/modprobe.d", "/usr/lib/modprobe.d", "/lib/modprobe.d"),
    uid=None,
    cmdline_path="/proc/cmdline",
    modules_dir=None,
    sys_module_dir="/sys/module/amdxdna",
    fw_dir="/usr/lib/firmware/amdnpu",
):
    """Detect AMD XDNA 2 NPU device node + actionable diagnostics across CachyOS, Bazzite, and SteamOS."""
    devs = sorted(glob.glob(os.path.join(accel_dir, "accel*")))
    if devs:
        dev = devs[0]
        if _user_can_rw_device(dev, uid=uid):
            return {"has_dev": True, "dev": dev, "status": "ok", "hint": ""}
        return {
            "has_dev": True,
            "dev": dev,
            "status": "permission",
            "hint": f"{dev} is not writable — add your user to the 'render' group (sudo usermod -aG render $USER) and reboot",
        }

    found_xdna2 = False
    found_xdna1 = False
    if os.path.isdir(pci_dir):
        try:
            for entry in os.listdir(pci_dir):
                vp = os.path.join(pci_dir, entry, "vendor")
                dp = os.path.join(pci_dir, entry, "device")
                try:
                    with open(vp, "r", encoding="utf-8") as vf:
                        vendor = vf.read().strip().lower()
                    with open(dp, "r", encoding="utf-8") as df:
                        device = df.read().strip().lower()
                except OSError:
                    continue
                if vendor == "0x1022":
                    if device == "0x17f0":
                        found_xdna2 = True
                    elif device == "0x1502":
                        found_xdna1 = True
        except OSError:
            pass

    if found_xdna2:
        bl = _find_amdxdna_blacklist(modprobe_dirs)
        if bl:
            return {
                "has_dev": False,
                "dev": None,
                "status": "blacklisted",
                "hint": f"XDNA 2 NPU found, but amdxdna is blacklisted in {bl} — remove it & reboot",
            }
        if not _has_amdxdna_module(modules_dir=modules_dir, sys_module_dir=sys_module_dir):
            return {
                "has_dev": False,
                "dev": None,
                "status": "kernel_missing",
                "hint": "XDNA 2 NPU found, but this kernel lacks amdxdna — update to SteamOS 3.8+/3.9 or Linux kernel ≥6.14",
            }
        iommu_off = _cmdline_disables_iommu(cmdline_path)
        if iommu_off:
            return {
                "has_dev": False,
                "dev": None,
                "status": "iommu_disabled",
                "hint": f"XDNA 2 NPU found, but boot flag '{iommu_off}' disables it (SteamOS default) — run enable-steamos-npu.sh or swap to iommu=pt & reboot",
            }
        if not _has_amdnpu_firmware(fw_dir):
            return {
                "has_dev": False,
                "dev": None,
                "status": "firmware_missing",
                "hint": "XDNA 2 NPU found, but /usr/lib/firmware/amdnpu/17f0_11 firmware is missing — update linux-firmware & reboot",
            }
        return {
            "has_dev": False,
            "dev": None,
            "status": "driver_missing",
            "hint": "XDNA 2 NPU (1022:17f0) found, but amdxdna didn't bind — check 'dmesg | grep -iE amdxdna|iommu'",
        }
    if found_xdna1:
        return {
            "has_dev": False,
            "dev": None,
            "status": "unsupported_xdna1",
            "hint": "Detected XDNA 1 NPU (1022:1502); Ally FrameGen requires XDNA 2 (Ryzen AI Z2 Extreme / Strix)",
        }
    return {
        "has_dev": False,
        "dev": None,
        "status": "not_found",
        "hint": "No AMD XDNA 2 NPU detected (requires ROG Xbox Ally X / Ryzen AI Z2 Extreme or Strix APU)",
    }


class Plugin:
    def __init__(self):
        self._proc = None
        self._install_task = None
        self._install_state = {"installing": False, "step": "", "error": ""}
        self._bench_result = None
        self._lock = asyncio.Lock()

    def _sync_bundled_assets(self):
        _copy_if_newer(os.path.join(BIN_DIR, "libally_fg_vk.so"), LAYER_SO_DST, 0o755)
        _copy_if_newer(os.path.join(BIN_DIR, "VkLayer_ALLYFG_frame_generation.json"), LAYER_JSON_DST, 0o644)
        _copy_if_newer(os.path.join(BIN_DIR, "ally-fg-npud"), DAEMON_BIN, 0o755)
        bundled_xdna = os.path.join(PLUGIN_DIR, "models", XDNA_MODEL_FILE)
        if os.path.isfile(bundled_xdna):
            _copy_if_newer(bundled_xdna, os.path.join(MODELS_DIR, XDNA_MODEL_FILE), 0o644)
        for srf in SR_MODEL_FILES:
            bundled_sr = os.path.join(PLUGIN_DIR, "models", srf)
            if os.path.isfile(bundled_sr):
                _copy_if_newer(bundled_sr, os.path.join(MODELS_DIR, srf), 0o644)
        bundled_omni = os.path.join(PLUGIN_DIR, "models", OMNI_MODEL_FILE)
        if os.path.isfile(bundled_omni):
            _copy_if_newer(bundled_omni, os.path.join(MODELS_DIR, OMNI_MODEL_FILE), 0o644)

        if not os.path.isfile(CONFIG_PATH):
            _write_all_configs(DEFAULT_GLOBAL, {})
        self._ensure_ncurses_symlink()

    def _ensure_ncurses_symlink(self):
        """Ensure runtime/lib/libncurses.so.6 points to a valid host library (Arch /usr/lib vs Fedora/Bazzite /usr/lib64)."""
        if not os.path.isdir(RUNTIME_LIB_DIR):
            return
        lp = os.path.join(RUNTIME_LIB_DIR, "libncurses.so.6")
        if os.path.exists(lp):
            return
        sys_nc = _find_system_lib(("libncursesw.so.6", "libncurses.so.6"))
        if sys_nc:
            if os.path.lexists(lp):
                os.unlink(lp)
            os.symlink(sys_nc, lp)

    def _has_runtime(self):
        return all(os.path.isfile(os.path.join(RUNTIME_LIB_DIR, f)) for f in REQUIRED_LIBS)

    def _has_models(self):
        return all(os.path.isfile(os.path.join(MODELS_DIR, f)) for f in MODEL_FILES)

    def _has_xdna_model(self):
        return os.path.isfile(os.path.join(MODELS_DIR, XDNA_MODEL_FILE))

    def _has_sr_model(self):
        return any(os.path.isfile(os.path.join(MODELS_DIR, f)) for f in SR_MODEL_FILES)

    def _has_omni_model(self):
        return os.path.isfile(os.path.join(MODELS_DIR, OMNI_MODEL_FILE))

    def _ensure_systemd_unit(self):
        settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
        idle_s = int(settings.get("idle_unload_sec", 30))
        os.makedirs(SYSTEMD_USER_DIR, exist_ok=True)
        unit = (
            "[Unit]\n"
            "Description=Ally FrameGen AMD XDNA 2 NPU Daemon\n"
            "\n"
            "[Service]\n"
            "Type=simple\n"
            f"ExecStart={DAEMON_BIN} --base {SHARE_DIR} --socket {SOCK_PATH} --stats {STATS_PATH} --idle-unload {idle_s}\n"
            "Restart=on-failure\n"
            "RestartSec=2\n"
            f"StandardOutput=append:{DAEMON_LOG}\n"
            f"StandardError=append:{DAEMON_LOG}\n"
            "\n"
            "[Install]\n"
            "WantedBy=default.target\n"
        )
        old = ""
        try:
            old = open(SERVICE_PATH, "r", encoding="utf-8").read()
        except OSError:
            pass
        if old != unit:
            tmp = SERVICE_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(unit)
            os.replace(tmp, SERVICE_PATH)
            subprocess.run(["systemctl", "--user", "daemon-reload"], env=_clean_env(),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)

    def _systemctl_user(self, *args):
        try:
            return subprocess.run(
                ["systemctl", "--user", *args],
                env=_clean_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=8,
            )
        except Exception:
            return None

    def _daemon_running(self, query_systemd=False):
        if self._proc is not None and self._proc.poll() is None:
            return True, self._proc.pid
        try:
            with open(STATS_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
            pid = int(st.get("pid", 0))
            if pid > 1 and os.path.exists(f"/proc/{pid}/cmdline"):
                cmd = open(f"/proc/{pid}/cmdline", "rb").read()
                if b"ally-fg-npud" in cmd:
                    return True, pid
        except Exception:
            pass
        if query_systemd:
            r = self._systemctl_user("show", "-p", "MainPID,ActiveState", "--value", SERVICE_NAME)
            if r is not None and r.returncode == 0:
                lines = [ln.strip() for ln in r.stdout.splitlines()]
                if len(lines) >= 2 and lines[1] in ("active", "activating"):
                    try:
                        pid = int(lines[0])
                        if pid > 1:
                            return True, pid
                    except ValueError:
                        pass
        return False, 0

    def _start_daemon_sync(self):
        running, pid = self._daemon_running(query_systemd=True)
        if running:
            return True, pid
        if not (os.path.isfile(DAEMON_BIN) and self._has_runtime() and (self._has_models() or self._has_xdna_model())):
            return False, 0
        # Prefer systemd --user so ally-fg-npud inherits PAM's 2 GB RLIMIT_MEMLOCK
        # (plugin_loader.service only has systemd's default 8 MB memlock, which breaks amdxdna mmap).
        self._ensure_systemd_unit()
        r = self._systemctl_user("start", SERVICE_NAME)
        if r is not None and r.returncode == 0:
            for _ in range(15):
                ok, pid = self._daemon_running(query_systemd=True)
                if ok:
                    decky.logger.info(f"Started {SERVICE_NAME} via systemd --user (pid={pid})")
                    return True, pid
                time.sleep(0.1)
        # Fallback if systemd --user bus is unavailable
        settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
        idle_s = int(settings.get("idle_unload_sec", 30))
        log_f = open(DAEMON_LOG, "ab")
        self._proc = subprocess.Popen(
            [
                DAEMON_BIN,
                "--base", SHARE_DIR,
                "--socket", SOCK_PATH,
                "--stats", STATS_PATH,
                "--idle-unload", str(idle_s),
            ],
            env=_clean_env(),
            stdout=log_f,
            stderr=log_f,
            start_new_session=True,
        )
        log_f.close()
        decky.logger.info(f"Started ally-fg-npud directly (pid={self._proc.pid})")
        return True, self._proc.pid

    def _stop_daemon_sync(self):
        self._systemctl_user("stop", SERVICE_NAME)
        running, pid = self._daemon_running()
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        elif running and pid > 1:
            try:
                os.kill(pid, signal.SIGTERM)
                for _ in range(20):
                    if not os.path.exists(f"/proc/{pid}"):
                        break
                    time.sleep(0.1)
            except Exception:
                pass

    def _read_stats(self):
        try:
            with open(STATS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _read_layer_stats(self):
        try:
            with open(LAYER_STATS_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
            pid = int(st.get("pid", 0))
            ts = int(st.get("ts", 0))
            if pid > 1 and os.path.exists(f"/proc/{pid}") and (time.time() - ts) < 6.0:
                return st
        except Exception:
            pass
        return {}

    def _build_state(self, game_id=None):
        gid = _clean_game_id(game_id)
        gcfg, apps = _read_all_configs()
        has_override = bool(gid and gid in apps)
        effective = dict(gcfg)
        if has_override:
            effective.update(apps[gid])
        settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
        running, pid = self._daemon_running()
        npu = _detect_npu()
        has_npu = bool(npu["has_dev"])
        has_rt = self._has_runtime()
        has_models = self._has_models()
        has_xdna = self._has_xdna_model()
        has_sr = self._has_sr_model()
        has_omni = self._has_omni_model()
        stats = self._read_stats() if running else {}
        layer_stats = self._read_layer_stats()
        return {
            "game_id": gid,
            "has_override": has_override,
            "config": effective,
            "global_config": gcfg,
            "daemon": {
                "running": running,
                "pid": pid,
                "autostart": bool(settings.get("autostart", True)),
            },
            "runtime": {
                "ready": has_npu and npu["status"] == "ok" and has_rt and (has_models or has_xdna),
                "has_npu_dev": has_npu,
                "npu_status": npu["status"],
                "npu_hint": npu["hint"],
                "has_runtime": has_rt,
                "has_models": has_models,
                "has_xdna_model": has_xdna,
                "has_sr_model": has_sr,
                "has_omni_model": has_omni,
                "installing": self._install_state["installing"],
                "install_step": self._install_state["step"],
                "install_error": self._install_state["error"],
            },
            "layer": {
                "installed": os.path.isfile(LAYER_SO_DST) and os.path.isfile(LAYER_JSON_DST),
            },
            "stats": stats,
            "layer_stats": layer_stats,
            "bench": self._bench_result,
        }

    async def _main(self):
        decky.logger.info("Ally FrameGen plugin starting")
        try:
            self._sync_bundled_assets()
        except Exception as e:
            decky.logger.error(f"Asset sync failed: {e}")
        settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
        if settings.get("autostart", True) and self._has_runtime() and (self._has_models() or self._has_xdna_model()):
            self._start_daemon_sync()

    async def _unload(self):
        decky.logger.info("Ally FrameGen plugin unloading")
        if self._install_task and not self._install_task.done():
            self._install_task.cancel()
        self._stop_daemon_sync()

    async def get_state(self, game_id=None):
        return self._build_state(game_id)

    async def set_config(self, patch, game_id=None):
        async with self._lock:
            gid = _clean_game_id(game_id)
            gcfg, apps = _read_all_configs()
            if gid:
                acfg = apps.setdefault(gid, {})
                _apply_patch(acfg, patch)
            else:
                _apply_patch(gcfg, patch)
            _write_all_configs(gcfg, apps)
            return self._build_state(gid)

    async def clear_game_override(self, game_id):
        async with self._lock:
            gid = _clean_game_id(game_id)
            gcfg, apps = _read_all_configs()
            if gid and gid in apps:
                del apps[gid]
                _write_all_configs(gcfg, apps)
            return self._build_state(gid)

    async def daemon_control(self, action, game_id=None):
        async with self._lock:
            settings = _load_json(SETTINGS_PATH, DEFAULT_SETTINGS)
            if action == "start":
                self._sync_bundled_assets()
                self._start_daemon_sync()
            elif action == "stop":
                self._stop_daemon_sync()
            elif action == "restart":
                self._stop_daemon_sync()
                self._sync_bundled_assets()
                self._start_daemon_sync()
            elif action == "autostart_on":
                settings["autostart"] = True
                _save_json(SETTINGS_PATH, settings)
            elif action == "autostart_off":
                settings["autostart"] = False
                _save_json(SETTINGS_PATH, settings)
            return self._build_state(game_id)

    async def run_bench(self, game_id=None):
        async with self._lock:
            if not (os.path.isfile(DAEMON_BIN) and self._has_runtime() and (self._has_models() or self._has_xdna_model())):
                self._bench_result = "Runtime/models missing"
                return self._build_state(game_id)
            gid = _clean_game_id(game_id)
            gcfg, apps = _read_all_configs()
            eff = dict(gcfg)
            if gid and gid in apps:
                eff.update(apps[gid])
            if (
                eff.get("upscale_enabled")
                and eff.get("upscale_npu", True)
                and eff.get("enabled")
                and eff.get("model") != "dualpyr"
                and self._has_omni_model()
            ):
                model_arg = "omni"
            elif eff.get("model") == "dualpyr" or not self._has_xdna_model():
                model_arg = "dualpyr"
            else:
                model_arg = "xdna"
            was_running, _ = self._daemon_running()
            if was_running:
                self._stop_daemon_sync()
            try:
                proc = await asyncio.create_subprocess_exec(
                    DAEMON_BIN, "--base", SHARE_DIR, "--bench", "--model", model_arg,
                    env=_clean_env(),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, err = await asyncio.wait_for(proc.communicate(), timeout=45)
                txt = out.decode("utf-8", "replace").strip()
                if proc.returncode == 0 and txt:
                    self._bench_result = txt.splitlines()[-1]
                else:
                    self._bench_result = (err.decode("utf-8", "replace").strip() or "Bench failed")[-160:]
            except Exception as e:
                self._bench_result = f"Bench error: {e}"
            finally:
                if was_running:
                    self._start_daemon_sync()
            return self._build_state(game_id)

    async def install_runtime(self, game_id=None):
        if self._install_state["installing"]:
            return self._build_state(game_id)
        self._install_state = {"installing": True, "step": "Starting...", "error": ""}
        self._install_task = asyncio.create_task(self._do_install_runtime())
        return self._build_state(game_id)

    async def _do_install_runtime(self):
        tmp_dir = tempfile.mkdtemp(prefix="ally-fg-inst-", dir=os.path.join(USER_HOME, ".cache"))
        env = _clean_env()

        async def run_cmd(*args):
            p = await asyncio.create_subprocess_exec(
                *args, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            out, err = await p.communicate()
            if p.returncode != 0:
                raise RuntimeError(f"{args[0]} failed: {err.decode('utf-8', 'replace')[-200:]}")
            return out

        try:
            self._stop_daemon_sync()
            os.makedirs(RUNTIME_LIB_DIR, exist_ok=True)
            os.makedirs(MODELS_DIR, exist_ok=True)

            self._install_state["step"] = "Downloading AMD XRT (90 MB)..."
            xrt_zip = os.path.join(tmp_dir, "xrt.zip")
            await run_cmd("curl", "-fSL", XRT_URL, "-o", xrt_zip)
            xrt_unzip = os.path.join(tmp_dir, "xrt_unzip")
            await run_cmd("unzip", "-oq", xrt_zip, "-d", xrt_unzip)
            xrt_ext = os.path.join(tmp_dir, "xrt_ext")
            os.makedirs(xrt_ext, exist_ok=True)
            for fn in os.listdir(xrt_unzip):
                if fn.endswith(("-base.deb", "-npu.deb", "-amdxdna.deb")):
                    dsub = os.path.join(tmp_dir, "deb_" + fn)
                    os.makedirs(dsub, exist_ok=True)
                    data_tar = await asyncio.to_thread(_extract_deb_data_tar, os.path.join(xrt_unzip, fn), dsub)
                    await run_cmd("tar", "-xf", data_tar, "-C", xrt_ext)

            self._install_state["step"] = "Downloading Ryzen AI 1.9 runtime (2.3 GB)..."
            rai_deb = os.path.join(tmp_dir, "rai.deb")
            await run_cmd("curl", "-fSL", RAI_DEB_URL, "-o", rai_deb)
            self._install_state["step"] = "Extracting minimal NPU libraries..."
            rai_sub = os.path.join(tmp_dir, "rai_deb")
            os.makedirs(rai_sub, exist_ok=True)
            rai_data_tar = await asyncio.to_thread(_extract_deb_data_tar, rai_deb, rai_sub)
            await run_cmd(
                "bash", "-c",
                f'cd "{rai_sub}" && tar -xf "{rai_data_tar}" '
                "./opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime.so.1.30.0 "
                "./opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime_providers_shared.so "
                "./opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime_vitisai_ep.so "
                "./opt/amd/ryzenai/1.9.0/deployment/lib/libdyn_dispatch_core.so && "
                f'(tar --wildcards -xf "{rai_data_tar}" "*AMD_AIE2P_4x8_CMC_Overlay.xclbin" || true)'
            )

            # Copy AIE2P xclbin overlay if extracted (needed for XDNA-VFI v1 ONNX compilation)
            xclbin_dst_dir = os.path.join(SHARE_DIR, "runtime", "xclbin")
            os.makedirs(xclbin_dst_dir, exist_ok=True)
            for root_d, _, fnames in os.walk(rai_sub):
                if "AMD_AIE2P_4x8_CMC_Overlay.xclbin" in fnames:
                    shutil.copy2(
                        os.path.join(root_d, "AMD_AIE2P_4x8_CMC_Overlay.xclbin"),
                        os.path.join(xclbin_dst_dir, "AMD_AIE2P_4x8_CMC_Overlay.xclbin"),
                    )
                    break

            for f in (
                os.path.join(rai_sub, "opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime.so.1.30.0"),
                os.path.join(rai_sub, "opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime_providers_shared.so"),
                os.path.join(rai_sub, "opt/amd/ryzenai/1.9.0/deployment/lib/libonnxruntime_vitisai_ep.so"),
                os.path.join(rai_sub, "opt/amd/ryzenai/1.9.0/deployment/lib/libdyn_dispatch_core.so"),
                os.path.join(xrt_ext, "opt/xilinx/xrt/lib/libxrt_core.so.2.26.89"),
                os.path.join(xrt_ext, "opt/xilinx/xrt/lib/libxrt_coreutil.so.2.26.89"),
                os.path.join(xrt_ext, "opt/xilinx/xrt/lib/libxrt_driver_xdna.so.2.26.260102.59.release"),
            ):
                shutil.copy2(f, os.path.join(RUNTIME_LIB_DIR, os.path.basename(f)))

            sys_ncurses = _find_system_lib(("libncursesw.so.6", "libncurses.so.6"))
            symlinks = [
                ("libonnxruntime.so.1", "libonnxruntime.so.1.30.0"),
                ("libonnxruntime.so", "libonnxruntime.so.1"),
                ("libxrt_core.so.2", "libxrt_core.so.2.26.89"),
                ("libxrt_coreutil.so.2", "libxrt_coreutil.so.2.26.89"),
                ("libxrt_driver_xdna.so.2", "libxrt_driver_xdna.so.2.26.260102.59.release"),
            ]
            if sys_ncurses:
                symlinks.append(("libncurses.so.6", sys_ncurses))
            for link, target in symlinks:
                lp = os.path.join(RUNTIME_LIB_DIR, link)
                if os.path.lexists(lp):
                    os.unlink(lp)
                os.symlink(target, lp)

            self._install_state["step"] = "Downloading & patching DualPyr v4 models..."
            mod_zip = os.path.join(tmp_dir, "models.zip")
            await run_cmd("curl", "-fSL", MODELS_URL, "-o", mod_zip)
            mod_ext = os.path.join(tmp_dir, "models_ext")
            await run_cmd("unzip", "-oq", mod_zip, "-d", mod_ext)
            patcher = os.path.join(BIN_DIR, "patch_xclbin.py")
            for mf in MODEL_FILES:
                await run_cmd("python3", patcher, os.path.join(mod_ext, mf), os.path.join(MODELS_DIR, mf))

            self._sync_bundled_assets()
            self._install_state = {"installing": False, "step": "Done", "error": ""}
            self._start_daemon_sync()
        except Exception as e:
            decky.logger.error(f"Runtime install failed: {e}")
            self._install_state = {"installing": False, "step": "", "error": str(e)}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
