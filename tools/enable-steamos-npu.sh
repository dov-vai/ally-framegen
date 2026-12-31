#!/usr/bin/env bash
# Enable AMD XDNA 2 NPU (amdxdna) on official SteamOS 3.8 / 3.9+ (ROG Xbox Ally X / Z2E).
#
# Official SteamOS 3.8+ already ships amdxdna.ko and /usr/lib/firmware/amdnpu/17f0_11,
# but Valve's jupiter-hw-support package hardcodes `amd_iommu=off` in /etc/default/grub-steamos.
# AMD XDNA 2 requires IOMMUv2 SVA/PASID, so amdxdna refuses to probe unless `amd_iommu=off`
# is removed (replacing it with `iommu=pt` keeps zero GPU/NVMe DMA translation overhead).
#
# Because /etc is a writable overlay on SteamOS, this works with `steamos-readonly` left ON.
#
# Usage:
#   sudo bash enable-steamos-npu.sh          # enable NPU + regenerate GRUB
#   sudo bash enable-steamos-npu.sh --revert # restore original GRUB & limits
set -euo pipefail

GRUB_STEAMOS="/etc/default/grub-steamos"
GRUB_STEAMOS_BAK="${GRUB_STEAMOS}.bak.ally-fg"
LIMITS_FILE="/etc/security/limits.d/90-ally-fg-memlock.conf"

if [[ "$(id -u)" -ne 0 ]]; then
    echo "Error: run this script as root (e.g. sudo bash enable-steamos-npu.sh)" >&2
    exit 1
fi

regen_grub() {
    if command -v update-grub >/dev/null 2>&1; then
        echo "==> Running update-grub..."
        update-grub
    elif command -v grub-mkconfig >/dev/null 2>&1; then
        local out="/boot/grub/grub.cfg"
        [[ -f /efi/EFI/steamos/grub.cfg ]] && out="/efi/EFI/steamos/grub.cfg"
        echo "==> Running grub-mkconfig -o ${out}..."
        grub-mkconfig -o "${out}"
    else
        echo "Warning: neither update-grub nor grub-mkconfig found — regenerate GRUB manually." >&2
    fi
}

if [[ "${1:-}" == "--revert" ]]; then
    echo "==> Reverting Ally FrameGen SteamOS NPU changes..."
    if [[ -f "${GRUB_STEAMOS_BAK}" ]]; then
        cp -a "${GRUB_STEAMOS_BAK}" "${GRUB_STEAMOS}"
        rm -f "${GRUB_STEAMOS_BAK}"
        echo "  Restored ${GRUB_STEAMOS} from backup."
    else
        echo "  No ${GRUB_STEAMOS_BAK} backup found (leaving ${GRUB_STEAMOS} untouched)."
    fi
    if [[ -f "${LIMITS_FILE}" ]]; then
        rm -f "${LIMITS_FILE}"
        echo "  Removed ${LIMITS_FILE}."
    fi
    regen_grub
    echo "Done. Reboot to restore default SteamOS boot flags."
    exit 0
fi

# 1. Verify XDNA 2 PCI device (1022:17f0)
found_xdna2=0
for d in /sys/bus/pci/devices/*; do
    [[ -r "$d/vendor" && -r "$d/device" ]] || continue
    v="$(cat "$d/vendor" 2>/dev/null || true)"
    p="$(cat "$d/device" 2>/dev/null || true)"
    if [[ "${v,,}" == "0x1022" && "${p,,}" == "0x17f0" ]]; then
        found_xdna2=1
        break
    fi
done
if [[ "${found_xdna2}" -eq 0 && "${1:-}" != "--force" ]]; then
    echo "Error: No AMD XDNA 2 NPU (PCI 1022:17f0) detected on this device." >&2
    echo "  Ally FrameGen requires Ryzen AI Z2 Extreme / Strix Point / Strix Halo." >&2
    echo "  (Pass --force to override.)" >&2
    exit 1
fi

# 2. Verify running kernel ships amdxdna.ko (SteamOS 3.7 uses 6.11 and does not!)
krel="$(uname -r)"
has_mod=0
if [[ -d /sys/module/amdxdna ]] \
    || compgen -G "/lib/modules/${krel}/kernel/drivers/accel/amdxdna/amdxdna.ko*" >/dev/null 2>&1 \
    || grep -q "amdxdna" "/lib/modules/${krel}/modules.dep" 2>/dev/null \
    || grep -q "amdxdna" "/lib/modules/${krel}/modules.builtin" 2>/dev/null; then
    has_mod=1
fi
if [[ "${has_mod}" -eq 0 ]]; then
    echo "Error: Running kernel (${krel}) does not include the amdxdna driver (requires Linux >= 6.14)." >&2
    echo "  If you are on SteamOS 3.7, update to SteamOS 3.8 / 3.9 Stable first" >&2
    echo "  (Settings -> System -> Update), reboot, and re-run this script." >&2
    exit 1
fi

# 3. Check amdnpu firmware
if ! compgen -G "/usr/lib/firmware/amdnpu/17f0_11/npu*.sbin*" >/dev/null 2>&1 \
    && ! compgen -G "/usr/lib/firmware/amdnpu/17f0_10/npu*.sbin*" >/dev/null 2>&1; then
    echo "Warning: /usr/lib/firmware/amdnpu/17f0_11 firmware not found — update linux-firmware." >&2
fi

# 4. Unblacklist amdxdna if a SteamOS tweak guide blacklisted it
for f in /etc/modprobe.d/*.conf; do
    [[ -f "$f" ]] || continue
    if grep -Eq '^[[:space:]]*(blacklist[[:space:]]+amdxdna|install[[:space:]]+amdxdna[[:space:]]+.*(false|true))' "$f"; then
        echo "==> Removing amdxdna blacklist in $f (backup: ${f}.bak.ally-fg)..."
        [[ -f "${f}.bak.ally-fg" ]] || cp -a "$f" "${f}.bak.ally-fg"
        sed -i -E 's|^([[:space:]]*(blacklist[[:space:]]+amdxdna|install[[:space:]]+amdxdna[[:space:]].*))$|# disabled by ally-framegen: \1|' "$f"
    fi
done

# 5. Swap amd_iommu=off -> iommu=pt in /etc/default/grub-steamos (and /etc/default/grub if present)
changed_grub=0
for gf in "${GRUB_STEAMOS}" /etc/default/grub /etc/default/grub.d/*.cfg; do
    [[ -f "$gf" ]] || continue
    if grep -Eq '\b(amd_iommu|iommu)=off\b' "$gf"; then
        echo "==> Updating ${gf}: replacing amd_iommu=off with iommu=pt..."
        [[ -f "${gf}.bak.ally-fg" ]] || cp -a "$gf" "${gf}.bak.ally-fg"
        sed -i -E 's/\bamd_iommu=off\b/iommu=pt/g; s/\biommu=off\b/iommu=pt/g' "$gf"
        changed_grub=1
    fi
done

if [[ "${changed_grub}" -eq 0 ]]; then
    echo "==> No amd_iommu=off found in GRUB defaults."
fi

# 6. Raise RLIMIT_MEMLOCK so amdxdna DMA buffer mmap (64 MB+) succeeds in systemd --user
echo "==> Writing ${LIMITS_FILE}..."
mkdir -p "$(dirname "${LIMITS_FILE}")"
cat > "${LIMITS_FILE}" <<'EOF'
# Allow AMD XDNA 2 NPU driver (amdxdna) to lock DMA buffers for Ally FrameGen
* soft memlock unlimited
* hard memlock unlimited
EOF

# 7. Regenerate GRUB config
if [[ "${changed_grub}" -eq 1 ]]; then
    regen_grub
    if [[ -f /efi/EFI/steamos/grub.cfg ]]; then
        if grep -q "amd_iommu=off" /efi/EFI/steamos/grub.cfg; then
            echo "Warning: amd_iommu=off still appears in /efi/EFI/steamos/grub.cfg — check /etc/default/grub*." >&2
        else
            echo "  Verified: amd_iommu=off removed from /efi/EFI/steamos/grub.cfg."
        fi
    fi
fi

echo ""
echo "All set! Reboot your handheld now."
echo "After reboot, verify with: ls -la /dev/accel/accel0"
echo "(To undo anytime: curl -fsSL https://raw.githubusercontent.com/kdryja/ally-framegen/main/tools/enable-steamos-npu.sh | sudo bash -s -- --revert)"
