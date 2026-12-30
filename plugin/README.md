# Ally FrameGen (Decky Plugin)

AMD XDNA 2 NPU-powered 2× / 3× / 4× frame generation for the ROG Xbox Ally X / X20 on CachyOS Handheld Edition (Gamescope Game Mode), featuring the custom single-pass **XDNA-VFI v1** NPU model (bundled) with live-switchable **DualPyr v4-Fast** fallback ([`sdil87/ally-fg`](https://github.com/sdil87/ally-fg) v0.5.0).

## Zero Launch Options

No Steam launch options are needed:
- `libally_fg_vk.so` registers as a user-local Vulkan implicit layer and automatically detects Steam games (`SteamAppId` / `SteamGameId`), staying completely transparent for Gamescope, Steam UI, desktop apps, media players, and games running `lsfg-vk`.
- Open **Ally FrameGen** in the Decky Quick Access Menu while in any game and flip **Frame Generation** on — it saves per-game settings in `~/.config/ally-fg/config.ini` and activates live without restarting the game.
- *(Optional escape hatches: `DISABLE_ALLY_FG=1` disables the layer completely; `ALLY_FG=1` forces activation on non-Steam desktop Vulkan apps.)*

## Install

```bash
sudo ./install.sh
```
