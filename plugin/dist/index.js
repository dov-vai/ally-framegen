// Ally FrameGen — hand-written Decky frontend (no Node build step).
// Zero launch options required: auto-hooks Steam games and reloads per-game settings live.
const manifest = { name: "Ally FrameGen" };
const API_VERSION = 2;
const internalAPIConnection = window.__DECKY_SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED_deckyLoaderAPIInit;
if (!internalAPIConnection) {
    throw new Error("[Ally FrameGen] Decky loader API not initialised");
}
let api;
try {
    api = internalAPIConnection.connect(API_VERSION, manifest.name);
} catch {
    api = internalAPIConnection.connect(1, manifest.name);
}
const callable = api.callable;
const useQAMVisible = api.useQuickAccessVisible || (() => true);
const definePlugin = (fn) => (...args) => fn(...args);

const React = window.SP_REACT;
const DFL = window.DFL;
const h = React.createElement;

const getState = callable("get_state");
const setConfig = callable("set_config");
const clearGameOverride = callable("clear_game_override");
const daemonControl = callable("daemon_control");
const installRuntime = callable("install_runtime");
const runBench = callable("run_bench");

const openSections = {};
let lastState = null;

const row = (key, el) => h(DFL.PanelSectionRow, { key }, el);

const MULT_NOTCHES = [
    { notchIndex: 0, label: "2×", value: 2 },
    { notchIndex: 1, label: "3×", value: 3 },
    { notchIndex: 2, label: "4×", value: 4 },
];

const TARGET_NOTCHES = [
    { notchIndex: 0, label: "Auto", value: 0 },
    { notchIndex: 1, label: "1080p", value: 1 },
    { notchIndex: 2, label: "1440p", value: 2 },
];

const TARGET_TO_IDX = { auto: 0, "1080p": 1, "1440p": 2 };
const IDX_TO_TARGET = ["auto", "1080p", "1440p"];

function currentGame() {
    const app = DFL.Router && DFL.Router.MainRunningApp;
    if (app && app.appid) {
        return { id: String(app.appid), name: app.display_name || `App ${app.appid}` };
    }
    return { id: null, name: "" };
}

// Debounced draft slider: keeps focus intact and never snaps back mid-adjustment.
function useDraftSlider(send, gen, setSt, setErr, refresh) {
    const [draft, setDraft] = React.useState(null);
    const timer = React.useRef(null);
    const moves = React.useRef(0);
    const sendRef = React.useRef(send);
    sendRef.current = send;
    React.useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
    const onChange = (value) => {
        const move = ++moves.current;
        gen.current++;
        setDraft(value);
        if (timer.current) clearTimeout(timer.current);
        timer.current = setTimeout(async () => {
            timer.current = null;
            const started = ++gen.current;
            let next = null;
            let error = null;
            try {
                next = await sendRef.current(value);
            } catch (e) {
                error = String(e);
            }
            const untouched = gen.current === started;
            gen.current++;
            if (move !== moves.current) return;
            if (next && untouched) {
                lastState = next;
                setSt(next);
            } else if (next) {
                refresh();
            }
            setErr(error);
            setDraft(null);
        }, 150);
    };
    return [draft, onChange];
}

function Fold({ id, title, summary, children }) {
    const [open, setOpen] = React.useState(!!openSections[id]);
    return h(DFL.PanelSection, null,
        row("fold", h(DFL.ButtonItem, {
            layout: "below",
            description: open ? null : summary,
            onClick: () => { openSections[id] = !open; setOpen(!open); },
        }, `${title} ${open ? "▴" : "▾"}`)),
        open ? children : null);
}

function statusSummary(st, game) {
    if (!st) return "…";
    const rt = st.runtime || {};
    if (rt.installing) return rt.install_step || "Installing…";
    const ls = st.layer_stats || {};
    const cfg = st.config || {};
    const srTag = ls.sr_active && ls.lr_h && ls.hr_h ? `${ls.lr_h}p→${ls.hr_h}p` : null;
    const srWaitingRes = !!cfg.upscale_enabled && !ls.sr_active && ls.lr_w && ls.lr_h;
    const s = st.stats || {};
    if (s.state === "error" && s.error) return `Error: ${s.error}`;
    if (s.state === "active" && s.app && s.fg_active) {
        const rf = Math.round(s.real_fps || 0);
        const of = Math.round(s.out_fps || 0);
        const fgMs = s.npu_ms ? `${Number(s.npu_ms).toFixed(1)}ms` : "";
        const isOmni = s.model === "xdna_omni";
        const srMs = (!isOmni && srTag && ls.sr_backend === "xdna_tsr_15x" && ls.sr_npu_ms)
            ? `+${Number(ls.sr_npu_ms).toFixed(1)}ms` : "";
        if (srTag) return isOmni
            ? `${srTag} · ${rf}→${of} FPS · ${fgMs} Omni`
            : `${srTag} · ${rf}→${of} FPS · ${fgMs}${srMs}`;
        if (srWaitingRes) return `${rf}→${of} FPS (SR waiting: set 720p)`;
        return `${rf} → ${of} FPS · ${fgMs || "idle"}`;
    }
    if (srTag) {
        const fps = Math.round(ls.out_fps || ls.real_fps || 0);
        const isNpu = ls.sr_backend === "xdna_tsr_15x";
        const srMs = ls.sr_npu_ms ? ` · ${Number(ls.sr_npu_ms).toFixed(1)} ms` : "";
        const lbl = isNpu ? `NPU AI${srMs}` : "GPU Bicubic";
        return fps > 0 ? `${srTag} · ${fps} FPS · ${lbl}` : `${srTag} · ${lbl}`;
    }
    if (srWaitingRes) return `Waiting: game is ${ls.lr_w}×${ls.lr_h} (set 720p)`;
    if (rt.npu_status === "permission") return "NPU permission denied";
    if (!rt.has_npu_dev) {
        if (rt.npu_status === "blacklisted") return "amdxdna driver blacklisted";
        if (rt.npu_status === "kernel_missing") return "Kernel missing amdxdna (need ≥6.14)";
        if (rt.npu_status === "iommu_disabled") return "IOMMU disabled (amd_iommu=off)";
        if (rt.npu_status === "firmware_missing") return "Missing amdnpu firmware";
        if (rt.npu_status === "driver_missing") return "amdxdna driver not loaded";
        if (rt.npu_status === "unsupported_xdna1") return "XDNA 1 NPU (needs XDNA 2)";
        return "No AMD XDNA 2 NPU";
    }
    if (!rt.ready) return "Runtime not installed";
    const d = st.daemon || {};
    if (!d.running) return "Daemon stopped";
    if (s.state === "active" && s.app) return "Off (passthrough)";
    if (game.id) {
        if (cfg.upscale_enabled && cfg.enabled) return "Armed (Upscaling + FG)";
        if (cfg.upscale_enabled) return "Armed (Upscaling)";
        if (cfg.enabled) return "Armed (Frame Gen)";
        return "Off";
    }
    return s.npu_loaded ? "Ready · warm" : "Ready · sleeping";
}

function applyOptimistic(prev, targetGameId, patch) {
    if (!prev) return prev;
    if (targetGameId) {
        return {
            ...prev,
            has_override: true,
            config: { ...(prev.config || {}), ...patch },
        };
    }
    const nextGlobal = { ...(prev.global_config || {}), ...patch };
    return {
        ...prev,
        global_config: nextGlobal,
        config: prev.has_override ? prev.config : { ...(prev.config || {}), ...patch },
    };
}

function Content() {
    const [st, setSt] = React.useState(lastState);
    const [benching, setBenching] = React.useState(false);
    const [err, setErr] = React.useState(null);
    const gen = React.useRef(0);
    const visible = useQAMVisible();
    const game = currentGame();
    const targetId = game.id;

    const refresh = async () => {
        const started = gen.current;
        const g = currentGame();
        try {
            const next = await getState(g.id);
            if (started !== gen.current) return;
            lastState = next;
            setSt(next);
            setErr(null);
        } catch (e) {
            setErr(String(e));
        }
    };

    React.useEffect(() => {
        if (!visible) return;
        refresh();
        const t = setInterval(refresh, 1500);
        return () => clearInterval(t);
    }, [visible, game.id]);

    // Optimistic config writes with zero panel-wide disabling and zero popup dropdowns.
    const commitConfig = (targetGameId, patch) => {
        const started = ++gen.current;
        setSt((prev) => {
            const opt = applyOptimistic(prev, targetGameId, patch);
            if (opt) lastState = opt;
            return opt;
        });
        setConfig(patch, targetGameId).then((next) => {
            if (gen.current === started) {
                gen.current++;
                lastState = next;
                setSt(next);
                setErr(null);
            }
        }).catch((e) => {
            setErr(String(e));
            refresh();
        });
    };

    const runAction = async (promiseFn) => {
        const started = ++gen.current;
        try {
            const next = await promiseFn();
            if (gen.current === started) {
                gen.current++;
                lastState = next;
                setSt(next);
                setErr(null);
            }
        } catch (e) {
            setErr(String(e));
        }
    };

    const [multDraft, onMult] = useDraftSlider(
        (v) => setConfig({ multiplier: v }, targetId),
        gen, setSt, setErr, refresh,
    );
    const [gMultDraft, onGMult] = useDraftSlider(
        (v) => setConfig({ multiplier: v }, null),
        gen, setSt, setErr, refresh,
    );
    const [srTargetDraft, onSrTarget] = useDraftSlider(
        (v) => setConfig({ upscale_target: IDX_TO_TARGET[v] || "auto" }, targetId),
        gen, setSt, setErr, refresh,
    );
    const [srSharpDraft, onSrSharp] = useDraftSlider(
        (v) => setConfig({ upscale_sharpness: v / 100.0 }, targetId),
        gen, setSt, setErr, refresh,
    );

    if (!st) {
        return h(DFL.PanelSection, null,
            row("loading", h(DFL.Field, { label: "Status", focusable: true }, err || "Loading…")));
    }

    const cfg = st.config || {};
    const gcfg = st.global_config || {};
    const rt = st.runtime || {};
    const daemon = st.daemon || {};
    const layerOk = !!(st.layer && st.layer.installed);
    const ls = st.layer_stats || {};
    const ready = !!rt.ready;
    const isActive = (st.stats && st.stats.state === "active" && st.stats.fg_active) || !!ls.sr_active;
    const srWaitingRes = !!cfg.upscale_enabled && !ls.sr_active && !!ls.lr_w && !!ls.lr_h;
    const activeColor = err || rt.install_error
        ? "#ff6b6b"
        : (srWaitingRes && !isActive ? "#f5c542" : (isActive ? "#58f287" : undefined));
    const curTargetIdx = TARGET_TO_IDX[cfg.upscale_target || "auto"] ?? 0;
    const curSharpPct = Math.round((cfg.upscale_sharpness ?? 0.35) * 100);
    const useNpuSr = cfg.upscale_npu !== false && !!rt.has_sr_model;
    const splitDesc = cfg.upscale_enabled
        ? (useNpuSr
            ? "Left: NPU AI Upscaling · Right: GPU Bicubic"
            : "Left: GPU Bicubic + Sharpen · Right: Bilinear")
        : "Left: Frame Gen · Right: Native";

    return h(React.Fragment, null,
        h(DFL.PanelSection, { title: game.id ? game.name : "Global Defaults" },
            row("status", h(DFL.Field, { label: "Status", focusable: true },
                h("span", { style: activeColor ? { color: activeColor } : undefined }, statusSummary(st, game)))),
            err ? row("err", h("div", { style: { fontSize: "11px", color: "#ff6b6b" } }, err)) : null,
            rt.install_error ? row("ierr", h("div", { style: { fontSize: "11px", color: "#ff6b6b" } }, rt.install_error)) : null,
            rt.npu_hint ? row("npu_hint", h("div", { style: { fontSize: "11px", color: "#f5c542", lineHeight: "1.35" } }, rt.npu_hint)) : null,
            !ready && !rt.installing && rt.has_npu_dev && rt.npu_status === "ok"
                ? row("install", h(DFL.ButtonItem, {
                    layout: "below",
                    onClick: () => runAction(() => installRuntime(targetId)),
                }, "Install NPU Runtime & Models"))
                : null,
            row("sr_enabled", h(DFL.ToggleField, {
                label: "Upscaling",
                description: ls.sr_active && ls.lr_w && ls.hr_w
                    ? `Active: ${ls.lr_w}×${ls.lr_h} → ${ls.hr_w}×${ls.hr_h} (${(st.stats && st.stats.model === "xdna_omni" && st.stats.fg_active) ? "XDNA-Omni NPU" : (ls.sr_backend === "xdna_tsr_15x" ? "NPU AI" : "GPU Bicubic")})`
                    : (srWaitingRes
                        ? `Game is at ${ls.lr_w}×${ls.lr_h} — lower game res to 720p (or set in Steam Properties)`
                        : "Upscale 720p → 1080p/1440p (works with or without Frame Gen)"),
                checked: !!cfg.upscale_enabled,
                disabled: !layerOk,
                onChange: (v) => commitConfig(targetId, { upscale_enabled: v }),
            })),
            cfg.upscale_enabled
                ? row("sr_npu", h(DFL.ToggleField, {
                    label: "NPU AI Upscaling",
                    description: !rt.has_sr_model
                        ? "NPU model missing (using fast GPU Bicubic)"
                        : (useNpuSr
                            ? (rt.has_omni_model && cfg.enabled && cfg.model !== "dualpyr"
                                ? "On: XDNA-Omni fused single-pass SR + FG on NPU (720p→1080p)"
                                : "On: XDNA-TSR neural upscaling on NPU (720p→1080p)")
                            : "Off: Fast GPU Bicubic + Sharpening"),
                    checked: useNpuSr,
                    disabled: !layerOk || !rt.has_sr_model,
                    onChange: (v) => commitConfig(targetId, { upscale_npu: v }),
                }))
                : null,
            cfg.upscale_enabled
                ? row("sr_target", h(DFL.SliderField, {
                    label: "Output Resolution",
                    value: srTargetDraft ?? curTargetIdx,
                    min: 0,
                    max: 2,
                    step: 1,
                    notchCount: 3,
                    notchLabels: TARGET_NOTCHES,
                    notchTicksVisible: true,
                    disabled: !layerOk,
                    onChange: onSrTarget,
                }))
                : null,
            cfg.upscale_enabled && !useNpuSr
                ? row("sr_sharp", h(DFL.SliderField, {
                    label: "GPU Sharpness",
                    description: `${srSharpDraft ?? curSharpPct}%`,
                    value: srSharpDraft ?? curSharpPct,
                    min: 0,
                    max: 100,
                    step: 5,
                    disabled: !layerOk,
                    onChange: onSrSharp,
                }))
                : null,
            row("enabled", h(DFL.ToggleField, {
                label: game.id ? "Frame Generation" : "Auto-Enable Frame Gen",
                checked: !!cfg.enabled,
                disabled: !ready,
                onChange: (v) => commitConfig(targetId, { enabled: v }),
            })),
            cfg.enabled
                ? row("mult", h(DFL.SliderField, {
                    label: "Frame Multiplier",
                    value: multDraft ?? (cfg.multiplier || 2),
                    min: 2,
                    max: 4,
                    step: 1,
                    notchCount: 3,
                    notchLabels: MULT_NOTCHES,
                    notchTicksVisible: true,
                    disabled: !ready,
                    onChange: onMult,
                }))
                : null,
            (cfg.upscale_enabled || cfg.enabled)
                ? row("split", h(DFL.ToggleField, {
                    label: "Split-Screen Compare",
                    description: splitDesc,
                    checked: !!cfg.split_screen,
                    disabled: !layerOk,
                    onChange: (v) => commitConfig(targetId, { split_screen: v }),
                }))
                : null),
        h(Fold, {
            id: "adv",
            title: "Advanced",
            summary: `${cfg.async_npu ? "Async NPU" : "Sync"} · ${cfg.hud_lock ? "HUD Lock" : "No HUD Lock"} · ${cfg.present_mode === "game" ? "Game VSync" : "FIFO"}`,
        },
            row("pipeline", h(DFL.ToggleField, {
                label: "Async NPU Pipeline",
                description: cfg.async_npu ? "Overlaps NPU with GPU for max FPS" : "Low-latency sync (lower FPS)",
                checked: !!cfg.async_npu,
                disabled: !ready,
                onChange: (v) => commitConfig(targetId, { async_npu: v }),
            })),
            row("hud", h(DFL.ToggleField, {
                label: "HUD / Crosshair Lock",
                description: "Prevents Frame Gen from warping UI elements",
                checked: !!cfg.hud_lock,
                disabled: !ready,
                onChange: (v) => commitConfig(targetId, { hud_lock: v }),
            })),
            row("present", h(DFL.ToggleField, {
                label: "Force VSync (FIFO)",
                description: cfg.present_mode === "game" ? "Game default" : "Smooth frame pacing",
                checked: cfg.present_mode !== "game",
                disabled: !ready,
                onChange: (v) => commitConfig(targetId, { present_mode: v ? "fifo" : "game" }),
            })),
            row("model", h(DFL.ToggleField, {
                label: "XDNA-VFI Frame Gen Model",
                description: !rt.has_xdna_model
                    ? "Using DualPyr fallback"
                    : (cfg.model === "dualpyr" ? "DualPyr v4-Fast (legacy)" : "XDNA-VFI v1 (16:9 NPU)"),
                checked: cfg.model !== "dualpyr" && !!rt.has_xdna_model,
                disabled: !ready || !rt.has_xdna_model,
                onChange: (v) => commitConfig(targetId, { model: v ? "xdna_vfi" : "dualpyr" }),
            })),
            row("bilat", h(DFL.ToggleField, {
                label: "Edge-Aware Frame Gen",
                description: cfg.edge_bilateral !== false ? "Joint bilateral flow edges" : "Standard bilinear",
                checked: cfg.edge_bilateral !== false,
                disabled: !ready,
                onChange: (v) => commitConfig(targetId, { edge_bilateral: v }),
            })),
            game.id && st.has_override
                ? row("reset_game", h(DFL.ButtonItem, {
                    layout: "below",
                    onClick: () => runAction(() => clearGameOverride(game.id)),
                }, "Reset Game to Global Defaults"))
                : null),
        game.id
            ? h(Fold, {
                id: "global",
                title: "Global Defaults",
                summary: `${gcfg.upscale_enabled ? "SR + " : ""}${gcfg.enabled ? "Auto-FG" : "Per-game"} · ${gcfg.multiplier || 2}×`,
            },
                row("g_sr_enabled", h(DFL.ToggleField, {
                    label: "Default Upscaling",
                    checked: !!gcfg.upscale_enabled,
                    disabled: !layerOk,
                    onChange: (v) => commitConfig(null, { upscale_enabled: v }),
                })),
                row("g_enabled", h(DFL.ToggleField, {
                    label: "Auto-Enable for Steam Games",
                    checked: !!gcfg.enabled,
                    disabled: !ready,
                    onChange: (v) => commitConfig(null, { enabled: v }),
                })),
                row("g_mult", h(DFL.SliderField, {
                    label: "Default Multiplier",
                    value: gMultDraft ?? (gcfg.multiplier || 2),
                    min: 2,
                    max: 4,
                    step: 1,
                    notchCount: 3,
                    notchLabels: MULT_NOTCHES,
                    notchTicksVisible: true,
                    disabled: !ready,
                    onChange: onGMult,
                })))
            : null,
        h(Fold, {
            id: "npu",
            title: "NPU & Daemon",
            summary: daemon.running ? `Running (PID ${daemon.pid})` : "Stopped",
        },
            row("daemon_btn", h(DFL.ButtonItem, {
                layout: "below",
                disabled: !ready,
                onClick: () => runAction(() => daemonControl(daemon.running ? "stop" : "start", targetId)),
            }, daemon.running ? "Stop NPU Daemon" : "Start NPU Daemon")),
            row("autostart", h(DFL.ToggleField, {
                label: "Start Daemon with Decky",
                checked: !!daemon.autostart,
                onChange: (v) => runAction(() => daemonControl(v ? "autostart_on" : "autostart_off", targetId)),
            })),
            row("bench", h(DFL.ButtonItem, {
                layout: "below",
                disabled: benching || !ready,
                description: st.bench || null,
                onClick: async () => {
                    setBenching(true);
                    try {
                        await runAction(() => runBench(targetId));
                    } finally {
                        setBenching(false);
                    }
                },
            }, benching ? "Benchmarking…" : "Benchmark NPU")),
            row("reinstall", h(DFL.ButtonItem, {
                layout: "below",
                disabled: rt.installing || !rt.has_npu_dev,
                onClick: () => runAction(() => installRuntime(targetId)),
            }, rt.installing ? (rt.install_step || "Installing…") : "Reinstall Runtime & Models"))));
}

const Icon = () => h("svg", {
    width: "18", height: "18", viewBox: "0 0 24 24", fill: "none",
    stroke: "currentColor", strokeWidth: "2", strokeLinecap: "round", strokeLinejoin: "round",
},
    h("rect", { x: "3", y: "4", width: "13", height: "12", rx: "2" }),
    h("path", { d: "M9 20h10a2 2 0 0 0 2-2V9" }),
    h("path", { d: "M8 10h3m-1.5-1.5v3" }));

const index = definePlugin(() => ({
    name: manifest.name,
    titleView: h("div", { className: DFL.staticClasses.Title }, manifest.name),
    alwaysRender: true,
    content: h(Content, null),
    icon: h(Icon, null),
}));

export { index as default };
