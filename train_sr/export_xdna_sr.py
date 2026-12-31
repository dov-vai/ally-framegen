"""
Deterministic PyTorch -> AMD XDNA 2 (XINT8) ONNX Exporter for XDNATSR15.

Builds the exact signed INT8 power-of-two QDQ ONNX graph (opset 19, INT8 I/O,
quantized weights + biases, Resize(nearest, 2x), zero CPU fallback nodes)
directly from a trained XDNATSR15 checkpoint, and verifies bit-exact parity
against PyTorch QAT using ONNX Runtime CPU.
"""

import argparse
import os
import numpy as np
import torch

from model_sr import XDNATSR15, QConv2d, QResBlock, QResizeUpBlock, P2ActQuant


def _varint(v: int) -> bytes:
    out = bytearray()
    if v < 0:
        v &= (1 << 64) - 1
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _f_varint(fn: int, v: int) -> bytes:
    return _varint((fn << 3) | 0) + _varint(v)


def _f_bytes(fn: int, b) -> bytes:
    if isinstance(b, str):
        b = b.encode("utf-8")
    return _varint((fn << 3) | 2) + _varint(len(b)) + b


def _attr_int(name: str, v: int) -> bytes:
    return _f_bytes(1, name) + _f_varint(3, v) + _f_varint(20, 2)


def _attr_ints(name: str, vs) -> bytes:
    b = _f_bytes(1, name) + _f_varint(20, 7)
    for v in vs:
        b += _f_varint(8, v)
    return b


def _attr_str(name: str, s: str) -> bytes:
    return _f_bytes(1, name) + _f_bytes(4, s) + _f_varint(20, 3)


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    dt_map = {np.float32: 1, np.uint8: 2, np.int8: 3, np.uint16: 4, np.int16: 5, np.int64: 7}
    dt = dt_map[arr.dtype.type]
    b = b""
    for d in arr.shape:
        b += _f_varint(1, int(d))
    b += _f_varint(2, dt) + _f_bytes(8, name) + _f_bytes(9, np.ascontiguousarray(arr).tobytes())
    return b


def _value_info(name: str, shape, dt: int) -> bytes:
    dims = b"".join(_f_bytes(1, _f_varint(1, int(d))) for d in shape)
    return _f_bytes(1, name) + _f_bytes(2, _f_bytes(1, _f_varint(1, dt) + _f_bytes(2, dims)))


def _node_proto(op: str, ins, outs, name: str, attrs=()) -> bytes:
    b = b""
    for i in ins:
        b += _f_bytes(1, i)
    for o in outs:
        b += _f_bytes(2, o)
    b += _f_bytes(3, name) + _f_bytes(4, op)
    for a in attrs:
        b += _f_bytes(5, a)
    return b


def _pow2_scale_np(arr: np.ndarray, min_exp: int = -12, max_exp: int = 4) -> float:
    max_abs = float(np.max(np.abs(arr))) if arr.size else 1e-5
    needed = max(max_abs / 127.0, 2.0 ** min_exp)
    exp = int(np.clip(np.ceil(np.log2(needed)), min_exp, max_exp))
    return float(2.0 ** exp)


def export_xdna_tsr15_onnx(model: XDNATSR15, out_path: str, H: int = 384, W: int = 640):
    assert H % 4 == 0 and W % 4 == 0, f"H/W must be divisible by 4, got {H}x{W}"
    model.eval()

    nodes = []
    inits = []
    ctr = [0]

    def uid(p: str) -> str:
        ctr[0] += 1
        return f"{p}_{ctr[0]}"

    def add_qdq(x: str, act_q: P2ActQuant) -> str:
        sc = float(act_q.scale.detach().cpu().item())
        s_n, z_n = uid("as"), uid("az")
        inits.append(_tensor_proto(s_n, np.array(sc, dtype=np.float32)))
        inits.append(_tensor_proto(z_n, np.array(0, dtype=np.int8)))
        q, dq = uid("aq"), uid("adq")
        nodes.append(_node_proto("QuantizeLinear", [x, s_n, z_n], [q], q))
        nodes.append(_node_proto("DequantizeLinear", [q, s_n, z_n], [dq], dq))
        return dq

    def add_input(name: str, act_q: P2ActQuant) -> str:
        sc = float(act_q.scale.detach().cpu().item())
        s_n, z_n = uid("ins"), uid("inz")
        inits.append(_tensor_proto(s_n, np.array(sc, dtype=np.float32)))
        inits.append(_tensor_proto(z_n, np.array(0, dtype=np.int8)))
        dq = uid("indq")
        nodes.append(_node_proto("DequantizeLinear", [name, s_n, z_n], [dq], dq))
        return dq

    def add_conv(x: str, mod: QConv2d) -> str:
        w = mod.conv.weight.detach().cpu().float().numpy()
        b = mod.conv.bias.detach().cpu().float().numpy()
        ws = float(mod.w_scale.detach().cpu().item()) if mod.qat_enabled else _pow2_scale_np(w, -10, 2)
        bs = float(mod.b_scale.detach().cpu().item()) if mod.qat_enabled else _pow2_scale_np(b, -14, 2)
        wq = np.clip(np.round(w / ws), -128, 127).astype(np.int8)
        bq = np.clip(np.round(b / bs), -128, 127).astype(np.int8)

        wn, wsn, wzn, wdq = uid("w"), uid("ws"), uid("wz"), uid("wdq")
        bn, bsn, bzn, bdq = uid("b"), uid("bs"), uid("bz"), uid("bdq")
        inits.extend([
            _tensor_proto(wn, wq),
            _tensor_proto(wsn, np.array(ws, dtype=np.float32)),
            _tensor_proto(wzn, np.array(0, dtype=np.int8)),
            _tensor_proto(bn, bq),
            _tensor_proto(bsn, np.array(bs, dtype=np.float32)),
            _tensor_proto(bzn, np.array(0, dtype=np.int8)),
        ])
        nodes.append(_node_proto("DequantizeLinear", [wn, wsn, wzn], [wdq], wdq))
        nodes.append(_node_proto("DequantizeLinear", [bn, bsn, bzn], [bdq], bdq))

        kH, kW = mod.conv.kernel_size
        sH, sW = mod.conv.stride
        pH, pW = mod.conv.padding
        dH, dW = mod.conv.dilation
        c_out = uid("c")
        attrs = [
            _attr_ints("kernel_shape", [kH, kW]),
            _attr_ints("strides", [sH, sW]),
            _attr_ints("pads", [pH, pW, pH, pW]),
            _attr_ints("dilations", [dH, dW]),
        ]
        nodes.append(_node_proto("Conv", [x, wdq, bdq], [c_out], c_out, attrs))
        cur = c_out
        if mod.relu:
            r = uid("r")
            nodes.append(_node_proto("Relu", [cur], [r], r))
            cur = r
        if mod.act_q is not None:
            cur = add_qdq(cur, mod.act_q)
        return cur

    def add_res(x: str, mod: QResBlock) -> str:
        y = add_conv(add_conv(x, mod.c1), mod.c2)
        a = uid("add")
        nodes.append(_node_proto("Add", [x, y], [a], a))
        return add_qdq(a, mod.add_q)

    def add_up(x: str, skip: str, mod: QResizeUpBlock) -> str:
        sc_n = uid("rscales")
        inits.append(_tensor_proto(sc_n, np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)))
        u = uid("up")
        nodes.append(_node_proto("Resize", [x, "", sc_n], [u], u, [
            _attr_str("mode", "nearest"),
            _attr_str("coordinate_transformation_mode", "asymmetric"),
            _attr_str("nearest_mode", "floor"),
        ]))
        u = add_qdq(u, mod.up_q)
        cat = uid("cat")
        nodes.append(_node_proto("Concat", [u, skip], [cat], cat, [_attr_int("axis", 1)]))
        cat = add_qdq(cat, mod.cat_q)
        return add_conv(cat, mod.fuse)

    # Inputs
    xc = add_input("in_curr", model.in_q_curr)
    xp = add_input("in_prev", model.in_q_prev)
    xs = add_input("in_state", model.in_q_state)

    x_cat = uid("incat")
    nodes.append(_node_proto("Concat", [xc, xp, xs], [x_cat], x_cat, [_attr_int("axis", 1)]))
    x = add_qdq(x_cat, model.in_cat_q)

    # Encoder
    s0 = add_conv(x, model.enc0)
    if model.res0 is not None:
        s0 = add_res(s0, model.res0)
    s1 = add_res(add_conv(s0, model.enc1), model.res1)
    s2 = add_res(add_res(add_res(add_conv(s1, model.enc2), model.res2_a), model.res2_b), model.res2_c)

    # Decoder
    d1 = add_res(add_up(s2, s1, model.up1), model.dec1)
    u0 = add_up(d1, s0, model.up0)
    d0 = add_res(u0, model.dec0) if isinstance(model.dec0, QResBlock) else add_conv(u0, model.dec0)

    # Dual INT8 outputs
    out_r = add_conv(d0, model.head_res)
    osr, ozr = uid("osr"), uid("ozr")
    inits.extend([
        _tensor_proto(osr, np.array(float(model.out_q_res.scale.detach().cpu().item()), dtype=np.float32)),
        _tensor_proto(ozr, np.array(0, dtype=np.int8)),
    ])
    nodes.append(_node_proto("QuantizeLinear", [out_r, osr, ozr], ["out_res"], "q_out_res"))

    out_s = add_conv(d0, model.head_state)
    oss, ozs = uid("oss"), uid("ozs")
    inits.extend([
        _tensor_proto(oss, np.array(float(model.out_q_state.scale.detach().cpu().item()), dtype=np.float32)),
        _tensor_proto(ozs, np.array(0, dtype=np.int8)),
    ])
    nodes.append(_node_proto("QuantizeLinear", [out_s, oss, ozs], ["out_state"], "q_out_state"))

    inputs_vi = [
        _value_info("in_curr", [1, 12, H, W], 3),
        _value_info("in_prev", [1, 12, H, W], 3),
        _value_info("in_state", [1, model.state_ch, H, W], 3),
    ]
    outputs_vi = [
        _value_info("out_res", [1, 27, H, W], 3),
        _value_info("out_state", [1, model.state_ch, H, W], 3),
    ]

    graph = (
        b"".join(_f_bytes(1, n) for n in nodes)
        + _f_bytes(2, "xdna_tsr_15x")
        + b"".join(_f_bytes(5, i) for i in inits)
        + b"".join(_f_bytes(11, v) for v in inputs_vi)
        + b"".join(_f_bytes(12, v) for v in outputs_vi)
    )
    opset = _f_bytes(1, "") + _f_varint(2, 19)
    proto = _f_varint(1, 9) + _f_bytes(7, graph) + _f_bytes(8, opset)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(proto)
    print(f"[export] Wrote {out_path} ({len(proto)/1024:.1f} KB, H={H}, W={W}, nodes={len(nodes)})", flush=True)


def verify_parity(model: XDNATSR15, onnx_path: str, H: int = 384, W: int = 640):
    try:
        import onnxruntime as ort
    except ImportError:
        print("[export] onnxruntime not installed here; skipping ORT-CPU parity check.")
        return

    model.eval()
    model.set_qat(True)
    rng = np.random.default_rng(123)
    in_c = rng.integers(-128, 128, size=(1, 12, H, W), dtype=np.int8)
    in_p = rng.integers(-128, 128, size=(1, 12, H, W), dtype=np.int8)
    in_s = rng.integers(-64, 64, size=(1, model.state_ch, H, W), dtype=np.int8)

    s_curr = float(model.in_q_curr.scale.detach().cpu().item())
    s_prev = float(model.in_q_prev.scale.detach().cpu().item())
    s_in_st = float(model.in_q_state.scale.detach().cpu().item())
    s_out_r = float(model.out_q_res.scale.detach().cpu().item())
    s_out_st = float(model.out_q_state.scale.detach().cpu().item())

    with torch.no_grad():
        tc = torch.from_numpy(in_c.astype(np.float32) * s_curr)
        tp = torch.from_numpy(in_p.astype(np.float32) * s_prev)
        ts = torch.from_numpy(in_s.astype(np.float32) * s_in_st)
        pr_f, ps_f = model.forward_raw(tc, tp, ts)
        pr_i8 = np.clip(np.round(pr_f.numpy() / s_out_r), -128, 127).astype(np.int8)
        ps_i8 = np.clip(np.round(ps_f.numpy() / s_out_st), -128, 127).astype(np.int8)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    or_i8, os_i8 = sess.run(None, {"in_curr": in_c, "in_prev": in_p, "in_state": in_s})

    dr = np.abs(pr_i8.astype(np.int32) - or_i8.astype(np.int32))
    ds = np.abs(ps_i8.astype(np.int32) - os_i8.astype(np.int32))
    print(
        f"[parity] {os.path.basename(onnx_path)}: "
        f"out_res MAE={dr.mean():.4f} LSB (max={dr.max()}) | "
        f"out_state MAE={ds.mean():.4f} LSB (max={ds.max()})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-384", required=True)
    ap.add_argument("--out-360", default="")
    ap.add_argument("--arch", default="v1", choices=("v1", "v2_fast"))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    m = XDNATSR15(arch=ck.get("arch", args.arch))
    m.set_qat(True)
    m.load_state_dict(ck["model"])
    export_xdna_tsr15_onnx(m, args.out_384, H=384, W=640)
    if args.verify:
        verify_parity(m, args.out_384, H=384, W=640)
    if args.out_360:
        export_xdna_tsr15_onnx(m, args.out_360, H=360, W=640)
        if args.verify:
            verify_parity(m, args.out_360, H=360, W=640)


if __name__ == "__main__":
    main()
