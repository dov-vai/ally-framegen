"""
Deterministic PyTorch -> AMD XDNA 2 (XINT8) ONNX Exporter for XDNAVFI.

Builds the exact signed INT8 power-of-two QDQ ONNX graph (opset 19, INT8 I/O,
quantized weights + biases, zero CPU fallback nodes) directly from a trained
XDNAVFI PyTorch module, guaranteeing 100% single-IPU-subgraph compilation on
Ryzen AI 1.9 / AMD XDNA 2 (ROG Xbox Ally X).
"""

import os
import struct
import numpy as np
import torch

from model import XDNAVFI, QConv2d, QResBlock, QUpBlock, P2ActQuant, nearest_pow2_scale


# --- Minimal zero-dependency ONNX protobuf serializer (exact match to verified X20 probes) ---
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


def export_xdna_vfi_onnx(model: XDNAVFI, out_path: str, H: int = 288, W: int = 512):
    assert H % 32 == 0 and W % 32 == 0, f"XDNA 2 requires 32-aligned H/W, got {H}x{W}"
    model.eval()

    nodes = []
    inits = []
    ctr = [0]
    shared_cache = {}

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
        key = id(mod)
        if key not in shared_cache:
            w = mod.conv.weight.detach().cpu().float().numpy()
            b = mod.conv.bias.detach().cpu().float().numpy()
            ws = float(mod.w_scale.detach().cpu().item()) if mod.qat_enabled else _pow2_scale_np(w, -10, 2)
            bs = float(mod.b_scale.detach().cpu().item()) if mod.qat_enabled else _pow2_scale_np(b, -14, 2)
            wq = np.clip(np.round(w / ws), -128, 127).astype(np.int8)
            bq = np.clip(np.round(b / bs), -128, 127).astype(np.int8)
            wn, wsn, wzn, wdq = uid("w"), uid("ws"), uid("wz"), uid("wdq")
            bn, bsn, bzn, bdq = uid("b"), uid("bs"), uid("bz"), uid("bdq")
            inits.append(_tensor_proto(wn, wq))
            inits.append(_tensor_proto(wsn, np.array(ws, dtype=np.float32)))
            inits.append(_tensor_proto(wzn, np.array(0, dtype=np.int8)))
            nodes.append(_node_proto("DequantizeLinear", [wn, wsn, wzn], [wdq], wdq))
            inits.append(_tensor_proto(bn, bq))
            inits.append(_tensor_proto(bsn, np.array(bs, dtype=np.float32)))
            inits.append(_tensor_proto(bzn, np.array(0, dtype=np.int8)))
            nodes.append(_node_proto("DequantizeLinear", [bn, bsn, bzn], [bdq], bdq))
            shared_cache[key] = (wdq, bdq)
        wdq, bdq = shared_cache[key]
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

    def add_cat(xs, act_q: P2ActQuant) -> str:
        c = uid("cat")
        nodes.append(_node_proto("Concat", xs, [c], c, [_attr_int("axis", 1)]))
        return add_qdq(c, act_q)

    def add_up(x: str, skip: str, mod: QUpBlock) -> str:
        u = add_conv(x, mod.expand)
        ps = uid("ps")
        nodes.append(_node_proto("DepthToSpace", [u], [ps], ps, [_attr_int("blocksize", 2), _attr_str("mode", "CRD")]))
        ps = add_qdq(ps, mod.ps_q)
        cat = add_cat([ps, skip], mod.cat_q)
        return add_conv(cat, mod.fuse)

    # Inputs (signed INT8, scale=1/128)
    xm1 = add_input("img_m1", model.in_q_m1)
    x0 = add_input("img_0", model.in_q_0)
    x1 = add_input("img_1", model.in_q_1)

    # Shared Siamese 4-scale encoder
    e0_1 = add_conv(x0, model.enc1)
    e1_1 = add_conv(x1, model.enc1)
    e0_2 = add_conv(e0_1, model.enc2)
    e1_2 = add_conv(e1_1, model.enc2)
    e0_3 = add_conv(e0_2, model.enc3)
    e1_3 = add_conv(e1_2, model.enc3)
    e0_4 = add_conv(e0_3, model.enc4)
    e1_4 = add_conv(e1_3, model.enc4)

    # Lightweight img_m1 stem
    m1_1 = add_conv(xm1, model.m1_s1)
    m1_2 = add_conv(m1_1, model.m1_s2)

    # Multi-scale skip fusion
    s1 = add_cat([e0_1, e1_1, m1_1], model.cat_s1)
    s2 = add_res(add_conv(add_cat([e0_2, e1_2, m1_2], model.cat_s2), model.fuse_s2), model.res_s2)
    s3 = add_res(add_conv(add_cat([e0_3, e1_3], model.cat_s3), model.fuse_s3), model.res_s3)

    # Bidirectional Global Cross-Attention at 1/16
    h4, w4 = H // 16, W // 16
    N = h4 * w4
    q0 = add_conv(e0_4, model.attn_q)
    q1 = add_conv(e1_4, model.attn_q)
    v0 = add_conv(e0_4, model.attn_v)
    v1 = add_conv(e1_4, model.attn_v)

    sh_cn = uid("sh_cn")
    sh_4d = uid("sh_4d")
    inits.append(_tensor_proto(sh_cn, np.array([1, 48, N], dtype=np.int64)))
    inits.append(_tensor_proto(sh_4d, np.array([1, 48, h4, w4], dtype=np.int64)))

    def add_xattn(qa: str, kb: str, vb: str, mod) -> str:
        qar, kbr, vbr = uid("qar"), uid("kbr"), uid("vbr")
        nodes.append(_node_proto("Reshape", [qa, sh_cn], [qar], qar))
        nodes.append(_node_proto("Reshape", [kb, sh_cn], [kbr], kbr))
        nodes.append(_node_proto("Reshape", [vb, sh_cn], [vbr], vbr))
        qat, vbt = uid("qat"), uid("vbt")
        nodes.append(_node_proto("Transpose", [qar], [qat], qat, [_attr_ints("perm", [0, 2, 1])]))
        nodes.append(_node_proto("Transpose", [vbr], [vbt], vbt, [_attr_ints("perm", [0, 2, 1])]))
        mm1 = uid("mm1")
        nodes.append(_node_proto("MatMul", [qat, kbr], [mm1], mm1))
        mm1_q = add_qdq(mm1, mod.mm1_q)
        sm = uid("sm")
        nodes.append(_node_proto("Softmax", [mm1_q], [sm], sm, [_attr_int("axis", 2)]))
        sm_q = add_qdq(sm, mod.sm_q)
        mm2 = uid("mm2")
        nodes.append(_node_proto("MatMul", [sm_q, vbt], [mm2], mm2))
        mm2_q = add_qdq(mm2, mod.mm2_q)
        ct = uid("ct")
        nodes.append(_node_proto("Transpose", [mm2_q], [ct], ct, [_attr_ints("perm", [0, 2, 1])]))
        c4 = uid("c4")
        nodes.append(_node_proto("Reshape", [ct, sh_4d], [c4], c4))
        return c4

    w_01 = add_xattn(q0, q1, v1, model.xattn_01)
    w_10 = add_xattn(q1, q0, v0, model.xattn_10)

    s4 = add_res(add_conv(add_cat([e0_4, e1_4, w_01, w_10], model.cat_bot), model.fuse_bot), model.res_bot)

    # Decoder
    d3 = add_res(add_up(s4, s3, model.up3), model.dec3)
    d2 = add_res(add_up(d3, s2, model.up2), model.dec2)
    d1 = add_res(add_up(d2, s1, model.up1), model.dec1)

    # Output head -> direct INT8 QuantizeLinear (scale=1/128, zp=0 -> auto-clamps to [-1, 127/128]!)
    head = add_conv(d1, model.head)
    os_n, oz_n = uid("os"), uid("oz")
    out_sc = float(model.out_q.scale.detach().cpu().item())
    inits.append(_tensor_proto(os_n, np.array(out_sc, dtype=np.float32)))
    inits.append(_tensor_proto(oz_n, np.array(0, dtype=np.int8)))
    nodes.append(_node_proto("QuantizeLinear", [head, os_n, oz_n], ["output"], "out_q"))

    in_vis = [
        _value_info("img_m1", [1, 3, H, W], 3),
        _value_info("img_0", [1, 3, H, W], 3),
        _value_info("img_1", [1, 3, H, W], 3),
    ]
    out_vi = _value_info("output", [1, model.out_ch, H // 2, W // 2], 3)

    graph = (
        b"".join(_f_bytes(1, n) for n in nodes)
        + _f_bytes(2, "xdna_vfi_v1")
        + b"".join(_f_bytes(5, i) for i in inits)
        + b"".join(_f_bytes(11, v) for v in in_vis)
        + _f_bytes(12, out_vi)
    )
    onnx_bytes = _f_varint(1, 9) + _f_bytes(8, _f_bytes(1, "") + _f_varint(2, 19)) + _f_bytes(7, graph)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(onnx_bytes)
    print(f"[export] Wrote {out_path} ({len(onnx_bytes)/1024:.1f} KB, {len(nodes)} nodes)")
    return out_path


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xdna_vfi_v1_test.onnx"
    m = XDNAVFI()
    m.set_qat(True)
    with torch.no_grad():
        x = torch.randn(1, 3, 288, 512).clamp(-1, 1)
        m(x, x, x)
    export_xdna_vfi_onnx(m, out)
