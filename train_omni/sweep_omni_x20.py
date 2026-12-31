"""
Live X20 AMD XDNA 2 Silicon Sweep for XDNA-Omni (Fused Single-Pass 720p->1080p SR + 2x/3x/4x VFI).

Generates 6 carefully designed Pareto candidate XINT8 ONNX models (100% signed INT8 QDQ,
opset 19, INT8 I/O, zero CPU fallback ops) covering:
  - Bidirectional GMFlow Global Cross-Attention (40x15 = 600 tokens) vs Pure Multi-Dilated Pyramid (80x45 d=1,2,4)
  - 320x180 (dec1) vs 160x90 (dec2) 16-channel VFI flow output head
  - Channel width variants c=(16,32,64,96) vs c=(16,24,48,80)

Run on X20 (or stage to X20) together with bench_omni.cpp to measure exact:
  * VAIP compile success & metaDef count (must be metaDef=1, 0 CPU fallback)
  * Real Z2E XDNA 2 latency (ms / FPS) at opt_level=2 and opt_level=3
  * Bit-exact parity vs ORT CPUExecutionProvider (MAE LSB / max LSB)
"""

import os
import sys
import numpy as np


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


def _fv(fn: int, v: int) -> bytes:
    return _varint((fn << 3) | 0) + _varint(v)


def _fb(fn: int, b) -> bytes:
    if isinstance(b, str):
        b = b.encode("utf-8")
    return _varint((fn << 3) | 2) + _varint(len(b)) + b


def _ai(n: str, v: int) -> bytes:
    return _fb(1, n) + _fv(3, v) + _fv(20, 2)


def _ais(n: str, vs) -> bytes:
    b = _fb(1, n) + _fv(20, 7)
    for v in vs:
        b += _fv(8, v)
    return b


def _as(n: str, s: str) -> bytes:
    return _fb(1, n) + _fb(4, s) + _fv(20, 3)


def _tp(name: str, arr: np.ndarray) -> bytes:
    dt = {np.float32: 1, np.uint8: 2, np.int8: 3, np.int64: 7}[arr.dtype.type]
    b = b"".join(_fv(1, int(d)) for d in arr.shape)
    return b + _fv(2, dt) + _fb(8, name) + _fb(9, np.ascontiguousarray(arr).tobytes())


def _vi(name: str, shape, dt: int = 3) -> bytes:
    dims = b"".join(_fb(1, _fv(1, int(d))) for d in shape)
    return _fb(1, name) + _fb(2, _fb(1, _fv(1, dt) + _fb(2, dims)))


def _np(op: str, ins, outs, name: str, attrs=()) -> bytes:
    return (
        b"".join(_fb(1, i) for i in ins)
        + b"".join(_fb(2, o) for o in outs)
        + _fb(3, name)
        + _fb(4, op)
        + b"".join(_fb(5, a) for a in attrs)
    )


class OmniGraphBuilder:
    def __init__(self, seed: int = 42):
        self.nodes, self.inits, self.ctr = [], [], 0
        self.rng = np.random.default_rng(seed)
        self.shared = {}
        self.params = 0

    def uid(self, p: str) -> str:
        self.ctr += 1
        return f"{p}_{self.ctr}"

    def qdq(self, x: str, sc: float = 1.0 / 32.0) -> str:
        sn, zn = self.uid("as"), self.uid("az")
        self.inits += [_tp(sn, np.array(sc, dtype=np.float32)), _tp(zn, np.array(0, dtype=np.int8))]
        q, dq = self.uid("aq"), self.uid("adq")
        self.nodes += [_np("QuantizeLinear", [x, sn, zn], [q], q), _np("DequantizeLinear", [q, sn, zn], [dq], dq)]
        return dq

    def inp(self, name: str, sc: float = 1.0 / 128.0) -> str:
        sn, zn = self.uid("ins"), self.uid("inz")
        self.inits += [_tp(sn, np.array(sc, dtype=np.float32)), _tp(zn, np.array(0, dtype=np.int8))]
        dq = self.uid("indq")
        self.nodes.append(_np("DequantizeLinear", [name, sn, zn], [dq], dq))
        return dq

    def conv(self, x, ic, oc, k=3, s=(1, 1), d=(1, 1), relu=True, quant_out=True, share_key=None):
        if isinstance(s, int):
            s = (s, s)
        if isinstance(d, int):
            d = (d, d)
        if isinstance(k, int):
            k = (k, k)
        if share_key and share_key in self.shared:
            wdq, bdq = self.shared[share_key]
        else:
            wq = self.rng.integers(-24, 25, size=(oc, ic, k[0], k[1]), dtype=np.int8)
            bq = np.zeros((oc,), dtype=np.int8)
            self.params += int(wq.size + bq.size)
            wn, wsn, wzn, wdq = self.uid("w"), self.uid("ws"), self.uid("wz"), self.uid("wdq")
            bn, bsn, bzn, bdq = self.uid("b"), self.uid("bs"), self.uid("bz"), self.uid("bdq")
            self.inits += [
                _tp(wn, wq),
                _tp(wsn, np.array(1.0 / 64.0, dtype=np.float32)),
                _tp(wzn, np.array(0, dtype=np.int8)),
                _tp(bn, bq),
                _tp(bsn, np.array(1.0 / 4096.0, dtype=np.float32)),
                _tp(bzn, np.array(0, dtype=np.int8)),
            ]
            self.nodes += [
                _np("DequantizeLinear", [wn, wsn, wzn], [wdq], wdq),
                _np("DequantizeLinear", [bn, bsn, bzn], [bdq], bdq),
            ]
            if share_key:
                self.shared[share_key] = (wdq, bdq)
        p0, p1 = (k[0] // 2) * d[0], (k[1] // 2) * d[1]
        co = self.uid("c")
        self.nodes.append(
            _np(
                "Conv",
                [x, wdq, bdq],
                [co],
                co,
                [
                    _ais("kernel_shape", [k[0], k[1]]),
                    _ais("strides", [s[0], s[1]]),
                    _ais("pads", [p0, p1, p0, p1]),
                    _ais("dilations", [d[0], d[1]]),
                ],
            )
        )
        cur = co
        if relu:
            r = self.uid("r")
            self.nodes.append(_np("Relu", [cur], [r], r))
            cur = r
        if quant_out:
            cur = self.qdq(cur, 1.0 / 32.0)
        return cur

    def res(self, x, c, d=1):
        y = self.conv(self.conv(x, c, c, 3, 1, d, True, True), c, c, 3, 1, d, False, True)
        a = self.uid("add")
        self.nodes.append(_np("Add", [x, y], [a], a))
        return self.qdq(a, 1.0 / 32.0)

    def cat(self, xs, sc=1.0 / 32.0):
        c = self.uid("cat")
        self.nodes.append(_np("Concat", xs, [c], c, [_ai("axis", 1)]))
        return self.qdq(c, sc)

    def up(self, x, skip, ic, sc_ch, oc, scale_hw=(2.0, 2.0)):
        sn = self.uid("rscales")
        self.inits.append(_tp(sn, np.array([1.0, 1.0, scale_hw[0], scale_hw[1]], dtype=np.float32)))
        u = self.uid("up")
        self.nodes.append(
            _np(
                "Resize",
                [x, "", sn],
                [u],
                u,
                [
                    _as("mode", "nearest"),
                    _as("coordinate_transformation_mode", "asymmetric"),
                    _as("nearest_mode", "floor"),
                ],
            )
        )
        u = self.qdq(u, 1.0 / 32.0)
        c = self.cat([u, skip], 1.0 / 32.0)
        return self.conv(c, ic + sc_ch, oc, 1, 1, 1, True, True)

    def xattn(self, qa, kb, vb, C, H, W):
        N = H * W
        sh_cn, sh_4d = self.uid("shcn"), self.uid("sh4d")
        self.inits += [
            _tp(sh_cn, np.array([1, C, N], dtype=np.int64)),
            _tp(sh_4d, np.array([1, C, H, W], dtype=np.int64)),
        ]
        qar, kbr, vbr = self.uid("qar"), self.uid("kbr"), self.uid("vbr")
        self.nodes += [
            _np("Reshape", [qa, sh_cn], [qar], qar),
            _np("Reshape", [kb, sh_cn], [kbr], kbr),
            _np("Reshape", [vb, sh_cn], [vbr], vbr),
        ]
        qat, vbt = self.uid("qat"), self.uid("vbt")
        self.nodes += [
            _np("Transpose", [qar], [qat], qat, [_ais("perm", [0, 2, 1])]),
            _np("Transpose", [vbr], [vbt], vbt, [_ais("perm", [0, 2, 1])]),
        ]
        mm1 = self.uid("mm1")
        self.nodes.append(_np("MatMul", [qat, kbr], [mm1], mm1))
        mm1q = self.qdq(mm1, 1.0 / 16.0)
        sm = self.uid("sm")
        self.nodes.append(_np("Softmax", [mm1q], [sm], sm, [_ai("axis", 2)]))
        smq = self.qdq(sm, 1.0 / 128.0)
        mm2 = self.uid("mm2")
        self.nodes.append(_np("MatMul", [smq, vbt], [mm2], mm2))
        mm2q = self.qdq(mm2, 1.0 / 32.0)
        ct = self.uid("ct")
        self.nodes.append(_np("Transpose", [mm2q], [ct], ct, [_ais("perm", [0, 2, 1])]))
        c4 = self.uid("c4")
        self.nodes.append(_np("Reshape", [ct, sh_4d], [c4], c4))
        return c4

    def out_q(self, x, name, sc=1.0 / 128.0):
        sn, zn = self.uid("os"), self.uid("oz")
        self.inits += [_tp(sn, np.array(sc, dtype=np.float32)), _tp(zn, np.array(0, dtype=np.int8))]
        self.nodes.append(_np("QuantizeLinear", [x, sn, zn], [name], f"q_{name}"))

    def save(self, path, gname, in_vis, out_vis):
        graph = (
            b"".join(_fb(1, n) for n in self.nodes)
            + _fb(2, gname)
            + b"".join(_fb(5, i) for i in self.inits)
            + b"".join(_fb(11, v) for v in in_vis)
            + b"".join(_fb(12, v) for v in out_vis)
        )
        proto = _fv(1, 9) + _fb(7, graph) + _fb(8, _fb(1, "") + _fv(2, 19))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(proto)
        print(f"Wrote {os.path.basename(path):28s} | {self.params/1e3:6.1f}K params | {len(proto)/1024:6.1f} KB | {len(self.nodes):3d} nodes")


def build_omni_candidate(
    path: str,
    name: str,
    c0: int = 16,
    c1: int = 32,
    c2: int = 64,
    c3: int = 96,
    flow_at: str = "dec1",
    use_gmflow: bool = True,
    s2_blocks: int = 2,
    dec1_res: bool = True,
    shared_siamese: bool = False,
):
    b = OmniGraphBuilder()
    xc = b.inp("in_curr", 1.0 / 128.0)
    xp = b.inp("in_prev", 1.0 / 128.0)
    xs = b.inp("in_state", 1.0 / 128.0)
    x = b.cat([xc, xp, xs], 1.0 / 128.0)

    # Shared SR+FG encoder: 640x360 -> 320x180 -> 160x90 -> 80x45
    s0 = b.conv(x, 32, c0, 3, 1, 1, True, True)
    s1 = b.res(b.conv(s0, c0, c1, 3, 2, 1, True, True), c1, 1)
    s2 = b.conv(s1, c1, c2, 3, 2, 1, True, True)
    for bi in range(s2_blocks):
        s2 = b.res(s2, c2, 2 if bi == 1 else 1)

    if use_gmflow:
        # Lightweight Siamese coarse motion pyramid -> 40x15 (600 tokens) GMFlow bidirectional cross-attention
        # Note: if shared_siamese=False, starts from xc/xp at 640x360 with stride 2->2->2->(3,2).
        m1c = b.conv(xc, 12, 16, 3, 2, 1, True, True, share_key="m1")
        m1p = b.conv(xp, 12, 16, 3, 2, 1, True, True, share_key="m1")
        m2c = b.conv(m1c, 16, 32, 3, 2, 1, True, True, share_key="m2")
        m2p = b.conv(m1p, 16, 32, 3, 2, 1, True, True, share_key="m2")
        m3c = b.conv(m2c, 32, 48, 3, 2, 1, True, True, share_key="m3")
        m3p = b.conv(m2p, 32, 48, 3, 2, 1, True, True, share_key="m3")
        m4c = b.conv(m3c, 48, 48, 3, (3, 2), 1, True, True, share_key="m4")  # 40x15
        m4p = b.conv(m3p, 48, 48, 3, (3, 2), 1, True, True, share_key="m4")  # 40x15
        qc = b.conv(m4c, 48, 32, 1, 1, 1, False, True, share_key="aq")
        qp = b.conv(m4p, 48, 32, 1, 1, 1, False, True, share_key="aq")
        vc = b.conv(m4c, 48, 32, 1, 1, 1, False, True, share_key="av")
        vp = b.conv(m4p, 48, 32, 1, 1, 1, False, True, share_key="av")
        w01 = b.xattn(qp, qc, vc, 32, 15, 40)
        w10 = b.xattn(qc, qp, vp, 32, 15, 40)
        g4 = b.conv(b.cat([m4p, m4c, w01, w10], 1.0 / 32.0), 48 + 48 + 32 + 32, c3, 3, 1, 1, True, True)
        s3_in = b.conv(s2, c2, c3, 3, 2, 1, True, True)
        s3 = b.res(b.up(g4, s3_in, c3, c3, c3, scale_hw=(3.0, 2.0)), c3, 1)
    else:
        # Pure conv 4-scale pyramid at 80x45 with multi-dilation d=1,2,4 (zero MatMul/Softmax!)
        s3 = b.conv(s2, c2, c3, 3, 2, 1, True, True)
        s3 = b.res(s3, c3, 1)
        s3 = b.res(s3, c3, 2)
        s3 = b.res(s3, c3, 4)

    # Unified decoder: 80x45 -> 160x90 -> 320x180 -> 640x360
    d2 = b.res(b.up(s3, s2, c3, c2, c2), c2, 1)
    u1 = b.up(d2, s1, c2, c1, c1)
    d1 = b.res(u1, c1, 1) if dec1_res else b.conv(u1, c1, c1, 3, 1, 1, True, True)
    d0 = b.conv(b.up(d1, s0, c1, c0, c0), c0, c0, 3, 1, 1, True, True)

    # SR Heads (640x360)
    b.out_q(b.conv(d0, c0, 27, 3, 1, 1, False, False), "out_res")
    b.out_q(b.conv(d0, c0, 8, 1, 1, 1, False, False), "out_state")

    # VFI Flow Head (16ch exact XDNA-VFI v1 interface!)
    if flow_at == "dec1":
        f_mid = b.conv(d1, c1, 24, 3, 1, 1, True, True)
        b.out_q(b.conv(f_mid, 24, 16, 3, 1, 1, False, False), "out_flow")
        flow_shape = [1, 16, 180, 320]
    else:
        f_mid = b.conv(d2, c2, 32, 3, 1, 1, True, True)
        b.out_q(b.conv(f_mid, 32, 16, 3, 1, 1, False, False), "out_flow")
        flow_shape = [1, 16, 90, 160]

    b.save(
        path,
        name,
        [
            _vi("in_curr", [1, 12, 360, 640]),
            _vi("in_prev", [1, 12, 360, 640]),
            _vi("in_state", [1, 8, 360, 640]),
        ],
        [
            _vi("out_res", [1, 27, 360, 640]),
            _vi("out_state", [1, 8, 360, 640]),
            _vi("out_flow", flow_shape),
        ],
    )


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/omni-sweep"
    os.makedirs(out_dir, exist_ok=True)
    build_omni_candidate(f"{out_dir}/omni_A_gmflow_320.onnx", "omni_A", c0=16, c1=32, c2=64, c3=96, flow_at="dec1", use_gmflow=True, s2_blocks=2, dec1_res=True)
    build_omni_candidate(f"{out_dir}/omni_B_gmflow_160.onnx", "omni_B", c0=16, c1=32, c2=64, c3=96, flow_at="dec2", use_gmflow=True, s2_blocks=2, dec1_res=True)
    build_omni_candidate(f"{out_dir}/omni_C_dil_320.onnx",    "omni_C", c0=16, c1=32, c2=64, c3=96, flow_at="dec1", use_gmflow=False, s2_blocks=2, dec1_res=True)
    build_omni_candidate(f"{out_dir}/omni_D_dil_160.onnx",    "omni_D", c0=16, c1=32, c2=64, c3=96, flow_at="dec2", use_gmflow=False, s2_blocks=2, dec1_res=True)
    build_omni_candidate(f"{out_dir}/omni_E_gmflow_fast.onnx","omni_E", c0=16, c1=24, c2=48, c3=80, flow_at="dec1", use_gmflow=True, s2_blocks=1, dec1_res=False)
    build_omni_candidate(f"{out_dir}/omni_F_dil_fast.onnx",   "omni_F", c0=16, c1=24, c2=48, c3=80, flow_at="dec2", use_gmflow=False, s2_blocks=1, dec1_res=False)


if __name__ == "__main__":
    main()
