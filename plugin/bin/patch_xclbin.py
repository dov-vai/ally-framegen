#!/usr/bin/env python3
"""Strip the 1-byte trailing NUL from embedded xclbin2 blobs inside Windows Ryzen AI 1.8.0.89
EPContext .onnx models so Linux XRT 2.26+ / Ryzen AI 1.9 VitisAIExecutionProvider loads them."""
import io
import os
import struct
import sys
import tarfile


def decode_varint(buf: bytes, pos: int):
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def encode_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def patch_pb_recursive(buf: bytes, patch_fn):
    pos = 0
    out = bytearray()
    changed = False
    n = len(buf)
    while pos < n:
        tag_start = pos
        tag, pos = decode_varint(buf, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            _, pos = decode_varint(buf, pos)
            out.extend(buf[tag_start:pos])
        elif wt == 1:
            pos += 8
            out.extend(buf[tag_start:pos])
        elif wt == 5:
            pos += 4
            out.extend(buf[tag_start:pos])
        elif wt == 2:
            ln, val_start = decode_varint(buf, pos)
            val = buf[val_start : val_start + ln]
            pos = val_start + ln
            new_val, sub_changed = patch_fn(fn, val)
            if sub_changed:
                changed = True
                out.extend(encode_varint(tag))
                out.extend(encode_varint(len(new_val)))
                out.extend(new_val)
            else:
                out.extend(buf[tag_start:pos])
        else:
            return buf, False
    return (bytes(out), True) if changed else (buf, False)


def strip_xclbin_nul(xmodel_bytes: bytes):
    def visitor(fn, val):
        if len(val) > 320 and val.startswith(b"xclbin2\x00"):
            m_len = struct.unpack_from("<Q", val, 304)[0]
            if len(val) == m_len + 1 and val[-1] == 0:
                return val[:-1], True
            return val, False
        if b"xclbin2\x00" in val:
            return patch_pb_recursive(val, visitor)
        return val, False

    return patch_pb_recursive(xmodel_bytes, visitor)


def patch_ep_tar(tar_bytes: bytes):
    tf_in = tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:*")
    members = tf_in.getmembers()
    xmodel_targets = {
        (m.linkname if (m.islnk() or m.issym()) else m.name)
        for m in members
        if m.name.endswith(".xmodel")
    }
    out_bio = io.BytesIO()
    tf_out = tarfile.open(fileobj=out_bio, mode="w", format=tarfile.GNU_FORMAT)
    patched_any = False
    for m in members:
        mc = tarfile.TarInfo(name=m.name)
        mc.type = m.type
        mc.mode = m.mode
        mc.uid = m.uid
        mc.gid = m.gid
        mc.mtime = m.mtime
        mc.uname = m.uname
        mc.gname = m.gname
        mc.linkname = m.linkname
        if m.isfile():
            data = tf_in.extractfile(m).read()
            if m.name in xmodel_targets:
                new_data, ch = strip_xclbin_nul(data)
                if ch:
                    data = new_data
                    patched_any = True
            mc.size = len(data)
            tf_out.addfile(mc, io.BytesIO(data))
        else:
            mc.size = 0
            tf_out.addfile(mc)
    tf_out.close()
    return out_bio.getvalue(), patched_any


def patch_onnx(in_path: str, out_path: str) -> bool:
    with open(in_path, "rb") as f:
        raw = f.read()

    def attr_visitor(fn, val):
        if fn == 4 and len(val) > 4096 and b"compiled.AMD_AIE2P" in val:
            return patch_ep_tar(val)
        return val, False

    def node_visitor(fn, val):
        if fn == 5 and b"ep_cache_context" in val:
            return patch_pb_recursive(val, attr_visitor)
        return val, False

    def graph_visitor(fn, val):
        if fn == 1 and b"EPContext" in val:
            return patch_pb_recursive(val, node_visitor)
        return val, False

    def model_visitor(fn, val):
        if fn == 7:
            return patch_pb_recursive(val, graph_visitor)
        return val, False

    patched, ok = patch_pb_recursive(raw, model_visitor)
    out_bytes = patched if ok else raw
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(out_bytes)
    os.replace(tmp, out_path)
    return ok


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: patch_xclbin.py <in.onnx> <out.onnx>")
    changed = patch_onnx(sys.argv[1], sys.argv[2])
    print("patched" if changed else "unchanged")
