"""Unit tests for Ally FrameGen Decky backend and Windows->Linux xclbin patcher."""
import asyncio
import io
import os
import struct
import sys
import tarfile
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "plugin"))
sys.path.insert(0, os.path.join(ROOT, "plugin", "bin"))

# Provide a minimal stub `decky` module when running outside Decky Loader.
if "decky" not in sys.modules:
    decky_stub = types.ModuleType("decky")

    class _Logger:
        def info(self, *a, **kw): pass
        def warning(self, *a, **kw): pass
        def error(self, *a, **kw): pass

    decky_stub.logger = _Logger()
    sys.modules["decky"] = decky_stub

import main as plugin_main  # noqa: E402
import patch_xclbin  # noqa: E402


def _pb_bytes(field_no: int, payload: bytes) -> bytes:
    tag = (field_no << 3) | 2
    return patch_xclbin.encode_varint(tag) + patch_xclbin.encode_varint(len(payload)) + payload


class TestConfigBackend(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self._orig_cfg_dir = plugin_main.CONFIG_DIR
        self._orig_cfg_path = plugin_main.CONFIG_PATH
        plugin_main.CONFIG_DIR = self._td.name
        plugin_main.CONFIG_PATH = os.path.join(self._td.name, "config.ini")

    def tearDown(self):
        plugin_main.CONFIG_DIR = self._orig_cfg_dir
        plugin_main.CONFIG_PATH = self._orig_cfg_path
        self._td.cleanup()

    def test_parse_and_clamp(self):
        self.assertEqual(plugin_main._parse_val("enabled", "1"), ("enabled", True))
        self.assertEqual(plugin_main._parse_val("enabled", "off"), ("enabled", False))
        self.assertEqual(plugin_main._parse_val("multiplier", "9"), ("multiplier", 4))
        self.assertEqual(plugin_main._parse_val("multiplier", "1"), ("multiplier", 2))
        self.assertEqual(plugin_main._parse_val("async_npu", "true"), ("async_npu", True))
        self.assertEqual(plugin_main._parse_val("present_mode", "game"), ("present_mode", "game"))
        self.assertEqual(plugin_main._parse_val("present_mode", "fifo"), ("present_mode", "fifo"))
        self.assertEqual(plugin_main._parse_val("model", "xdna_vfi"), ("model", "xdna_vfi"))
        self.assertEqual(plugin_main._parse_val("model", "dualpyr"), ("model", "dualpyr"))
        self.assertEqual(plugin_main._parse_val("edge_bilateral", "0"), ("edge_bilateral", False))
        self.assertEqual(plugin_main._parse_val("edge_bilateral", "1"), ("edge_bilateral", True))
        self.assertEqual(plugin_main._parse_val("upscale_enabled", "1"), ("upscale_enabled", True))
        self.assertEqual(plugin_main._parse_val("upscale_enabled", "off"), ("upscale_enabled", False))
        self.assertEqual(plugin_main._parse_val("upscale_npu", "0"), ("upscale_npu", False))
        self.assertEqual(plugin_main._parse_val("sr_npu", "on"), ("upscale_npu", True))
        self.assertEqual(plugin_main._parse_val("upscale_target", "1440p"), ("upscale_target", "1440p"))
        self.assertEqual(plugin_main._parse_val("upscale_target", "1080"), ("upscale_target", "1080p"))
        self.assertEqual(plugin_main._parse_val("upscale_target", "weird"), ("upscale_target", "auto"))
        self.assertEqual(plugin_main._parse_val("upscale_sharpness", "0.5"), ("upscale_sharpness", 0.5))
        self.assertEqual(plugin_main._parse_val("upscale_sharpness", "75"), ("upscale_sharpness", 0.75))
        self.assertEqual(plugin_main._parse_val("upscale_sharpness", "-5"), ("upscale_sharpness", 0.0))
        self.assertEqual(plugin_main._parse_val("split_screen", "1"), ("split_screen", True))
        self.assertEqual(plugin_main._parse_val("split", "off"), ("split_screen", False))

    def test_global_and_per_game_overrides(self):
        plugin = plugin_main.Plugin()
        asyncio.run(plugin.set_config({"enabled": False, "multiplier": 2, "model": "xdna_vfi"}, None))
        asyncio.run(plugin.set_config({"enabled": True, "multiplier": 3, "async_npu": False, "model": "dualpyr", "edge_bilateral": False, "upscale_enabled": True, "upscale_npu": False, "upscale_target": "1440p", "upscale_sharpness": 0.65, "split_screen": True}, "427410"))

        st_game = asyncio.run(plugin.get_state("427410"))
        self.assertTrue(st_game["has_override"])
        self.assertTrue(st_game["config"]["enabled"])
        self.assertEqual(st_game["config"]["multiplier"], 3)
        self.assertFalse(st_game["config"]["async_npu"])
        self.assertEqual(st_game["config"]["model"], "dualpyr")
        self.assertFalse(st_game["config"]["edge_bilateral"])
        self.assertTrue(st_game["config"]["upscale_enabled"])
        self.assertFalse(st_game["config"]["upscale_npu"])
        self.assertEqual(st_game["config"]["upscale_target"], "1440p")
        self.assertAlmostEqual(st_game["config"]["upscale_sharpness"], 0.65)
        self.assertTrue(st_game["config"]["split_screen"])
        self.assertFalse(st_game["global_config"]["enabled"])
        self.assertFalse(st_game["global_config"]["upscale_enabled"])
        self.assertTrue(st_game["global_config"]["upscale_npu"])
        self.assertFalse(st_game["global_config"]["split_screen"])
        self.assertEqual(st_game["global_config"]["upscale_target"], "auto")
        self.assertEqual(st_game["global_config"]["multiplier"], 2)
        self.assertEqual(st_game["global_config"]["model"], "xdna_vfi")
        self.assertTrue(st_game["global_config"]["edge_bilateral"])

        st_other = asyncio.run(plugin.get_state("999999"))
        self.assertFalse(st_other["has_override"])
        self.assertFalse(st_other["config"]["enabled"])
        self.assertEqual(st_other["config"]["multiplier"], 2)

        st_cleared = asyncio.run(plugin.clear_game_override("427410"))
        self.assertFalse(st_cleared["has_override"])
        self.assertFalse(st_cleared["config"]["enabled"])
        self.assertEqual(st_cleared["config"]["multiplier"], 2)

        with open(plugin_main.CONFIG_PATH, encoding="utf-8") as f:
            raw = f.read()
        self.assertIn("split_screen = 0", raw)
        self.assertNotIn("[app:427410]", raw)


class TestPatchXclbin(unittest.TestCase):
    def _build_fake_onnx(self, extra_nul: bool) -> bytes:
        # Synthetic axlf header: "xclbin2\0", m_header.m_length at offset 304.
        m_len = 384
        xclbin = bytearray(m_len)
        xclbin[0:8] = b"xclbin2\x00"
        struct.pack_into("<Q", xclbin, 304, m_len)
        if extra_nul:
            xclbin.append(0)
        xmodel = _pb_bytes(1, bytes(xclbin))

        tar_buf = io.BytesIO()
        with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
            ti = tarfile.TarInfo(name="compiled.AMD_AIE2P_4x8.xmodel")
            ti.size = len(xmodel)
            tf.addfile(ti, io.BytesIO(xmodel))
        tar_bytes = tar_buf.getvalue()
        # Pad tar beyond 4096 bytes to match real EPContext attribute size guard.
        if len(tar_bytes) < 5120:
            tar_bytes += b"\x00" * (5120 - len(tar_bytes))

        attr = _pb_bytes(1, b"ep_cache_context") + _pb_bytes(4, tar_bytes)
        node = _pb_bytes(4, b"EPContext") + _pb_bytes(5, attr)
        graph = _pb_bytes(1, node)
        return _pb_bytes(7, graph)

    def test_strips_single_trailing_nul_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "in.onnx")
            dst = os.path.join(td, "out.onnx")
            dst2 = os.path.join(td, "out2.onnx")

            with open(src, "wb") as f:
                f.write(self._build_fake_onnx(extra_nul=True))

            self.assertTrue(patch_xclbin.patch_onnx(src, dst))
            # Second pass must be a no-op.
            self.assertFalse(patch_xclbin.patch_onnx(dst, dst2))
            with open(dst, "rb") as f1, open(dst2, "rb") as f2:
                self.assertEqual(f1.read(), f2.read())


if __name__ == "__main__":
    unittest.main()
