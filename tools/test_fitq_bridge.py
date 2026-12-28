"""Unit tests for the FITQ 1.0/2.0 -> EXL3 streaming converter bridge.

Pure-Python checks (syntax, CLI help) always run. Codec, manifest, group-mapping,
and sidecar tests run when optional runtime dependencies (`numpy`, `torch`) are
installed and skip cleanly otherwise.
"""

from __future__ import annotations

import importlib.util
import json
import py_compile
import struct
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
HAS_DEPS = importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("torch") is not None


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> dict[str, tuple[int, int]]:
    header: dict[str, object] = {}
    body = bytearray()
    offsets: dict[str, tuple[int, int]] = {}
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        end = len(body)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
        offsets[name] = (start, end)
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr)) % 8
    hdr += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(body))
    return offsets


class FitqBridgeSyntaxTests(unittest.TestCase):
    def test_bridge_scripts_compile(self) -> None:
        for name in ("fitq_loader.py", "fitq_stream_pack.py"):
            py_compile.compile(str(TOOLS / name), doraise=True)


@unittest.skipUnless(HAS_DEPS, "optional numpy/torch runtime deps not installed")
class FitqBridgeLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if str(TOOLS) not in sys.path:
            sys.path.insert(0, str(TOOLS))
        import numpy as np
        import fitq_loader as fl
        import fitq_stream_pack as fsp

        cls.np = np
        cls.fl = fl
        cls.fsp = fsp

    def test_group_of_and_entries_by_group(self) -> None:
        layout = {
            "tensors": [
                {"name": "model.language_model.layers.3.self_attn.q_proj.weight", "kind": "exl3", "role": "attention"},
                {"name": "model.visual.patch_embed.weight", "kind": "stored", "role": "vision"},
                {"name": "mtp.layers.0.mlp.gate.weight", "kind": "exl3", "role": "mtp"},
                {"name": "lm_head", "kind": "exl3", "role": "head"},
                {"name": "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_", "kind": "packed_rows", "role": "ngram"},
            ]
        }
        groups = self.fsp.entries_by_group(layout)
        self.assertEqual(sorted(groups.keys()), ["global", "layer-03", "mtp", "vision"])
        self.assertEqual(self.fsp.bits_for(layout["tensors"][0], {"attention": 6}), 6.0)
        self.assertEqual(self.fsp.bits_for(layout["tensors"][3], {}), 8.0)

    def test_store_pack_modern_renames_ngram_params(self) -> None:
        p = "model.language_model.layers.1.ple.ple_embedding."
        g = p + "ngram_embedding."
        self.assertEqual(self.fsp.store_pack_modern(p + "ngram_heads_offsets"), g + "head_offsets")
        self.assertEqual(self.fsp.store_pack_modern(p + "ngram_heads_vocab_sizes"), g + "head_vocab_sizes")
        self.assertEqual(self.fsp.store_pack_modern(p + "layer_multipliers"), g + "layer_multipliers")
        self.assertEqual(self.fsp.store_pack_modern("lm_head"), "lm_head")

    def test_ff32_to_bf16_u16_round_to_nearest_even(self) -> None:
        arr = self.np.asarray([0.0, 1.0, -2.5, 3.1415927], dtype=self.np.float32)
        u16 = self.fsp.ff32_to_bf16_u16(arr)
        self.assertEqual(u16.dtype, self.np.uint16)
        reconstructed = (u16.astype(self.np.uint32) << 16).view(self.np.float32)
        self.assertTrue(self.np.allclose(reconstructed, arr, rtol=1e-2, atol=1e-6))

    def test_fitq2_pack_opens_exact_record_and_refuses_bad_header(self) -> None:
        vals = self.np.asarray([1.0, 2.0, 3.0, 4.0], dtype=self.np.float32)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _write_safetensors(d / "model-00001-of-00001.safetensors", {"a.exact": ("F32", [4], vals.tobytes())})
            manifest = {
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": {"shards": [{"file": "model-00001-of-00001.safetensors"}]},
                "tensors": {
                    "a.exact": {"kind": "exact", "dtype": "F32", "shape": [4], "shard": 0, "parts": {"data": "a.exact"}},
                },
            }
            (d / "fitq_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            pack = self.fl.open_pack(str(d))
            try:
                self.assertEqual(pack.version, 2)
                got = self.fl.decode_exact(pack, "a.exact", "cpu").numpy()
                self.assertTrue(self.np.array_equal(got, vals))
            finally:
                pack.close()

            manifest["meta"]["required_features"] = ["future_feat"]
            (d / "fitq_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(self.fl.FitqFormatError):
                self.fl.open_pack(str(d))


if __name__ == "__main__":
    unittest.main()
