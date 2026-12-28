#!/usr/bin/env python3
"""Streaming FITQ 1.0 -> REXL3 EXL3 pack builder for Qwen4-MoE.

Reads a `model.fitq` pack, decodes its rings/codebooks/Hadamard signs on CPU, and encodes every linear
listed by an REXL3 `--pack-layout` JSON with REXL3's own `libgb_quant.so` C ABI (the same encoder the
`rexl3-quant` CLI uses). Output is a normal EXL3 pack (`model.safetensors.index.json`, EXL3 trellis parts,
stored tensors, `ngram_rows.safetensors`) that stock `rexl3-serve` loads with `--allow-unvalidated-pack`.

Group mode: `--group <name>` writes `OUT/<name>.safetensors` and `OUT/manifests/<name>.json`.
`--assemble` merges manifests into the pack index/config and writes the ngram sidecar.
"""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fitq_loader as F  # noqa: E402

MUL1 = 0x83DCD12D
GROUP_EXPERT_RE = re.compile(r"^(.*)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$")
ORDER = [
    "chat_template.jinja", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "preprocessor_config.json", "processor_config.json",
    "video_preprocessor_config.json", "merges.txt", "vocab.json", "tiktoken.model",
]


def die(msg: str):
    print(f"[fitq-pack] ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def _load_cudart():
    names = [
        os.environ.get("CUDART_SO"),
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcudart.so",
    ]
    errs = []
    for n in names:
        if not n:
            continue
        try:
            return C.CDLL(n)
        except OSError as e:
            errs.append(f"{n}: {e}")
    die("cannot load libcudart; set CUDART_SO (" + "; ".join(errs) + ")")


class Quant:
    def __init__(self, lib_path: str):
        self.cudart = _load_cudart()
        self.cudart.cudaMalloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
        self.cudart.cudaMalloc.restype = C.c_int
        self.cudart.cudaFree.argtypes = [C.c_void_p]
        self.cudart.cudaFree.restype = C.c_int
        self.cudart.cudaMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
        self.cudart.cudaMemcpy.restype = C.c_int
        self.lib = C.CDLL(lib_path)
        self.lib.rexl3_quant_ctx_create.argtypes = [C.c_int, C.c_char_p, C.c_size_t]
        self.lib.rexl3_quant_ctx_create.restype = C.c_void_p
        self.lib.rexl3_quant_ctx_destroy.argtypes = [C.c_void_p]
        self.lib.rexl3_quant_last_error.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t]
        self.lib.rexl3_quant_last_error.restype = C.c_size_t
        self.lib.rexl3_quant_prepare_dev.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint64, C.c_void_p, C.c_double, C.c_int, C.c_int]
        self.lib.rexl3_quant_prepare_dev.restype = C.c_void_p
        self.lib.rexl3_quant_prepared_destroy.argtypes = [C.c_void_p]
        self.lib.rexl3_quant_prepared_uncalibrated.argtypes = [C.c_void_p]
        self.lib.rexl3_quant_prepared_uncalibrated.restype = C.c_int
        self.lib.rexl3_quant_encode_batch_dev.argtypes = [
            C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
            C.c_size_t, C.c_size_t, C.c_double, C.c_size_t, C.c_int, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_int,
            C.POINTER(C.c_void_p), C.POINTER(C.c_void_p), C.POINTER(C.c_void_p), C.POINTER(C.c_void_p),
            C.POINTER(C.c_double), C.c_int, C.c_int, C.POINTER(C.c_int),
        ]
        self.lib.rexl3_quant_encode_batch_dev.restype = C.c_int
        self.ctx = None
        self._err = C.create_string_buffer(512)
        self._hbuf = {}
        self._prep = {}
        self._t0 = time.time()

    def _errmsg(self):
        self.lib.rexl3_quant_last_error(self.ctx, self._err, len(self._err))
        return self._err.value.decode("utf-8", "replace")

    def open(self):
        self.ctx = self.lib.rexl3_quant_ctx_create(0, self._err, len(self._err))
        if not self.ctx:
            die(f"rexl3_quant_ctx_create: {self._err.value.decode()}")
        print(f"[quant] ctx opened ({time.time()-self._t0:.1f}s)", flush=True)

    def prepared(self, k: int):
        if k in self._prep:
            return self._prep[k]
        if k % 128 != 0:
            die(f"k {k} is not a multiple of 128")
        h = np.eye(k, dtype=np.float32)
        dev = C.c_void_p()
        rc = self.cudart.cudaMalloc(C.byref(dev), h.nbytes)
        if rc != 0:
            die(f"cudaMalloc identity {k}: {rc}")
        rc = self.cudart.cudaMemcpy(dev, C.c_void_p(h.ctypes.data), h.nbytes, 1)
        if rc != 0:
            die(f"cudaMemcpy identity {k}: {rc}")
        p = self.lib.rexl3_quant_prepare_dev(self.ctx, dev, k, 1, None, 0.025, 1, 1)
        # keep identity device allocation alive; only one per distinct k is small
        self._hbuf[k] = dev
        if not p:
            die(f"prepare identity k={k}: {self._errmsg()}")
        u = self.lib.rexl3_quant_prepared_uncalibrated(p)
        if u != 0:
            die(f"identity Hessian k={k} unexpectedly uncalibrated code {u}")
        self._prep[k] = p
        return p

    def encode_batch(self, mats: list[np.ndarray], k: int, n: int, bits: float, batch: int = 32):
        """mats: list of [k, n] contiguous float32 arrays (W = in x out). Returns list of
        (trellis_i16_bytes, suh_u16_bytes, svh_u16_bytes)."""
        out = []
        prep = self.prepared(k)
        words = (k // 16) * (n // 16) * int(round(16 * bits))
        for base in range(0, len(mats), batch):
            chunk = mats[base:base + batch]
            B = len(chunk)
            wptrs = (C.c_void_p * B)(*[C.c_void_p(x.ctypes.data) for x in chunk])
            pp = (C.c_void_p * B)(*[prep] * B)
            trs = [np.empty(words, dtype=np.int16) for _ in chunk]
            tptrs = (C.c_void_p * B)(*[C.c_void_p(x.ctypes.data) for x in trs])
            suhs = [np.empty(k, dtype=np.uint16) for _ in chunk]
            suptrs = (C.c_void_p * B)(*[C.c_void_p(x.ctypes.data) for x in suhs])
            svhs = [np.empty(n, dtype=np.uint16) for _ in chunk]
            svptrs = (C.c_void_p * B)(*[C.c_void_p(x.ctypes.data) for x in svhs])
            errs = np.empty(B, dtype=np.float64)
            unc = np.empty(B, dtype=np.int32)
            rc = self.lib.rexl3_quant_encode_batch_dev(
                self.ctx, B, pp, wptrs, None, k, n, bits, 128, 1, 2, 0, 1, 1, 0,
                tptrs, suptrs, svptrs, None,
                errs.ctypes.data_as(C.POINTER(C.c_double)), 0, 0,
                unc.ctypes.data_as(C.POINTER(C.c_int)),
            )
            if rc != 0:
                die(f"encode_batch k={k} n={n} bits={bits} B={B}: {self._errmsg()}")
            for i in range(B):
                out.append((trs[i].tobytes(), suhs[i].tobytes(), svhs[i].tobytes()))
            print(f"[quant] encoded {base+B}/{len(mats)} k={k} n={n} bits={bits} "
                  f"proxy_err_mean={float(errs.mean()):.3e} uncal={int(unc.max())} elapsed={time.time()-self._t0:.1f}s", flush=True)
        return out

    def close(self):
        for p in self._prep.values():
            self.lib.rexl3_quant_prepared_destroy(p)
        for dev in self._hbuf.values():
            self.cudart.cudaFree(dev)
        if self.ctx:
            self.lib.rexl3_quant_ctx_destroy(self.ctx)
            self.ctx = None


class Decoder:
    """FITQ record decoder with exact/plain8/packed/int8row support and per-group caching."""
    def __init__(self, pack: F.FitqPack, dev="cpu"):
        self.p = pack
        self.dev = torch.device(dev)
        self.cache = {}
        self.expert_cache = {}

    def exact(self, name):
        if name not in self.cache:
            self.cache[name] = F.decode_exact(self.p, name, self.dev)
        return self.cache[name]

    def matrix(self, name):
        if name not in self.cache:
            rec = self.p.records[name]
            if rec["kind"] == "int8row":
                R, Cc = int(rec["shape"][0]), int(rec["shape"][1])
                u8 = torch.from_numpy(self.p.part_numpy(name, "u8", "u1", count=R * Cc).reshape(R, Cc).copy())
                sc = torch.from_numpy(self.p.part_numpy(name, "scale", "<f2", count=R).copy()).float()
                self.cache[name] = ((u8.float() - 128.0) * sc[:, None]).to(torch.bfloat16)
            elif rec["kind"] in ("plain8", "packed"):
                self.cache[name] = F.decode_matrix_group(self.p, [(name, rec)], self.dev, torch.bfloat16)[0].cpu()
            elif rec["kind"] == "exact":
                t = F.decode_exact(self.p, name, self.dev)
                self.cache[name] = t.to(torch.bfloat16) if t.is_floating_point() else t
            else:
                die(f"unsupported record kind {rec['kind']} for {name}")
        return self.cache[name]

    def decode_experts(self, prefix):
        """Decode all experts under `<prefix>.mlp.experts.<e>.{gate_up,down}` -> dict part -> stacked BF16 CPU tensor."""
        if prefix in self.expert_cache:
            return self.expert_cache[prefix]
        parts = {}
        for name, rec in self.p.records.items():
            if rec["kind"] == "signs" or not name.startswith(prefix + ".mlp.experts."):
                continue
            rest = name[len(prefix + ".mlp.experts."):]
            bits = rest.split(".")
            if len(bits) < 2:
                continue
            try:
                e = int(bits[0])
            except ValueError:
                continue
            part = bits[1]
            if part.endswith(".weight"):
                part = part[:-7]
            if part not in ("gate_up", "down"):
                continue
            parts.setdefault(part, []).append((e, name, rec))
        out = {}
        for part, entries in parts.items():
            entries.sort(key=lambda x: x[0])
            if len(entries) != 256:
                die(f"{prefix}: {part} has {len(entries)} experts, expected 256")
            shape = tuple(int(x) for x in entries[0][2]["shape"])
            outw = torch.empty((256,) + shape, dtype=torch.bfloat16)
            for start in range(0, len(entries), 32):
                ch = entries[start:start + 32]
                groups = {}
                for e, n, r in ch:
                    groups.setdefault(F._group_key(r), []).append((e, n, r))
                for g in groups.values():
                    ids = [e for e, _, _ in g]
                    dec = F.decode_matrix_group(self.p, [(n, r) for _, n, r in g], self.dev, torch.bfloat16).cpu()
                    outw.index_copy_(0, torch.tensor(ids, dtype=torch.long), dec)
            out[part] = outw
        if set(out) != {"gate_up", "down"}:
            die(f"{prefix}: expert records incomplete: {sorted(out)}")
        self.expert_cache[prefix] = out
        return out

    def drop(self, name):
        self.cache.pop(name, None)


def group_of(entry: dict) -> str | None:
    kind = entry["kind"]
    if kind not in ("exl3", "stored"):
        return None
    name = entry["name"]
    m = re.match(r"^model\.language_model\.layers\.(\d+)\.", name)
    if m:
        return f"layer-{int(m.group(1)):02d}"
    if name.startswith("model.visual."):
        return "vision"
    if name.startswith("mtp."):
        return "mtp"
    return "global"


def entries_by_group(layout: dict) -> dict[str, list[dict]]:
    groups = {}
    for e in layout["tensors"]:
        g = group_of(e)
        if g is not None:
            groups.setdefault(g, []).append(e)
    return groups


def bits_for(entry: dict, bits_map: dict[str, float]) -> float:
    role = entry.get("role", "")
    return float(bits_map.get(role, 8.0))


def target_dtype(entry: dict) -> str:
    return entry.get("write") or (entry.get("dtypes") or ["BF16"])[0]


def store_pack_modern(name: str) -> str:
    """Map FITQ/source ngram parameter names to the modern pack-layout names."""
    g = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    s = "model.language_model.layers.1.ple.ple_embedding."
    return {
        s + "ngram_heads_offsets": g + "head_offsets",
        s + "ngram_heads_vocab_sizes": g + "head_vocab_sizes",
        s + "layer_multipliers": g + "layer_multipliers",
        g + "layer_multipliers": g + "layer_multipliers",
    }.get(name, name)


def decode_stored_bytes(dec: Decoder, entry: dict) -> bytes:
    name = entry["name"]
    shape = list(entry.get("shape", []))
    want = target_dtype(entry)
    if name.endswith("ngram_embedding.head_bias") and name not in dec.p.records:
        heads = 16
        row = 128
        # find row width from table shard if present
        for n, r in dec.p.records.items():
            if ".ngram_embedding.shard_0.weight" in n:
                row = int(r["shape"][1]); break
        z = np.zeros(heads * row, dtype=np.uint16)
        return z.tobytes()
    aliases = {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_offsets": "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_vocab_sizes": "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.layer_multipliers": "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
    }
    src = aliases.get(name, name)
    if src not in dec.p.records:
        die(f"stored tensor {name}: no FITQ record/source (looked for {src})")
    rec = dec.p.records[src]
    if rec["kind"] == "exact":
        t = dec.exact(src)
        if t.dtype in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8, torch.bool):
            if want == "I64":
                a = t.detach().cpu().numpy().astype("<i8", copy=False)
                return a.tobytes()
            die(f"stored integer {name}: expected {want}, got exact {t.dtype}")
        if want == "I64":
            die(f"stored {name}: target I64 from floating FITQ tensor")
        if want == "F16":
            x = t.detach().cpu().to(torch.float16).contiguous().view(torch.int16).numpy().view(np.uint16)
            return x.astype("<u2", copy=False).tobytes()
        if want == "BF16":
            x = t.detach().cpu().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
            return x.astype("<u2", copy=False).tobytes()
        die(f"stored {name}: unsupported target dtype {want}")
    if rec["kind"] == "int8row":
        x = dec.matrix(src)
        if want == "BF16":
            return x.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2", copy=False).tobytes()
        if want == "F16":
            x2 = x.to(torch.float16).contiguous()
            return x2.view(torch.int16).numpy().view(np.uint16).astype("<u2", copy=False).tobytes()
        die(f"stored {name}: unsupported target dtype {want} for int8row")
    if rec["kind"] in ("plain8", "packed"):
        x = dec.matrix(src)
        if want == "BF16":
            return x.contiguous().view(torch.int16).numpy().view(np.uint16).astype("<u2", copy=False).tobytes()
        if want == "F16":
            x2 = x.to(torch.float16).contiguous()
            return x2.view(torch.int16).numpy().view(np.uint16).astype("<u2", copy=False).tobytes()
        die(f"stored {name}: unsupported target dtype {want}")
    die(f"stored {name}: unsupported FITQ record kind {rec['kind']}")


def decode_exl3_weight(dec: Decoder, entry: dict, expert_tensors: dict | None):
    name = entry["name"]
    m = GROUP_EXPERT_RE.match(name)
    if m:
        pre, eid, part = m.group(1), int(m.group(2)), m.group(3)
        if expert_tensors is None:
            die(f"{name}: expert linear outside layer/mtp group")
        if part == "gate_proj":
            w = expert_tensors["gate_up"][eid, :512, :]
        elif part == "up_proj":
            w = expert_tensors["gate_up"][eid, 512:, :]
        else:
            w = expert_tensors["down"][eid]
        return w
    src = name + ".weight"
    if src not in dec.p.records:
        die(f"{name}: missing FITQ record {src}")
    rec = dec.p.records[src]
    if rec["kind"] == "exact":
        t = dec.exact(src)
        return t.to(torch.bfloat16)
    return dec.matrix(src)


def encode_group(group: str, entries: list[dict], model_dir: str, layout: dict, out_dir: str, bits_spec: dict[str, float], batch: int = 32):
    model_dir = os.path.abspath(model_dir)
    out_dir = os.path.abspath(out_dir)
    shard_dir = out_dir
    man_dir = os.path.join(out_dir, "manifests")
    os.makedirs(shard_dir, exist_ok=True)
    os.makedirs(man_dir, exist_ok=True)
    pack = F.open_pack(model_dir)
    F.PACK = pack
    dec = Decoder(pack, "cpu")
    lib = os.environ.get("GB_QUANT_SO")
    if not lib:
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (
            os.path.join(here, "libgb_quant.so"),
            os.path.join(here, "..", "target", "release", "libgb_quant.so"),
            os.path.join(here, "..", "target", "release", "deps", "libgb_quant.so"),
        ):
            if os.path.isfile(cand):
                lib = cand
                break
    if not lib or not os.path.isfile(lib):
        die("libgb_quant.so not found; set GB_QUANT_SO or build `cargo build --release -p gb-quant`")
    q = Quant(lib)
    q.open()
    try:
        ex = None
        if group.startswith("layer-"):
            li = int(group.split("-")[1])
            ex = dec.decode_experts(f"model.language_model.layers.{li}")
            print(f"[{group}] decoded experts ({time.time()-q._t0:.1f}s)", flush=True)
        elif group == "mtp" and any(".mlp.experts." in e["name"] for e in entries):
            ex = dec.decode_experts("mtp.layers.0")
            print(f"[{group}] decoded MTP experts ({time.time()-q._t0:.1f}s)", flush=True)

        # Build tasks in layout order. Batch exl3 entries by (k,n,bits) per group.
        results = {}  # entry name -> parts tuple
        stored_vals = {}
        tasks = {}
        for idx, e in enumerate(entries):
            if e["kind"] == "exl3":
                k, n = int(e["k"]), int(e["n"])
                b = bits_for(e, bits_spec)
                tasks.setdefault((k, n, b), []).append((idx, e))
            elif e["kind"] == "stored":
                stored_vals[e["name"]] = decode_stored_bytes(dec, e)
            else:
                die(f"unexpected layout kind {e['kind']} in group {group}")
        for (k, n, b), lst in tasks.items():
            # decode weights and batch encode; decode in chunks to bound memory
            mats = []
            names = []
            for _, e in lst:
                w = decode_exl3_weight(dec, e, ex)
                # W for C ABI is [k, n] row-major f32
                wm = w.to(torch.float32).transpose(0, 1).contiguous().numpy()
                if wm.shape != (k, n):
                    die(f"{e['name']}: weight shape {tuple(w.shape)} vs layout k={k} n={n}")
                mats.append(wm)
                names.append(e["name"])
            # free caches aggressively for large layers after decoding? Keep expert cache until all tasks done
            out = q.encode_batch(mats, k, n, b, batch=batch)
            for nm, parts in zip(names, out):
                results[nm] = (b,) + parts
            del mats, names, out
        # Write shard in layout order
        tensors = []
        for e in entries:
            nm = e["name"]
            if e["kind"] == "stored":
                raw = stored_vals[nm]
                shape = [int(x) for x in e.get("shape", [])]
                dtype = target_dtype(e)
                tensors.append((nm, dtype, shape, raw))
            else:
                b, tr, suh, svh = results[nm]
                k, n = int(e["k"]), int(e["n"])
                tensors.append((nm + ".trellis", "I16", [k // 16, n // 16, int(16 * b)], tr))
                tensors.append((nm + ".suh", "F16", [k], suh))
                tensors.append((nm + ".svh", "F16", [n], svh))
                tensors.append((nm + ".mul1", "I32", [], MUL1.to_bytes(4, "little", signed=False)))
        # safetensors header
        header = {}
        off = 0
        for nm, dt, shape, raw in tensors:
            header[nm] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
            off += len(raw)
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        hb += b" " * ((8 - len(hb) % 8) % 8)
        shard_name = f"{group}.safetensors"
        path = os.path.join(shard_dir, shard_name)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(len(hb).to_bytes(8, "little"))
            f.write(hb)
            for nm, dt, shape, raw in tensors:
                f.write(raw)
        os.replace(tmp, path)
        names = [t[0] for t in tensors]
        manifest = {
            "group": group, "shard": shard_name, "bytes": os.path.getsize(path),
            "tensors": {nm: len(raw) for nm, dt, shape, raw in tensors},
            "names": names,
        }
        with open(os.path.join(man_dir, group + ".json"), "w") as f:
            json.dump(manifest, f)
        print(f"[{group}] wrote {shard_name} {os.path.getsize(path)/1e6:.1f} MB tensors={len(names)} elapsed={time.time()-q._t0:.1f}s", flush=True)
    finally:
        q.close()
        pack.close()


def ngram_tables(pack: F.FitqPack, cfg: dict):
    text = cfg.get("text_config", cfg)
    layer = int(text.get("ple_layer_ids", [2])[0]) - 1
    stage = f"model.language_model.layers.{layer}.ple.ple_embedding"
    prefix = f"{stage}.ngram_embedding"
    shards = {}
    for name, rec in pack.records.items():
        if name.startswith(prefix + ".shard_") and name.endswith(".weight"):
            sid = int(name[len(prefix + ".shard_"):-len(".weight")])
            shards[sid] = (name, rec)
    if sorted(shards) != list(range(128)):
        die(f"expected 128 table shards, found {len(shards)}")
    return stage, prefix, shards


def ff32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even f32 -> bf16 uint16 (finite values)."""
    u = x.astype(np.float32, copy=False).view(np.uint32)
    # round to nearest even: add 0x7fff + lsb
    u = u + np.uint32(0x7fff) + ((u >> np.uint32(16)) & np.uint32(1))
    return (u >> np.uint32(16)).astype(np.uint16)


def make_ngram_sidecar(model_dir: str, out_dir: str):
    model_dir = os.path.abspath(model_dir)
    out_dir = os.path.abspath(out_dir)
    pack = F.open_pack(model_dir)
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    stage, prefix, shards = ngram_tables(pack, cfg)
    text = cfg.get("text_config", cfg)
    heads = (int(text.get("ngram_size", 3)) - 1) * int(text.get("heads_per_ngram", 8))
    row_dim = int(shards[0][1]["shape"][1])
    # parameters
    params = []
    for modern, src_candidates in [
        ("head_offsets", [prefix + ".ngram_heads_offsets", stage + ".ngram_heads_offsets", prefix + ".head_offsets"]),
        ("head_vocab_sizes", [prefix + ".ngram_heads_vocab_sizes", stage + ".ngram_heads_vocab_sizes", prefix + ".head_vocab_sizes"]),
        ("layer_multipliers", [prefix + ".layer_multipliers", stage + ".layer_multipliers"]),
    ]:
        found = next((s for s in src_candidates if s in pack.records), None)
        if found is None:
            die(f"ngram parameter {modern} missing")
        t = F.decode_exact(pack, found, "cpu")
        a = t.detach().cpu().numpy().astype("<i8", copy=False)
        params.append((prefix + "." + modern, "I64", [int(a.size)], a.tobytes()))
    # head bias zeros F16
    z = np.zeros(heads * row_dim, dtype=np.uint16)
    params.append((prefix + ".head_bias", "F16", [heads, row_dim], z.tobytes()))
    # plan header for 128 shards + params
    entries = []
    for i in range(128):
        _, rec = shards[i]
        shape = [int(x) for x in rec["shape"]]
        entries.append((prefix + f".shard_{i}.weight", "BF16", shape))
    for nm, dt, shape, raw in params:
        entries.append((nm, dt, shape))
    header = {}
    off = 0
    for nm, dt, shape in entries:
        esz = 8 if dt == "I64" else 2
        nb = int(np.prod(shape)) * esz
        header[nm] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    total_rows = sum(int(shards[i][1]["shape"][0]) for i in range(128))
    header["__metadata__"] = {
        "format": "ngram_rows_bf16",
        "rows": str(total_rows),
        "shard_rows": str(int(shards[0][1]["shape"][0])),
        "row_dim": str(row_dim),
    }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    path = os.path.join(out_dir, "ngram_rows.safetensors")
    tmp = path + ".tmp"
    t0 = time.time()
    with open(tmp, "wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)
        for i in range(128):
            name, rec = shards[i]
            R, Cc = int(rec["shape"][0]), int(rec["shape"][1])
            kind = rec["kind"]
            if kind == "exact":
                dtype_name = str(rec.get("dtype", "")).upper()
                if dtype_name == "BF16":
                    raw_u16 = pack.part_numpy(name, "data", "<u2", count=R * Cc).reshape(R, Cc)
                    for r0 in range(0, R, 65536):
                        r1 = min(R, r0 + 65536)
                        f.write(raw_u16[r0:r1].tobytes())
                else:
                    t = F.decode_exact(pack, name, "cpu").to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
                    f.write(t.tobytes())
            elif kind == "int8row":
                u8 = pack.part_numpy(name, "u8", "u1", count=R * Cc).reshape(R, Cc)
                sc = pack.part_numpy(name, "scale", "<f2", count=R).astype(np.float32)
                for r0 in range(0, R, 65536):
                    r1 = min(R, r0 + 65536)
                    x = (u8[r0:r1].astype(np.float32) - np.float32(128.0)) * sc[r0:r1, None]
                    f.write(ff32_to_bf16_u16(x).tobytes())
            else:
                die(f"unsupported ngram table shard kind {kind!r} for {name}")
            if i % 16 == 0:
                print(f"[ngram] shard {i}/127 elapsed={time.time()-t0:.1f}s", flush=True)
        for _, _, _, raw in params:
            f.write(raw)
    os.replace(tmp, path)
    print(f"[ngram] wrote {path} {os.path.getsize(path)/1e9:.2f} GB elapsed={time.time()-t0:.1f}s", flush=True)


def assemble(model_dir: str, layout: dict, out_dir: str, name: str, bits_spec: dict[str, float]):
    model_dir = os.path.abspath(model_dir)
    out_dir = os.path.abspath(out_dir)
    man_dir = os.path.join(out_dir, "manifests")
    expected = {}
    for e in layout["tensors"]:
        if e["kind"] == "exl3":
            for s in ("trellis", "suh", "svh", "mul1"):
                expected[e["name"] + "." + s] = None
        elif e["kind"] == "stored":
            expected[e["name"]] = None
        # packed_rows/sidecar excluded
    weight_map = {}
    total = 0
    header_sha = {}
    for fn in sorted(os.listdir(man_dir)):
        if not fn.endswith(".json"):
            continue
        m = json.load(open(os.path.join(man_dir, fn)))
        shard = m["shard"]
        for nm, sz in m["tensors"].items():
            if nm not in expected:
                die(f"manifest tensor {nm} not in layout")
            if nm in weight_map:
                die(f"duplicate tensor {nm}")
            weight_map[nm] = shard
            total += int(sz)
    missing = [k for k, v in expected.items() if k not in weight_map]
    if missing:
        die(f"missing {len(missing)} tensors, first: {missing[:5]}")
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=2)
        f.write("\n")
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    # weighted average bits over exl3 linears
    bits_sum = 0.0
    params = 0.0
    head_bits = None
    for e in layout["tensors"]:
        if e["kind"] != "exl3":
            continue
        p = int(e["k"]) * int(e["n"])
        b = bits_for(e, bits_spec)
        bits_sum += p * b
        params += p
        if e.get("role") == "head":
            head_bits = b
    qcfg = {
        "quant_method": "exl3",
        "version": "0.1.5",
        "bits": round(bits_sum / params, 2) if params else 0,
        "codebook": "mul1",
        "quantizer": {
            "tool": "fitq_stream_pack.py",
            "encoder": "libgb_quant built from REXL3 source (FITQ 1.0 source decode)",
            "layout_sha256": layout.get("sha256"),
            "bits": bits_spec,
        },
    }
    if head_bits is not None:
        qcfg["head_bits"] = head_bits
    cfg["quantization_config"] = qcfg
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    for f in ORDER:
        p = os.path.join(model_dir, f)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(out_dir, f))
    for f in ("LICENSE",):
        p = os.path.join(model_dir, f)
        if os.path.isfile(p):
            shutil.copy2(p, os.path.join(out_dir, f))
    report = {
        "schema": "rexl3.pack.v1",
        "name": name,
        "family": layout.get("family"),
        "layout_sha256": layout.get("sha256"),
        "linears": sum(1 for e in layout["tensors"] if e["kind"] == "exl3"),
        "tensors": len(weight_map),
        "bytes": total,
        "bits": bits_spec,
        "source": "FITQ (fitq_stream_pack.py; 1.0 .fitq or 2.0 folder)",
        "shards": sorted(set(weight_map.values())),
    }
    with open(os.path.join(out_dir, "rexl3-pack.json"), "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(f"[assemble] index tensors={len(weight_map)} bytes={total/1e9:.2f}GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", help="encode one group and write its shard/manifest")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--ngram", action="store_true", help="write ngram_rows.safetensors")
    ap.add_argument("--name", default="Qwen4-35B-A3B-Kearuga-REXL3")
    ap.add_argument("--bits", default="expert=8,attention=8,shared_expert=8,head=8,mtp=8")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--list-groups", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))
    layout = json.load(open(args.layout))
    bits_spec = {}
    for kv in args.bits.split(","):
        if not kv:
            continue
        r, b = kv.split("=", 1)
        bits_spec[r] = float(b)
    groups = entries_by_group(layout)
    if args.list_groups:
        for g in sorted(groups):
            print(g, len(groups[g]))
        return
    if args.group:
        if args.group not in groups:
            die(f"unknown group {args.group}; groups: {sorted(groups)}")
        encode_group(args.group, groups[args.group], args.model, layout, args.out, bits_spec, batch=args.batch)
        return
    if args.ngram:
        make_ngram_sidecar(args.model, args.out)
        return
    if args.assemble:
        assemble(args.model, layout, args.out, args.name, bits_spec)
        return
    die("choose --group, --ngram, --assemble, or --list-groups")


if __name__ == "__main__":
    main()
