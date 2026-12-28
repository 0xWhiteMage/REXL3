# Qwen4-35B-A3B Kearuga FITQ 2.0 (5.70 bpw) — FITQ → EXL3 bridge recipe

[0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw](https://huggingface.co/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw)
is a clean-base `Qwen4-35B-A3B` quantized with FITQ 2.0 at 5.70 bpw: 20 shards, 63.8 GiB on disk,
24.82 GiB of text decoder weights plus a 38.15 GiB exact-BF16 PLE n-gram table.

REXL3 serves **EXL3 packs only** — it does not load a FITQ 2.0 folder directly. The scripts on this
branch (`tools/fitq_loader.py`, `tools/fitq_stream_pack.py`) stream the FITQ 2.0 container through
REXL3's own EXL3 encoder (`libgb_quant.so`) and build an EXL3 pack that stock `rexl3-serve` loads.

> **This is a lossy re-quantization, not a code-preserving transcode.** FITQ records (`fq5`, `fq6`,
  `plain8`, `exact`) are decoded to BF16 on CPU and re-encoded from scratch as EXL3 trellis at the
  per-role bit widths you pass with `--bits`. There is no `fq5`/`fq6` → EXL3 width mapping in the
  script. EXL3 linear widths must be whole integers 1–8 (the `qwen4_moe` layout rejects 1.5/2.5/3.5).
> Quality of the resulting EXL3 pack has not been measured against the FITQ 2.0 release.

## Build (Linux + CUDA host, GB10 / sm_121)

`libgb_quant.so` must be a CUDA build (not the `gb_quant_no_cuda` stub) and must match the CUDA
runtime `rexl3-serve` uses.

```bash
cd /path/to/rexl3                      # branch kearuga-fitq @ 3092303 or later
export CUDA_HOME=/usr/local/cuda-13.0
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export REXL3_CUDA_ARCH=sm_121
export REXL3_COMMIT="$(git rev-parse HEAD)"

env -u REXL3_NO_CUDA -u GB_NO_CUDA -u GB_CUDA_ARCH \
  cargo +1.89.0 build --release --locked -p gb-server --bin rexl3-serve
env -u REXL3_NO_CUDA -u GB_NO_CUDA -u GB_CUDA_ARCH \
  cargo +1.89.0 build --release --locked -p gb-quant --lib
# -> target/release/rexl3-serve, target/release/libgb_quant.so
```

The Python bridge needs Python 3.11+ with `numpy` and `torch` (CPU torch is enough; FITQ decode is
CPU, CUDA is used for the EXL3 encode).

## Convert the FITQ 2.0 folder to an EXL3 pack

```bash
SRC=/models/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw     # fitq_manifest.json + shards + config.json
OUT=/models/qwen4-35b-a3b-kearuga-fitq2-5.7-exl3
mkdir -p "$OUT"

export GB_QUANT_SO="$PWD/target/release/libgb_quant.so"
export CUDART_SO="$CUDA_HOME/lib64/libcudart.so"
export TORCH_THREADS=8

# 1. Pack layout, derived from the source config.json (no GPU needed)
./target/release/rexl3-serve --pack-layout --model "$SRC" > "$OUT/layout.json"

# 2. Choose EXL3 widths per Qwen4 role (whole bits 1-8; all roles default to 8)
BITS="expert=6,attention=6,shared_expert=6,head=6,mtp=6"

# 3. Encode every group (GPU)
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --list-groups \
| awk '{print $1}' | while read -r g; do
    python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" \
      --group "$g" --bits "$BITS" --batch 32
  done

# 4. Exact-BF16 PLE table → ngram_rows.safetensors (~38.15 GiB, CPU)
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" --ngram

# 5. Assemble index/config/sidecar (same --bits as the group runs)
python3 tools/fitq_stream_pack.py --model "$SRC" --layout "$OUT/layout.json" --out "$OUT" \
  --assemble --bits "$BITS" --name "Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw-REXL3"
```

Result: `config.json` (`quantization_config.quant_method = "exl3"`),
`model.safetensors.index.json`, `global.safetensors`, `layer-00..layer-39.safetensors`,
`mtp.safetensors`, `vision.safetensors`, `ngram_rows.safetensors` (root-level sidecar, **not** in the
index), `rexl3-pack.json`.

Notes:

- `--bits` is per role: `expert`, `attention`, `shared_expert`, `head`, `mtp` (default all 8). The
  5.70 bpw source has expert codes averaging 5.59 bpw and effective 6.08 bpw; `expert=6,…` is the
  closest whole-width EXL3 re-encode; `expert=5` is smaller/lossier, default 8 is largest.
- `GB_QUANT_SO` / `CUDART_SO`: if `CARGO_TARGET_DIR` moved the build, set both explicitly.
- Disk: source ~63.8 GiB + output ~64–77 GiB (6-bit to 8-bit EXL3 body + 38.15 GiB ngram sidecar)
  + temporary ~38 GiB during `--ngram`; plan ≥150 GiB free.
- The PLE n-gram table is copied exact BF16 into `ngram_rows.safetensors`; the engine reads it from
  the root sidecar and warms it in the background after ready.

## Serve

```bash
./target/release/rexl3-serve \
  --model "$OUT" \
  --allow-unvalidated-pack \
  --host 127.0.0.1 --port 8965 \
  --max-model-len 262144 \
  --slots 16 \
  --spec mtp \
  --prefix-cache on \
  --no-vision \
  --default-reasoning-effort high \
  --served-model-name default \
  --queue-timeout 1500
```

- `--allow-unvalidated-pack` is required: the converted pack is not one of the release's
  fingerprinted validated packs. Without it, boot refuses by fingerprint.
- `--spec mtp` uses the in-pack MTP head (the source layout includes MTP); `--no-vision` matches the
  qualified Qwen4 pack profile (the vision tower is carried as stored tensors; it is not qualified).
- **Serving levers after bridging to EXL3:**
  - **DFlash2 drafting:** replace `--spec mtp` with `--spec auto --draft <dflash2-pack-dir>` (uses a
    separate Qwen4 DFlash2 EXL3 draft pack, as in `docs/packs/qwen4-35b-a3b.md`; MTP is not loaded
    when `--draft` is set). For reference on a different pack (upstream `qwen4-35b-a3b-sage-rexl3-5.89`
    on REXL3 v0.1.4, GB10, 2026-12-25), DFlash2 raised thinking-on code C1/C4 from 90.9/179.0 to
    103.8/221.2 tok/s and prose C4 from 166.2 to 200.0 tok/s (not measured on a bridged FITQ 2.0 pack).
  - **Exact vs coded n-gram table:** this bridge writes the exact BF16 `ngram_rows.safetensors`
    (38.15 GiB); `--prefix-cache on`, `--slots 16`, and `--max-model-len 262144` match the sealed
    Qwen4 profile.
- The n-gram sidecar warms after readiness; expect slightly slower decode during the first ~50 s
  while the 38.15 GiB `ngram_rows.safetensors` faults into page cache.
- `--verify-pack` needs a `crc32.txt` that this bridge does not write; generate one with
  `rexl3-serve --print-crc32 --model "$OUT" > "$OUT/crc32.txt"` if you want it.

## Status

- Source pack reference (official QuantMark `fast_core`, HF `3040b071`): top-1 **93.887%**,
  `macro_all_kl` **0.017444** (top-20 lower bound), fidelity **98.27%**, effective bpw **6.084**
  (submission PR `kindlingai/quantmark#49`).
- Adds `tools/fitq_loader.py` (FITQ 1.0/2.0 reader, Torch CPU decoder) and `tools/fitq_stream_pack.py`
  (streaming FITQ → EXL3 pack builder, n-gram sidecar, assembly). Both scripts require `numpy` and
  `torch` (optional converter dependencies outside REXL3's stdlib-only core `tools/`).
- Checks done: `python3 -m py_compile` on both bridge scripts, `git diff --check`, prior CPU
  FITQ 2.0 golden-vector decode, synthetic 128-shard n-gram sidecar, and layout/assemble round-trip.
  No full-model EXL3 build + serve of this 5.70 bpw pack has been run yet; no speed or quality claim
  is made for the bridged pack.
- Related upstream context: `REXL3/REXL3#216` (`qwen4_moe` family port on one GB10).
- Upstream repository: `REXL3/REXL3`; public fork: `0xWhiteMage/REXL3`.
