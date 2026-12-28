## New features and improvements

- Added standalone converter scripts (`tools/fitq_loader.py`, `tools/fitq_stream_pack.py`) to stream FITQ 1.0 and FITQ 2.0 Qwen4-35B-A3B packs through `libgb_quant.so` into EXL3 packs with exact-BF16 `ngram_rows.safetensors` sidecars (#273). Both scripts are optional tools requiring `numpy` and `torch` and are not imported by REXL3's stdlib-only governance/CI tooling.
