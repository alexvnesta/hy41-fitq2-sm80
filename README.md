> **Note:** Active DeepSeek-V4.1-Flash FITQ 2.0 serving development now lives in the dedicated standalone repository **[alexvnesta/deepseek-v41-fitq2-sm80](https://github.com/alexvnesta/deepseek-v41-fitq2-sm80)**. This repository is archived read-only for `Hy4.1-flash-FITQ2-6.0bpw` (`main` branch).

# DeepSeek-V4.1-Flash & Hy4.1-Flash FITQ 2.0 Serving Stack for Ampere (`sm_80`)

Clean-room Apache-2.0 CUDA kernels (`csrc_v2/_fitq2_C.so`), C11 `O_DIRECT` asymmetric LFU-Clock Engram offload (`serve/engram_fastio.c`), and vLLM `0.35.0` / `0.36.0` serving overlays built for **2× 80 GB NVIDIA Ampere (`sm_80`)** GPUs (A100 80 GB PCIe/SXM and unlocked 80 GB CMP 170HX).

- **Pre-quantized & HEALED weights on Hugging Face:**
  - **DeepSeek-V4.1-Flash-1214 (unpruned 384E, 2.12 bpw HEALED, full vision, uncompressed `int8row` Engram):** [`alexvnesta/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw`](https://huggingface.co/alexvnesta/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw)
  - **Hy4.1-Flash (6.00 bpw FITQ 2.0):** [`alexvnesta/Hy4.1-flash-FITQ2-6.0bpw`](https://huggingface.co/alexvnesta/Hy4.1-flash-FITQ2-6.0bpw)

---

## Performance & Quality Highlights (Dual A100 80 GB PCIe, `TP=2`, `409.6K` Context)

![Dual A100 Serving Speedup](docs/images/bench_serving_speedup.png)

![HEAL Quantization Fidelity and local-llm-bench](docs/images/bench_quality_and_heal.png)

![Cold NIAH Stability and Configurable Host RAM Tiers](docs/images/bench_niah_and_ram.png)

| Metric | Result (`2× A100 80 GB PCIe`, `TP=2`, `409.6K` ctx) |
|---|---|
| **Official `local-llm-bench` decode (`T=1.0`, `c=1`)** | **`136.8–145.6 tok/s`** (`145.6` @ 2K; `5.3×–5.6×` local `Hy4.1-Flash 6.0 bpw`) |
| **12-domain paired probe (`c=1` / `c=4` agg, `T=1.0`)** | **`177.7 tok/s` (`c=1`) / `343.9 tok/s` (`c=4` agg)** · **`358.6 tok/s`** code-edit (`T=0.0`) |
| **Cold 32K–138.1K prefill (0% prefix cache)** | **`7,024–7,061 tok/s`** (32K) — **`6,848 tok/s`** at `138.1K` (**`9/9` NIAH PASS**) |
| **Cached 32K prefix prefill** | **`137,067–138,359 tok/s`** (`0.18s` TTFT) |
| **HBM KV capacity (`fp8` MLA)** | **`1,826,441` tokens (`4.46×` full 409.6K context)** *(calibrated `fq2` MTP)* |
| **Held-out 7-domain `fitq eval` (post-`+0 B` HEAL)** | **`0.0190` geom-mean KL** (`7/7` domains improved, Wilcoxon `p = 4.44e-9`, `0` code/structured HC flips) |
| **Official `local-llm-bench` accuracy (`effort=high`)** | **`48/48 (100%)` Reasoning** (`8.4s` med) · **`22/22 (100%)` Agency** · **`57/60 (95%)` HumanEval-Remix** |
| **Vision** | **Full exact BF16 vision tower**, CPU-offloaded with async 2-buffer H2D prefetch (`0 B` persistent VRAM) |

---

## Quick Start: Build the Patched vLLM `0.35.0` Container

Our DeepSeek-V4.1-Flash container layers cleanly on top of official `vllm/vllm-openai:v0.35.0` + [`ToyBox456/vllm-dsv41-fitq`](https://github.com/ToyBox456/vllm-dsv41-fitq), compiling our SM80 FITQ 2.0 CUDA kernels (`csrc_v2/_fitq2_C.so`, strict IEEE RNE, zero `--use_fast_math`) and applying all serving patches automatically:

```bash
git clone -b fitq2-sm80 https://github.com/alexvnesta/hy41-fitq2-sm80.git
cd hy41-fitq2-sm80

# One-command CPU-only Docker build (~5-8 min; compiles SM80 CUDA kernels via nvcc)
./serve/build_dsv41_fitq2_image.sh
```

> **Why vLLM `0.35.0` instead of `0.36.0`?** Diffing `vllm/models/deepseek_v41/nvidia/` between `v0.35.0` and `v0.36.0` shows 9/11 files are byte-for-byte identical, and the two small changes only affect `PP>1` sequence-parallelism and helper module moves. `ToyBox456/vllm-dsv41-fitq` and our SHA-256-pinned SM80 patches cleanly target `v0.35.0` with zero SM80 performance left on the table.

---

## Quick Start: Download & Serve (Auto-Sized to Your Host RAM)

```bash
hf download alexvnesta/DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw \
  --local-dir ./DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw

# Default launch: automatically sizes the Engram RAM cache to your host RAM
./serve/run_dsv41_fitq2_serve.sh ./DeepSeek-V4.1-Flash-1214-FITQ2-2.12bpw
```

### Configuring Host System RAM (Engram Cache & CPU KV)

DeepSeek-V4.1-Flash stores two uncompressed `~93 GiB` `int8row` Engram tables on NVMe (`TP0`: bigrams; `TP1`: trigrams). Live telemetry shows `TP1` trigrams generate **`~31×` more cache misses** than `TP0` bigrams, so `serve/run_dsv41_fitq2_serve.sh` supports asymmetric `"TP0,TP1"` allocation in GiB and defaults to **`VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=auto`** (reading `/proc/meminfo` and reserving `max(32 GiB, 22% RAM) + CPU_KV` for OS and vLLM safety):

| Host RAM | `CACHE_GIB=auto` Default | Manual Override Example | Notes |
|---:|---|---|---|
| **32 GB** | `0` (pure `O_DIRECT` NVMe) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=0 CPU_KV_BYTES=0` | Safe on low-RAM hosts; relies on fast NVMe queue depth (`32` threads) |
| **64 GB** | `5,23` (`28 GiB` total) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=8,24` | Caches hot bigram/trigram working set while keeping `32+ GiB` free |
| **96 GB** | `12,48` (`60 GiB` total) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=12,48` | Strong decode & prefill hit rates (`>50%` of trigrams resident) |
| **128 GB** | `18,73` (`91 GiB` total) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=18,72` | Covers hot bigrams + `~78%` of all trigram rows |
| **160 GB** | `18,93` (or `18,74` w/ VMs) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=18,74` | `18,74` leaves room for a 32 GiB host VM; dedicated hosts cache 100% of trigrams |
| **256 GB+** | `93,93` (`186 GiB` total) | `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB=93,93` | **100% RAM-resident Engram** (zero NVMe decode/prefill misses after warm-up) |

Useful launcher environment overrides:
- `VLLM_DSV41_ENGRAM_FASTIO_CACHE_GIB`: `"auto"` (default), `"0"` (NVMe-only), single integer `"32"` (32 GiB per TP rank), or asymmetric `"TP0,TP1"` (e.g., `"18,74"`).
- `HOST_RAM_RESERVE_GIB`: override how many GiB `"auto"` leaves free for the OS and other host services (e.g., `HOST_RAM_RESERVE_GIB=64` if running VMs alongside vLLM).
- `CPU_KV_BYTES`: CPU L2 KV offload pool in bytes (default `2147483648` = `2 GiB`; set `0` on tight-RAM hosts).
- `GPU_DEVICES`: CUDA device indices (default `"0,1"`).
- `PORT`: HTTP API port (default `18141`).
- `MAX_MODEL_LEN`: context window (default `409600`).

---

## Key Optimizations Included

1. **SM80 FITQ 2.0 CUDA Kernels (`csrc_v2/`):**
   - `fitq2_fast.cu`: persistent `mma.m16n8k32` (`u8 × s8`) fused MoE with `cp.async` staging, dynamic `GemmSmem` sizing (`max_w`), carry-free `IADD3` decode for `fq0p5..fq6` + `plain8`, and `FITQ2_HEAVY_FIRST` expert scheduling.
   - `fitq2_grouped_woa_and_prefill.cu`: single-launch batched `wo_a`, cooperative-grid fused shared-MLP (`M <= 32`), and tiled `TR=64` prefill GEMM/MoE (`M >= 192` / `M >= 2048`).
   - Full FITQ 2.0 VRAM reclaim (`VLLM_FITQ2_LINEAR_MODE=a8`, `WO_A_A8=1`, `LM_HEAD_A8=1`, `EMBED_INT8=1`).
2. **Native C11 ABI 3 Engram FastIO (`serve/engram_fastio.c`, `serve/dsv41_engram_fastio.py`):**
   - Multi-threaded `O_DIRECT` + `preadv` reader with scan-resistant two-pass 2-bit LFU-Clock RAM cache (`+0 B` metadata overhead), asymmetric per-rank sizing (`TP0,TP1`), `batch=1` parallel decode miss fan-out, and async background hot-row persistence (`VLLM_DSV41_ENGRAM_FASTIO_WARM_DIR`).
3. **Engram WKV & TP=2 Comm (`serve/dsv41_engram_wkv_opt.py`, `serve/patch_ampere_one_shot_tp2.py`):**
   - Compact/replicated Engram WKV prefill eliminating ~200 MiB/chunk PCIe AllGather, plus one-shot Lamport TP=2 all-reduce.
4. **CPU-Offloaded Exact Vision (`serve/dsv41_vision_offload.py`):**
   - Keeps the exact BF16 vision tower in host RAM with 2-buffer async H2D prefetch (`0 B` persistent VRAM).
5. **Lossless DSpark Speculative Decoding (`DSpark k=5`, `probabilistic` + `block` rejection) & Calibrated MTP Compression (`personalize/compress_dsv41_mtp_fq2.py`):**
   - Zero-copy MTP overlay builder supporting live target-aligned activation Hessians, batched GPU LDLQ, `rot_out=128`, `srow_refit`, and routing-aware mixed-precision expert code maps.

---

## Repository Layout

- `csrc_v2/`: FITQ 2.0 SM80 CUDA/C++ kernels (`_fitq2_C.so`) and optional INT8 DSpark shortlist kernel (`_dspark_shortlist_C.so`).
- `serve/`: vLLM `0.35.0` patchers, FITQ 2.0 loader/MoE runtime, C11 Engram FastIO, standalone Dockerfile (`Dockerfile.dsv41-fitq2-standalone`), build script (`build_dsv41_fitq2_image.sh`), and portable launcher (`run_dsv41_fitq2_serve.sh`).
- `personalize/`: Zero-copy MTP compressor (`compress_dsv41_mtp_fq2.py`) and overlay relinker (`relink_mtp_overlay.py`).
- `hy41_sm80/`: Hy4.1-Flash SM80 (`vLLM 0.36.0`) runtime, Triton IndexPool kernels, and steering modules.
- `csrc/` & `ref/`: Clean-room FITQ 1.0 CUDA kernels and NumPy reference oracle.
- `tools/`: Kernel build driver (`build_v2.py`), release chart generator (`generate_release_charts.py`), and benchmarking utilities.
- `tests/`: Conformance, VRAM reclaim, Engram LFU-Clock, and GPU kernel test suites (`pytest -n auto`).
