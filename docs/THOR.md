# Jetson Thor (sm_110a): the tcgen05 + CuTe-DSL recipe

The same checkout and container setup serve both **DGX Spark (`sm_121`, 48 SMs, 273 GB/s)** and **Jetson Thor (`sm_110a`, compute capability 11.0, 20 SMs, 273 GB/s, 227 KiB shared memory/SM)**. Every Thor optimization is gated on `sm_110` / capability family `110` (plus `NVIDIA_Thor` device config or runtime env checks), so GB10/Spark behavior is completely unchanged.

---

## Findings on `v0.33` (`flashinfer 0.7.2.post1`)

Profiling stock `v0.33` on Thor (`MAXN` power mode: GPU 1575 MHz, CPU 2601 MHz, EMC 4266 MHz) showed strong decode throughput (`44.9 tok/s` solo sampled, `154.1 tok/s` @ 8 concurrent on `mtp-fast`), but cold prefill lagged DGX Spark by ~25% (`2,769 / 2,621 / 2,470 tok/s` at 8k/32k/100k vs Spark's `3,516 / 3,459 / 3,392 tok/s`). Kernel profiling isolated four causes:

1. **GDN prefill fell back to FLA Triton.** `qwen_gdn_linear_attn.py` only routed major `9`/`10`/`12` to FlashInfer, while `flashinfer/gdn_prefill.py` only routed `arch_major == 10` to the `tcgen05` CuTe-DSL kernel. Extending both to major `11` compiles `gdn_blackwell_prefill_sm110a_cute_dsl` natively for `sm_110a_20`: **`1.463–1.896 ms` vs `9.331 ms` FLA Triton at `T=8192` (4.9x–6.4x faster, `cos=0.999986`)**. Note that FlashInfer's `chunk_gated_delta_rule` takes `g = exp(log_decay)` and L2-normalized `q`/`k` (vLLM's `fi_chunk_gated_delta_rule` already runs `l2norm_fwd` and `torch.exp` before calling FlashInfer).
2. **NVFP4 MoE used `FLASHINFER_CUTLASS` instead of `FLASHINFER_CUTEDSL` (`tcgen05` + TMEM).** Extending SM100 gates in FlashInfer (`moe_utils.py`, `fused_moe/cute_dsl/fused_moe.py`, `blockscaled_contiguous_*_fusion.py`) and vLLM (`flashinfer_cutedsl_moe.py`) enables `CuteDslMoEWrapper` on `sm_110a`: **`7.276 ms` vs `11.592 ms` at `M=4096` (1.59x faster)** and **`15.774 ms` vs `29.489 ms` at `M=16384` (1.87x faster)** (`cos=0.986721`). Because `MTP=3` and `DFlash2` (`DRAFT_TOKENS=4`) pass `M >= 4` into target verification, `CuteDslMoEWrapper` also wins over `cutlass_fused_moe` in decode (`0.434–0.489 ms` vs `0.520 ms` at `M=4`). Enabling FlashInfer's managed `autotune_v2` adds another ~2–6% (`E=512, N=512, K=2048`: `M=4` `0.571 -> 0.535 ms`, `M=4096` `4.750 -> 4.649 ms`).
3. **20-SM Triton kernels lacked Thor-tuned configs.** QSA sparse attention (`vllm/models/qwen4_exp/nvidia/ops/qsa.py`) fell back to generic defaults, and the MTP draft FP8 MoE layer (`E=512, N=640`, block `[128, 128]`) logged a missing `NVIDIA_Thor` config warning. Adding an `sm_110`-only QSA table (`1.11x–1.19x` kernel speedup across decode/prefill) and a tuned `NVIDIA_Thor` Triton FP8 MoE JSON removes both bottlenecks.
4. **PLE mmap `FAST_ROWS` vs page-cache pressure.** Skipping a redundant second `np.unique` in `MmapPleTable._gather` (`pre_unique=True`) helps in-memory/CPU gather, **but setting `FAST_ROWS=256` regressed live solo sampled decode from `46.4` to `42.5 tok/s`**. With ~75+ GiB weights and KV resident in Thor's 122 GiB unified pool, ~50% of the 47.7 GiB PLE table misses Linux page cache; single-threaded inline reads serialize NVMe 4 KiB page faults (`4.11 ms/op` host gather), whereas **`FAST_ROWS=0`** overlaps faults across 32 worker threads (`2.03 ms/op`). Keep `FAST_ROWS=0`.

---

## Design

### Build-time ([`Dockerfile`](../Dockerfile))
- **`GPU_ARCH=110a` & `FLA_SMEM_DEFAULT=232448`**: `./flash setup` detects `11.0`, builds `_C_det.so` for `sm_110a`, and gives FLA Triton Thor's full 227 KiB shared-memory budget (Spark keeps `121a` / 99 KiB).
- **Patch 24 ([`src/patch_thor_tcgen05.py`](../src/patch_thor_tcgen05.py))**: Re-wires eight vLLM capability gates behind `_thor_tcgen05(part)` (`VLLM_THOR_TCGEN05=1` AND capability family `110`):
  - `MOE_CUTEDSL` (**default on**): `flashinfer_cutedsl_moe.py::_supports_current_device` (`FLASHINFER_CUTEDSL`, selected ahead of CUTLASS in vLLM's NVFP4 oracle).
  - `GDN` (**default on**): `qwen_gdn_linear_attn.py` (`head_k_dim == 128`, CUDA >= 13 -> `flashinfer` GDN prefill).
  - `ROUTER` (**default on**): `gate_linear.py::is_blackwell` (`bf16x3` CuTe-DSL router GEMM).
  - `W4A16` (**default off**, opt-in `VLLM_THOR_TCGEN05_W4A16=1`): `kernels/linear/nvfp4/flashinfer.py` & `kernels/linear/__init__.py` (`FlashInferCuteDslNvFp4W4A16LinearKernel` for quantized NVFP4 draft `lm_head`; `261.6 GB/s` vs Marlin `249.4 GB/s` on `248,320 × 2,560`, kept opt-in so cold `AutoTuner` compilation next to 75 GiB weights + 13 GiB KV doesn't OOM; safest with `FI_AUTOTUNE=0`).
  - `MOE` (**default off** in helper; `serve.sh` sets `=1` as fallback when `MOE_CUTEDSL=0`): `flashinfer_cutlass_moe.py::_supports_current_device` (`FLASHINFER_CUTLASS`).
  - `MOE_TRTLLM` (**default off**, dead on FlashInfer `0.7.2.post1`): `trtllm_nvfp4_moe.py` lacks `Sm110a` BMM cubins.
  - `ATTN` (**default off**): `platforms/cuda.py::_get_backend_priorities` (FlashAttention stays default; TRT-LLM attention lacks `sm_110` kernels).
- **Patch 25 ([`src/patch_thor_flashinfer.py`](../src/patch_thor_flashinfer.py) + `src/configs/`)**:
  - Extends FlashInfer `gdn_prefill.py`, `jit/moe_utils.py`, `fused_moe/cute_dsl/fused_moe.py`, both CuTe-DSL grouped-GEMM fusion files, and `gemm/gemm_bf16_fp4.py` (`_cute_dsl_uses_sm100_layout`) to major `11` / `110`.
  - Injects `_is_sm110()` and `_select_sm110_config()` into `vllm/models/qwen4_exp/nvidia/ops/qsa.py`.
  - Injects `_SM110_TUNED_SPLITK` into `vllm/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py` (`1.27x–1.96x` faster across `M=5..48` on 20 SMs) and warms `M in {1, 2, 3, 4}` to eliminate live `HcDownSiluFma` JIT pauses.
  - Registers `(11, 0): QWEN4_EXP_SM110_GEMM_PLANS` in `vllm/models/qwen4_exp/nvidia/low_latency_gemm.py` (`248,320 × 2,560` target BF16 `lm_head` `1.08x–1.17x` / `264 GB/s` at `M=4`; `13,952 × 2,560` `1.51x–1.57x`; `16,384 × 2,560` `1.30x–1.39x`; `2,560 × 6,144` `1.12x`).
  - Installs [`E=512,N=640,device_name=NVIDIA_Thor,dtype=fp8_w8a8,block_shape=[128,128].json`](../src/configs/E=512,N=640,device_name=NVIDIA_Thor,dtype=fp8_w8a8,block_shape=[128,128].json) into vLLM's `fused_moe/configs/`.
  - Stamps `LABEL qwen38.thor=3`, checked by [`scripts/image-capabilities.sh`](../scripts/image-capabilities.sh) (`image_has_thor_v2`) and [`./flash`](../flash) (`doctor`/`setup`/`serve`) so older `110a` images trigger a clean rebuild.
- **PLE mmap async prefetch overlap ([`src/vllm_ple_mmap.py`](../src/vllm_ple_mmap.py))**: Enables `supports_prefetch=True` (`VLLM_PLE_MMAP_PREFETCH=1` default) so Layer 1's n-gram hashing + 32-thread CPU mmap gather + side-stream H2D overlap with Layer 0 GPU compute (inside breakable piecewise CUDA graphs).

### Runtime ([`scripts/serve.sh`](../scripts/serve.sh)) & Profiles
- **Platform auto-detection**: On Thor (`PLATFORM=thor` / compute cap `11.*`), `serve.sh` uses `--runtime=nvidia` (Jetson's runtime rejects `--gpus all`), leaves `CPUSET` empty (all 14 CPU cores), sets `TCGEN05=1`, `VLLM_THOR_TCGEN05_MOE_CUTEDSL=1`, `VLLM_THOR_TCGEN05_MOE=1`, `FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS=2` (uses 18 of 20 SMs instead of 12 for cooperative MoE routing while leaving 2 SMs for side-stream PLE H2D overlap), `COMPILE_CACHE=~/.cache/qwen38-flash-dgx-compile`, and `FAST_ROWS=0`.
- **Safe side-container pre-warm**: Because Thor's 122 GiB memory is unified, compiling JIT kernels next to a loaded ~75 GiB model can OOM. Once per FlashInfer version (`fi-thor-${FI_VER}-110a-v3.ok`), `serve.sh` runs [`bench/probe_fi_cutlass_moe.py`](../bench/probe_fi_cutlass_moe.py) in a side container to build and numerically verify `cutlass_fused_moe`, `CuteDslMoEWrapper`, exact `16Q/48V int64` `chunk_gated_delta_rule`, and CuTe-DSL `W4A16` directly into `COMPILE_CACHE/flashinfer`.
- **FlashInfer managed autotuner**: `FI_AUTOTUNE=auto` enables `--enable-flashinfer-autotune` and sets `VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/root/.cache/flashinfer/autotune_v2` on Thor when `COMPILE_CACHE` is a host directory (first boot profiles 22/22 entries in ~46s and replays them on subsequent boots in ~3s; Spark stays on `--no-enable-flashinfer-autotune`).
- **Profiles**:
  - [`profiles/thor.env`](../profiles/thor.env): `mtp-fast` parity (`MODE=hybrid`, `YARN=1`, `CTX=500000`, `SEQS=16`, `KV_DTYPE=fp8_e4m3`, `KV_CACHE_MEM=13958643712`, `MAMBA_SSM_DTYPE=bfloat16`, `MTP=3`, `DRAFT_VOCAB=0`, `MTP_DRAFT_QUANT=nvfp4`, `BATCH_TOKENS=16384`, `TCGEN05=1`).
  - [`profiles/thor-dflash.env`](../profiles/thor-dflash.env): `DFlash2` on Thor (`DRAFT_MODEL=incoai/Qwen3.8-Flash-Next-DFlash2`, `DRAFT_TOKENS=4`, `MTP_DRAFT_QUANT=nvfp4`, `VLLM_USE_V2_MODEL_RUNNER=1`, `CTX=500000`, `SEQS=8`, `KV_DTYPE=fp8_e4m3`, `KV_CACHE_MEM=22548578304`, `BATCH_TOKENS=16384`, `TCGEN05=1`). Note that DFlash2 carries its own KV cache and with `GDN=1` checkpoint alignment (`block_size=1728`) requires `>=18.15 GiB` KV at 500k context (`24.23 GiB` at 1M), so `thor-dflash.env` pins `CTX=500000` with `21 GiB` KV (`578,125` tokens). `MTP_DRAFT_QUANT=nvfp4` quantizes DFlash2's shared `248,320 × 2,560` `lm_head` from `1.27 GiB` BF16 to `358 MB` NVFP4. First boot of the V2 model runner takes ~460s.

---

## Results (`v0.33`, Thor `MAXN` vs DGX Spark)

### `thor` (`MTP=3`, `NVFP4` draft head, `FAST_ROWS=0`)

| Benchmark | Thor Before (`thor` / `mtp-fast`) | Thor `qwen38.thor=2` | Thor `qwen38.thor=3` (P0+P1) | DGX Spark (`mtp-fast`) |
|---|---|---|---|---|
| Solo sampled decode (3-prompt median) | `45.8` / `44.9 tok/s` | `46.4 tok/s` | — | `42.6 tok/s` |
| 8-concurrent sampled decode | `139.4` / `154.1 tok/s` | `156.0 tok/s` | — | `128.3 tok/s` |
| Cold prefill 8k / 32k / 100k (nonce) | `2,626 / 2,719 / 2,633 tok/s` | `3,650 / 3,297 / 3,129 tok/s` | — | `3,516 / 3,459 / 3,392 tok/s` |
| `bench/cold_prefill.py` (42.3k tokens) | `2,706 tok/s` | `3,167 tok/s` | **`3,207 tok/s`** | — |
| `bench/perf.py` solo greedy (`FAST_ROWS=0`) | `51.1` / `55.2 tok/s` | `59.4 tok/s` (`FAST_ROWS=256`) | **`59.1 tok/s`** (peak `60.1`, `FAST_ROWS=0`) | — |
| `bench/perf.py` 1 / 4 / 8 streams (300 tok) | — | — | **`55.8` / `119.5` / `196.4 tok/s`** (`25.0 tok/s` per stream @ 8) | — |

Key `qwen38.thor=3` kernel & telemetry wins on Thor (`sm_110a`):
- **PLE mmap Layer-0 prefetch overlap (`supports_prefetch=True`)**: critical-path wait drops to **`0.10 ms/op`** vs `5.35 ms/op` NVMe gather in decode, **`1.49 ms/op`** vs `2.77 ms/op` gather at 4–8 concurrent streams (`>50%` hidden), and **`7.52 ms/op`** vs `1,884 ms/op` gather on 16k prefill (`99.6%` hidden).
- **`HcDownSiluMma` (`K=10240, N=324`, 96×/pass)**: **`1.84x–1.96x`** faster at `M=5..16` (`22.1–23.8 us -> 11.3–12.6 us`, saving ~1.08 ms/step) and **`1.27x–1.40x`** at `M=24..48`; `M in {1, 2, 3, 4}` warmup eliminates live `HcDownSiluFma` JIT warnings.
- **`low_latency_gemm.py` `(11, 0)` plans**: target BF16 `lm_head` (`248,320 × 2,560`) **`1.08x–1.17x`** (`5.44 -> 4.82 ms`, **`264 GB/s`** at `M=4`); QSA QKV (`13,952 × 2,560`) **`1.51x–1.57x`**; GDN QKVZ (`16,384 × 2,560`) **`1.30x–1.39x`**; output proj (`2,560 × 6,144`) **`1.12x`** (all `cos=1.000000`).
- **CuTe-DSL `W4A16` (`248,320 × 2,560`)**: **`261.6 GB/s`** (`1.368 ms`) vs Marlin `249.4 GB/s` (`1.435 ms`, `1.03x–1.06x` across `M=1..16`, `cos=0.995482`); opt-in via `VLLM_THOR_TCGEN05_W4A16=1`.

### `thor-dflash` (`DFlash2`, `DRAFT_TOKENS=4`)

| Benchmark | Thor Before (`dflash-1m`) | Thor After (`thor-dflash`) | DGX Spark (`dflash-1m`) |
|---|---|---|---|
| Solo greedy decode (`bench/perf.py`) | `60.1 tok/s` | **`62.5 tok/s`** | `46.4 tok/s` |
| Solo sampled decode (3-prompt median) | `39.2 tok/s` | **`42.7 tok/s`** | `40.2 tok/s` |
| 8-concurrent sampled decode | `136.6 tok/s` | **`141.2 tok/s`** | `112.2 tok/s` |
| Cold prefill 8k / 32k / 100k medians | `2,829 / 2,863 / 2,782 tok/s` | **`3,144 / 3,082 / 3,170 tok/s`** (rep 2: `3,468 / 3,293 / 3,169`) | `2,751 tok/s` (8k) |
| `bench/cold_prefill.py` (42.3k tokens) | — | **`3,147 tok/s`** | — |
| `bench/perf.py` 1 / 2 / 4 / 8 / 16 streams | `54.5 / 85.1 / 124.3 / 197.5 / 189.2 tok/s` | **`58.4 / 96.6 / 137.5 / 184.0 / 194.9 tok/s`** | — |

---

## How to Use

```bash
# Build the sm_110a image (enforced by label qwen38.thor=3) and check prerequisites
./flash setup thor
./flash doctor thor

# Serve MTP3 (recommended default; pre-warms FlashInfer cache on first run)
./flash serve thor
./flash wait
./flash test

# Or serve DFlash2 (V2 runner; first boot takes ~7.5 min)
./flash serve thor-dflash
TIMEOUT=1200 ./flash wait
./flash test
```

### Runtime Overrides & Fallbacks
- `VLLM_THOR_TCGEN05_MOE_CUTEDSL=0 ./flash serve thor` — fall back from `FLASHINFER_CUTEDSL` to `FLASHINFER_CUTLASS` NVFP4 MoE (`MOE=1`).
- `VLLM_THOR_TCGEN05_MOE_CUTEDSL=0 VLLM_THOR_TCGEN05_MOE=0 ./flash serve thor` — fall back to stock `VLLM_CUTLASS` MoE.
- `VLLM_THOR_TCGEN05_GDN=0 ./flash serve thor` — revert GDN prefill to FLA Triton.
- `VLLM_THOR_TCGEN05_ROUTER=0 ./flash serve thor` — revert router GEMM to cuBLAS.
- `VLLM_THOR_TCGEN05_W4A16=1 FI_AUTOTUNE=0 ./flash serve thor` — opt in to CuTe-DSL W4A16 for the NVFP4 draft `lm_head` (instead of Marlin).
- `DOCKER_EXTRA="-e VLLM_PLE_MMAP_PREFETCH=0" ./flash serve thor` — disable PLE Layer-0 async prefetch overlap.
- `FLASHINFER_TRTLLM_MOE_OVERLAP_RESERVED_SMS=8 ./flash serve thor` — restore FlashInfer's default 8-SM cooperative routing reservation.
- `FI_AUTOTUNE=0 ./flash serve thor` — pass `--no-enable-flashinfer-autotune`.
- `TCGEN05=0 ./flash serve thor` — disable all Thor `tcgen05` gates cleanly.

### Offline Patch Verification (CPU-only)

```bash
python3 src/test_thor_patch_cpu.py
python3 src/test_thor_flashinfer_cpu.py
docker run --rm -v "$PWD/src:/t:ro" -w /t --entrypoint python3 qwen38-flash-dgx:v0.33 test_ple_mmap_cpu.py
```

Note on Triton FP8 MoE: `fp8.py: Using TRITON Fp8 MoE backend` is only the single MTP draft MoE layer (`mtp.layers.0.mlp.experts`), not the main NVFP4 routed experts, and now loads the tuned `NVIDIA_Thor` config cleanly.

## Power model 4 (INFERENCE): the host-side knob

Everything above happens inside the container; the other half of a Thor's throughput is set
outside it. A Jetson AGX Thor's `/etc/nvpmodel.conf` defines five power models, and the file's
own `DEFAULT` is **1 (`120W`)**; the usual reflex on a dev kit is `nvpmodel -m 0` (`MAXN`) plus
`jetson_clocks`. For this recipe run **power model 4, `INFERENCE`** — a custom entry added to this
device's conf, tuned from the 120W model, whose comment says the whole thing: *"GPU at the
OC3-clean ceiling (1395MHz), CPU/video/PVA capped to keep total SoC power under the thermal
envelope (avoids MAXN throttle oscillation)"*. A second custom entry, **mode 5**
(`INFERENCE_10C_MAXN_GPU`), takes the other side of the same trade — GPU uncapped at its 1575 MHz
top, only `CORE_0-9` online — and is documented in [Power model 5](POWER-MODE-5.md);
mode 4 stays the verified default.

```bash
sudo nvpmodel -m 4        # applies live between models 0/1/4 — all three keep 14 cores online
nvpmodel -q               # -> "NV Power Mode: INFERENCE" and "4"
nvpmodel -q --verbose | grep -E 'PARAM (GPU|EMC|CPU_AE_0):'   # REAL_VAL must equal CONF_VAL
```

| model | CPU cores | CPU ceiling | GPU ceiling | EMC | what it is for |
|---|---|---|---|---|---|
| `0` MAXN | 14 | 2601 MHz | uncapped (sits at 1575 MHz) | 4266 MHz | nothing constrained: fastest clocks, highest power draw |
| `1` 120W | 14 | 2601 MHz | 1386 MHz | 4266 MHz | the conf's `DEFAULT` — workable, just not the tuned setting |
| **`4` INFERENCE** | **14** | **2268 MHz** | **1395 MHz** | **4266 MHz** | full core count and full memory clock, GPU pinned at the ceiling that runs clean, video/PVA down (this recipe uses neither) |
| `5` INFERENCE_10C_MAXN_GPU | **10** | 2268 MHz | uncapped (sits at 1575 MHz) | 4266 MHz | custom: the OC3 fix on the CPU side instead of the GPU side — 4 cores off to buy the GPU its top clock, [own document](POWER-MODE-5.md) |
| `2`/`3` 90W/70W | **12** | 2601 / 1998 MHz | 1530 MHz | 4266 MHz | take two cores offline (`nvpmodel` asks for a reboot to do it) — wrong for a recipe that gathers the PLE table on the CPU |

Measured on the dev kit this recipe was validated on — 128 GB, driver 595.78, the server exactly
as `./flash serve thor` starts it (hybrid, 500k, MTP=2, `SEQS=8`, `GPU_MEM=0.80`, chunked prefill
at 8192, `VLLM_THOR_TCGEN05=1`), box otherwise idle, 2026-10-19. Three rounds of 8 streams × 900
tokens (thinking off, `bench/common.py` prompts), cold prefills of a 216 KB filler block (43.6k
prompt tokens, a random nonce in front so the prefix cache cannot hit), and clocks and power
sampled at 0.5 s from devfreq and `hwmon`:

| setting | single-stream decode | 8-stream per-stream, 3 rounds | cold prefill 43.6k | SoC power med/max | Tj max |
|---|---|---|---|---|---|
| model 4 as configured | 46.0 tok/s | 19.8 · 20.1 · 19.4 | 2,206 tok/s | 80 / 98 W | 60 °C |
| model 4 + CPU ceiling raised to 2601 MHz | — | 20.9 · 21.9 · 20.8 | — | 79 / 94 W | 59 °C |
| model 4 + CPU 2601 + `jetson_clocks` | — | 21.2 · 20.6 · 20.7 | — | 81 / 98 W | 59 °C |
| model 1 (`120W`) | 45.9 | 20.5 · 21.2 · 20.3 | 2,199 | 80 / 91 W | 61 °C |
| model 0 (`MAXN`) | 47.1 | 20.5 · 22.3 · 22.0 | 2,258 | 84 / 101 W | 64 °C |

Three things come out of this. **The GPU ceiling is nearly free**: MAXN's 180 MHz of extra
headroom is worth ~2% single-stream (47.1 vs 46.0 tok/s) and ~2% prefill (2,258 vs 2,206), and at
equal CPU ceiling the 8-stream rounds overlap within their spread (rows 2 and 5) — a step here is
memory- and CPU-bound, not FLOP-bound. **The CPU ceiling is the one real concession**: 2268 MHz is invisible
single-stream but costs ~5% of the concurrent throughput, because every step reads 16 rows of the
mmapped table on the CPU ([the PLE gather](HOW-IT-WORKS.md#the-lever)) — so lift it right after
selecting the model:

```bash
sudo nvpmodel -m 4
sudo sh -c 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; do echo 2601000 > $c; done'
```

**and `jetson_clocks` adds nothing** on top of that (rows 2 and 3 are the same within noise): it
pins min=max *inside* whatever ceilings the model set, so it does not undo `nvpmodel -m 4` — it
just removes the down-DVFS that keeps an idle box quiet. Leave it off unless you measured a reason.
One honest caveat about the reason mode 4 exists: the *"MAXN throttle oscillation"* its conf
comment warns about did **not** reproduce in these runs — through the sustained rounds the GPU
never fell below its cap in any model (0/285, 0/265 and 0/262 samples below cap) and Tj stayed
≤ 64 °C, so treat the ceiling as insurance for a hotter room or a closed
chassis, not as measured performance. Any later `nvpmodel -m …` rewrites the ceilings, so keep the
two lines in that order. To survive reboots, the unit on this box (without the `jetson_clocks`
line its first version had, and without one local `Before=`):

```ini
# /etc/systemd/system/jetson-perf.service
[Unit]
Description=Jetson power model 4 (INFERENCE)
Requires=nvpmodel.service
After=nvpmodel.service

[Service]
Type=oneshot
RemainAfterExit=yes
# nvpmodel fails if the GPU driver has not finished probing (no gpu-gpc-0 devfreq node yet)
ExecStartPre=/bin/sh -c 'i=0; while [ $i -lt 30 ] && [ ! -e /sys/class/devfreq/gpu-gpc-0/available_frequencies ]; do sleep 1; i=$((i+1)); done'
ExecStart=/bin/sh -c 'for i in 1 2 3 4; do /usr/sbin/nvpmodel -m 4 && exit 0; sleep 5; done; /usr/sbin/nvpmodel -m 4'
ExecStart=/bin/sh -c 'for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq; do echo 2601000 > $c; done'

[Install]
WantedBy=multi-user.target
```

`sudo systemctl daemon-reload && sudo systemctl enable --now jetson-perf`, then check with
`nvpmodel -q --verbose` — on a box where the retry raced the driver the model can silently stay
wherever it was. These are host settings, not container ones: `serve.sh` and `flash` never touch
them, and one image checkout on two machines still needs this done once per machine.
