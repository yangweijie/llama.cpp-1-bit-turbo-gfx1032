<div align="center">
<img src="media/llama-cpp-1bit-turbo-eagle.png" alt="llama.cpp 1-Bit Turbo EAGLE" width="600"></img>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

---
</div>

## llama.cpp 1-Bit Turbo EAGLE — AMD ROCm Inference with 1-Bit Models, RotorQuant KV, and EAGLE3 Speculative Decoding

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that brings high-performance inference to AMD consumer GPUs (RX 6000/7000 series) with 1-bit GGUF model support, RotorQuant KV cache compression, EAGLE3 speculative decoding, and PHANTOM-X ghost-draft speculation.

---

## Core Features

### 📦 PrismML 1-Bit GGUF Model Support (Q1_0_G128)
Native Q1_0_G128 ternary quantization (-1, 0, +1) with 128-element groups:
- HIP/CUDA/Metal GPU dequantization and dot-product kernels
- CPU fallback dequant and quantize-fns
- Enables GPU inference of [PrismML Bonsai](https://huggingface.co/PrismML) 1-bit GGUF models
- GGUF type 41 remapped to `GGML_TYPE_Q1_0_g128` for PrismML compatibility

**Benchmarks (AMD RX 6700 XT, 12GB VRAM):**

| Model | Prompt (t/s) | Generation (t/s) | VRAM |
|-------|-------------|-------------------|------|
| Bonsai-1.7B | 2152 | 209 | ~0.5 GB |
| Bonsai-4B | 867 | 122 | ~1.1 GB |
| Bonsai-8B | 454 | 92 | ~2.2 GB |

### 🌀 RotorQuant KV Cache Compression
Geometric-rotation-based KV cache quantization ported from the [RotorQuant paper](https://github.com/scrya-com/rotorquant) by [Scrya](https://github.com/scrya-com) (ICLR 2026). Registered as native GGML types with CPU, CUDA/HIP, and Flash Attention support:

| GGML Type | Method | Bits | Rotation |
|-----------|--------|------|----------|
| `GGML_TYPE_PLANAR3_0` (44) | PlanarQuant | 3-bit | 2D Givens |
| `GGML_TYPE_PLANAR4_0` (45) | PlanarQuant | 4-bit | 2D Givens |
| `GGML_TYPE_ISO3_0` (46) | IsoQuant | 3-bit | Hadamard/Isometric |
| `GGML_TYPE_ISO4_0` (47) | IsoQuant | 4-bit | Hadamard/Isometric |
| `GGML_TYPE_PLANAR6_0` (49) | PlanarQuant | 6-bit (6.5 bpe) | 2D Givens |

- CPU quantize/dequantize, CUDA/HIP dispatch, Flash Attention V-dequant path
- Data-oblivious (no calibration needed)

#### Mixed KV cache (K and V use different types)

`-ctk` and `-ctv` may differ freely on the Flash Attention path. RotorQuant KV keeps
K at a near-lossless precision and spends the aggressive quantization on V, which is
where the VRAM savings come from:

```bash
# recommended: lossless-ish K, aggressively compressed V
llama-cli -m model.gguf -ngl 99 -fa on -ctk q8_0 -ctv planar3
```

Supported mixed pairs (all resolved to the Flash Attention **vec** kernel; K head dim
must be 64/128/256):

| K type | V type | Notes |
|--------|--------|-------|
| `f16` / `f32` | `planar3`, `planar4`, `planar6`, `iso3`, `iso4` | supported — K preserved, V compressed |
| `q8_0` | `planar3`, `planar4`, `planar6` | supported — K essentially lossless |
| `q8_0` | `f16` (and `f16` K + `q8_0` V) | plain quantized K, vec path always registered |
| `planar3` / `planar4` | `planar3` / `planar4` cross pairs, `f16` | kernel exists, but **rejected by default** (K-side RotorQuant) |
| `planar6` | `planar6`, `f16` / `f32` | kernel exists, but **rejected by default** (K-side RotorQuant) |

RotorQuant is a **V-only** quantizer here. `llama_init_from_model()` refuses any
RotorQuant type as the K cache with

```
planar6 is not usable as a K cache type (RotorQuant is V-only: ...)
keep K at f16/f32/q8_0 and quantize V instead, e.g. -ctk q8_0 -ctv planar6
```

because the quality loss is not a kernel or layout bug: the stored blocks are
bit-reproducible (dequantizing the stored block reproduces a host-side re-quantization of
the pre-quantization K source to ~1e-4 relative), yet 6-bit K alone already costs +42 PPL
on a 0.5B model, and 4-/3-bit K are unusable. Set
`LLAMA_KV_ROTORQUANT_K_ALLOW=1` to run those pairs anyway (degraded, for experiments).

Pairs that have a *kernel* but no compiled instance — e.g. `q8_0` K + `iso3` V — are
rejected with `unsupported K/V cache type combination: q8_0/iso3 (no flash-attention
kernel is compiled for it)` instead of aborting deep inside ggml-backend. A hard
`llama_params_fit` error also stops `common_init_result` now, instead of continuing with
half-fitted parameters. Previously either case ended in
`GGML_ASSERT(*cur_backend_id != -1)` followed by an access violation.

Block size change (breaking for anything that hardcoded the old layout):
`QK_PLANAR3`, `QK_PLANAR4`, `QK_ISO3` and `QK_ISO4` were reduced from 128 to 64
elements per block in the same change that added `QK_PLANAR6 = 64`, so all five
RotorQuant types now share one 64-element block (and their `qs`/`signs` arrays and
`ggml_half` scale/norm header layout changed accordingly). KV caches are runtime-only
and are never serialized into GGUF, so no model file needs re-conversion, but the bit
layout of these four types is *not* compatible with builds from before this change, and
their measured PPL/perf differ from earlier numbers.

Implementation notes:

- `GGML_CUDA_FA_ALL_QUANTS` is **off** by default in this fork, so every accepted
  mixed pair needs its own `fattn-vec-instance-*` translation unit registered in both
  `ggml/src/ggml-cuda/CMakeLists.txt` and `ggml/src/ggml-hip/CMakeLists.txt`, a
  `FATTN_VEC_CASE` in `ggml_cuda_flash_attn_ext_vec()`, an admission branch in
  `ggml_cuda_get_best_fattn_kernel()` and a vec-only dispatch
  (`rotorquant_v_mixed`). A pair that passes the admission check without a compiled
  instance aborts at `GGML_ABORT("fatal error")` instead of falling back.
- Debug a suspected silent CPU fallback with `FADBG=1`: every FA call prints
  `Ktype=... Vtype=... best=<id>` where `100` = vec (GPU), `200` = tile,
  `0` = no kernel (CPU fallback).
- Other diagnostics, all off unless the variable is set and all read through `getenv()`
  on the CPU side (no extra kernel argument, no extra allocation, no extra sync on the
  default path): `KVDUMP` / `KVDUMP_AT` dump the K/V tensors handed to FA,
  `KVTD` / `KVTD_AT` dump the *dequantized* K plus the Q that FA actually consumes,
  `KVRAW` / `KVRAW_AT` dump pre-rotation K for per-channel statistics, `KSRC` dumps the
  source of `SET_ROWS` before quantization. They are kept because they are what localised
  the mixed-KV dispatch bug and proved the quantize/dequantize path bit-exact; delete the
  `[KR]`/`[KTD]`/`[QTD]`/`[KVDUMP]`/`[KS]` blocks in
  `ggml/src/ggml-cuda/ggml-cuda.cu` if a lean upstream diff is wanted.

`PLANAR6_0` block layout: 64 elements in 52 bytes — `ggml_half norm`,
`ggml_half rnorm` and `qs[48]`, i.e. four 6-bit codes packed little-endian into
three bytes (`q0 | q1<<6 | q2<<12 | q3<<18`) with
`x ≈ (q - 31.5) * norm / 31.5`. Adding a further RotorQuant type means touching, in
order: `ggml.h` (enum, bump `GGML_TYPE_COUNT`), `ggml-common.h` (block + `QK_`/`QR_`
constants), `ggml-planar-quant.{h,c}` (CPU reference), `ggml.c` (type traits +
`ggml_quantize_chunk`), `ggml-quants.c` (data validation), CUDA/HIP
`dequantize.cuh`, `cpy-utils.cuh`, `set-rows.cu`, `convert.cu`, `ggml-cuda.cu`
(KV dump + `SET_ROWS`), `fattn-common.cuh` (`rotorquant_deq_pair`, KQ vec dot, V
dequant), `fattn-vec.cuh`, `fattn.cu` (admission + dispatch), the
`template-instances/` + both `CMakeLists.txt`, `ggml-cpu/ops.cpp` switch lists,
`common/arg.cpp` (`kv_cache_types`) and `tools/llama-bench/llama-bench.cpp`
(`planar6` shorthand).

#### Measured: Qwen2.5-0.5B (f16 weights), RX 6600M / gfx1032, ROCm

Perplexity, 32 chunks × `n_ctx=256` on the repo's own Markdown corpus:

| K / V | PPL | Δ vs f16/f16 |
|-------|-----|--------------|
| `f16 / f16` | 75.36 | — |
| `f16 / planar6` | 75.33 | −0.03 |
| `f16 / planar4` | 75.94 | +0.58 |
| `f16 / planar3` | 76.32 | +0.96 |
| `q8_0 / planar6` | 76.30 | +0.94 |
| `q8_0 / f16` | 76.44 | +1.08 |
| `q8_0 / planar4` | 77.47 | +2.11 |
| `q8_0 / planar3` | 78.48 | +3.12 |
| `planar6 / planar6` | 116.37 | +41.0 |
| `planar6 / f16` † | 117.34 | +42.0 |
| `planar4 / f16` † | 367.88 | +292 |
| `planar3 / f16` † | 986.13 | +911 |

† needs `LLAMA_KV_ROTORQUANT_K_ALLOW=1`; rejected by default.

PPL is flat within noise for `f16 / planar6`, so V-side 6-bit is effectively lossless;
`q8_0 / planar6` is the best of the new q8_0-K row. Any RotorQuant type on **K** falls
off a cliff, and the cliff is steep: 6-bit → 4-bit → 3-bit costs +41 → +292 → +911 PPL.
The K-side error is amplified because K participates in the QK dot product before the
rotation is undone, which is why K must stay at `f16`/`q8_0`.

Rotation ablation (`LLAMA_ATTN_ROT_DISABLE=1` turns the in-graph Walsh-Hadamard
rotation off; same corpus and settings, so only the rotation differs):

| K / V | rotation on (default) | rotation off | effect of rotating |
|-------|----------------------|--------------|--------------------|
| `f16 / planar6` | 75.33 | 75.56 | −0.2 |
| `f16 / planar4` | 75.94 | 79.97 | −4.0 |
| `f16 / planar3` | 76.32 | 111.47 | −35.1 |
| `q8_0 / planar3` | 78.48 | 115.34 | −36.9 |
| `planar6 / f16` † | 117.34 | 110.72 | +6.6 |
| `planar4 / f16` † | 367.88 | 248.66 | +119 |
| `planar3 / f16` † | 986.13 | 1088.92 | −103 |

Two conclusions: (1) the rotation is what makes a 3-bit V cache usable at all — without
it `planar3` V goes from +0.96 to +36 PPL, and no amount of bit-width tweaking recovers
that, so keep rotation on; (2) the K-side failure is **not** a rotation bug — disabling
the rotation does not rescue any RotorQuant K configuration (it merely trades one broken
number for another), which is the second independent reason the types are V-only.

`llama-bench -p 512 -n 128 -r 3` (t/s):

| K / V | pp512 | tg128 |
|-------|-------|-------|
| `f16 / f16` | 7677.90 | 124.19 |
| `f16 / planar4` | 7475.46 | 119.79 |
| `f16 / planar6` | 7412.42 | 118.84 |
| `f16 / planar3` | 7353.71 | 110.55 |
| `q8_0 / planar3` | 5048.70 | 107.33 |
| `q8_0 / planar4` | 4891.54 | 118.07 |
| `q8_0 / planar6` | 4811.22 | 116.85 |
| `q8_0 / f16` | 4597.21 | 121.38 |
| `planar6 / planar6` | 4298.09 | 115.67 |

Takeaways: `planar3` on V is close to free in PPL while cutting V-cache memory from
16 bit to 3.25 bit per element (~4.9×); `planar6` on V (6.5 bpe, ~2.5×) costs nothing
measurable but saves less, so it is the safe choice when quality matters more than VRAM.
Putting a RotorQuant quantizer on **K** is not viable at any bit width (the K-side cliff
sits around 5–6 bit and even 6-bit loses ~41 PPL on this 0.5B model), which is why `q8_0`
(or `f16`) K + `planar3` V is the recommended pairing. All vec-kernel pairs run at
4.3–7.7 k t/s prompt and ~107–125 t/s generation on the RX 6600M; a silent CPU fallback
shows up as a pp512 collapse to a few hundred t/s and is detectable with `FADBG=1`.

Correctness evidence, and what it does *not* cover:

- The KV path was checked numerically, not just by eyeballing loss: dumping the
  dequantized K that FA consumes (`KVTD=1`) and re-quantizing the pre-quantization
  `SET_ROWS` source (`KSRC=1`) on the host agrees to 3e-5…3e-4 relative, so the CUDA
  quantize/dequantize/pack layout, the 64-element block, and the FA-side dequant all
  match each other. What is left is quantizer resolution (per-block absmax ranges of
  ~2% relative K error after the rotation), which is why K cannot be compressed here.
- `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` finishes with 0 failures, but every
  `planar*`/`iso*` FA case is *skipped* as `not supported [ROCm0]` (only the `q8_0` cases
  actually execute). That run therefore proves the admission logic is consistent with the
  backend, not that RotorQuant FA numerics are right; the PPL table above and the
  setup-guard smoke tests are the real evidence.

### 🦅 EAGLE3 Speculative Decoding
Full integration of [EAGLE3](https://github.com/SafeAILab/EAGLE) (Lossless Acceleration of LLM Decoding by Feature Extrapolation) by [Yuhui Li et al. / SafeAILab](https://github.com/SafeAILab/EAGLE):
- Hidden state extraction → FC encoder → 1-layer transformer decoder → autoregressive draft loop
- GGUF converter for EAGLE3 safetensors (`convert_hf_to_gguf.py`)
- Automatic weight tying (lm_head → token_embd) for EAGLE3 models
- `spec_harness` reusable validation tool for any speculative draft model
- Works with `llama-speculative-simple` — just pass `-md <eagle3.gguf>` alongside your target model

---

## AMD ROCm Exclusive Features

### 👻 PHANTOM-X — Zero-Copy Ghost-Draft N-Gram Speculation
Single-file C++ implementation (`common/phantom.h`, 525 lines) of our novel speculative decoding algorithm:
- Bloom filter negative bigram learning with FNV-1a hash and aging
- N-gram corpus for context-aware draft generation
- Pinned memory ring buffer for zero-copy CPU→GPU DMA
- Adaptive ghost-pool scaling (1–8 workers)
- Integrated into `common/speculative.cpp`

### 🔧 Wave32 RDNA2 Kernel Optimizations
Custom 128-thread Wave32 paths for RDNA2 architecture:
- **RMSNorm** — Wave32-optimized reduction
- **RoPE** — Rotary position embedding for RDNA2 wavefront size

### 🔗 gfx1031 Compatibility
Full compatibility layer for gfx1031 (RX 6700 XT) via gfx1030 normalization:
- `HSA_OVERRIDE_GFX_VERSION=10.3.0` environment variable
- `GPU_TARGETS=gfx1030` build targeting
- Null context guard for model loading failures (fail-fast on OOM)

---

## Branches

| Branch | What |
|--------|------|
| `master` | Main — Q1_0_G128 + EAGLE3 + RotorQuant KV + PHANTOM-X + Wave32 RDNA2 |
| `audio/lfm2.5-bringup` | LFM2.5-Audio pipeline (experimental) |

---

## Quick Start (ROCm)

### Prerequisites
- AMD GPU with ROCm support (tested on RX 6700 XT / gfx1031)
- ROCm 6.x
- CMake 3.14+

### Build
```bash
git clone https://github.com/carlosfundora/llama.cpp-1-bit-turbo.git
cd llama.cpp-1-bit-turbo

export HSA_OVERRIDE_GFX_VERSION=10.3.0    # Required for gfx1031 → gfx1030
export GPU_TARGETS=gfx1030

cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

### Serve a 1-Bit Model
```bash
./build/bin/llama-server \
  -m /path/to/Bonsai-1.7B-Q1_0.gguf \
  --host 0.0.0.0 --port 8080
```

### EAGLE3 Speculative Decoding
```bash
./build/bin/llama-speculative-simple \
  -m /path/to/Bonsai-4B.gguf \
  -md /path/to/Bonsai-4B-EAGLE3-f16.gguf \
  -ngl 99 -ngld 99 \
  -p "The capital of France is" \
  -n 128
```

---

## Upstream README

## Quick start

Getting started with llama.cpp is straightforward. Here are several ways to install it on your machine:

- Install `llama.cpp` using [brew, nix or winget](docs/install.md)
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed, you'll need a model to work with. Head to the [Obtaining and quantizing models](#obtaining-and-quantizing-models) section to learn more.

Example command:

```sh
# Use a local model file
llama-cli -m my_model.gguf

# Or download and run a model directly from Hugging Face
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF

# Launch OpenAI-compatible API server
llama-server -hf ggml-org/gemma-3-1b-it-GGUF
```

## Description

The main goal of `llama.cpp` is to enable LLM inference with minimal setup and state-of-the-art performance on a wide
range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is the main playground for developing new features for the [ggml](https://github.com/ggml-org/ggml) library.

<details>
<summary>Models</summary>

Typically finetunes of the base models below are supported as well.

Instructions for adding support for new models: [HOWTO-add-model.md](docs/development/HOWTO-add-model.md)

#### Text-only

- [X] LLaMA 🦙
- [x] LLaMA 2 🦙🦙
- [x] LLaMA 3 🦙🦙🦙
- [X] [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-v0.1)
- [x] [Mixtral MoE](https://huggingface.co/models?search=mistral-ai/Mixtral)
- [x] [DBRX](https://huggingface.co/databricks/dbrx-instruct)
- [x] [Jamba](https://huggingface.co/ai21labs)
- [X] [Falcon](https://huggingface.co/models?search=tiiuae/falcon)
- [X] [Chinese LLaMA / Alpaca](https://github.com/ymcui/Chinese-LLaMA-Alpaca) and [Chinese LLaMA-2 / Alpaca-2](https://github.com/ymcui/Chinese-LLaMA-Alpaca-2)
- [X] [Vigogne (French)](https://github.com/bofenghuang/vigogne)
- [X] [BERT](https://github.com/ggml-org/llama.cpp/pull/5423)
- [X] [Koala](https://bair.berkeley.edu/blog/2023/04/03/koala/)
- [X] [Baichuan 1 & 2](https://huggingface.co/models?search=baichuan-inc/Baichuan) + [derivations](https://huggingface.co/hiyouga/baichuan-7b-sft)
- [X] [Aquila 1 & 2](https://huggingface.co/models?search=BAAI/Aquila)
- [X] [Starcoder models](https://github.com/ggml-org/llama.cpp/pull/3187)
- [X] [Refact](https://huggingface.co/smallcloudai/Refact-1_6B-fim)
- [X] [MPT](https://github.com/ggml-org/llama.cpp/pull/3417)
- [X] [Bloom](https://github.com/ggml-org/llama.cpp/pull/3553)
- [x] [Yi models](https://huggingface.co/models?search=01-ai/Yi)
- [X] [StableLM models](https://huggingface.co/stabilityai)
- [x] [Deepseek models](https://huggingface.co/models?search=deepseek-ai/deepseek)
- [x] [Qwen models](https://huggingface.co/models?search=Qwen/Qwen)
- [x] [PLaMo-13B](https://github.com/ggml-org/llama.cpp/pull/3557)
- [x] [Phi models](https://huggingface.co/models?search=microsoft/phi)
- [x] [PhiMoE](https://github.com/ggml-org/llama.cpp/pull/11003)
- [x] [GPT-2](https://huggingface.co/gpt2)
- [x] [Orion 14B](https://github.com/ggml-org/llama.cpp/pull/5118)
- [x] [InternLM2](https://huggingface.co/models?search=internlm2)
- [x] [CodeShell](https://github.com/WisdomShell/codeshell)
- [x] [Gemma](https://ai.google.dev/gemma)
- [x] [Mamba](https://github.com/state-spaces/mamba)
- [x] [Grok-1](https://huggingface.co/keyfan/grok-1-hf)
- [x] [Xverse](https://huggingface.co/models?search=xverse)
- [x] [Command-R models](https://huggingface.co/models?search=CohereForAI/c4ai-command-r)
- [x] [SEA-LION](https://huggingface.co/models?search=sea-lion)
- [x] [GritLM-7B](https://huggingface.co/GritLM/GritLM-7B) + [GritLM-8x7B](https://huggingface.co/GritLM/GritLM-8x7B)
- [x] [OLMo](https://allenai.org/olmo)
- [x] [OLMo 2](https://allenai.org/olmo)
- [x] [OLMoE](https://huggingface.co/allenai/OLMoE-1B-7B-0924)
- [x] [Granite models](https://huggingface.co/collections/ibm-granite/granite-code-models-6624c5cec322e4c148c8b330)
- [x] [GPT-NeoX](https://github.com/EleutherAI/gpt-neox) + [Pythia](https://github.com/EleutherAI/pythia)
- [x] [Snowflake-Arctic MoE](https://huggingface.co/collections/Snowflake/arctic-66290090abe542894a5ac520)
- [x] [Smaug](https://huggingface.co/models?search=Smaug)
- [x] [Poro 34B](https://huggingface.co/LumiOpen/Poro-34B)
- [x] [Bitnet b1.58 models](https://huggingface.co/1bitLLM)
- [x] [Flan T5](https://huggingface.co/models?search=flan-t5)
- [x] [Open Elm models](https://huggingface.co/collections/apple/openelm-instruct-models-6619ad295d7ae9f868b759ca)
- [x] [ChatGLM3-6b](https://huggingface.co/THUDM/chatglm3-6b) + [ChatGLM4-9b](https://huggingface.co/THUDM/glm-4-9b) + [GLMEdge-1.5b](https://huggingface.co/THUDM/glm-edge-1.5b-chat) + [GLMEdge-4b](https://huggingface.co/THUDM/glm-edge-4b-chat)
- [x] [GLM-4-0414](https://huggingface.co/collections/THUDM/glm-4-0414-67f3cbcb34dd9d252707cb2e)
- [x] [SmolLM](https://huggingface.co/collections/HuggingFaceTB/smollm-6695016cad7167254ce15966)
- [x] [EXAONE-3.0-7.8B-Instruct](https://huggingface.co/LGAI-EXAONE/EXAONE-3.0-7.8B-Instruct)
- [x] [FalconMamba Models](https://huggingface.co/collections/tiiuae/falconmamba-7b-66b9a580324dd1598b0f6d4a)
- [x] [Jais](https://huggingface.co/inceptionai/jais-13b-chat)
- [x] [Bielik-11B-v2.3](https://huggingface.co/collections/speakleash/bielik-11b-v23-66ee813238d9b526a072408a)
- [x] [RWKV-7](https://huggingface.co/collections/shoumenchougou/rwkv7-gxx-gguf)
- [x] [RWKV-6](https://github.com/BlinkDL/RWKV-LM)
- [x] [QRWKV-6](https://huggingface.co/recursal/QRWKV6-32B-Instruct-Preview-v0.1)
- [x] [GigaChat-20B-A3B](https://huggingface.co/ai-sage/GigaChat-20B-A3B-instruct)
- [X] [Trillion-7B-preview](https://huggingface.co/trillionlabs/Trillion-7B-preview)
- [x] [Ling models](https://huggingface.co/collections/inclusionAI/ling-67c51c85b34a7ea0aba94c32)
- [x] [LFM2 models](https://huggingface.co/collections/LiquidAI/lfm2-686d721927015b2ad73eaa38)
- [x] [Hunyuan models](https://huggingface.co/collections/tencent/hunyuan-dense-model-6890632cda26b19119c9c5e7)
- [x] [BailingMoeV2 (Ring/Ling 2.0) models](https://huggingface.co/collections/inclusionAI/ling-v2-68bf1dd2fc34c306c1fa6f86)

#### Multimodal

- [x] [LLaVA 1.5 models](https://huggingface.co/collections/liuhaotian/llava-15-653aac15d994e992e2677a7e), [LLaVA 1.6 models](https://huggingface.co/collections/liuhaotian/llava-16-65b9e40155f60fd046a5ccf2)
- [x] [BakLLaVA](https://huggingface.co/models?search=SkunkworksAI/Bakllava)
- [x] [Obsidian](https://huggingface.co/NousResearch/Obsidian-3B-V0.5)
- [x] [ShareGPT4V](https://huggingface.co/models?search=Lin-Chen/ShareGPT4V)
- [x] [MobileVLM 1.7B/3B models](https://huggingface.co/models?search=mobileVLM)
- [x] [Yi-VL](https://huggingface.co/models?search=Yi-VL)
- [x] [Mini CPM](https://huggingface.co/models?search=MiniCPM)
- [x] [Moondream](https://huggingface.co/vikhyatk/moondream2)
- [x] [Bunny](https://github.com/BAAI-DCAI/Bunny)
- [x] [GLM-EDGE](https://huggingface.co/models?search=glm-edge)
- [x] [Qwen2-VL](https://huggingface.co/collections/Qwen/qwen2-vl-66cee7455501d7126940800d)
- [x] [LFM2-VL](https://huggingface.co/collections/LiquidAI/lfm2-vl-68963bbc84a610f7638d5ffa)

</details>

<details>
<summary>Bindings</summary>

- Python: [ddh0/easy-llama](https://github.com/ddh0/easy-llama)
- Python: [abetlen/llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- Go: [go-skynet/go-llama.cpp](https://github.com/go-skynet/go-llama.cpp)
- Node.js: [withcatai/node-llama-cpp](https://github.com/withcatai/node-llama-cpp)
- JS/TS (llama.cpp server client): [lgrammel/modelfusion](https://modelfusion.dev/integration/model-provider/llamacpp)
- JS/TS (Programmable Prompt Engine CLI): [offline-ai/cli](https://github.com/offline-ai/cli)
- JavaScript/Wasm (works in browser): [tangledgroup/llama-cpp-wasm](https://github.com/tangledgroup/llama-cpp-wasm)
- Typescript/Wasm (nicer API, available on npm): [ngxson/wllama](https://github.com/ngxson/wllama)
- Ruby: [yoshoku/llama_cpp.rb](https://github.com/yoshoku/llama_cpp.rb)
- Ruby: [docusealco/rllama](https://github.com/docusealco/rllama)
- Rust (more features): [edgenai/llama_cpp-rs](https://github.com/edgenai/llama_cpp-rs)
- Rust (nicer API): [mdrokz/rust-llama.cpp](https://github.com/mdrokz/rust-llama.cpp)
- Rust (more direct bindings): [utilityai/llama-cpp-rs](https://github.com/utilityai/llama-cpp-rs)
- Rust (automated build from crates.io): [ShelbyJenkins/llm_client](https://github.com/ShelbyJenkins/llm_client)
- C#/.NET: [SciSharp/LLamaSharp](https://github.com/SciSharp/LLamaSharp)
- C#/VB.NET (more features - community license): [LM-Kit.NET](https://docs.lm-kit.com/lm-kit-net/index.html)
- Scala 3: [donderom/llm4s](https://github.com/donderom/llm4s)
- Clojure: [phronmophobic/llama.clj](https://github.com/phronmophobic/llama.clj)
- React Native: [mybigday/llama.rn](https://github.com/mybigday/llama.rn)
- Java: [kherud/java-llama.cpp](https://github.com/kherud/java-llama.cpp)
- Java: [QuasarByte/llama-cpp-jna](https://github.com/QuasarByte/llama-cpp-jna)
- Zig: [deins/llama.cpp.zig](https://github.com/Deins/llama.cpp.zig)
- Flutter/Dart: [netdur/llama_cpp_dart](https://github.com/netdur/llama_cpp_dart)
- Flutter: [xuegao-tzx/Fllama](https://github.com/xuegao-tzx/Fllama)
- PHP (API bindings and features built on top of llama.cpp): [distantmagic/resonance](https://github.com/distantmagic/resonance) [(more info)](https://github.com/ggml-org/llama.cpp/pull/6326)
- Guile Scheme: [guile_llama_cpp](https://savannah.nongnu.org/projects/guile-llama-cpp)
- Swift [srgtuszy/llama-cpp-swift](https://github.com/srgtuszy/llama-cpp-swift)
- Swift [ShenghaiWang/SwiftLlama](https://github.com/ShenghaiWang/SwiftLlama)
- Delphi [Embarcadero/llama-cpp-delphi](https://github.com/Embarcadero/llama-cpp-delphi)
- Go (no CGo needed): [hybridgroup/yzma](https://github.com/hybridgroup/yzma)
- Android: [llama.android](/examples/llama.android)

</details>

<details>
<summary>UIs</summary>

*(to have a project listed here, it should clearly state that it depends on `llama.cpp`)*

- [AI Sublime Text plugin](https://github.com/yaroslavyaroslav/OpenAI-sublime-text) (MIT)
- [BonzAI App](https://apps.apple.com/us/app/bonzai-your-local-ai-agent/id6752847988) (proprietary)
- [cztomsik/ava](https://github.com/cztomsik/ava) (MIT)
- [Dot](https://github.com/alexpinel/Dot) (GPL)
- [eva](https://github.com/ylsdamxssjxxdd/eva) (MIT)
- [iohub/collama](https://github.com/iohub/coLLaMA) (Apache-2.0)
- [janhq/jan](https://github.com/janhq/jan) (AGPL)
- [johnbean393/Sidekick](https://github.com/johnbean393/Sidekick) (MIT)
- [KanTV](https://github.com/zhouwg/kantv?tab=readme-ov-file) (Apache-2.0)
- [KodiBot](https://github.com/firatkiral/kodibot) (GPL)
- [llama.vim](https://github.com/ggml-org/llama.vim) (MIT)
- [LARS](https://github.com/abgulati/LARS) (AGPL)
- [Llama Assistant](https://github.com/vietanhdev/llama-assistant) (GPL)
- [LlamaLib](https://github.com/undreamai/LlamaLib) (Apache-2.0)
- [LLMFarm](https://github.com/guinmoon/LLMFarm?tab=readme-ov-file) (MIT)
- [LLMUnity](https://github.com/undreamai/LLMUnity) (MIT)
- [LMStudio](https://lmstudio.ai/) (proprietary)
- [LocalAI](https://github.com/mudler/LocalAI) (MIT)
- [LostRuins/koboldcpp](https://github.com/LostRuins/koboldcpp) (AGPL)
- [MindMac](https://mindmac.app) (proprietary)
- [MindWorkAI/AI-Studio](https://github.com/MindWorkAI/AI-Studio) (FSL-1.1-MIT)
- [Mobile-Artificial-Intelligence/maid](https://github.com/Mobile-Artificial-Intelligence/maid) (MIT)
- [Mozilla-Ocho/llamafile](https://github.com/Mozilla-Ocho/llamafile) (Apache-2.0)
- [nat/openplayground](https://github.com/nat/openplayground) (MIT)
- [nomic-ai/gpt4all](https://github.com/nomic-ai/gpt4all) (MIT)
- [ollama/ollama](https://github.com/ollama/ollama) (MIT)
- [oobabooga/text-generation-webui](https://github.com/oobabooga/text-generation-webui) (AGPL)
- [PocketPal AI](https://github.com/a-ghorbani/pocketpal-ai) (MIT)
- [psugihara/FreeChat](https://github.com/psugihara/FreeChat) (MIT)
- [ptsochantaris/emeltal](https://github.com/ptsochantaris/emeltal) (MIT)
- [pythops/tenere](https://github.com/pythops/tenere) (AGPL)
- [ramalama](https://github.com/containers/ramalama) (MIT)
- [semperai/amica](https://github.com/semperai/amica) (MIT)
- [withcatai/catai](https://github.com/withcatai/catai) (MIT)
- [Autopen](https://github.com/blackhole89/autopen) (GPL)

</details>

<details>
<summary>Tools</summary>

- [akx/ggify](https://github.com/akx/ggify) – download PyTorch models from Hugging Face Hub and convert them to GGML
- [akx/ollama-dl](https://github.com/akx/ollama-dl) – download models from the Ollama library to be used directly with llama.cpp
- [crashr/gppm](https://github.com/crashr/gppm) – launch llama.cpp instances utilizing NVIDIA Tesla P40 or P100 GPUs with reduced idle power consumption
- [gpustack/gguf-parser](https://github.com/gpustack/gguf-parser-go/tree/main/cmd/gguf-parser) - review/check the GGUF file and estimate the memory usage
- [Styled Lines](https://marketplace.unity.com/packages/tools/generative-ai/styled-lines-llama-cpp-model-292902) (proprietary licensed, async wrapper of inference part for game development in Unity3d with pre-built Mobile and Web platform wrappers and a model example)
- [unslothai/unsloth](https://github.com/unslothai/unsloth) – 🦥 exports/saves fine-tuned and trained models to GGUF (Apache-2.0)

</details>

<details>
<summary>Infrastructure</summary>

- [Paddler](https://github.com/intentee/paddler) - Open-source LLMOps platform for hosting and scaling AI in your own infrastructure
- [GPUStack](https://github.com/gpustack/gpustack) - Manage GPU clusters for running LLMs
- [llama_cpp_canister](https://github.com/onicai/llama_cpp_canister) - llama.cpp as a smart contract on the Internet Computer, using WebAssembly
- [llama-swap](https://github.com/mostlygeek/llama-swap) - transparent proxy that adds automatic model switching with llama-server
- [Kalavai](https://github.com/kalavai-net/kalavai-client) - Crowdsource end to end LLM deployment at any scale
- [llmaz](https://github.com/InftyAI/llmaz) - ☸️ Easy, advanced inference platform for large language models on Kubernetes.
- [LLMKube](https://github.com/defilantech/llmkube) - Kubernetes operator for llama.cpp with multi-GPU and Apple Silicon Metal
  support"
</details>

<details>
<summary>Games</summary>

- [Lucy's Labyrinth](https://github.com/MorganRO8/Lucys_Labyrinth) - A simple maze game where agents controlled by an AI model will try to trick you.

</details>


## Supported backends

| Backend | Target devices |
| --- | --- |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [SYCL](docs/backend/SYCL.md) | Intel and Nvidia GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [CANN](docs/build.md#cann) | Ascend NPU |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [WebGPU [In Progress]](docs/build.md#webgpu) | All |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [Hexagon [In Progress]](docs/backend/snapdragon/README.md) | Snapdragon |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |

## Obtaining and quantizing models

The [Hugging Face](https://huggingface.co) platform hosts a [number of LLMs](https://huggingface.co/models?library=gguf&sort=trending) compatible with `llama.cpp`:

- [Trending](https://huggingface.co/models?library=gguf&sort=trending)
- [LLaMA](https://huggingface.co/models?sort=trending&search=llama+gguf)

You can either manually download the GGUF file or directly use any `llama.cpp`-compatible models from [Hugging Face](https://huggingface.co/) or other model hosting sites, by using this CLI argument: `-hf <user>/<model>[:quant]`. For example:

```sh
llama-cli -hf ggml-org/gemma-3-1b-it-GGUF
```

By default, the CLI would download from Hugging Face, you can switch to other options with the environment variable `MODEL_ENDPOINT`. The `MODEL_ENDPOINT` must point to a Hugging Face compatible API endpoint.

After downloading a model, use the CLI tools to run it locally - see below.

`llama.cpp` requires the model to be stored in the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) file format. Models in other data formats can be converted to GGUF using the `convert_*.py` Python scripts in this repo.

The Hugging Face platform provides a variety of online tools for converting, quantizing and hosting models with `llama.cpp`:

- Use the [GGUF-my-repo space](https://huggingface.co/spaces/ggml-org/gguf-my-repo) to convert to GGUF format and quantize model weights to smaller sizes
- Use the [GGUF-my-LoRA space](https://huggingface.co/spaces/ggml-org/gguf-my-lora) to convert LoRA adapters to GGUF format (more info: https://github.com/ggml-org/llama.cpp/discussions/10123)
- Use the [GGUF-editor space](https://huggingface.co/spaces/CISCai/gguf-editor) to edit GGUF meta data in the browser (more info: https://github.com/ggml-org/llama.cpp/discussions/9268)
- Use the [Inference Endpoints](https://ui.endpoints.huggingface.co/) to directly host `llama.cpp` in the cloud (more info: https://github.com/ggml-org/llama.cpp/discussions/9669)

To learn more about model quantization, [read this documentation](tools/quantize/README.md)

## [`llama-cli`](tools/cli)

#### A CLI tool for accessing and experimenting with most of `llama.cpp`'s functionality.

- <details open>
    <summary>Run in conversation mode</summary>

    Models with a built-in chat template will automatically activate conversation mode. If this doesn't occur, you can manually enable it by adding `-cnv` and specifying a suitable chat template with `--chat-template NAME`

    ```bash
    llama-cli -m model.gguf

    # > hi, who are you?
    # Hi there! I'm your helpful assistant! I'm an AI-powered chatbot designed to assist and provide information to users like you. I'm here to help answer your questions, provide guidance, and offer support on a wide range of topics. I'm a friendly and knowledgeable AI, and I'm always happy to help with anything you need. What's on your mind, and how can I assist you today?
    #
    # > what is 1+1?
    # Easy peasy! The answer to 1+1 is... 2!
    ```

    </details>

- <details>
    <summary>Run in conversation mode with custom chat template</summary>

    ```bash
    # use the "chatml" template (use -h to see the list of supported templates)
    llama-cli -m model.gguf -cnv --chat-template chatml

    # use a custom template
    llama-cli -m model.gguf -cnv --in-prefix 'User: ' --reverse-prompt 'User:'
    ```

    </details>

- <details>
    <summary>Constrain the output with a custom grammar</summary>

    ```bash
    llama-cli -m model.gguf -n 256 --grammar-file grammars/json.gbnf -p 'Request: schedule a call at 8pm; Command:'

    # {"appointmentTime": "8pm", "appointmentDetails": "schedule a a call"}
    ```

    The [grammars/](grammars/) folder contains a handful of sample grammars. To write your own, check out the [GBNF Guide](grammars/README.md).

    For authoring more complex JSON grammars, check out https://grammar.intrinsiclabs.ai/

    </details>


## [`llama-server`](tools/server)

#### A lightweight, [OpenAI API](https://github.com/openai/openai-openapi) compatible, HTTP server for serving LLMs.

- <details open>
    <summary>Start a local HTTP server with default configuration on port 8080</summary>

    ```bash
    llama-server -m model.gguf --port 8080

    # Basic web UI can be accessed via browser: http://localhost:8080
    # Chat completion endpoint: http://localhost:8080/v1/chat/completions
    ```

    </details>

- <details>
    <summary>Support multiple-users and parallel decoding</summary>

    ```bash
    # up to 4 concurrent requests, each with 4096 max context
    llama-server -m model.gguf -c 16384 -np 4
    ```

    </details>

- <details>
    <summary>Enable speculative decoding</summary>

    ```bash
    # the draft.gguf model should be a small variant of the target model.gguf
    llama-server -m model.gguf -md draft.gguf
    ```

    </details>

- <details>
    <summary>Serve an embedding model</summary>

    ```bash
    # use the /embedding endpoint
    llama-server -m model.gguf --embedding --pooling cls -ub 8192
    ```

    </details>

- <details>
    <summary>Serve a reranking model</summary>

    ```bash
    # use the /reranking endpoint
    llama-server -m model.gguf --reranking
    ```

    </details>

- <details>
    <summary>Constrain all outputs with a grammar</summary>

    ```bash
    # custom grammar
    llama-server -m model.gguf --grammar-file grammar.gbnf

    # JSON
    llama-server -m model.gguf --grammar-file grammars/json.gbnf
    ```

    </details>


## [`llama-perplexity`](tools/perplexity)

#### A tool for measuring the [perplexity](tools/perplexity/README.md) [^1] (and other quality metrics) of a model over a given text.

- <details open>
    <summary>Measure the perplexity over a text file</summary>

    ```bash
    llama-perplexity -m model.gguf -f file.txt

    # [1]15.2701,[2]5.4007,[3]5.3073,[4]6.2965,[5]5.8940,[6]5.6096,[7]5.7942,[8]4.9297, ...
    # Final estimate: PPL = 5.4007 +/- 0.67339
    ```

    </details>

- <details>
    <summary>Measure KL divergence</summary>

    ```bash
    # TODO
    ```

    </details>

[^1]: [https://huggingface.co/docs/transformers/perplexity](https://huggingface.co/docs/transformers/perplexity)

## [`llama-bench`](tools/llama-bench)

#### Benchmark the performance of the inference for various parameters.

- <details open>
    <summary>Run default benchmark</summary>

    ```bash
    llama-bench -m model.gguf

    # Output:
    # | model               |       size |     params | backend    | threads |          test |                  t/s |
    # | ------------------- | ---------: | ---------: | ---------- | ------: | ------------: | -------------------: |
    # | qwen2 1.5B Q4_0     | 885.97 MiB |     1.54 B | Metal,BLAS |      16 |         pp512 |      5765.41 ± 20.55 |
    # | qwen2 1.5B Q4_0     | 885.97 MiB |     1.54 B | Metal,BLAS |      16 |         tg128 |        197.71 ± 0.81 |
    #
    # build: 3e0ba0e60 (4229)
    ```

    </details>

## [`llama-simple`](examples/simple)

#### A minimal example for implementing apps with `llama.cpp`. Useful for developers.

- <details>
    <summary>Basic text completion</summary>

    ```bash
    llama-simple -m model.gguf

    # Hello my name is Kaitlyn and I am a 16 year old girl. I am a junior in high school and I am currently taking a class called "The Art of
    ```

    </details>


## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- See [good first issues](https://github.com/ggml-org/llama.cpp/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) for tasks suitable for first contributions
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information
- Make sure to read this: [Inference at the edge](https://github.com/ggml-org/llama.cpp/discussions/205)
- A bit of backstory for those who are interested: [Changelog podcast](https://changelog.com/podcast/532)

## Other documentation

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development documentation

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)

#### Seminal papers and background on the models

If your issue is with model generation quality, then please at least scan the following links and papers to understand the limitations of LLaMA models. This is especially important when choosing an appropriate model size and appreciating both the significant and subtle differences between LLaMA models and ChatGPT:
- LLaMA:
    - [Introducing LLaMA: A foundational, 65-billion-parameter large language model](https://ai.facebook.com/blog/large-language-model-llama-meta-ai/)
    - [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
- GPT-3
    - [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- GPT-3.5 / InstructGPT / ChatGPT:
    - [Aligning language models to follow instructions](https://openai.com/research/instruction-following)
    - [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155)

## XCFramework
The XCFramework is a precompiled version of the library for iOS, visionOS, tvOS,
and macOS. It can be used in Swift projects without the need to compile the
library from source. For example:
```swift
// swift-tools-version: 5.10
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "MyLlamaPackage",
    targets: [
        .executableTarget(
            name: "MyLlamaPackage",
            dependencies: [
                "LlamaFramework"
            ]),
        .binaryTarget(
            name: "LlamaFramework",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b5046/llama-b5046-xcframework.zip",
            checksum: "c19be78b5f00d8d29a25da41042cb7afa094cbf6280a225abe614b03b20029ab"
        )
    ]
)
```
The above example is using an intermediate build `b5046` of the library. This can be modified
to use a different version by changing the URL and checksum.

## Completions
Command-line completion is available for some environments.

#### Bash Completion
```bash
$ build/bin/llama-cli --completion-bash > ~/.llama-completion.bash
$ source ~/.llama-completion.bash
```
Optionally this can be added to your `.bashrc` or `.bash_profile` to load it
automatically. For example:
```console
$ echo "source ~/.llama-completion.bash" >> ~/.bashrc
```

## Dependencies

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [stb-image](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [miniaudio.h](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain

---

## 1-Bit Turbo EAGLE — CLI Reference

### EAGLE3 Speculative Decoding

Run EAGLE3 speculative decoding with `llama-speculative-simple`:

```bash
# Basic EAGLE3 speculative decoding
./build/bin/llama-speculative-simple \
  -m /path/to/Bonsai-4B.gguf \
  -md /path/to/Bonsai-4B-EAGLE3-f16.gguf \
  -ngl 99 -ngld 99 \
  -p "The capital of France is" \
  -n 128

# With FlashAttention enabled
./build/bin/llama-speculative-simple \
  -m /path/to/Bonsai-4B.gguf \
  -md /path/to/Bonsai-4B-EAGLE3-f16.gguf \
  -ngl 99 -ngld 99 --flash-attn \
  -p "Write a Python function to compute fibonacci numbers" \
  -n 256
```

| Flag | Description |
|------|-------------|
| `-m <path>` | Target model (Q1_0_G128 GGUF) |
| `-md <path>` | EAGLE3 draft model (F16 or quantized GGUF) |
| `-ngl <n>` | GPU layers for target model (99 = all) |
| `-ngld <n>` | GPU layers for draft model (99 = all) |
| `--flash-attn` / `-fa` | Enable FlashAttention |
| `-n <n>` | Number of tokens to generate |
| `-p <text>` | Prompt text |
| `--draft-max <n>` | Max draft tokens per round (default: 5) |
| `--draft-p-min <f>` | Min confidence to continue drafting (default: 0.5) |

### Converting EAGLE3 Models to GGUF

```bash
# Convert EAGLE3 safetensors → GGUF (auto-detects EAGLE3 architecture)
python convert_hf_to_gguf.py /path/to/Bonsai-4B-EAGLE3/ --outtype f16

# Weight tying: lm_head is automatically skipped, runtime uses token_embd
```

### Speculative Harness (spec_harness) — Validation Tool

Reusable tool for validating any speculative draft model against its target:

```bash
# Build
cmake --build build --target llama-spec-harness

# Capture target hidden states + tokens
./build/bin/llama-spec-harness \
  -m /path/to/Bonsai-4B.gguf -ngl 99 \
  -p "The capital of France is" -n 50 \
  -o /tmp/spec_capture.bin

# Validate with Python reference decoder
python scripts/spec_harness.py validate \
  --capture /tmp/spec_capture.bin \
  --eagle3-model /path/to/Bonsai-4B-EAGLE3/ \
  --report
```

### Q1_0_G128 Benchmarks (AMD RX 6700 XT, gfx1030, 12GB)

```
Model           pp (t/s)    tg (t/s)    VRAM
Bonsai-1.7B     2152        209         ~0.5 GB
Bonsai-4B       867         122         ~1.1 GB
Bonsai-8B       454         92          ~2.2 GB
```

### Environment

```bash
export HSA_OVERRIDE_GFX_VERSION=10.3.0   # Required for gfx1031 → gfx1030
export GPU_TARGETS=gfx1030               # Build target

# Build
cmake -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```
