# Running 1-bit (Q1_0 / Q1_0_g128) GGUF models on AMD RDNA2 (gfx1032) on Windows

Notes from getting `Bonsai-4B-Q1_0.gguf` (PrismML 1-bit, GGUF type 41 → `GGML_TYPE_Q1_0_g128`)
to run fully offloaded on an RX 6600M (gfx1032, 14 CU, 8 GB) under ROCm on Windows.

Short version: the ROCm runtime has to be assembled by hand (ROCm 10.1.0 pip wheels), the build must be
static, and `Q1_0`/`Q1_0_g128` must be routed to the MMVQ kernel — the upstream cuBLAS fallback aborts in
`hipblasCreate()` on this GPU.

---

## 1. Which ROCm actually works on gfx1032 / Windows

| Runtime | Device enumeration | `hipblasCreate()` | Verdict |
|---|---|---|---|
| Official ROCm 7.1 (`D:\Program Files\AMD\ROCm\7.1`) | `hipInfo` reports *no ROCm-capable device* | n/a | unusable for offload; usable as **build-time** toolchain only |
| TheRock runtime (bundled with Unsloth Studio, `amdhip64_7.dll`) | OK — `AMD Radeon RX 6600M, gfx1032, VMM: no, Wave Size: 32, 8176 MiB` | **fails** (`ROCm error: unknown error`) | can enumerate, cannot run GEMM |
| ROCm 10.1.0 (assembled from pip wheels) | OK | **OK** | the working configuration |

`HIP_VERSION` inside the 10.1.0 core package still reports `7.16.26385` and the DLLs are still
`amdhip64_7.dll` / `hiprtc0716.dll` — 10.1 is a packaging/branding version, the HIP ABI is still 7.x.
Do not read the version string and conclude it is a different ABI.

A quick way to tell "the runtime is broken" from "llama.cpp is broken" is to create a handle from pure
Python `ctypes` against the same directory:

```
hipInit(0) -> 0
hipGetDeviceCount -> 1
rocblas_create_handle -> 0
hipblasCreate -> 0
```

If that passes, the runtime is fine and the problem is in the build/DLL layout. If it fails, no amount of
rebuilding llama.cpp will help.

## 2. Assembling a ROCm 10.1.0 runtime directory

The 10.1.0 packages are not distributed as a Windows installer; they come as wheels. Three are required
and must be merged into one flat directory:

* `rocm_sdk_core` — `amdhip64_7.dll`, `amd_comgr.dll`, `hiprtc0716.dll`, `rocm_kpack.dll`, …
* `rocm_sdk_libraries` — `hipblas.dll`, `rocblas.dll`, `libhipblaslt.dll`, `MIOpen.dll`, `origami.dll`, …
* `rocm_sdk_device_gfx1032` — the per-arch payload (see below)

Per-architecture payload (`device_gfx1032`):

* `.kpack\blas_lib_gfx1032.kpack`, `fft_lib_gfx1032.kpack`, `miopen_lib_gfx1032.kpack`,
  `rand_lib_gfx1032.kpack`, `solver_lib_gfx1032.kpack`, `sparse_lib_gfx1032.kpack`
* `bin\rocblas\library\Kernels.so-000-gfx1032.hsaco`, `TensileLibrary_lazy_gfx1032.dat`

Practical rules that cost time to rediscover:

1. **Every DLL from `rocm_sdk_libraries` must be copied**, not just the obvious ones. Missing `origami.dll`
   (a dependency of `libhipblaslt.dll`) or `rocfft.dll` (dependency of `hipfft.dll`) produces
   `0xC0000135` at load time.
2. llama.cpp links `hipblas`, so a `libhipblas.dll` must exist next to it; copying `hipblas.dll` to
   `libhipblas.dll` is enough (both are the same binary).
3. Set `ROCBLAS_TENSILE_LIBPATH=<rundir>\rocblas\library` and copy the ~142 files from
   `bin\rocblas\library` there, otherwise rocBLAS silently finds no kernels.
4. Set `HIP_PATH` / `ROCM_PATH` to the rundir and put the rundir **first** in `PATH`. Stale TheRock
   entries earlier in `PATH` will be picked up and you will be debugging the wrong runtime.

## 3. Building on Windows (MSVC + hipcc + Ninja)

```
-DGGML_HIP=ON
-DGPU_TARGETS=gfx1032
-DAMDGPU_TARGETS=gfx1032
-DBUILD_SHARED_LIBS=OFF     # required, see below
```

* Official ROCm ships `libhipblas.dll.a` (GNU import library) but no MSVC `hipblas.lib`. Generate one from
  the DLL exports (`dumpbin /exports` → `.def` → `lib /def:`) and drop a shim `hipblasConfig.cmake`
  next to it so `find_package(hipblas)` succeeds.
* `BUILD_SHARED_LIBS=ON` fails at `mtmd.dll` with `undefined symbol: common_init_from_params(...)`;
  `tools/mtmd/CMakeLists.txt` documents that mtmd cannot link against `common`. Static build avoids it.
* A pure-CPU MSVC build fails in `common/phantom.h` (`__builtin_popcountll` not available on MSVC); the
  HIP build compiles that translation unit with clang and is unaffected.

## 4. Why Q1_0 GPU offload aborted, and the fix

Chain of evidence:

1. `ggml/src/ggml-cuda/mmq.cu` — the `GGML_TYPE_Q1_0` / `GGML_TYPE_Q1_0_g128` cases in
   `mul_mat_q_case` are commented out ("disabled due to accuracy issues; for now commenting these to use
   cuBLAS fallback").
2. Re-enabling them does not compile: `mmq_type_traits` only has a `GGML_TYPE_Q1_0` specialization, and
   `mmq.cuh` still has `// extern DECL_MMQ_CASE(GGML_TYPE_Q1_0_g128);` commented out. The pool of
   instantiated kernels simply does not contain `Q1_0_g128`.
3. Therefore `ggml_cuda_should_use_mmq()` returns false for these types and `ggml_cuda_mul_mat` falls
   through to `ggml_cuda_op_mul_mat_cublas()`.
4. That path needs a hipBLAS handle, and `hipblasCreate()` aborts on this GPU. The crash site is
   `common.cuh:1446 cublas_handle`, process exit code `0xC0000409`.

The MMVQ kernel *is* implemented for both types (`vec_dot_q1_0_q8_1`, `vec_dot_q1_0_g128_q8_1`,
`mul_mat_vec_q_switch_ncols_dst`), it is only gated by `src1->ne[1] <= MMVQ_MAX_BATCH_SIZE` (8) in the
dispatcher. So the fix is:

* `ggml-cuda.cu`: treat `Q1_0`/`Q1_0_g128` as MMVQ-only types and ignore the batch-size gate.
* `mmvq.cu`: inside `ggml_cuda_mul_mat_vec_q`, process `ncols_dst` in chunks of `MMVQ_MAX_BATCH_SIZE`,
  offsetting `src1_q8_1`, `ids_d` and `dst_d` per chunk, so prompt-sized batches still work.
* `mmvq.cu` / `mmvq.cuh`: types for which `ggml_cuda_mmvq_has_wide_ncols()` is true (`Q1_0`,
  `Q1_0_g128`) additionally get `ncols_dst` 16 and 32 specializations, and the chunk loop picks the
  widest kernel that fits the remaining columns instead of always using 8. This cuts the number of
  full passes over the weight matrix for prompt-sized batches. Other types are unchanged.

Resulting behaviour on the RX 6600M with `-ngl 99`, `Bonsai-4B-Q1_0.gguf`, `-c 2048`, `-t 8`:

| | CPU (`-ngl 0`) | GPU (ROCm 10.1, `-ngl 99`) |
|---|---|---|
| Prompt | 11.2 t/s | 278–468 t/s |
| Generation | 6.5 t/s | 96–110 t/s |

Effect of the wide specializations, measured through `/completion` timings on `llama-server`
(`-ngl 99 -c 4096`, `temperature 0`, median of 3 runs, same prompt repeated):

| prompt tokens | 8-column chunks | 8/16/32-column chunks | delta |
|---:|---:|---:|---:|
| 47 | 417.7 t/s | 444.8 t/s | +6.5% |
| 139 | 464.6 t/s | 505.0 t/s | +8.7% |
| 553 | 451.1 t/s | 493.7 t/s | +9.4% |

Generation speed is unaffected (~104 t/s).

`llama-bench` is not usable as the harness: it aborts (`0xC0000409`, `ggml-cuda.cu:102 ROCm error`)
on this model even with a `-p 8` test and even on the pre-specialization build. Use the
`llama-server` timings instead — note that `llama-cli --show-timings` writes through the Windows
console handle and therefore disappears when stdout/stderr are redirected to a file.

Memory breakdown at `-c 4096`: `ROCm0 1417 = model 540 + context 576 + compute 301`, host `~70 MiB` —
all 36 layers resident on the GPU.

## 5. Tooling notes (Windows / llama-cli b9242)

* `llama-cli` always runs in conversation mode: `-no-cnv` / `--no-conversation` is rejected with
  `--no-conversation is not supported by llama-cli, please use llama-completion instead`. Use `-st`
  (`--single-turn`) instead — it renders the answer and then exits. Without either, the process stays
  in the REPL once stdin hits EOF and emits megabytes of `> ` prompts.
* Launchers at the repo root: `run-hip10.bat` (ROCm 10.1.0 runtime, GPU offload) and `run-bonsai.bat`
  (TheRock runtime, CPU only — see §6 for why). Both are parameterised through environment variables
  (`MODEL`, `RUNDIR`, `NGL`, `THREADS`, `CTX`, `NPREDICT`, `QPROMPT`, `CONV`, `ROCM_CORE`,
  `ROCM_TMP`, `LLAMA_CLI`) and read an optional `run-local.cmd` next to them for per-machine
  defaults. The `run-hip/` and `run-hip10/` runtime directories themselves stay gitignored: the
  DLLs/kpack are not portable, assemble them per §2.
* Do not name a batch variable `%PROMPT%` — cmd expands it to its own prompt string (`$P$G`).
* Launching long-running GPU processes from a wrapper that waits on redirected handles can hang for
  minutes after the child has finished; poll the log file instead of waiting on the process.

## 6. Still open

* MMQ for these types is not enabled: needs a `Q1_0_g128` `mmq_type_traits` specialization plus the
  accuracy investigation upstream flagged. The 16/32-column MMVQ specialization is in place (§4), but
  prompt throughput is still launch-bound above 32 columns — going past that would need more kernel
  instantiation (register and shared-memory pressure grows with `ncols_dst`) or a real MMQ path.
* The TheRock runtime directory (`run-hip/`) cannot create a hipBLAS handle at all — any offload there
  aborts, independent of the model type. Not investigated further.
