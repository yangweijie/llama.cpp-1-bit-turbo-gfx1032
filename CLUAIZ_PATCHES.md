# Cluaiz fork patches

This fork (`cluaiz/llama.cpp`, branch `cluaiz-main`) is upstream `ggml-org/llama.cpp` plus the changes below. Each one
lists the upstream lines it touches and how to re-apply it after an upstream merge. Fork-only code lives in files
whose names contain `cluaiz`, which upstream never touches, so a merge conflicts only on the marked lines.

Find every marked upstream line with:

```
git grep -n "cluaiz:" -- src include ggml common CMakeLists.txt
```

## 1. MoE expert prefetch (advisory, off by default)

What it does: right before the MoE cache (`src/llama-moe-cache.cpp`, `copy()`) uploads the experts a layer
selected, it asks the OS to read the selected host (mmap) experts of every fill and every CPU miss in one call,
with upstream's own `llama_prefetch` (`src/llama-mmap.cpp`). The addresses are the cache's own
(`w->data + expert*nb[2]`). No thread, no buffer, no new cache policy, no backend code. A failed prefetch is only
a warning from `llama_prefetch`; the upload then reads the pages as before. Off unless the application calls the
setter, so with the setter unused this fork behaves like upstream.

| File | Kind | Change |
|---|---|---|
| `include/llama-cluaiz.h` | new, fork only | `llama_cluaiz_set_moe_prefetch(ctx, max_bytes)`, 0 = off |
| `src/llama-cluaiz-prefetch.h` | new, fork only | `llama_cluaiz_moe_prefetch` template called by `copy()`: collects the ranges up to the cap |
| `src/llama-cluaiz-prefetch.cpp` | new, fork only | setter, per-context cap table keyed by the context's GPU backends, Linux readahead-window steps, counters and log lines |
| `src/llama-moe-cache.cpp` | upstream, 2 lines | `#include "llama-cluaiz-prefetch.h"` after `#include "llama-moe-cache.h"`; the call `llama_cluaiz_moe_prefetch(backend, l.experts, fills, cpu);` in `impl::copy()` after the CPU map update and before the comment `// upload the missing experts ...` |
| `src/CMakeLists.txt` | upstream, 2 places | `llama-cluaiz-prefetch.cpp` in `LLAMA_CORE_SOURCES` after `llama-moe-cache.cpp`; the guard block before `add_library(llama` that stops the configure step when the call is missing from `llama-moe-cache.cpp` |

Why no new field in `llama_context_params`: upstream appends fields there, so every merge would conflict and the
hand-written Rust mirror of the struct would drift. The setter keeps the struct identical to upstream.

Why the table is keyed by backend: `copy()` only receives its backend, and `llama_context` keeps its MoE cache
private. The setter walks `ctx->get_sched()` backends (public scheduler API). The caller sets 0 before
`llama_free(ctx)` so a freed backend address never keeps a cap.

Why `llama_prefetch` itself is not changed: on Linux one `MADV_WILLNEED` reads at most one readahead window
whatever the range length (upstream PR #32515, open on 2026-11-22). The fork file calls `llama_prefetch` once per
128 KiB window on Linux instead of editing it. If #32515 (or a similar change) is merged upstream, drop the window
loop in `llama-cluaiz-prefetch.cpp` and pass the ranges in one call as on Windows.

Windows asks each expert slice once per context (since run 60, 2026-11-24): `PrefetchVirtualMemory` runs on the
calling thread and costs about 43 us per MiB for pages already in the working set and about 85 us per MiB for
pages on the standby list, and saves nothing for them; only pages read from the disk gain (run 60
micro-benchmark, `test/cloud/runs/2026-11-24-run60-windows-prefetch-cost/`). Run 44 asked 173-215 GB per run for 11.5 GB of experts.
`llama-cluaiz-prefetch.cpp` keeps the addresses already asked in the context's entry and skips them (`ask_once`,
`_WIN32` only); the cap now counts only the ranges really asked. Linux is unchanged (asks every time). The end
line reports the skipped MiB.

Known limit: `llama_prefetch` logs one warning per failed call (upstream behaviour, not changed here). A slice
evicted after it was asked is read by page faults again on Windows (as with the prefetch off).

### Re-apply after an upstream merge

1. Merge. If `src/llama-moe-cache.cpp` or `src/CMakeLists.txt` conflict, keep upstream's version and re-add the
   marked lines from the table above.
2. Check that `copy()` still has the names the call uses: `backend`, `l.experts` (host expert tensors, experts
   along dim 2), `fills` and `cpu` (vectors of a struct with `int32_t expert`). If a name or meaning changed, adapt
   the call or the template, never drop the call: the CMake guard fails the build when the call is gone.
3. Check that `llama_prefetch(llama_memory_ranges)` and `llama_context::get_sched()` still exist; the fork file
   does not compile otherwise.
4. Build the Engine (`cargo build -p cmd` in the Engine repo) and run its live check with the MoE cache on
   (`engine/llama/README.md`, section on the MoE expert prefetch).

## 2. Earlier fork-only commits

Latest upstream merge: upstream tag `b13004` (`a105b1924`, 2026-12-05, 597 upstream commits after `e574a17b0`), merged on 2026-12-05 with no conflicts; `git diff --stat b13004 HEAD` lists the same fork files as below. The Engine's Rust mirrors of `mtmd_gen_audio_info` and `mtmd_helper_gen_audio_inp` (`engine/llama/src/ffi/mtmd.rs`) were updated for the fields upstream added.

From `git log e574a17b0..17d1465f0 --no-merges` (2026-11-22). `e574a17b0` is the upstream side of the last
merge (`90a3d489b`, upstream at "model : metal : workaround fusion for LFM3 (#32296)", 2026-11-15). What each
commit still changes today was read with `git show <commit>` and `git diff e574a17b0 HEAD -- <file>`
(2026-11-23). These commits have no `cluaiz:` markers; the `git grep` above does not find them.

| Commit | Title | Still different from upstream today | Re-apply |
|---|---|---|---|
| `55551986f` | PTX BFE CUDA dequantization and RMS-Norm numerical clamp | no (reverted by `4dfb0b68c`) | nothing |
| `447ab54f6` | kernel optimizations (BitNet AVX2, M-RoPE KV cache, cached CUDA context, legacy GGUF mapping) | only the M-RoPE part in `src/llama-kv-cache.cpp` (the rest reverted by `4f51802a5` and `4dfb0b68c`) | section 2.2 |
| `d81e1b3ff` | expose C-ABI for native thinking tags extraction and prompt templating | yes, `common/chat.{h,cpp}` (its `src/llama-sampler.cpp` change was reverted by `4dfb0b68c`) | section 2.1 |
| `4f51802a5` | restore default GGML_OP_OFFLOAD_MIN_BATCH to 32 | no: `ggml/src/ggml-cuda/ggml-cuda.cu` equals upstream | nothing |
| `4dfb0b68c` | revert unverified kernel hacks and numerical overrides | no: its 5 files equal upstream | nothing |
| `44cf982da` | persistent templates handle to eliminate per-message re-parsing | yes, `common/chat.{h,cpp}` | section 2.1 |
| `8f9842cd1` | model: support embeddinggemma2 (text+vision+audio) | no: a backport of upstream PR #30054, which upstream has as `4fbc76dec` (2026-10-06); its 10 files equal upstream | nothing |
| `17d1465f0` | render the C ABI prompt with common_chat_prompt::str() | yes, `common/chat.cpp` | section 2.1 |

`git diff --stat e574a17b0 HEAD` lists only these fork files: `CLUAIZ_PATCHES.md`, `common/chat.cpp` (+147),
`common/chat.h` (+55), `src/llama-kv-cache.cpp` (+6 -2), and the section 1 files.

### 2.1 Chat C ABI (`d81e1b3ff`, `44cf982da`, `17d1465f0`)

What it does: plain C functions over upstream's chat template code in `common/`, so the Engine (Rust FFI,
`engine/llama/src/ffi/llama_cpp.rs`) can render a prompt with the model's own Jinja template and read its
thinking tags without C++ types.

| File | Change |
|---|---|
| `common/chat.h` | appended at the end of the file, in one `extern "C" { }` block: the `LLAMA_COMMON_API` macro (`__declspec(dllexport)` on Windows, `visibility("default")` elsewhere) and the declarations of the five functions below, plus the opaque `struct llama_chat_templates_handle` |
| `common/chat.cpp` | appended at the end of the file, in one `extern "C" { }` block: the five functions and the static helper `llama_chat_render_with_templates` |

The functions:

- `llama_chat_extract_thinking_tags(model, custom_tmpl, out_start, max_start_len, out_end, max_end_len)`:
  `common_chat_templates_init`, then `common_chat_templates_apply` with `enable_thinking = true` and one user
  message "hi"; when the result has `supports_thinking`, copies `thinking_start_tag` and the first of
  `thinking_end_tags`. Returns false on any failure (exceptions are caught).
- `llama_chat_apply_template_native(model, custom_tmpl, roles, contents, n_messages, add_ass, enable_thinking, buf, buf_size)`:
  parses the template, then renders through `llama_chat_render_with_templates`.
- `llama_chat_templates_handle_init(model, custom_tmpl)` / `llama_chat_templates_handle_free(handle)`: the
  handle holds a `common_chat_templates_ptr`, parsed once per loaded model (`44cf982da`). It must be freed
  before the model. NULL on failure.
- `llama_chat_apply_template_handle(handle, roles, contents, n_messages, add_ass, enable_thinking, buf, buf_size)`:
  same output as `llama_chat_apply_template_native`, without parsing again.
- `llama_chat_render_with_templates` (static): fills `common_chat_templates_inputs` (`enable_thinking`,
  `add_generation_prompt = add_ass`, one `common_chat_msg` per role/content), calls
  `common_chat_templates_apply`, takes `params.prompt.str()` (`17d1465f0`: upstream's chat refactor made
  `common_chat_params::prompt` a list of parts), copies at most `buf_size - 1` bytes plus a NUL and returns the
  full prompt length, or -1 on an exception.

Engine callers: `engine/llama/src/native/templater.rs` (handle init, render with the handle or the native
call, thinking tags), `engine/llama/src/native/core.rs` (handle free), `engine/runtime/src/host.rs` (thinking
tags).

Re-apply after an upstream merge:

1. Both blocks are appended at the end of the files, so a merge conflicts only when upstream also adds at the
   end. Keep upstream's new lines and put the `extern "C"` block after them again.
2. Check that the upstream names the code uses still exist in `common/chat.h`: `common_chat_templates_init`,
   `common_chat_templates_apply`, `common_chat_templates_ptr`, `common_chat_templates_inputs` with
   `enable_thinking`, `add_generation_prompt` and `messages`, `common_chat_msg` with `role` and `content`,
   `common_chat_params` with `prompt` (and `common_chat_prompt::str()`), `supports_thinking`,
   `thinking_start_tag`, `thinking_end_tags`. If one changed, adapt the C function body; keep the C signatures,
   which the Rust declarations in `engine/llama/src/ffi/llama_cpp.rs` mirror.
3. Build the Engine (`cargo build -p cmd`). A missing symbol fails the link. Check the exports:
   `grep -c llama_chat_apply_template_handle target/debug/llama-common.dll` gives 1 (2026-11-23).
4. Live check: one chat answer through the Engine with a thinking model (the prompt is rendered and the
   thinking tags are found).

### 2.2 M-RoPE KV shift (`447ab54f6`, the part that is left)

What it does: lets the KV cache move positions (context shift, cache reuse) for models with M-RoPE
(`n_pos_per_embd() > 1`), which upstream refuses.

`src/llama-kv-cache.cpp`, three places:

1. `llama_kv_cache::seq_add`: the line
   `GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");`
   is commented out, with the note `// Bypass for M-RoPE multimodal models`.
2. `llama_kv_cache::seq_div`: the same for its `seq_div()` assert.
3. `llama_kv_cache::get_can_shift`: inside `if (hparams.n_pos_per_embd() > 1) {`, before `return false;`,
   `if (hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE) { return true; }`
   with the comment `// Allow shifting for M-RoPE models (e.g. Qwen2-VL, Qwen3.5-VL)`.

Effect in the Engine: `llama_memory_can_shift` returns true for these models, so `engine/llama/src/native/stream.rs`
may shift or reuse the cache. The Engine still turns both off for prompts with media, for quantized keys and
when `llama_memory_can_shift` is false (`stream.rs`, `can_shift`).

Not checked in this note: whether the shifted positions are numerically right for M-RoPE models (upstream's
asserts say the operation is not supported). No test of it was found or run for this note.

Re-apply after an upstream merge:

1. If the three places conflict, take upstream's version and redo the three edits above. Find them with
   `git grep -n "n_pos_per_embd" -- src/llama-kv-cache.cpp`.
2. Check that `LLAMA_ROPE_TYPE_MROPE` and `LLAMA_ROPE_TYPE_IMROPE` still exist in `include/llama.h`.
3. Check: `git diff <upstream commit> HEAD -- src/llama-kv-cache.cpp` shows exactly these three hunks
   (+6 -2), then build the Engine (`cargo build -p cmd`).

## 3. Load prefetch skip for CPU-mapped weights (off by default)

What it does: at load, `llama_mmap` asks the OS to read the whole file except upstream's lazy ranges (Linux
`MAP_POPULATE` + `POSIX_MADV_WILLNEED`, Windows `PrefetchVirtualMemory`, `src/llama-mmap.cpp`). When the
application calls `llama_cluaiz_set_lazy_host_weights(true)` on the loading thread, the fork adds to those lazy
ranges every weight that stays mapped from the file in the CPU's default buffer type (the condition
`is_default_buft` in `src/llama-model.cpp`, e.g. MoE experts kept on the CPU), unless the same weight is also in
another context (copied at load). Those pages are then read on first use. Upstream's own mechanism does the rest:
with lazy ranges, no `MAP_POPULATE`; `WILLNEED` / `PrefetchVirtualMemory` on the complement only; Linux also
`POSIX_MADV_RANDOM` on the lazy ranges. Nothing else of the lazy-tensor feature (`lazy_read`, row gathering) is
used. Off unless the setter is called, so with the setter unused this fork behaves like upstream.

Why not upstream's settings: upstream has no setting for the load prefetch (`init_mappings(true, ...)` is fixed
in `src/llama-model.cpp`), and its `lazy_mode` marks only tensors the architecture flags as `TENSOR_READ_LAZY`
(per-layer token embeddings) and moves them to a row-gather path, which experts must not take (checked in
`competitor-repos/llama.cpp` at `d3c3e24`, 2026-11-16).

| File | Kind | Change |
|---|---|---|
| `include/llama-cluaiz.h` | fork only | `llama_cluaiz_set_lazy_host_weights(bool)`, thread-local, default false |
| `src/llama-cluaiz-load.h`, `src/llama-cluaiz-load.cpp` | new, fork only | the setter and `llama_cluaiz_mmap_lazy_ranges(ml, idx)`: `ml.lazy.for_file(idx)` plus the CPU-mapped weight ranges when on; one log line `llama_cluaiz_lazy_host_weights: file N: M MiB of CPU-mapped weights left out of the load prefetch` |
| `src/llama-model-loader.cpp` | upstream, 2 lines | `#include "llama-cluaiz-load.h"` after `#include "llama-model-loader.h"`; in `init_mappings()` the last argument of `std::make_unique<llama_mmap>(...)` is `llama_cluaiz_mmap_lazy_ranges(*this, idx)` instead of `lazy.for_file(idx)` |
| `src/CMakeLists.txt` | upstream, 2 places | `llama-cluaiz-load.cpp` in `LLAMA_CORE_SOURCES` after `llama-cluaiz-prefetch.cpp`; a second guard block before `add_library(llama` that stops the configure step when the call is missing from `llama-model-loader.cpp` |

### Re-apply after an upstream merge

1. If `src/llama-model-loader.cpp` conflicts, keep upstream's version and re-add the two marked lines. If
   upstream renamed `lazy.for_file`, change `llama-cluaiz-load.cpp` to call the new name.
2. Check that the names the fork file uses still exist: `llama_model_loader::{lazy, use_mmap, ctx_map,
   get_weight}`, `ctx_key::buft`, `llama_tensor_weight::{idx, offs}`, `llama_mmap::ranges`, and that the CPU
   default buffer type is still the one condition for wrapping the mapping (`is_default_buft` in
   `llama-model.cpp`). If the mapping condition changed, follow it in `llama-cluaiz-load.cpp`.
3. Build (`cargo build -p cmd`); the guard fails the configure step if the call is gone.
4. Live check: a load with `CLUAIZ_LAZY_HOST_WEIGHTS=on` and a model larger than free RAM prints the log line
   above with a non-zero MiB (`engine/llama/README.md`).
## 4. Pack-of-Pups ternary types (`pups_e`, `pups_l`)

What it does: adds two quantized types to the fork's ggml for the ternary weights of a Pack-of-Pups pack
(`format: pack-of-pups`, version 2). `GGML_TYPE_PUPS_E = 44` holds expert rows: 256 values per block in 70
bytes (fp16 scale, 52 bytes of base-3 trits, 16 bytes of 2-bit step codes, four values per code).
`GGML_TYPE_PUPS_L = 45` holds rows of the row-lookup table: 128 values per block in 28 bytes (fp16 scale, 26
bytes of trits). `pups_e` has a dot product against Q8_K on the CPU for `MUL_MAT` and `MUL_MAT_ID`, and a
Vulkan path for `MUL_MAT_ID` (patch 5). `pups_l` has no dot product and is read by `GET_ROWS` only, and the
CPU backend refuses `MUL_MAT` on it.

The 2-bit step levels are not stored in the blocks, so they are one process-wide table.
`ggml_pups_set_levels(levels[4])` keeps the first values and returns false for different ones,
`ggml_pups_levels_set()` reports whether they are set, `ggml_pups_levels_data()` returns them (NULL before).
The loader reads the optional F32[4] key `pups.levels` in `load_hparams`, and `create_tensor` refuses a
`pups_e`/`pups_l` tensor while no levels are set. The file type is `LLAMA_FTYPE_MOSTLY_PUPS_E = 43`
(`llama_ftype_name` prints `(guessed) PUPS_E`). `LLM_ARCH_QWEN4EXP` is added to the architectures that accept
`prism.hadamard` folded weights, because the expert matmuls go through `build_lora_mm_id`.

Speed of the dot product (2026-12-27, MSVC 19.44, one thread, rows of 2048 values, random blocks, the same
benchmark against two builds of this tree): the generic kernel ran 200,000 dots in 1.115 s (0.37 GMAC/s); the
AVX2 kernel of `arch/x86/quants.c` ran them in 0.059 s (6.92 GMAC/s), 19x faster. `q8_0 x q8_0` in the same
AVX2 build was 35.5 GMAC/s. `test-pups-quants` passes in both builds (baseline x64 and AVX2). On 3072 real
expert blocks of the imported product the AVX2 kernel stayed within 6.0e-8 of the terms' size of a double
reference (the generic kernel: 1.3e-7).

| File | Kind | Change |
|---|---|---|
| `ggml/include/ggml.h` | upstream, 3 places | `GGML_TYPE_PUPS_E = 44`, `GGML_TYPE_PUPS_L = 45`, `GGML_TYPE_COUNT = 46` in `enum ggml_type`; `ggml_pups_set_levels` and `ggml_pups_levels_set` after `ggml_needs_scale` |
| `ggml/src/ggml-common.h` | upstream, appended | `block_pups_e` (70 bytes) and `block_pups_l` (28 bytes) with their `static_assert`s, after `block_tq2_0` |
| `ggml/src/ggml-quants.h` | upstream, appended | `dequantize_row_pups_e`, `dequantize_row_pups_l` and `ggml_pups_levels_data`, all `GGML_API` |
| `ggml/src/ggml-quants.c` | upstream, appended | the levels table and its three functions, both dequantizers, the two cases in `ggml_validate_row_data` |
| `ggml/src/ggml.c` | upstream, appended entries | `[GGML_TYPE_PUPS_E]` and `[GGML_TYPE_PUPS_L]` in `type_traits`: `to_float` set, `from_float_ref` NULL |
| `ggml/src/ggml-cpu/ggml-cpu.c` | upstream, appended entries | both entries in `type_traits_cpu`: `pups_e` dots against Q8_K with nrows 1, `pups_l` has no dot |
| `ggml/src/ggml-cpu/quants.h`, `ggml/src/ggml-cpu/quants.c` | upstream, appended | `ggml_vec_dot_pups_e_q8_K_generic` and its two declarations |
| `ggml/src/ggml-cpu/arch/x86/quants.c` | upstream, appended | `ggml_vec_dot_pups_e_q8_K`: the AVX2 kernel, built from a constant trit table, a 20-float step table (4 codes x 5 counts of nonzero trits) and integer group sums in 32-bit lanes; a build without AVX2 calls the generic kernel. It differs from the generic kernel only in the order of its float additions (checked against the generic formula on random blocks, within 1e-5 of the terms' size). |
| `ggml/src/ggml-cpu/arch-fallback.h` | upstream, 7 lines | `#define ggml_vec_dot_pups_e_q8_K_generic ggml_vec_dot_pups_e_q8_K` in every branch except x86: generic, arm, ppc, loongarch, riscv, s390x, wasm. The x86 branch has no line, because `arch/x86/quants.c` defines the function itself. |
| `ggml/src/ggml-cpu/ops.cpp` | upstream, 2 lines | `case GGML_TYPE_PUPS_E:` and `case GGML_TYPE_PUPS_L:` in the quantized branch of `ggml_compute_forward_get_rows` |
| `ggml/src/ggml-cpu/ggml-cpu.cpp` | upstream, 2 lines | `if (src0->type == GGML_TYPE_PUPS_L) return false;` inside the `GGML_OP_MUL_MAT` and `GGML_OP_MUL_MAT_ID` cases of `ggml_backend_cpu_device_supports_op`. It must stay inside the cases: `GET_ROWS` on `pups_l` has to pass, and `vec_dot == NULL` also holds for Q8_1, Q8_K and I32. |
| `include/llama.h` | upstream, 1 line | `LLAMA_FTYPE_MOSTLY_PUPS_E = 43` |
| `src/llama-arch.h`, `src/llama-arch.cpp` | upstream, 1 line each | `LLM_KV_PUPS_LEVELS` and the key `pups.levels` |
| `src/llama-model-loader.cpp` | upstream, 3 places | the name in `llama_ftype_name`; `get_arr<std::vector<float>>` in the explicit instantiation list; the levels check in `create_tensor` (`buft_for_tensor`) |
| `src/llama-model.cpp` | upstream, 2 places | the `pups.levels` read in `load_hparams` after `load_hparams_hadamard`; `LLM_ARCH_QWEN4EXP` in the `prism.hadamard` architecture list |
| `tests/test-pups-quants.cpp` | new, fork only | sizes, the type table of 0..43, dequantization, the dot product, `GET_ROWS`, validation and the levels setter |
| `tests/CMakeLists.txt` | upstream, 2 lines | the `test-pups-quants` target and ctest entry, inside the `NOT GGML_BACKEND_DL AND GGML_CPU` block |

### Re-apply after an upstream merge

1. If a table conflicts, keep upstream's rows and re-add the marked lines: `git grep -n "cluaiz:" -- ggml src include`.
2. Keep the type ids 44 and 45. The Engine's `GGML_TYPE_COUNT` mirror and every GGUF the importer writes use them.
3. Check that `type_traits` and `type_traits_cpu` have one entry per type. A missing entry has block size 0 and the CPU aborts on the first tensor.
4. Check that the arch list in `load_hparams_hadamard` still has `LLM_ARCH_QWEN4EXP`, and that `load_hparams` still calls `load_hparams_hadamard` before the `pups.levels` read.
5. Build and run the test (MSVC, CPU only, default shared libraries):

   ```
   cmake -S engine/llama/llama.cpp -B build/fork -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
       -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF
   cmake --build build/fork --target test-pups-quants --config Release -j 8
   cmake --build build/fork --target llama --config Release -j 8
   ```

   The test prints `test-pups-quants: all checks passed` and exits 0. On 2026-12-27 the configure, both builds and
   the run passed with MSVC 19.44; the build uses shared libraries (the default for a standalone checkout), so the
   test also proves that `ggml-base.dll` exports `dequantize_row_pups_*` and `ggml_pups_*`.
6. The Engine side (`engine/models/src/pups/`) writes the blocks and `pups.levels`; this patch only reads them.

## 5. Pack-of-Pups ternary experts on Vulkan

What it does: adds a Vulkan compute path for the `pups_e` expert matmul (`MUL_MAT_ID` with Q8_1
activations), so the ternary experts can run on a Vulkan device. The CPU path of patch 4 is unchanged.

The shader family is `mul_mat_vec_id_pups_e_q8_1_f32` in three variants (plain, subgroup add, subgroup
add without shared memory). It is generated from the existing `mul_mat_vecq.comp` with
`DATA_A_PUPS_E=1` and `MUL_MAT_ID=1`, so it shares the bindings, the reduction and the workgroup choice
with the other quantized types. `block_pups_e` (70 bytes: fp16 scale, 52 trit bytes, 16 step bytes) is
declared in `types.glsl`. `load_a_tile` unpacks four trits per 4-byte word, `dot_a_tile` dots them with
the Q8_1 activation words through `dotPacked4x8EXT` (`OpSDot` with `PackedVectorFormat4x8Bit`). The step
is `clamp(1 + level[code] / sqrt(used), 0.125, 2)` per group of four values, as on the CPU.

The step levels are one process-wide table (`ggml_pups_levels_data`), so they travel in the push
constants of the matvec pipelines (`pups_levels[4]` after the last field of `vk_mat_vec_push_constants`
and `vk_mat_vec_id_push_constants`) instead of in a buffer. The host fills them from
`ggml_pups_levels_data()` on every dispatch.

The ternary experts have no F32 kernel and no multi-column kernel, so `quantize_y` is forced for
`pups_e` (Q8_1 activations) and the `mul_mat_vec_id` path is used for every batch size, including
prompt processing.

Measured on 2026-12-27 (Intel Arc B390, Windows, the imported 35B.A3B product, 40 layers, MTP off):
- single `MUL_MAT_ID` over 64 real expert blocks, 8 rows: GPU max abs error 0.0067 against a double
  reference, CPU q8_K 0.0030. The difference is the activation quantization (Q8_1 on the GPU, Q8_K on
  the CPU). The same 8 rows with zero levels and with 3 tokens x 2 experts match as well.
- full model logits, 5-token prompt, 248320-token vocabulary: cosine 0.9988, KL 0.0093, same top-1,
  top-10 10/10, top-50 48/50.
- speed, 128-token prompt, 32 generated tokens, `llama_decode` + `llama_synchronize` per token:
  GPU prefill 36 t/s and generation 14.4 t/s; CPU 32 t/s and 7.7 t/s. The dense Q8_0 weights (2.97 GB
  per token) dominate both; the experts are 0.27 GB per token.

| File | Kind | Change |
|---|---|---|
| `ggml/src/ggml-vulkan/vulkan-shaders/types.glsl` | upstream, appended | `block_pups_e`, `QUANT_K_PUPS_E 256`, `QUANT_R_PUPS_E 1`, and the `DATA_A_PUPS_E` block (`QUANT_K`, `QUANT_R`, `QUANT_AUXF 1`, `A_TYPE block_pups_e`) |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq_funcs.glsl` | upstream, appended | `get_dm`, `PUPS_POW3`, `a_tile`, `load_a_tile` and `dot_a_tile` for `DATA_A_PUPS_E` |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vecq.comp` | upstream, 2 lines | `K_PER_ITER 32` for `DATA_A_PUPS_E` |
| `ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl` | upstream, 1 line | `float pups_levels[4];` at the end of the push constant block |
| `ggml/src/ggml-vulkan/ggml-vulkan-push-constants.h` | upstream, 2 places | the same field in `vk_mat_vec_push_constants` and `vk_mat_vec_id_push_constants` |
| `ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` | upstream, 2 places | the three shader variants with their arrays in the generated header and source |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | upstream, 6 places | `extern "C" const float * ggml_pups_levels_data(void);`; the pipeline creation next to the other Q8_1 types; `case GGML_TYPE_PUPS_E:` in both switches of `ggml_vk_get_dequantize_mul_mat_vec_id` and in the `MUL_MAT_ID` whitelist of `supports_op`; `quantize_y` forced for `pups_e` in `ggml_vk_mul_mat_vec_id_q_f16`; the levels in the push constants and the expert loop for any batch size; `ggml_vk_use_mul_mat_vec_id` true for `pups_e` |

### Re-apply after an upstream merge

1. `git grep -n "cluaiz:" -- ggml/src/ggml-vulkan` lists the marked lines. The shader block is one
   `#if defined(DATA_A_PUPS_E)` section in `mul_mat_vecq_funcs.glsl`.
2. `load_a_tile` must not touch `cache_b_qs`: `iter()` loads the activation block after it. A dot in
   `load_a_tile` reads undefined values (it did, and the output was noise).
3. The push constant field must stay at the end of both structs, at the same offset in C++ and GLSL.
4. Run `test-pups-quants` (CPU) and a Vulkan `MUL_MAT_ID` with `pups_e`; `cluaiz bench --placements`
   with a `--features vulkan` build compares the GPU and CPU placements.
