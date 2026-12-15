# Local source patches

Unified diffs applied to the cloned upstream trees on every build by
`GgmlBuilder._apply_source_patches()` (`scripts/manage.py`). They cover defects
chimera cannot work around from its own code — an upstream `GGML_ASSERT` that
aborts the process, or a compile flag that has to be set inside upstream's own
`if (MSVC)` block.

## How they are applied

- `ggml-*.patch` go to llama.cpp's tree only. whisper.cpp compiles llama.cpp's
  ggml, not its own copy. Not to stable-diffusion.cpp: shared-ggml mode compiles
  llama.cpp's patched tree (`SD_GGML_SOURCE_DIR`), and `SD_USE_VENDORED_GGML=1`
  compiles leejet's fork, whose layout they do not match. A vendored Metal build
  therefore ships sd.cpp without the MSL pin. `<project>-*.patch` go only to the
  matching tree.
- Applied with `git apply -p1` from the tree root, in sorted filename order.
  Where two patches touch the same file, the later one's hunk offsets already
  account for the earlier one.
- An already-applied patch is skipped. A patch that no longer applies fails the
  build and prints git's reason. Rebase it, or delete it if upstream fixed the
  defect, and record which under "Retired patches". A skipped patch ships the
  build without its fix; chimera 0.3.0 and 0.3.1 shipped without the Metal MSL
  pin this way.

Trees are wiped and re-fetched by `make reset`, so nothing here is persistent
state — the `.patch` files are the single source of truth, and double as the
payload for the corresponding upstream PR.

## Current patches

### `ggml-metal-pin-msl-version-set-lang.patch`

Metal derives the MSL version from the SDK the *host process* linked against
whenever `MTLCompileOptions.languageVersion` is unset, so shader compilation
depended on the binary rather than on the machine. Below MSL 3.1 the embedded
library fails to compile outright (`no matching constructor for ... 'threadgroup
metal::half4x4[512]'`) and the Metal backend never initializes; below 3.1 the
bf16 kernels are also `#undef`'d while `props.has_bfloat` stays true. The patch
pins an `@available` ladder (3.2 on macOS 15+, 3.1 on 14+, 3.0 on 13+) inside
`ggml_metal_compile_options_set_lang()`.

It stops below 4.0. llama.cpp v0.4.0+ otherwise requests MSL 4.0 on
tensor-capable GPUs (M5/M6/A19/A20), and the MSL 4.0 tensor kernels blank
stable-diffusion output. It matches llama.cpp b12977.

### `llama.cpp-metal-norm-fusion-reused-intermediate.patch`

Targets `ggml/src/ggml-metal/ggml-metal-fusion.cpp`.
[#32300](https://github.com/ggml-org/llama.cpp/pull/32300) let the norm output
be either operand of a fused MUL/ADD. It did not check that the other operand
is independent of the chain. The fused kernel writes only the last node.
Z-Image's final layer is `add(norm(x), mul(norm(x), scale))`: the ADD's other
operand is the norm output, which is never written. On Metal, `z_image_turbo`
renders beyond 256x256 at 2 steps came out uniform (`test-sd-all`: max channel
stddev 0.0). Diffusion on CPU, or `GGML_METAL_FUSION_DISABLE=1`, rendered
correctly. The patch backports
[#34108](https://github.com/ggml-org/llama.cpp/pull/34108) (`a420321aa`, first
in `b13104`): each elided intermediate must have exactly one use. Named
`llama.cpp-*`, not `ggml-*`: it targets llama.cpp's ggml only, which whisper.cpp
and shared-ggml sd.cpp compile. Taken from inferna. Matches llama.cpp b12977.
Drop it once llama.cpp vendors #34108.

### `llama.cpp-stream-cancel-on-shutdown.patch`

A request with `X-Conversation-Id` survives client disconnect: after the
connection ends, its HTTP worker keeps draining generation results into the
session. That drain stops only when the session is cancelled.
`stream_session_manager::stop_gc()` finalized sessions at shutdown but never
cancelled them. The task loop had already exited, so no result arrived and
`ctx_http.join()` blocked until a second signal. The patch cancels each
session before finalizing it. Upstream `llama-server` shuts down in the same
order and hangs the same way (reproduced on b11146). Matches llama.cpp b11146.
Upstream PR brief: `llama.cpp-stream-cancel-on-shutdown.md`.

### `stable-diffusion.cpp-diag-mask-inf-removed.patch`

llama.cpp v1.0.0 (b12359) removed `ggml_diag_mask_inf` and its op
([#29801](https://github.com/ggml-org/llama.cpp/pull/29801)). The MiniMax H3
audio VAE still calls it, so the shared-ggml build fails to compile. The patch
builds the same causal mask as `ggml_tri(ggml_fill(zeros, -inf), UPPER)`. The
CPU, Metal, CUDA, Vulkan, SYCL and OpenCL `tri` kernels select rather than
multiply, so no `-inf * 0` NaN. leejet's ggml fork has both ops, so the patch
also applies in vendored mode. Taken from cyllama. Matches sd.cpp
master-1094-3bad892. No test exercises this VAE.

## Retired patches

The three stable-diffusion.cpp patches were dropped at `master-898-2bb7294`,
each fixed upstream. The two older Metal patches were replaced.

- `conditioner-compute-failure`: `LLMEmbedder` returns an empty condition
  instead of asserting, and the pipeline fails the generation.
- `graph-cut-budget-clamp`: segmentation is now planned per run against live
  free VRAM ([#1878](https://github.com/leejet/stable-diffusion.cpp/pull/1878)).
- `msvc-bigobj`: upstream adds `/bigobj` to the `stable-diffusion` target.
- `ggml-metal-pin-msl-version{,-perkind}.patch`: stopped matching at llama.cpp
  v0.4.0 and whisper.cpp v1.9.4, which moved both compile sites into
  `ggml_metal_compile_options_set_lang()`. Replaced by `-set-lang`.
