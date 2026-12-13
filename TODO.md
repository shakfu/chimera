# TODO

## Critical

## High

### llama.cpp b11669 bump

- [x] (0.7.0) Special-token injection in `chat` and `gen --mmproj`: user-input parts holding special-token text now tokenize with `parse_special=false` (`tokenize_chat_prompt`, `mtmd_tokenize_chat_prompt`).

- [x] (0.7.0) Chat reasoning parse was dead (`common_chat_parser_params` does not copy `.parser`). Fixed by the session port; default format is now `deepseek`.

- [x] (0.7.0) Port `command_chat` to `common_chat_session`. `apply_sampling()` is not called: the sampler outlives the turn and chat sends no tools.

## Medium

### llama.cpp b11669 bump

- [x] (0.7.0) `serve --port` default 8080 -> 9931 (upstream #30159).

- [x] (0.7.0) `--moe-cache-mib` on gen/chat/serve; `serve` also gained `--cpu-moe` / `--n-cpu-moe`.

- [x] (0.7.0) `LLAMA_ARG_SLOT_SAVE_PATH` for `serve --slot-save-path`. `--spec-draft-n-ubatch` not applicable: chimera has no speculative decoding.

- [x] (0.7.0) Slot files: the new checkpoint / draft blocks are optional appendices and `LLAMA_STATE_SEQ_VERSION` is still 4, so 0.6.0 files restore. Covered by a `make test` case.

- [x] (0.7.0) Temp-0 greedy selection: `make test-golden` passes unchanged (goldens pin shapes, not text).

- [ ] (0.7.0) Smoke-test new models. Done: d1-omni-600M on `/v1/systemone`, embeddinggemma-2 with `--embeddings-mmproj`. Not run (not in `models/`): d1-3B (listed in `DECISION_MODELS`, runs when present), vllm d2/d3, pplx-decider, cohere2 and MiniCPM-V 4.7 vision.

- [x] (0.7.0) `CHIMERA_VERSION` 0.7.0 and CHANGELOG entry.

### Validation

- [ ] CI matrix for Vulkan + CUDA on Linux x86_64. Compile-only legs exist in `.github/workflows/ci-gpu.yml` (workflow_dispatch-only): they build each backend and assert its ggml registration symbol linked, but do not execute kernels. Remaining: (a) promote to a nightly `schedule:` once stable, (b) real runtime coverage needs a self-hosted / paid GPU runner (catches silent runtime backend non-registration, which compile-only is blind to). #in-progress

- [ ] Validate non-Metal macOS backends (Vulkan, CPU-only).

- [ ] `combine_archives.py` Windows path support. The combined static-lib output (`libchimera*.a`/`.lib`) has never built on Windows: the inventory looks for `build/llama.cpp/build/src/libllama.lib` but MSVC emits `.../src/Release/llama.lib` (no `lib` prefix, extra per-config `Release/` subdir). collect() needs to insert the config subdir and drop the `lib` prefix on the `windows` target. Until then the CI `combined-archive link contract` + `python bindings` legs are gated to Linux + macOS. Needs an MSVC box to validate (untestable from a Unix host).

### CLI / loader

- [ ] VRAM-aware `--gpu-layers` auto-fit for `chat`/`gen`/`embed`. Today only `serve` gets it: it loads through `common_init_from_params`, which runs llama.cpp's `llama_params_fit` (gated on `fit_params`, default true), so its `-1` default offloads as much as fits with a ~1 GiB margin. The `chat`/`gen`/`embed` loaders build raw `llama_model_params` and call `llama_model_load_from_file` directly (`chimera_llama.cpp:457`, `chimera_embed.cpp:76`), bypassing the fit step — so they default to `0` because `-1` there is an unsafe all-layers/OOM load. Fix is to route those loads through the fit step (either via `common_init_from_params` or a direct `llama_params_fit` call), then move their default to `-1`. Full trace + the two implementation options + caveats in [`docs/dev/gpu-layers-default.md`](docs/dev/gpu-layers-default.md).

### Multimodal / video

- [ ] End-to-end video test. Only the plumbing is covered today (the `--video`-without-`--mmproj` guard is a smoke test); the actual decode path has never been exercised in CI because it needs a video-capable mmproj (Qwen-VL class) plus a short clip fixture in `models/`. Add a `test-slow` case mirroring the existing `gen --mmproj --image` vision-pipeline test once a fixture exists.

### Documentation

- [ ] Example gallery: short transcripts of each subcommand against a well-known small model.

- [ ] Backend matrix table: which subcommand × backend combinations have been tested.

- [ ] Document the model formats each subcommand accepts (and which common GGUF variants don't work).

## Low

### Validation

- [ ] GPU legs for ROCm-Windows and SYCL-Windows. These are the only backend x platform combos left worth adding (ROCm and SYCL are Linux-only today; OpenCL/CANN/MUSA target hardware no hosted runner has -- see `docs/dev/release.md`). Each needs a leg in BOTH `.github/workflows/ci-gpu.yml` (compile-only) and `release-gpu.yml` (versioned `chimera-<v>-windows-x86_64-{rocm,sycl}.zip`). Hurdles: (a) ROCm-Windows needs the AMD HIP SDK for Windows installed on the runner (no container; an installer/choco step, not the Linux rocm/dev image), assert via `dumpbin //DEPENDENTS` for `amdhip64.dll`; (b) SYCL-Windows needs the Intel oneAPI toolkit on Windows with CC=icx/CXX=icpx -- the `if(GGML_SYCL)` INTERFACE_COMPILE_OPTIONS strip in `CMakeLists.txt` already applies, assert via `dumpbin` for the sycl runtime DLL. Both are link-only (no AMD/Intel GPU on hosted runners) and untestable from a Unix host, so expect first-run churn.

- [ ] Promote the Windows MSVC leg out of `experimental: true` once it passes consistently across a release or two.

### Build / packaging

- [ ] **Decide whether to add `89-real` (and `86-real`) to the CUDA arch list.** Release binaries build `75-real;80-virtual`, so Ampere+ GPUs JIT-compile PTX on first load (~24 s empty-cache on an RTX 4060, per cyllama `docs/dev/cuda-wheel.md`). `89-real` removes that on Ada at 0.97x `compute_80` throughput. Estimated cost: +34 MB per compressed asset (~135 MB Linux, ~126 MB Windows), +146 MB unpacked, one more nvcc pass per kernel on each CUDA leg. `86-real` (RTX 30) adds about the same and is unmeasured. Build both variants, measure asset size, CI time and first-load time, then choose.

- [ ] Homebrew tap (or formula PR to homebrew-core once the project is stable enough).

### Server — deferred routes / features

- [ ] HTTPS in `chimera serve`. `CHIMERA_OPENSSL=ON` compiles TLS into cpp-httplib, but `serve` never sets `common_params::ssl_file_key` / `ssl_file_cert`, so upstream's `server-http.cpp` always starts a plain `httplib::Server`. Reopened from the wontfix list: a cert is read at startup, so rotating one needs a restart, not a rebuild. Steps:
  1. Add `ssl_key_file` and `ssl_cert_file` to `ServeOptions` (`src/chimera/chimera.h`).
  2. Add `--ssl-key-file` / `--ssl-cert-file` next to `--host` / `--port` in `src/chimera_cli/chimera.cpp`, with upstream's env names `LLAMA_ARG_SSL_KEY_FILE` / `LLAMA_ARG_SSL_CERT_FILE`.
  3. Copy both into `params.ssl_file_key` / `params.ssl_file_cert` where `chimera_serve.cpp` sets `params.port`. Reject one flag without the other: upstream silently serves plain HTTP in that case.
  4. Check that the `listening on` line and any printed URLs use `https://` when TLS is on.
  5. Bind both fields in `bindings/chimera_ext.cpp` (`def_rw`); `bindings/tests/test_binding_coverage.py` fails until they are.
  6. Smoke tests on the default build: both flags exit non-zero with upstream's "built without SSL support"; one flag alone is rejected.
  7. Opt-in test target (e.g. `make test-https`): build with `CHIMERA_OPENSSL=1` + `-DCHIMERA_OPENSSL=ON`, make a self-signed cert with `openssl req -x509`, start `serve`, and `curl --cacert` `/health`.
  8. Decide whether release binaries ship with OpenSSL. They do not today (no workflow sets `CHIMERA_OPENSSL`), so without this HTTPS stays source-build only. Shipping it means static OpenSSL on every leg, an OpenSSL install on the Windows runners, and a larger binary; measure the size.
  9. Docs: `CMakeLists.txt` `CHIMERA_OPENSSL` option text, the not-bound list at the top of `chimera_serve.cpp`, `docs/serve.md` (TLS section and the not-supported list), `docs/dev/cli-api-coverage.md`, `docs/dev/server.md` 6.5, README "System dependencies", CHANGELOG.

- [ ] SSE for image generation progress on `/v1/images/*`. Pick a client convention; OpenAI's spec doesn't define one. SD already reports step-by-step progress to the callback we currently route to stderr.

### RAG / SQLite

- [ ] Auto-reattach media on `chimera chat --resume`. Today `media_json` records the paths but resume doesn't reload them.

- [ ] Streaming progress for `POST /v1/vector_stores/:name/files` ingestion (a 10 MB text file takes many seconds; the client gets no feedback until done).

- [ ] `chimera serve --enable-rag` audit table for ingest/search calls.

### Multimodal / video

- [ ] Chat `/video` re-decodes the entire clip via ffmpeg on every turn. The REPL re-tokenizes the whole media history each turn (see the `multimodal_active` branch in `command_chat`), and a video lazy bitmap is single-use, so each video entry is rebuilt from its path before every turn — O(history) ffmpeg invocations. Correct but heavy; an incremental-`n_past` / decoded-frame-cache path would avoid the repeated decode. Inherent to the current re-tokenize design, not video-specific.

- [ ] Video input on `chimera serve`. Only `gen` and `chat` route video today. The server multimodal path runs through upstream server-context (no chimera-side `--video-*` knobs); decide whether to expose fps/timestamp/ffmpeg-dir there and verify a video sent via the OpenAI `image_url` field decodes (it would currently use upstream's default decode params, if it works at all).

## Server — deferred routes / features

Longer-term:

## RAG / SQLite

Longer-term:

## Multimodal / video

Video input (`gen --video`, chat `/video`) landed on top of upstream's `MTMD_VIDEO` decoder (ffmpeg/ffprobe at runtime). Open items:

## Out of scope (wontfix)

Recorded so the same proposals aren't re-litigated from scratch. Each was considered, weighed against chimera's "single static busybox-style binary" identity, and consciously rejected. Reopen the discussion only if a concrete user request shows up.

- **`POST /props`** — runtime mutation of server props. Conflicts with "CLI is the config." Configuration belongs in flags and the DB, not a write API that lets clients reshape the server out from under other clients. Wontfix.

- **Multi-tenancy / `is_router_server`** — multiple LLMs in one process, routed by the request's `model` field. Effectively a rewrite of `command_serve` for a deployment shape chimera isn't aimed at (one process = one model is core to the busybox identity). Users who need multi-model routing should run one chimera per model behind a real reverse proxy. Wontfix. See [`docs/dev/server-router-mode.md`](docs/dev/server-router-mode.md) for the full decision record (architecture, port cost, the concurrency / single-GPU analysis, when to revisit).

- **Auth beyond `--api-key`** — JWT, per-key rate limiting, multi-tenant auth. Reverse proxies and API gateways solve this an order of magnitude better than chimera can. Wontfix.
