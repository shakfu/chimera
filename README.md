# chimera

chimera is a statically linked C++ inference multitool for local ggml-backed models.

It bundles [llama.cpp](https://github.com/ggml-org/llama.cpp), [whisper.cpp](https://github.com/ggml-org/whisper.cpp), [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), [SQLite](https://sqlite.org), and [sqlite-vec](https://github.com/asg017/sqlite-vec) into one native binary. One process can run:

- text generation
- interactive chat with persistent history
- speech-to-text
- text-to-image
- embeddings
- a personal RAG index (vector store)
- an OpenAI-compatible HTTP server for all of the above

All of these share one set of ggml backends and one SQLite database.

The build also produces `libchimera.a`, a static library. It lets another C++ program embed chimera's engines and HTTP server. See [As a library](#as-a-library) and [`docs/dev/oop-layer.md`](docs/dev/oop-layer.md) for the API.

## Quick start

Fetch the dependencies, then build the executable and the library:

```sh
make build # or just make
```

Optionally, install the executable:

```sh
make install
```

Run it:

```sh
chimera info
chimera gen -m models/model.gguf -p "Tell me one useful thing about local inference."
```

Every subcommand takes `--help`. [`docs/cheatsheet.md`](docs/cheatsheet.md) has examples you can copy.

## Who it's for

chimera suits CLI users who run more than one ggml-backed modality: text, audio, or image. It runs them in one process, with one ggml backend set, one SQLite database, and one OpenAI-compatible HTTP API. You don't need three separate servers. It fits best if:

- You want upstream's flags. `gen`, `chat`, and `embed` expose most of llama.cpp's sampler, RoPE, YaRN, multi-GPU, cache, and adapter flags directly.

- You ship one static binary to several machines and want no Python or Node runtime on them.

- You build on the HTTP server and want text, audio, image, embedding, RAG, and chat-history routes on one origin.

- You write C++ and want to drive llama.cpp, whisper.cpp, or sd.cpp from your own process. Link `libchimera.a` to get the model loading, sampler setup, and HTTP server code that the `chimera` binary uses. `#include "chimera.hpp"` adds the optional OOP layer with persistent model handles.

- You build for several ggml backends (CPU, CUDA, ROCm, SYCL, Vulkan, Metal) from one source tree. `chimera info` reports which backend a binary links.

chimera has no GUI. `make build-with-webui` embeds llama.cpp's chat UI at `/`. There is no model browser, launcher, or settings panel. [chimera-desktop](https://github.com/shakfu/chimera-desktop) is a desktop app built on chimera. Ollama, LM Studio, and Jan are other graphical options that work with chimera's OpenAI-compatible API.

## Project properties

- llama.cpp, whisper.cpp, and stable-diffusion.cpp link one shared copy of ggml (`--sd-shared-ggml` in the deps build). So one process can host an LLM, a Whisper model, and a Stable Diffusion pipeline.

- Chat history, embedding caches, and vector-store collections live in one SQLite database. sqlite-vec provides ANN search. `chat`, `serve`, `index`, and `search` all use the same file.

- `chimera serve` is OpenAI-compatible for every modality. It serves `/v1/chat/completions`, `/v1/embeddings`, `/v1/audio/transcriptions`, and `/v1/images/generations`. It adds chimera-specific routes for RAG, KV-slot snapshots, and chat history.

- `scripts/manage.py` pins the llama.cpp, whisper.cpp, and sd.cpp versions. `make bump-check` diffs the vendored upstream server headers against a target llama.cpp version. `chimera_pin_check.cpp` static-asserts on the struct fields chimera uses. A bump that renames or retypes one fails at compile time, not at runtime.

- CPU, CUDA, ROCm (HIP), SYCL, Vulkan, and Metal each have a Makefile target. `chimera info` lists the built, loaded, and registered backends and the devices found.

- [`docs/dev/cli-api-coverage.md`](docs/dev/cli-api-coverage.md) lists which upstream flags chimera exposes and which it omits on purpose.

- The build produces three archives: `libchimera.a` (chimera's own code), `libchimera_thirdparty.a` (the bundled C++ stack), and `libchimera_ggml.a` (ggml core and per-backend archives, which must be whole-archived). C++ projects can use the procedural API or the optional header-only OOP layer. See [As a library](#as-a-library).

## Subcommands

| Command    | Purpose                                                                |
|------------|------------------------------------------------------------------------|
| `gen`      | One-shot llama text generation (text + optional images via `--mmproj`) |
| `chat`     | Interactive chat with persistent KV cache across turns; optional save-to-DB |
| `tokenize` | Print token ids (or `id<TAB>piece`) for a prompt                       |
| `embed`    | Emit a single pooled embedding vector for a prompt                     |
| `whisper`  | Transcribe a WAV file (streaming, segment-by-segment)                  |
| `sd`       | Text-to-image / img2img / inpaint with stable-diffusion.cpp            |
| `serve`    | OpenAI-compatible HTTP server (text + audio + image + RAG)             |
| `index`    | Vector-store collections (create / ingest / list / stats / drop)       |
| `search`   | KNN search over a vector-store collection                              |
| `db`       | Embedded SQLite management (status, backup, vacuum)                    |
| `info`     | Print versions + ggml backends/devices + CPU features (useful for bug reports) |

Native backend logging is off by default. The top-level `-v,--verbose` flag turns it on.

[`docs/cheatsheet.md`](docs/cheatsheet.md) is a one-page command reference. [`docs/serve.md`](docs/serve.md) covers the HTTP server.

## Build

```bash
make build
```

This does three things:

1. Runs `python scripts/manage.py build --all --deps-only --sd-shared-ggml`. That clones and builds llama.cpp, whisper.cpp, and stable-diffusion.cpp into `thirdparty/<project>/{include,lib}`. It also copies the SQLite and sqlite-vec amalgamations into `thirdparty/{sqlite,sqlite-vec}/`. stable-diffusion.cpp normally builds its own copy of ggml, which would clash with llama.cpp's at link time. `--sd-shared-ggml` builds it against llama.cpp's ggml instead, so all three link into one static binary.

2. Configures with `cmake -S . -B build -DSD_USE_VENDORED_GGML=OFF`.

3. Builds the `chimera` target.

The output is `build/chimera`.

`make deps` rebuilds only the third-party libraries. `make rebuild` rebuilds only chimera, for when you changed nothing else.

`make build-with-webui` is experimental. It matches `make build` but sets `-DCHIMERA_WEBUI_EMBED=ON`. This embeds llama.cpp's prebuilt web chat UI (`GET /` and `/bundle.{js,css}`) in the binary. The binary grows by about 6 MB stripped (about 7 MB unstripped). No Node toolchain is needed. The UI version follows the vendored llama.cpp version. `chimera serve --no-webui` turns it off at runtime. Implementation notes are in [`docs/dev/webui.md`](docs/dev/webui.md).

### System dependencies

The default build does not need OpenSSL. On macOS it links the system Security and CoreFoundation frameworks.

`chimera serve` speaks HTTP only. For HTTPS, put a reverse proxy such as nginx or caddy in front; see [`docs/serve.md`](docs/serve.md). The `CHIMERA_OPENSSL` build option links OpenSSL into cpp-httplib. `serve` still has no `--ssl-key-file` or `--ssl-cert-file` flags, so that option alone does not enable HTTPS. [`TODO.md`](TODO.md) tracks direct HTTPS.

## Install

```bash
make install                       # /usr/local/bin/chimera (may need sudo)
make install PREFIX=$HOME/.local   # ~/.local/bin/chimera
make install DESTDIR=/tmp/stage PREFIX=/usr   # for packaging
```

`make uninstall` removes the binary from the same `$PREFIX/bin/`.

## Test

```bash
make smoke    # CLI plumbing only -- no model files needed
make test     # smoke + end-to-end runs gated on models/ presence
```

`scripts/test.py` skips an end-to-end check when its model file is missing. The script lists the paths it searches. A fresh clone therefore reports SKIP, not FAIL. Of the 62 tests, a fresh checkout usually reports 56 PASS and 6 SKIP.

Those targets test the tree you just built. `scripts/rat.py` (run artifact tests) tests a build artifact before release. It unpacks the binary into `build/rat/` and runs it on every modality:

```bash
python3 scripts/rat.py test --bin path/to/chimera test-all   # a downloaded CI artifact or a local build
python3 scripts/rat.py run --cuda --fast   # install the latest CUDA release, smoke it, clean up
```

[`docs/dev/rat.md`](docs/dev/rat.md) lists the targets and the model registry.

### Backends

macOS builds enable Metal by default. Other backends have their own build target. Each target rebuilds the third-party deps with `GGML_<BACKEND>=1` and configures chimera with `-DGGML_<BACKEND>=ON`:

```bash
make build-cuda      # NVIDIA CUDA
make build-rocm      # AMD ROCm (HIP)
make build-sycl      # Intel oneAPI / SYCL
make build-vulkan    # Vulkan (cross-platform)
```

The host must already have the backend toolkit: CUDA Toolkit, ROCm, oneAPI, or the Vulkan SDK. The default builds for many GPU architectures and is slow. To build for fewer, set `CMAKE_CUDA_ARCHITECTURES` (e.g. `89` for Ada/RTX 40xx) or `CMAKE_HIP_ARCHITECTURES` (e.g. `gfx1100` for RDNA3). The build reads these from the environment:

- CUDA performance flags `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_FORCE_CUBLAS`, `GGML_CUDA_FA_ALL_QUANTS`
- the ROCm flash-attention flag `GGML_HIP_ROCWMMA_FATTN`

`chimera info` prints the linked backends.

The CUDA release binaries target `75-real;80-virtual`. That is native code for Turing (RTX 20, T4) and PTX for Ampere and newer. On Ampere and newer, the driver JIT-compiles kernels on first use, so the first run can take 25 s or more. The driver caches the result in `~/.nv/ComputeCache` (Linux) or `%APPDATA%\NVIDIA\ComputeCache` (Windows), and later runs start fast. The cache can evict chimera's kernels. To prevent that, raise `CUDA_CACHE_MAXSIZE` (bytes; default 1 GiB, max 4 GiB). In containers, mount a persistent `CUDA_CACHE_PATH`. See [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html).

On Windows, or any host without GNU make, run the build through `manage.py`. One command builds the deps, then configures and builds chimera:

```bash
python scripts/manage.py build_chimera --cuda      # NVIDIA CUDA
python scripts/manage.py build_chimera --rocm      # AMD ROCm (HIP)
python scripts/manage.py build_chimera --sycl      # Intel oneAPI / SYCL
python scripts/manage.py build_chimera --vulkan    # Vulkan (cross-platform)
python scripts/manage.py build_chimera             # CPU-only (Metal on macOS)
```

Options:

- `--webui` embeds the prebuilt web UI.
- `--build-dir <dir>` changes the CMake build directory.
- `--build-type Debug` builds without optimization.

The environment variables above apply here too.

To run the two stages yourself, for example to mix backends or build deps separately, set `GGML_<BACKEND>=1` on `make deps` and pass `-DGGML_<BACKEND>=ON` to `cmake`.

## Usage

```bash
chimera gen -m models/Qwen3-4B-Q8_0.gguf -p "Why did..."
chimera chat -m models/Qwen3-4B-Q8_0.gguf
chimera tokenize -m models/Qwen3-4B-Q8_0.gguf -p "hello world" --pieces
chimera embed -m models/bge-small-en-v1.5-q8_0.gguf -p "a quick brown fox"
chimera whisper -m models/ggml-base.en.bin -i audio.wav
chimera sd -m models/sd-v1-5.gguf -p "a cat" -o out.png
chimera serve -m models/Qwen3-4B-Q8_0.gguf            # OpenAI-compatible HTTP server
chimera index create -n notes -e models/bge-small-en-v1.5-q8_0.gguf
chimera search -n notes -q "how does X work" -k 5
chimera db status
```

`gen`, `tokenize`, and `embed` accept `-f <file>` in place of `-p`; `-f -` reads stdin. `chat` accepts `--system-prompt-file <file>`.

### Server (`serve`)

`chimera serve` provides an OpenAI-compatible HTTP API. With no extra flags it serves the text-LLM endpoints. Each opt-in flag adds endpoints and loads its model next to the LLM, in the same process:

```bash
chimera serve -m model.gguf                                  # text-only
chimera serve -m model.gguf --embeddings                     # +/v1/embeddings (single-model embed mode)
chimera serve -m model.gguf --enable-embeddings embed.gguf   # +/v1/embeddings (dedicated model)
chimera serve -m model.gguf --enable-embeddings vlm.gguf \
  --embeddings-mmproj mmproj.gguf --embeddings-pooling mean  # +image/audio input to /v1/embeddings
chimera serve -m decision-model.gguf                         # +/v1/systemone (laya, kev, lev, ...)
chimera serve -m model.gguf --reranking rerank.gguf          # +/v1/rerank
chimera serve -m model.gguf --enable-audio whisper.gguf      # +/v1/audio/{transcriptions,translations}
chimera serve -m model.gguf --enable-image sd.gguf           # +/v1/images/*
chimera serve -m model.gguf --enable-rag    embed.gguf       # +/v1/vector_stores/*
chimera serve -m model.gguf --persist-chats                  # save every chat to DB
```

Any OpenAI client can connect:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:9931/v1", api_key="not-used")
```

Default endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/messages` + `/v1/messages/count_tokens` (Anthropic compat), `/v1/responses`, `/v1/models`, `/v1/embeddings`, `/infill`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/metrics`, `/props`, and `/v1/systemone` (decision models only).

Opt-in endpoints: `/v1/audio/{transcriptions,translations}`, `/v1/images/{generations,edits,variations}`, `/v1/rerank`, and `/v1/vector_stores/*`.

`llama-server`'s paths without `/v1` (`/completion`, `/embeddings`, `/models`, ...) also work. [`docs/serve.md`](docs/serve.md) documents the full API. [`docs/dev/server.md`](docs/dev/server.md) lists which routes are bound, which are left out, and why.

### Vector store / RAG (`index`, `search`)

The RAG index lives in the local SQLite file (vendored SQLite + sqlite-vec). It needs no external service.

```bash
chimera index create -n notes -e models/bge-small-en-v1.5-q8_0.gguf
chimera index ingest -n notes -f path/to/doc.md
chimera index ingest -n notes -g 'docs/**/*.md'
chimera search       -n notes -q "how does X work?" -k 5
```

While `chimera serve --enable-rag` runs, the same index answers HTTP queries at `POST /v1/vector_stores/:name/search`. [`docs/dev/sqlite.md`](docs/dev/sqlite.md) covers the schema, migrations, and the phased plan.

### Persistent chat history

`chimera chat --persist` saves every turn to the SQLite DB. Any later chimera run can list, search, or resume those chats:

```bash
chimera chat -m model.gguf --persist            # save turns as they happen
chimera chat --resume 42                        # resume saved chat #42
chimera chat --resume last                      # most recent
chimera chat --list                             # list saved chats (no model load)
chimera chat --search "secret password"         # FTS5 over messages (no model load)
```

chimera looks for the DB at `$CHIMERA_DB` first, then at the platform XDG path:

- macOS: `~/Library/Application Support/chimera/chimera.db`
- Linux: `~/.local/share/chimera/chimera.db`
- Windows: `%LOCALAPPDATA%\chimera\`

`--db <path>` overrides it on `chat`, `index`, `search`, and `db`.

### Vision input (`gen --mmproj --image`)

`gen` accepts one or more `--image` paths together with a vision projector (`--mmproj`). The projector encodes each image, and chimera inserts it into the prompt at the default media marker. `mtmd_helper_eval_chunks` then evaluates the chunks into the llama context.

```bash
chimera gen \
  -m models/gemma-4-E4B-it-Q4_K_M.gguf \
  --mmproj models/mmproj-gemma-4-E4B-it-BF16.gguf \
  --image photo.png \
  -p "Describe this image in one sentence." -n 64
```

Notes:

- chimera wraps the prompt in the model's chat template. VL models are almost always instruct-tuned and stall on turn 0 without it.

- If the prompt has no media marker (`<__media__>` by default), chimera prepends one per `--image`, so images come before the text. To interleave images and text, place the markers yourself.

- `--image` may be repeated. Each image gets its own marker.

- The vision encoder runs on the default backend (Metal on macOS). `--gpu-layers` does not affect it; that flag controls LLM offload only.

- Only `gen` takes vision input. Multi-turn vision in `chat` is not implemented yet (see `TODO.md`).

### Image-to-image / inpainting (`sd --init-image`)

`sd` takes `--init-image` for img2img, plus an optional `--mask-image` for inpainting. Both images must match `-W,-H`, because the SD pipeline does not resize them.

```bash
# img2img: re-render an input image guided by a new prompt
chimera sd -m models/sd-v1-5.gguf \
  --init-image input.png --strength 0.6 \
  -p "the same scene but at night" -W 512 -H 512 -s 20 -o out.png

# inpaint: only repaint regions where the mask is non-zero
chimera sd -m models/sd-v1-5.gguf \
  --init-image input.png --mask-image mask.png \
  -p "a hat on the person's head" -W 512 -H 512 -s 20 -o out.png
```

`--strength` ranges from 0 to 1. At 0 the init image is kept; at 1 it is replaced by noise, which equals text-to-image. With `--init-image`, chimera builds the SD context with `vae_decode_only=false`.

### Dropping modalities at build time

llama.cpp is required: it provides the LLM engine, the slot scheduler, and the HTTP server context. whisper.cpp and stable-diffusion.cpp are optional. Dropping one makes the binary smaller and the link faster. It also removes that project's upstream changes from your build.

```bash
# default: link both modalities if the static libs are present, skip otherwise
cmake -S . -B build -DCHIMERA_WITH_WHISPER=AUTO -DCHIMERA_WITH_SD=AUTO

# require whisper.cpp (configure fails if libwhisper.a is missing)
cmake -S . -B build -DCHIMERA_WITH_WHISPER=ON

# text + RAG only — drop both audio and image (Apple-silicon Metal: ~34 MB -> ~12 MB)
cmake -S . -B build -DCHIMERA_WITH_WHISPER=OFF -DCHIMERA_WITH_SD=OFF
```

Turning a modality OFF removes:

| Off | Removed |
|---|---|
| `WHISPER=OFF` | `chimera whisper` subcommand; `chimera serve --enable-audio`; `POST /v1/audio/{transcriptions,translations}`; `whisper.cpp` link API |
| `SD=OFF` | `chimera sd` subcommand; `chimera serve --enable-image`; `POST /v1/images/{generations,edits,variations}`; stable-diffusion.cpp + stb_image_write link API |

Neither flag affects `gen --mmproj --image`. That path uses libmtmd, llama.cpp's vision pipeline, not chimera_sd.

### Line editing in `chat` (linenoise)

If [linenoise](https://github.com/shakfu/linenoise) is under `thirdparty/`, interactive `chat` gets readline-style editing and history (Up/Down arrows, `Ctrl-R`). History is saved to `$CHIMERA_HISTORY` if set, else `$HOME/.chimera_chat_history`. The build links it by default; you can turn it off:

```bash
# probe automatically (default; links if liblinenoise.a is present)
cmake -S . -B build -DCHIMERA_LINENOISE=AUTO

# require linenoise (configure fails if missing)
cmake -S . -B build -DCHIMERA_LINENOISE=ON

# skip linenoise entirely (chat falls back to plain getline)
cmake -S . -B build -DCHIMERA_LINENOISE=OFF
```

`python scripts/manage.py build -L` builds the library. Piped or redirected stdin always uses `getline`, so this option does not affect scripts or the test suite.

### Exit codes

| Code  | Meaning                                                           |
|-------|-------------------------------------------------------------------|
| 0     | success                                                           |
| 1     | generic runtime error                                             |
| 2     | bad input (missing / invalid file or argument)                    |
| 3     | model-load failure (model not found, mmproj incompatible, etc.)   |
| 4     | generation / inference failure                                    |
| >= 100| CLI11 parse error (forwarded from CLI11's own exit codes)         |

## As a library

`make build` produces the `chimera` executable and three static archives. An external C++ project links all three:

| Archive | Role | Link mode |
|---|---|---|
| `build/libchimera.a` | chimera's own code (model lifecycle, sampler, generation, HTTP server, RAG, SQLite glue) | Normal link |
| `build/libchimera_thirdparty.a` | Bundled C++ stack (llama, mtmd, server-context, cpp-httplib, whisper, sd, vendored libwebp / linenoise) | Normal link |
| `build/libchimera_ggml.a` | ggml core + per-backend archives | **Whole-archive required** (otherwise GPU backends silently fail to register) |

There are two C++ APIs.

The procedural API is in `chimera/*.h`. Fill in a `LlamaCommonOptions`, `WhisperOptions`, `SdOptions`, or `ServeOptions`. Then call `command_prompt`, `command_embed`, `command_tokenize`, `command_whisper`, `command_sd`, or `command_serve`. Lower-level helpers are public too, for callers that run the engines step by step: `load_llama_model`, `new_llama_context`, `run_generation`, `make_sampler`, `chimera_whisper::transcribe`, `chimera_sd::generate`, and others.

The OOP layer is header-only: `#include "chimera.hpp"`. Its classes load the model in the constructor and reuse it across calls: `chimera::Llama`, `chimera::Embedder`, `chimera::Tokenizer`, `chimera::Whisper`, `chimera::SD`, and the `chimera::Server` wrapper. `Llama::generate` accepts a streaming callback (`std::function<void(std::string_view)>`) in place of stdout. The header is not compiled into the archives. A program that does not include it pays nothing for it.

Example:

```cpp
#include "chimera.hpp"

int main() {
    chimera::Llama llm("Qwen3-1.7B-Q4_0.gguf");
    llm.options().n_predict = 64;
    auto reply = llm.generate("What is the capital of France?");
    // Or stream tokens through a callback:
    llm.generate("And Spain?", [](std::string_view piece) {
        std::cout << piece << std::flush;
    });
}
```

The Python bindings in `bindings/` wrap the OOP layer with [nanobind](https://github.com/wjakob/nanobind). The `chimera` Python module has the same classes. Build it with `make bindings`, which sets up the toolchain with `uv`, or with `uv pip install ./bindings`. See [`docs/bindings.md`](docs/bindings.md), and [Related projects](#related-projects) for the sibling bindings.

```python
import chimera
llm = chimera.Llama("Qwen3-1.7B-Q4_0.gguf")
print(llm.generate("What is the capital of France?"))
```

`tests/external/` is a standalone CMake project. It links the three archives the way a non-CMake consumer would and tests both C++ APIs end to end. It shows the exact link flags: `-Wl,-force_load` on macOS, a `--whole-archive` group on Linux, `/WHOLEARCHIVE:` on Windows. `make test-external-smoke` runs it through CTest. `make test-external-oop` runs only the OOP-layer tests.

Read these in order:

1. [`docs/dev/combine_archives.md`](docs/dev/combine_archives.md): the three-archive link contract, why ggml must be whole-archived, and the validation plan.

2. [`docs/dev/oop-layer.md`](docs/dev/oop-layer.md): the design of `chimera.hpp`. It covers persistent handles, the dirty-options policy, the streaming callback, and the upstream-drift guards.

3. [`docs/bindings.md`](docs/bindings.md): the Python bindings. It covers build and install, usage, and notes on the GIL, exceptions, and string options.

## Related projects

For the same features from Python, see [cyllama](https://github.com/shakfu/cyllama) (Cython) or [inferna](https://github.com/shakfu/inferna) (nanobind). Both are sibling projects that wrap llama.cpp, whisper.cpp, and stable-diffusion.cpp.

[chimera-desktop](https://github.com/shakfu/chimera-desktop) is a Tauri desktop app built on chimera. It adds a browser for saved chats and a sidecar status bar.

## Origin

chimera started inside the [cyllama](https://github.com/shakfu/cyllama) project and shared its `scripts/manage.py` and `thirdparty/` build setup. It moved to this repository to get its own release schedule.

## License

MIT. Each vendored third-party library has its own license, all MIT or similarly permissive. After `make deps`, see `thirdparty/<project>/LICENSE`.
