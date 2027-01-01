# chimera cheatsheet

Copy-pasteable one-liners. For prose, see [`serve.md`](serve.md); for driving a
chimera-hosted model with the hax coding agent, see [`agents/hax.md`](agents/hax.md).

```text
chimera <subcommand> [flags]
```

| Subcommand | Purpose |
|------------|---------|
| `gen`      | One-shot text generation. |
| `chat`     | Interactive REPL. |
| `tokenize` | Print token ids for a prompt. |
| `embed`    | Print an embedding vector. |
| `whisper`  | Transcribe a WAV file. |
| `sd`       | Text-to-image / img2img. |
| `serve`    | OpenAI-compatible HTTP server. |
| `index`    | Vector-store collections (create / ingest / list / stats / drop). |
| `search`   | KNN search over a vector-store collection. |
| `db`       | Embedded SQLite management (status, backup, vacuum).        |
| `info`     | Print versions + ggml backends/devices + CPU features. |

Global: `-v` (verbose backend logs), `-V` (version), `-h` (help). Every subcommand also accepts `-h` for its own flags.

---

## gen — one-shot text

```sh
chimera gen -m model.gguf -p "Tell me a joke"
chimera gen -m model.gguf -f prompt.txt
chimera gen -m model.gguf -f -                    # stdin
chimera gen -m model.gguf -p "..." -n 128 \
    --temp 0.8 --top-k 40 --top-p 0.95 --seed 42
chimera gen -m vl.gguf -p "describe this" \
    --mmproj mmproj.gguf --image img.png

# Structured output (mutually exclusive group)
chimera gen -m model.gguf -p "Pick a fruit:" \
    --grammar 'root ::= "apple" | "banana" | "cherry"'
chimera gen -m model.gguf -p "Extract:" --json-schema-file schema.json

# Perf / KV-quant / LoRA
chimera gen -m model.gguf -p "..." --flash-attn \
    --cache-type-k q8_0 --cache-type-v q8_0 --ubatch-size 256
chimera gen -m model.gguf -p "..." --lora adapter.gguf:0.7    # repeatable
chimera gen -m model.gguf -p "..." --stats    # token counts, timings, tokens/s on stderr

# Repetition + presence/frequency penalties + Mirostat / DRY
chimera gen -m model.gguf -p "..." \
    --repeat-penalty 1.1 --repeat-last-n 256 \
    --presence-penalty 0.3 --frequency-penalty 0.3
chimera gen -m model.gguf -p "..." --mirostat 2 --mirostat-ent 5.0
chimera gen -m model.gguf -p "..." --dry-multiplier 0.8 --dry-base 1.75 \
    --dry-allowed-length 2 --dry-sequence-breaker '\n'

# Long-context (RoPE / YaRN)
chimera gen -m model.gguf -p "..." -c 32768 \
    --rope-scaling yarn --yarn-orig-ctx 8192

# Multi-GPU
chimera gen -m model.gguf -p "..." --split-mode layer \
    --tensor-split 0.6,0.4 --main-gpu 0
```

---

## chat — interactive REPL

```sh
chimera chat -m model.gguf
chimera chat -m model.gguf --system "You are a curt assistant."
chimera chat -m model.gguf --system-prompt-file system.txt
chimera chat -m vl.gguf --mmproj mmproj.gguf
chimera chat -m model.gguf --color {auto|always|never}

# Chat template / Jinja
chimera chat -m model.gguf --chat-template-file template.jinja
chimera chat -m model.gguf --chat-template-kwargs enable_thinking true
chimera chat -m model.gguf --no-jinja             # opt out of Jinja renderer

# Qwen3.5+ dropped the /no_think soft switch; the only way to disable
# reasoning is via the template kwarg (key and value are space-separated
# tokens, not key=value):
chimera chat -m qwen3.5.gguf --chat-template-kwargs enable_thinking false

# Reasoning models (DeepSeek-R1 / o1-style). --reasoning-budget caps
# tokens inside the <think>...</think> block; if the cap is hit, the
# sampler forces the optional message + closing tag so generation ends
# cleanly. On a non-thinking template, --reasoning-budget warns and
# is ignored.
chimera chat -m model.gguf --reasoning deepseek --reasoning-budget 2048
chimera chat -m model.gguf --reasoning deepseek \
    --reasoning-budget 1024 \
    --reasoning-budget-message "Time's up. Final answer:"

# Extra samplers (all sentinels default to "off" so unset is a no-op)
chimera chat -m model.gguf --typical 0.95            # locally typical
chimera chat -m model.gguf --top-nsigma 1.0          # nsigma truncation
chimera chat -m model.gguf --xtc-probability 0.1 --xtc-threshold 0.15
chimera chat -m model.gguf --dynatemp-range 0.2 --dynatemp-exp 1.2

# Sampler chain ordering (matches llama-cli's --samplers shape)
chimera chat -m model.gguf \
    --samplers "dry;top_k;typ_p;top_p;min_p;xtc;temperature"

# Vision-token budget (only meaningful with --mmproj)
chimera gen -m model.gguf --mmproj mmproj.gguf --image cat.png -p "describe" \
    --image-min-tokens 64 --image-max-tokens 1024

# MoE expert offload (keep experts on CPU to fit a big MoE on a smaller GPU)
chimera chat -m mixtral.gguf --cpu-moe                # all MoE on CPU
chimera chat -m mixtral.gguf --n-cpu-moe 8            # MoE of first 8 layers on CPU
chimera chat -m mixtral.gguf --cpu-moe --moe-cache-mib 2048   # GPU cache for hot experts (GPU builds)

# Manual tensor / KV-meta overrides (power-user)
chimera chat -m model.gguf \
    --override-tensor 'blk\.[0-3]\.ffn=CPU,output\.weight=CPU'
chimera chat -m model.gguf \
    --override-kv 'tokenizer.ggml.add_bos_token=bool:false'

# Activation steering / control vectors
chimera chat -m model.gguf --control-vector cvec.gguf
chimera chat -m model.gguf \
    --control-vector-scaled cvec.gguf:0.7 \
    --control-vector-layer-start 8 --control-vector-layer-end 24

# Persistent chats (off by default; data goes to the SQLite DB)
chimera chat -m model.gguf --persist             # save every turn
chimera chat --resume 42                         # resume saved chat #42
chimera chat --resume last                       # most recent
chimera chat --list                              # list saved chats, no model load
chimera chat --search "secret password"          # FTS5 over messages, no model load
```

The same sampler / RoPE / multi-GPU / LoRA / grammar flags shown under `gen` also work here.

Slash commands inside the REPL:

```text
/help                 list commands
/exit, /quit          quit
/regen                drop last assistant turn, re-sample
/clear                reset history + KV
/read <file>          attach a text file to the next message
/glob <pattern>       attach text files matching a glob
/image <file>         attach an image      (requires --mmproj with vision)
/audio <file>         attach an audio file (requires --mmproj with audio)
```

History persists at `$CHIMERA_HISTORY` or `~/.chimera_chat_history`.

`--persist` saves message content, reasoning spans (when emitted), attached-media paths, token counts, model path, and timestamps to a local SQLite DB (see [Privacy / data on disk](#privacy--data-on-disk)). Ctrl-C mid-generation stores the partial turn with a `partial=1` flag; `--list` shows `(N interrupted)` next to affected chats.

---

## tokenize — vocab debugging

```sh
chimera tokenize -m model.gguf -p "Hello world"
chimera tokenize -m model.gguf -f prompt.txt
chimera tokenize -m model.gguf -p "..." --pieces      # id<TAB>piece
chimera tokenize -m model.gguf -p "..." --no-bos --no-special
```

---

## embed — embedding vectors

```sh
chimera embed -m bge.gguf -p "hello world"
chimera embed -m bge.gguf -f prompt.txt -o vec.txt
chimera embed -m bge.gguf -p "..." --pooling mean     # mean|cls|last|none
chimera embed -m bge.gguf -p "..." --no-normalize
chimera embed -m bge.gguf -p "..." --cache-embeddings   # memoize to SQLite
chimera embed -m bge.gguf -p "..." --cache-embeddings --cache-db /tmp/cache.db
chimera embed -m bge.gguf -p "..." --flash-attn --ubatch-size 256
chimera embed -m bge.gguf -p "..." --no-mmap --mlock     # pin model in RAM
chimera embed -m bge.gguf -p "..." --load-mode dio        # auto|none|mmap|mlock|mmap+mlock|dio
```

`--load-mode` names llama.cpp's `llama_load_mode` directly and overrides `--no-mmap`/`--mlock`; `auto` (upstream's own default since v0.3.0 — the loader picks a strategy from the device's capabilities), `mmap+mlock` and `dio` (direct I/O, where the platform supports it) are reachable only this way. Note that since v0.3.0 plain `mlock` locks *without* mmap; `mmap+mlock` is the old combined behavior. Also available on `gen` and `chat`.

---

## whisper — transcribe a WAV file

```sh
chimera whisper -m ggml-base.en.bin -i speech.wav
chimera whisper -m ggml-base.en.bin -i speech.wav -o out.txt
chimera whisper -m ggml-base.en.bin -i speech.wav --timestamps
chimera whisper -m ggml-base.en.bin -i speech.wav --language auto
chimera whisper -m ggml-base.en.bin -i speech.wav --translate

# Structured output files. Combinable. Each writes <output-file>.<ext>;
# --output-file defaults to the input WAV's stem. Segment timestamps are
# auto-enabled when any format file is requested.
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --output-file out --output-srt --output-vtt --output-json
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --output-csv --output-lrc
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --output-json-full        # per-word timing in JSON

# Decoding strategy
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --beam-size 5 --temperature 0 --no-fallback
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --prompt "JFK inaugural address, 1961."     # vocabulary biasing

# Region of audio (slice the input without re-encoding)
chimera whisper -m ggml-base.en.bin -i long.wav \
    --offset 30000 --duration 60000             # 30s..90s

# Segment shaping (pairs naturally with --output-srt / --output-vtt)
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --output-srt --max-len 42 --split-on-word

# Decoder fallback thresholds
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --temperature-inc 0.2 --entropy-thold 2.4 \
    --logprob-thold -1.0 --no-speech-thold 0.6

# Voice activity detection (requires a VAD model file)
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --vad --vad-model silero-v5.1-small.bin \
    --vad-threshold 0.5 --vad-min-speech-duration-ms 250

# Token suppression + speaker turns
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --suppress-nst --suppress-regex '\[.*\]'
chimera whisper -m ggml-tdrz.bin -i meeting.wav --tinydiarize

# Perf / host control
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --flash-attn --device 0                     # GPU build, device 0
chimera whisper -m ggml-base.en.bin -i speech.wav --no-gpu
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --processors 4                              # split decode (may degrade accuracy at chunk seams)
chimera whisper -m ggml-base.en.bin -i tiny.wav \
    --audio-ctx 768                             # halve the audio context for tiny.en speedups

# Exit-after-detect language identification (prints just the ISO code).
# Format-file flags are no-op'd. Requires a multilingual model — *.en.bin
# returns garbage codes because the model is single-language.
chimera whisper -m ggml-base.bin -i unknown.wav --detect-language

# Stereo speaker diarization. Requires a 2-channel WAV; each segment
# is prefixed with '(speaker 0)' / '(speaker 1)' / '(speaker ?)' based
# on the per-channel energy ratio over the segment's time range. Works
# with --output-srt etc. — the prefix is embedded in the text.
chimera whisper -m ggml-base.en.bin -i interview.wav --diarize
chimera whisper -m ggml-base.en.bin -i interview.wav --diarize \
    --output-srt --output-file interview

# Constrained decoding (GBNF). Pin the transcript to a fixed set of
# alternatives. --grammar-rule defaults to "root"; --grammar-penalty
# scales the logit penalty for non-matching tokens (default 100.0).
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --grammar 'root ::= "yes" | "no" | "maybe"'
chimera whisper -m ggml-base.en.bin -i speech.wav \
    --grammar-file fixed_phrases.gbnf --grammar-rule sentence \
    --grammar-penalty 50.0
```

Non-WAV input? Convert first:

```sh
ffmpeg -i input.mp3 -ar 16000 -ac 1 input.wav
```

---

## sd — text-to-image / img2img

```sh
# txt2img
chimera sd -m sd.gguf -p "a red cube" -o out.png \
    -W 512 -H 512 -s 20 --cfg-scale 7

# img2img (round-trip an existing image)
chimera sd -m sd.gguf -p "make it blue" -o out.png \
    --init-image in.png -W 512 -H 512 --strength 0.6

# inpaint (init + single-channel mask, both matching -W,-H)
chimera sd -m sd.gguf -p "in the masked area" -o out.png \
    --init-image in.png --mask-image mask.png -W 512 -H 512

# batch of N images: out.png becomes out_001.png ... out_NNN.png
chimera sd -m sd.gguf -p "..." -o out.png -b 4

# Split-checkpoint models (Z-Image, Flux, SD3): use component paths
# instead of -m. --offload-to-cpu + --diffusion-fa are the Z-Image-Turbo
# recipe; -W/-H/--cfg-scale per the upstream docs.
chimera sd -p "a lovely plump cat" -o out.png \
    --diffusion-model z_image_turbo-Q6_K.gguf \
    --vae ae.safetensors \
    --llm Qwen3-4B-Q8_0.gguf \
    --cfg-scale 1.0 --offload-to-cpu --diffusion-fa \
    -H 1024 -W 512

# Flux / SD3: distilled guidance + flow-matching shift
chimera sd -p "..." -o out.png \
    --diffusion-model flux1-dev.gguf --vae ae.safetensors \
    --t5xxl t5xxl_fp16.safetensors --clip-l clip_l.safetensors \
    --guidance 3.5 --flow-shift 1.15

# Perf / VRAM control
chimera sd -m sd.gguf -p "..." -o out.png \
    --fa --max-vram 6.0                       # global flash-attn, soft 6 GiB cap
chimera sd -m sd.gguf -p "..." -o out.png \
    --clip-on-cpu --vae-on-cpu                # surgical per-component CPU offload
chimera sd -m sd.gguf -p "..." -o out.png --no-mmap

# Sampler / generation knobs
chimera sd -m sd.gguf -p "..." -o out.png \
    --eta 0.0 --timestep-shift 0 \
    --img-cfg-scale 5.0                       # separate img-cond CFG (Flux/SD3)
chimera sd -m sd.gguf -p "..." -o out.png \
    --sigmas "14.6,10.0,5.0,1.0"              # custom sigma schedule
chimera sd --diffusion-model flux1-dev.gguf -p "..." -o out.png \
    --prediction flux_flow --lora-apply-mode at_runtime

# Reference / PhotoMaker
chimera sd -m sd.gguf -p "person on a beach" -o out.png \
    --ref-image style1.png --ref-image style2.png \
    --increase-ref-index
chimera sd -m sd.gguf -p "person on a beach" -o out.png \
    --ref-image style1.png \
    --ref-image-args "preset=qwen,vlm_size=512,resize_before_vae=off"
# ^ comma-separated key=value list layered on the preset sd picks from the
#   model architecture. --increase-ref-index / --no-auto-resize-ref-image are
#   applied after it and override a colliding key.
chimera sd --diffusion-model flux1-dev.gguf -p "the same person, painting" -o out.png \
    --photo-maker pm.safetensors \
    --pm-id-images-dir ./id_images/ --pm-style-strength 0.7

# TAESD fast-preview, alternate text/vision encoders
chimera sd -m sd.gguf -p "..." -o out.png --taesd taesd.safetensors
chimera sd --diffusion-model qwen-image.gguf -p "..." -o out.png \
    --llm-vision qwen_vision.safetensors

# Textual-inversion embeddings (filename stem becomes the prompt token).
# A directory containing e.g. mychar.safetensors lets you write "mychar" in -p.
chimera sd -m sd.gguf --embd-dir ./embeddings/ \
    -p "mychar standing on a mountain" -o out.png

# Hires fix (2-pass: low-res sample then upscale + refine)
chimera sd -m sd.gguf -p "..." -o out.png \
    --hires --hires-scale 2.0 --hires-denoising-strength 0.5
chimera sd -m sd.gguf -p "..." -o out.png \
    --hires --hires-upscaler Model --upscale-model real-esrgan.pth \
    --hires-width 1024 --hires-height 1024 --hires-steps 12

# Inference cache (skip recomputing similar blocks across steps).
# --cache-mode picks the algorithm; --cache-option tunes it.
chimera sd -m sd.gguf -p "..." -o out.png \
    --cache-mode easycache --cache-option "threshold=0.1,start=0.2,end=0.9"
chimera sd --diffusion-model flux1-dev.gguf -p "..." -o out.png \
    --cache-mode dbcache --cache-option "threshold=0.08,Fn=8,Bn=0,warmup=8"
chimera sd -m sd.gguf -p "..." -o out.png \
    --cache-mode spectrum --cache-option "w=0.40,m=3,lam=1.0,warmup=4"

# Sampler-cached-memory (SCM)
chimera sd --diffusion-model flux1-dev.gguf -p "..." -o out.png \
    --cache-mode dbcache --scm-mask mask.bin --scm-policy dynamic
```

---

## serve — OpenAI-compatible HTTP server

```sh
chimera serve -m model.gguf                                    # text-only
chimera serve -m embed.gguf --embeddings                       # /v1/embeddings (single-model embed mode)
chimera serve -m model.gguf --enable-embeddings embed.gguf     # +/v1/embeddings (dedicated model, LLM stays generative)
chimera serve -m model.gguf --enable-embeddings vlm.gguf --embeddings-mmproj mmproj.gguf --embeddings-pooling mean  # +image/audio parts
chimera serve -m Laya-Q8_0.gguf                                # decision model: POST /v1/systemone
chimera serve -m model.gguf --reranking rerank.gguf            # +/v1/rerank (cross-encoder)
chimera serve -m model.gguf --enable-audio whisper.gguf        # +/v1/audio/{transcriptions,translations}
chimera serve -m model.gguf --enable-image sd.gguf             # +/v1/images/*
chimera serve -m model.gguf --enable-image sd.gguf \
              --sd-control-net cn.safetensors                  # per-request control_image
chimera serve -m model.gguf --enable-image sd.gguf \
              --sd-photo-maker pm.safetensors \
              --sd-pm-id-dir identities/                       # per-request PhotoMaker (pm_id_images / pm_id_image_set)
chimera serve -m model.gguf --enable-image sd.gguf \
              --sd-lora pixelart=loras/pixelart.safetensors \
              --sd-lora cyberpunk=loras/cyberpunk.safetensors  # per-request SD LoRA by name
chimera serve -m model.gguf --enable-rag embed.gguf            # +/v1/vector_stores/*
chimera serve -m model.gguf --persist-chats                    # log every chat to DB
chimera serve -m model.gguf --enable-rag embed.gguf --cache-embeddings  # memoize embed(text)
chimera serve -m model.gguf --enable-rag embed.gguf --rag-db /path/to.db
chimera serve -m model.gguf --persist-chats     --chat-db /path/to.db
chimera serve -m model.gguf --host 0.0.0.0 --port 9931
chimera serve -m model.gguf --api-key sk-local
chimera serve -m model.gguf --alias qwen3                      # /v1/models id (default: the -m path)
chimera serve -m model.gguf --parallel 4                       # 4 concurrent slots
```

Default bind: `127.0.0.1:9931`. Stop with Ctrl-C.

### Hitting it with curl

```sh
# Chat (non-streaming)
curl -s http://127.0.0.1:9931/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"any","messages":[{"role":"user","content":"Hi"}]}'

# Chat (streaming SSE)
curl -sN http://127.0.0.1:9931/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"any","stream":true,"messages":[{"role":"user","content":"Hi"}]}'

# Legacy text completion
curl -s http://127.0.0.1:9931/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"any","prompt":"The capital of France is","max_tokens":4}'

# Embeddings (server must be started with --embeddings or --enable-embeddings)
curl -s http://127.0.0.1:9931/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"any","input":"hello world"}'
# Array input is also accepted: "input":["a","b","c"] -> one vector per item

# Rerank (requires --reranking <model.gguf>)
curl -s http://127.0.0.1:9931/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model":"any","query":"capital of France","documents":["Paris is the capital.","Berlin is in Germany.","Bananas are yellow."],"top_n":3}'

# Models / health / metrics / props
curl -s http://127.0.0.1:9931/v1/models
curl -s http://127.0.0.1:9931/health
curl -s http://127.0.0.1:9931/metrics             # Prometheus format
curl -s http://127.0.0.1:9931/props               # template + defaults

# Anthropic Messages (point Anthropic SDK at chimera)
curl -s http://127.0.0.1:9931/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"any","max_tokens":64,"messages":[{"role":"user","content":"Hi"}]}'
curl -s http://127.0.0.1:9931/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"any","messages":[{"role":"user","content":"Hi"}]}'

# Fill-in-the-middle (code models only; 501 on chat models)
curl -s http://127.0.0.1:9931/infill \
  -H 'Content-Type: application/json' \
  -d '{"input_prefix":"def add(a, b):\n    return ","input_suffix":"\n","n_predict":4}'

# Vocab helpers
curl -s http://127.0.0.1:9931/tokenize \
  -H 'Content-Type: application/json' \
  -d '{"content":"hello world"}'
curl -s http://127.0.0.1:9931/detokenize \
  -H 'Content-Type: application/json' \
  -d '{"tokens":[15339,1917]}'

# Render the chat template against messages without generating
curl -s http://127.0.0.1:9931/apply-template \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}]}'

# OpenAI Responses API (stateful within one chimera serve invocation)
curl -s http://127.0.0.1:9931/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"any","input":"Say hi"}'

# Audio transcription (WAV / RIFF only — transcode other formats with
#   ffmpeg -i in.<ext> -ar 16000 -ac 1 out.wav)
curl -s http://127.0.0.1:9931/v1/audio/transcriptions \
  -F file=@speech.wav -F response_format=json
# response_format: json | text | verbose_json | srt | vtt

# Word-level timestamps in verbose_json (adds a top-level `words[]` array)
curl -s http://127.0.0.1:9931/v1/audio/transcriptions \
  -F file=@speech.wav -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word'

# Audio translation (any source language -> English)
curl -s http://127.0.0.1:9931/v1/audio/translations \
  -F file=@speech.wav -F response_format=json

# Audio language detection (exit-after-detect probe; chimera-specific)
# Returns {"language": "<2-letter code>", "duration": <seconds>}
curl -s http://127.0.0.1:9931/v1/audio/detect-language \
  -F file=@speech.wav

# Image generation
curl -s http://127.0.0.1:9931/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a watercolor cat","n":1,"size":"512x512"}'

# Image edit (img2img / inpaint; optional `mask` field)
curl -s http://127.0.0.1:9931/v1/images/edits \
  -F image=@in.png -F prompt="now at sunset" -F strength=0.6

# Image variation (img2img, no prompt)
curl -s http://127.0.0.1:9931/v1/images/variations \
  -F image=@in.png

# Image with per-request ControlNet (server started with --sd-control-net)
curl -s http://127.0.0.1:9931/v1/images/edits \
  -F image=@in.png \
  -F control_image=@canny.png \
  -F control_strength=0.7 \
  -F prompt="a cyberpunk skyline"

# Image with per-request PhotoMaker (server started with --sd-photo-maker)
# Two shapes — explicit base64 (`pm_id_images`) or named set from --sd-pm-id-dir
# (`pm_id_image_set`). `pm_id_images` wins if both are supplied.
curl -s http://127.0.0.1:9931/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a portrait of <person>","pm_id_image_set":"alice","pm_style_strength":25}'

# Image with per-request SD LoRA selection (server started with --sd-lora foo=...)
curl -s http://127.0.0.1:9931/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a moonlit forest","loras":[{"name":"pixelart","scale":0.7}]}'

# List registered SD LoRA aliases (names only; paths are server-side)
curl -s http://127.0.0.1:9931/v1/images/lora-adapters

# Vector store (requires --enable-rag)
curl -s -X POST http://127.0.0.1:9931/v1/vector_stores \
  -H 'Content-Type: application/json' -d '{"name":"notes"}'
curl -s -X POST http://127.0.0.1:9931/v1/vector_stores/notes/files \
  -H 'Content-Type: application/json' -d '{"text":"..."}'
curl -s -X POST http://127.0.0.1:9931/v1/vector_stores/notes/files \
  -F file=@doc.md
curl -s -X POST http://127.0.0.1:9931/v1/vector_stores/notes/search \
  -H 'Content-Type: application/json' -d '{"query":"...","k":5}'
curl -s http://127.0.0.1:9931/v1/vector_stores
curl -s http://127.0.0.1:9931/v1/vector_stores/notes
curl -s -X POST http://127.0.0.1:9931/v1/vector_stores/notes/delete
```

### Pointing the OpenAI SDK at chimera

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:9931/v1", api_key="not-used")
```

---

## index, search — vector store / RAG

```sh
chimera index create -n notes -e bge-small.gguf       # discover dim, create
chimera index create -n notes -e bge-small.gguf --distance l2 \
                     --chunk-tokens 256 --chunk-overlap 32  # custom per-collection defaults
chimera index ingest -n notes -f path/to/doc.md       # one file
chimera index ingest -n notes -g 'docs/**/*.md'       # glob, one model load
chimera index ingest -n notes -f doc.md --chunk-tokens 384 --chunk-overlap 48  # per-call override
chimera index list                                    # collections + counts
chimera index stats  -n notes
chimera index drop   -n notes

chimera search -n notes -q "how does X work" -k 5                    # hybrid (default)
chimera search -n notes -q "how does X work" -k 5 --mode semantic    # vec0 KNN only
chimera search -n notes -q "Eiffel"            -k 5 --mode lexical   # FTS5 BM25 only
chimera search -n notes -q "Eiffel tower Paris" -k 5 --mode hybrid   # RRF fusion

# Cache per-chunk + per-query embeddings in --db so re-runs skip the model:
chimera index ingest -n notes -f doc.md --cache-embeddings
chimera search       -n notes -q "..." --cache-embeddings
```

Chunking is sentence-aware by default: text is split on sentence terminators and blank lines, then packed into `--chunk-tokens` budgets with `--chunk-overlap` tokens of context carried forward as whole-sentence tails. Oversize singleton sentences (run-ons, machine-generated text) fall back to a mid-stream token-window cut so ingestion never refuses input.

Retrieval modes:

- **`semantic`** — vec0 KNN on the embedding, using whatever distance metric the collection was created with (default cosine). Best for conceptual matches that don't share vocabulary with the corpus.

- **`lexical`** — FTS5 BM25 over the chunk text. Best for exact keyword / proper-noun lookups; skips loading the embedding model.

- **`hybrid`** *(default)* — runs both, combines by reciprocal-rank fusion (`Σ 1 / (60 + rank_i)`). Strictly improves recall over either leg on typical English prose at the cost of one extra SELECT.

Override the DB location: `--db <path>` on any subcommand, or set `$CHIMERA_DB` once. The pooling defaults to `mean`; use `--pooling cls` for BERT-style models.

---

## db — embedded SQLite management

```sh
chimera db status                                     # path + version + schema
chimera db status --db /tmp/scratch.db                # arbitrary file
```

---

## info — versions + ggml backends + CPU features

```sh
chimera info
chimera info --list-devices       # one device name per line; pipes into --device
```

Prints chimera version, the platform tag, llama / whisper / sd version + ggml view + backend registries + enumerated devices, plus sqlite + sqlite-vec versions. Useful for bug reports.

`--list-devices` is a parsing-friendly variant: just the device names ("CUDA0", "Vulkan1", "CPU", ...), one per line, suitable for piping into `--device` on `gen` / `chat` / `embed`.

---

## Exit codes

| Code  | Meaning                              |
|-------|--------------------------------------|
| 0     | Success                              |
| 1     | Runtime error                        |
| 2     | Bad input                            |
| 3     | Model-load failure                   |
| 4     | Generation / inference failure       |
| ≥ 100 | CLI11 argument parse error           |

---

## Environment

| Variable           | Effect |
|--------------------|--------|
| `CHIMERA_HISTORY`  | Where `chat` reads/writes its readline history. Defaults to `~/.chimera_chat_history`. |
| `CHIMERA_DB`       | Path to the SQLite DB used by `--persist`, `--persist-chats`, `index`, `search`, and `--cache-embeddings`. Defaults to the platform XDG path (see below). |
| `XDG_DATA_HOME`    | On Linux (and honored cross-platform when set), the DB lives at `$XDG_DATA_HOME/chimera/chimera.db`. |

---

## Privacy / data on disk

All write-to-disk features are **opt-in**. Without persistence flags chimera runs purely in memory.

| Flag                              | Writes to                            | Records                                                                                  |
|-----------------------------------|--------------------------------------|------------------------------------------------------------------------------------------|
| `chat --persist`                  | SQLite DB (chats + messages)         | Verbatim message content, reasoning spans, model path, token counts, timestamps, paths of any attached `/image` / `/audio` (bytes are not copied), `source='chat'`. Ctrl-C mid-generation saves the partial turn with `partial=1`. |
| `serve --persist-chats`           | SQLite DB (chats + messages)         | Same shape as above with `source='serve'`. One row per `/v1/chat/completions` request — the OpenAI API has no chat id, so multi-turn clients produce multiple rows sharing content. |
| `index ingest` / `serve --enable-rag` | SQLite DB (collections + documents + per-collection `vec0_*`) | Ingested text (chunked), source URIs, embedding vectors. |
| `embed --cache-embeddings`        | SQLite DB (`embedding_cache`)        | SHA-256 of input text plus its embedding vector (raw float32). |
| Linenoise input history           | `$CHIMERA_HISTORY` or `~/.chimera_chat_history` | Every line you type at the `chat` prompt across all sessions. |

Default DB path:

- macOS: `~/Library/Application Support/chimera/chimera.db`

- Linux: `$XDG_DATA_HOME/chimera/chimera.db` or `~/.local/share/chimera/chimera.db`

- Windows: `%LOCALAPPDATA%\chimera\chimera.db`

`chimera serve` never persists request headers, client IPs, API keys, or raw HTTP bodies. Nothing leaves the machine — all storage is local.

To wipe persisted chats: `sqlite3 chimera.db "DELETE FROM chats; DELETE FROM messages;"` (FTS5 triggers cascade). To wipe everything: remove `chimera.db`, `chimera.db-wal`, and `chimera.db-shm` together.

See [`serve.md`](serve.md#privacy--data-on-disk) for the full table of columns and additional notes.

---

## Building from source

```sh
make deps                          # fetch + build llama.cpp / whisper.cpp / sd.cpp / linenoise
make build                         # configure + build chimera
make rebuild                       # incremental chimera build (skips deps)
make test                          # script tests + smoke + end-to-end suite
make install PREFIX=/usr/local     # ./build/chimera -> $PREFIX/bin/
make uninstall PREFIX=/usr/local
make clean                         # remove build/
make reset                         # clean + remove fetched thirdparty sources
```

---

## hax coding agent

Runs [hax](https://github.com/shakfu/hax) against a model hosted by `chimera
serve`. hax is an external binary on `PATH` (or `HAX=<path>`), not a bundled
one. Details in [`agents/hax.md`](agents/hax.md).

```sh
make agent-hax-default                      # known-good model + GPU offload, no args
make agent-hax-default HAX_ARGS='-p "list TODOs"'
make agent-hax-default AGENT_MODEL=models/Qwen3.5-9B-Q4_K_M.gguf

make agent-hax MODEL=models/Qwen3-4B-Q8_0.gguf \
    CHIMERA_SERVE_ARGS="--gpu-layers 99 -c 32768"

scripts/agent_hax.sh models/Qwen3-4B-Q8_0.gguf -p "prompt"   # without make
```

Needs a model that can drive tool calls: 4B is the floor, 8B-9B works. A 1B
model loops until hax aborts.
