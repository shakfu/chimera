#pragma once

// Library-side llama.cpp glue. Hosts the model-loading, context-creation,
// sampler, grammar, LoRA, and generation helpers that used to live in the
// CLI translation unit (src/chimera_cli/chimera.cpp). Moving them here is
// what lets `command_prompt`, `command_embed`, and `command_tokenize` ship
// inside libchimera.a (and what the optional OOP layer in chimera.hpp wraps
// on top of). CLI shell code (`command_chat`, REPL, color, spinner) still
// lives in src/chimera_cli/ and calls back into these helpers.

#include "chimera.h"

#include "chat.h"
#include "common.h"
#include "llama.h"
#include "mtmd.h"
#include "sampling.h"

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

// --- smart-pointer wrappers --------------------------------------------------

struct LlamaModelDeleter {
    void operator()(llama_model * model) const;
};

struct LlamaContextDeleter {
    void operator()(llama_context * ctx) const;
};

using LlamaModelPtr   = std::unique_ptr<llama_model,   LlamaModelDeleter>;
using LlamaContextPtr = std::unique_ptr<llama_context, LlamaContextDeleter>;

// mtmd handles — exposed because `command_chat` (in chimera_cli/) keeps
// these alive across turns when an mmproj is loaded.
struct MtmdContextDeleter {
    void operator()(mtmd_context * c) const;
};
struct MtmdBitmapDeleter {
    void operator()(mtmd_bitmap * b) const;
};
struct MtmdInputChunksDeleter {
    void operator()(mtmd_input_chunks * c) const;
};
// Opaque video-decode context (mtmd-helper.h). When a media file decodes as
// video, mtmd_helper_bitmap_init_from_file() returns a lazy bitmap whose frame
// callback reads from this context, so it must outlive mtmd_tokenize(). Forward-
// declared here to keep mtmd-helper.h out of this header (matches mtmd_context).
struct mtmd_helper_video;
struct MtmdVideoDeleter {
    void operator()(mtmd_helper_video * v) const;
};
using MtmdContextPtr     = std::unique_ptr<mtmd_context, MtmdContextDeleter>;
using MtmdBitmapPtr      = std::unique_ptr<mtmd_bitmap, MtmdBitmapDeleter>;
using MtmdInputChunksPtr = std::unique_ptr<mtmd_input_chunks, MtmdInputChunksDeleter>;
using MtmdVideoPtr       = std::unique_ptr<mtmd_helper_video, MtmdVideoDeleter>;

// --- video input ------------------------------------------------------------

// A lazily-decoded video as an mtmd bitmap plus its backing decode context.
// The bitmap's frame callback reads from `video` during mtmd_tokenize(), so
// `video` must outlive that call. On failure both are null.
struct ChimeraVideoBitmap {
    mtmd_bitmap *       bitmap = nullptr;
    mtmd_helper_video * video  = nullptr;
};

// Build a lazy video bitmap honoring custom decode params, replicating the
// frame-pump callback that mtmd_helper_bitmap_init_from_file() uses internally
// (which hardcodes default params and so cannot honor --video-fps etc.).
//   fps_target:   <=0 uses the video's native fps; otherwise resample to this.
//   timestamp_ms: interval for timestamp text chunks; 0 disables them.
//   ffmpeg_dir:   directory holding ffmpeg/ffprobe; empty searches PATH.
// Caller owns the result: wrap .bitmap in MtmdBitmapPtr and .video in
// MtmdVideoPtr. Requires mtmd_helper_get_capabilities(model, mctx).video.
ChimeraVideoBitmap load_video_lazy_bitmap(
    mtmd_context * mctx, const std::string & path,
    float fps_target, int64_t timestamp_ms, const std::string & ffmpeg_dir);

// --- file I/O ---------------------------------------------------------------

std::string read_file(const std::string & path);

// Resolve a prompt from either --prompt or --prompt-file. Exactly one must
// be supplied; both empty is a usage error. "-" reads stdin.
std::string resolve_prompt(const std::string & prompt, const std::string & prompt_file);

// --- tokenization -----------------------------------------------------------

std::vector<llama_token> tokenize(const llama_vocab * vocab,
                                  const std::string & text,
                                  bool                add_special,
                                  bool                parse_special);

std::string token_to_piece(const llama_vocab * vocab, llama_token token);

// Tokenize a rendered chat prompt with add_special=false. Special-token text
// in user-input parts stays literal; template parts parse specials. Prompts
// with no such text tokenize as one string, matching pre-0.7.0 output.
std::vector<llama_token> tokenize_chat_prompt(const llama_vocab *        vocab,
                                              const common_chat_prompt & prompt);

// mtmd_tokenize() with the same rule. Media markers map to `bitmaps` in
// order. Returns mtmd_tokenize()'s codes.
int32_t mtmd_tokenize_chat_prompt(mtmd_context *              mctx,
                                  const llama_vocab *         vocab,
                                  mtmd_input_chunks *         output,
                                  const common_chat_prompt &  prompt,
                                  const mtmd_bitmap * const * bitmaps,
                                  size_t                      n_bitmaps,
                                  bool                        add_special);

// --- model + context loaders ------------------------------------------------

LlamaModelPtr   load_llama_model(const LlamaCommonOptions & opts);
LlamaContextPtr new_llama_context(llama_model *              model,
                                  const LlamaCommonOptions & opts,
                                  size_t                     min_prompt_tokens);

// --- LoRA, decoding, sampling -----------------------------------------------

struct LoraAdapters {
    std::vector<llama_adapter_lora_ptr> adapters;
};

LoraAdapters load_loras(llama_model *                    model,
                        llama_context *                  ctx,
                        const std::vector<std::string> & specs);

void decode_tokens(llama_context *                ctx,
                   const std::vector<llama_token> & tokens,
                   int32_t                          n_batch);

// Decode n tokens (n <= llama_n_batch(ctx)) on sequence 0, continuing after
// its last cached position. Outputs the last token, or every token with
// output_all. Returns llama_process()'s code, or -1 if the batch is full.
int32_t decode_seq0(llama_context *     ctx,
                    const llama_token * tokens,
                    int32_t             n,
                    bool                output_all = false);

// Sentinels match upstream defaults so unset means "leave the chain alone".
struct ReasoningBudgetParams {
    const llama_vocab * vocab = nullptr;
    std::string         thinking_start_tag;
    // A template may advertise several end tags; the first also forms the
    // forced sequence. Mirrors common_chat_params::thinking_end_tags.
    std::vector<std::string> thinking_end_tags;
    int                 budget = -1;
    std::string         budget_message;
    // Arm the on-demand reasoning-budget sampler even when budget < 0, so
    // common_sampler_reasoning_budget_force() can end thinking at runtime
    // (the chat loop fires this on Ctrl-C while the model is still in its
    // <think> block). Maps to common_params_sampling::reasoning_control.
    bool                control = false;
};

common_sampler_ptr make_sampler(const llama_model *           model,
                                const LlamaCommonOptions &    opts,
                                const ReasoningBudgetParams & rbp = {});

// --- chat-history helper ----------------------------------------------------

common_chat_msg make_chat_msg(const std::string & role, const std::string & content);

// --- generation -------------------------------------------------------------

// Streaming hook for the generation loop. Invoked once per sampled token
// with the detokenized piece (UTF-8). An empty / default-constructed
// callback means "no streaming" - the loop still runs and the full
// generated text is returned, but no per-token side effect fires.
// Callers that want stdout streaming pass a lambda that writes to cout;
// callers that want to feed a UI / pipe / logger pass their own sink.
// Trailing newlines / flushing / buffering are the caller's choice.
using TokenCallback = std::function<void(std::string_view)>;

// Token counts and wall-clock seconds of one generation (`gen --stats`).
// Prompt time covers the prompt decode, plus media encoding on the mtmd path;
// generation time covers the sample loop, sampling included.
struct GenStats {
    size_t prompt_tokens      = 0;
    size_t generated_tokens   = 0;
    double prompt_seconds     = 0.0;
    double generation_seconds = 0.0;
};

// Sample up to n_predict tokens from a context that already has the prompt
// decoded into its KV cache. Invokes `on_token` per sampled token when set.
// Optional out_tokens receives the generated token ids in order. Exposed
// so the OOP layer's persistent-context generate() can drive its own
// prompt-decode + sample cycle without calling run_generation (which
// builds and destroys a fresh ctx every call).
std::string sample_loop(llama_context *            ctx,
                        common_sampler *           sampler,
                        const llama_vocab *        vocab,
                        int                        n_predict,
                        const TokenCallback &      on_token = {},
                        std::vector<llama_token> * out_tokens = nullptr);

std::string run_generation(llama_model *              model,
                           const LlamaCommonOptions & opts,
                           const std::string &        prompt,
                           bool                       add_special,
                           const TokenCallback &      on_token = {},
                           GenStats *                 stats = nullptr);

std::string run_generation_mtmd(llama_model *              model,
                                const LlamaCommonOptions & opts,
                                const std::string &        user_prompt,
                                const TokenCallback &      on_token = {},
                                GenStats *                 stats = nullptr);
