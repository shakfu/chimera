// chimera_embed.cpp — implementation of the embedding helper. See
// chimera_embed.h for the public contract.

#include "chimera_embed.h"
#include "chimera.h"   // ChimeraError, ExitCode
#include "chimera_embed_cache.h"
#include "chimera_llama.h"  // decode_seq0
#include "chimera_llama_load_mode.h"

#include "common.h"   // common_cpu_get_num_math
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>

namespace chimera_embed {

namespace {

struct LlamaModelDeleter   { void operator()(llama_model   * m) const { if (m) llama_model_free(m); } };
struct LlamaContextDeleter { void operator()(llama_context * c) const { if (c) llama_free(c);       } };
using LlamaModelPtr   = std::unique_ptr<llama_model,   LlamaModelDeleter>;
using LlamaContextPtr = std::unique_ptr<llama_context, LlamaContextDeleter>;

enum llama_pooling_type parse_pooling(const std::string & name) {
    if (name == "mean") return LLAMA_POOLING_TYPE_MEAN;
    if (name == "cls")  return LLAMA_POOLING_TYPE_CLS;
    if (name == "last") return LLAMA_POOLING_TYPE_LAST;
    if (name == "none") return LLAMA_POOLING_TYPE_NONE;
    if (name == "rank") return LLAMA_POOLING_TYPE_RANK;
    fail(ExitCode::BadInput,
         "unsupported pooling: " + name + " (use mean|cls|last|none|rank)");
}

enum llama_attention_type parse_attention(const std::string & name) {
    if (name.empty())          return LLAMA_ATTENTION_TYPE_UNSPECIFIED;
    if (name == "causal")      return LLAMA_ATTENTION_TYPE_CAUSAL;
    if (name == "non-causal")  return LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    fail(ExitCode::BadInput,
         "unsupported attention: " + name + " (use causal|non-causal)");
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text,
                                  bool add_special, bool parse_special) {
    std::vector<llama_token> tokens(text.size() + 8);
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()),
                               add_special, parse_special);
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()),
                           add_special, parse_special);
    }
    if (n < 0) fail(ExitCode::Generate, "failed to tokenize text for embedding");
    tokens.resize(static_cast<size_t>(n));
    return tokens;
}

}  // namespace

struct Embedder::Impl {
    LlamaModelPtr        model;
    LlamaContextPtr      ctx;
    enum llama_pooling_type ptype;
    bool                 rank      = false;  // effective pooling is RANK
    int                  n_embd_   = 0;      // output width: n_cls_out when rank
    int                  n_ctx_    = 0;
    int                  n_ubatch_ = 0;
    bool                 normalize = true;
    // Truncation is reported once per Embedder, not once per call: the
    // vector-store path embeds thousands of chunks through one instance,
    // and a per-chunk warning would bury the ingest output.
    bool                 warned_truncate = false;
    chimera_embed_cache::Cache * cache = nullptr;  // not owned
};

Embedder::Embedder(const Config & cfg) : impl_(std::make_unique<Impl>()) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg.gpu_layers;
    mparams.load_mode    = chimera_llama_load_mode(cfg.load_mode, cfg.use_mmap, cfg.use_mlock);
    mparams.main_gpu     = cfg.main_gpu;

    // The model_params raw pointers must stay valid until the model load
    // completes; parse into local storage that outlives mparams use.
    std::vector<float> tensor_split_local;
    std::vector<ggml_backend_dev_t> devices_local;
    if (!cfg.tensor_split.empty()) {
        for (size_t i = 0, prev = 0; ; ++i) {
            if (i == cfg.tensor_split.size() || cfg.tensor_split[i] == ',') {
                if (i > prev) {
                    try { tensor_split_local.push_back(std::stof(cfg.tensor_split.substr(prev, i - prev))); }
                    catch (...) { fail(ExitCode::BadInput, "invalid --tensor-split entry"); }
                }
                if (i == cfg.tensor_split.size()) break;
                prev = i + 1;
            }
        }
        if (!tensor_split_local.empty()) mparams.tensor_split = tensor_split_local.data();
    }
    if (!cfg.split_mode.empty()) {
        if (cfg.split_mode == "none")        mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
        else if (cfg.split_mode == "layer")  mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
        else if (cfg.split_mode == "row")    mparams.split_mode = LLAMA_SPLIT_MODE_ROW;
        else if (cfg.split_mode == "tensor") mparams.split_mode = LLAMA_SPLIT_MODE_TENSOR;
        else fail(ExitCode::BadInput, "unknown --split-mode: " + cfg.split_mode);
    }
    if (!cfg.devices.empty()) {
        for (size_t i = 0, prev = 0; ; ++i) {
            if (i == cfg.devices.size() || cfg.devices[i] == ',') {
                if (i > prev) {
                    const std::string name = cfg.devices.substr(prev, i - prev);
                    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
                    if (!dev) fail(ExitCode::BadInput, "unknown device: '" + name + "'");
                    devices_local.push_back(dev);
                }
                if (i == cfg.devices.size()) break;
                prev = i + 1;
            }
        }
        devices_local.push_back(nullptr);
        mparams.devices = devices_local.data();
    }

    impl_->model.reset(llama_model_load_from_file(cfg.model.c_str(), mparams));
    if (!impl_->model) {
        fail(ExitCode::Load, "failed to load embedding model: " + cfg.model);
    }

    const uint32_t n_train = llama_model_n_ctx_train(impl_->model.get());

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = cfg.n_ctx == 0 ? n_train : cfg.n_ctx;
    cparams.n_batch         = std::max<uint32_t>(cfg.n_batch, cparams.n_ctx);
    cparams.n_ubatch        = cfg.n_ubatch > 0 ? cfg.n_ubatch : cparams.n_batch;
    // ggml maps <= 0 to 4 threads; resolve -1 to the core count instead.
    cparams.n_threads       = cfg.threads > 0 ? cfg.threads : common_cpu_get_num_math();
    cparams.n_threads_batch = cparams.n_threads;
    cparams.embeddings      = true;
    cparams.pooling_type    = parse_pooling(cfg.pooling);
    cparams.attention_type  = parse_attention(cfg.attention);
    cparams.no_perf         = true;
    if (cfg.flash_attn) cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (cfg.rope_freq_base  > 0.0f) cparams.rope_freq_base  = cfg.rope_freq_base;
    if (cfg.rope_freq_scale > 0.0f) cparams.rope_freq_scale = cfg.rope_freq_scale;
    if (!cfg.rope_scaling.empty()) {
        if (cfg.rope_scaling == "none")          cparams.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_NONE;
        else if (cfg.rope_scaling == "linear")   cparams.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
        else if (cfg.rope_scaling == "yarn")     cparams.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN;
        else if (cfg.rope_scaling == "longrope") cparams.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LONGROPE;
        else fail(ExitCode::BadInput, "unknown --rope-scaling: " + cfg.rope_scaling);
    }
    if (cfg.yarn_orig_ctx > 0)   cparams.yarn_orig_ctx    = cfg.yarn_orig_ctx;
    cparams.yarn_ext_factor  = cfg.yarn_ext_factor;
    cparams.yarn_attn_factor = cfg.yarn_attn_factor;
    cparams.yarn_beta_fast   = cfg.yarn_beta_fast;
    cparams.yarn_beta_slow   = cfg.yarn_beta_slow;

    impl_->ctx.reset(llama_init_from_model(impl_->model.get(), cparams));
    if (!impl_->ctx) {
        fail(ExitCode::Load, "failed to create llama context for embedding");
    }
    impl_->ptype     = cparams.pooling_type;
    // Effective type: UNSPECIFIED resolves to the GGUF's own default, which
    // is RANK for reranker models. RANK yields n_cls_out scores per
    // sequence, not n_embd floats.
    impl_->rank      = llama_pooling_type(impl_->ctx.get()) == LLAMA_POOLING_TYPE_RANK;
    impl_->n_embd_   = impl_->rank
        ? static_cast<int>(llama_model_n_cls_out(impl_->model.get()))
        : llama_model_n_embd(impl_->model.get());
    if (impl_->n_embd_ <= 0) {
        fail(ExitCode::Load, "embedding model reports a zero-width output: " + cfg.model);
    }
    impl_->n_ctx_    = static_cast<int>(cparams.n_ctx);
    impl_->n_ubatch_ = static_cast<int>(cparams.n_ubatch);
    impl_->normalize = cfg.normalize;
}

Embedder::Embedder(Embedder &&) noexcept = default;
Embedder & Embedder::operator=(Embedder &&) noexcept = default;
Embedder::~Embedder() = default;

int pooling_from_name(const std::string & name) { return parse_pooling(name); }

int Embedder::n_embd() const { return impl_->n_embd_; }
int Embedder::n_ctx () const { return impl_->n_ctx_;  }

std::vector<int> Embedder::tokenize(const std::string & text,
                                    bool add_special, bool parse_special) const {
    const llama_vocab * vocab = llama_model_get_vocab(impl_->model.get());
    auto toks = ::chimera_embed::tokenize(vocab, text, add_special, parse_special);
    return std::vector<int>(toks.begin(), toks.end());
}

std::string Embedder::detokenize(const std::vector<int> & tokens) const {
    if (tokens.empty()) return {};
    const llama_vocab * vocab = llama_model_get_vocab(impl_->model.get());

    // Two-call pattern: ask once for the required length, allocate,
    // then materialize. The negative return is the buffer size needed.
    std::string out(tokens.size() * 4 + 32, '\0');
    while (true) {
        const int32_t n = llama_detokenize(
            vocab, tokens.data(), static_cast<int32_t>(tokens.size()),
            out.data(), static_cast<int32_t>(out.size()),
            /*remove_special=*/true, /*unparse_special=*/false);
        if (n >= 0) {
            out.resize(static_cast<size_t>(n));
            return out;
        }
        // n is the negative of the required buffer length.
        out.resize(static_cast<size_t>(-n));
    }
}

void Embedder::set_cache(chimera_embed_cache::Cache * cache) {
    impl_->cache = cache;
}

std::vector<float> Embedder::embed(const std::string & text) {
    if (text.empty()) return {};

    if (impl_->cache) {
        std::vector<float> hit;
        if (impl_->cache->lookup(text, impl_->n_embd_, hit)) {
            return hit;
        }
    }

    const llama_vocab * vocab = llama_model_get_vocab(impl_->model.get());
    // Disambiguate from the public Embedder::tokenize member (3 args).
    auto tokens = ::chimera_embed::tokenize(
        vocab, text, /*add_special=*/true, /*parse_special=*/true);
    if (tokens.empty()) {
        fail(ExitCode::BadInput, "input tokenized to zero tokens");
    }

    // An embedding pass decodes the whole input as one batch, and
    // llama_context asserts `n_ubatch >= n_tokens` for the encoder — an
    // abort() inside llama.cpp, not a return code, so an over-long input
    // has to be clamped here or it takes the process down. Same policy as
    // the two guards in chimera_serve.cpp: clamp rather than fail.
    //
    // The limit is the smaller of the two bounds. They are equal by
    // default (n_ubatch follows n_batch, which is raised to n_ctx in the
    // constructor), but an explicit --ubatch-size can lower one without
    // the other.
    //
    // This fires on any input past the model's context, and reliably on
    // ingest: the chunkers budget `chunk_tokens` content tokens against
    // n_ctx(), then `add_special` above adds the model's BOS/[CLS] and
    // separator on top, so a full-width chunk arrives n_special tokens
    // over the line. Re-seat that trailing separator after the resize --
    // `cls` and `last` pooling both read the ends of the sequence, and
    // dropping it would change what those two pool over.
    const size_t limit =
        static_cast<size_t>(std::max(1, std::min(impl_->n_ctx_, impl_->n_ubatch_)));
    if (tokens.size() > limit) {
        const llama_token tail = tokens.back();
        const size_t      had  = tokens.size();
        tokens.resize(limit);
        if (llama_vocab_is_control(vocab, tail)) {
            tokens.back() = tail;
        }
        if (!impl_->warned_truncate) {
            impl_->warned_truncate = true;
            std::fprintf(stderr,
                         "chimera: warning: embedding input truncated to %zu tokens "
                         "(had %zu); further truncations are not reported\n",
                         limit, had);
        }
    }

    // Each call processes a single sequence; clear any leftover KV from
    // the previous call so the new tokens get a fresh sequence id.
    llama_memory_seq_rm(llama_get_memory(impl_->ctx.get()), 0, 0, -1);

    // Embedding contexts output every token; marking them avoids upstream's
    // override warning.
    if (decode_seq0(impl_->ctx.get(), tokens.data(),
                    static_cast<int32_t>(tokens.size()), /*output_all=*/true) != 0) {
        fail(ExitCode::Generate, "failed to decode input for embedding");
    }

    const float * emb = nullptr;
    if (impl_->ptype == LLAMA_POOLING_TYPE_NONE) {
        emb = llama_get_embeddings(impl_->ctx.get());
    } else {
        emb = llama_get_embeddings_seq(impl_->ctx.get(), 0);
        if (emb == nullptr) {
            emb = llama_get_embeddings_ith(
                impl_->ctx.get(), static_cast<int32_t>(tokens.size()) - 1);
        }
    }
    if (emb == nullptr) {
        fail(ExitCode::Generate, "no embeddings produced (model may not support pooling)");
    }

    std::vector<float> vec(emb, emb + impl_->n_embd_);
    // Rank scores are not a direction; L2-normalizing one score maps it to +-1.
    if (impl_->normalize && !impl_->rank) {
        double norm_sq = 0.0;
        for (float v : vec) norm_sq += static_cast<double>(v) * v;
        const float norm = static_cast<float>(std::sqrt(norm_sq));
        if (norm > 0.0f) {
            for (float & v : vec) v /= norm;
        }
    }
    if (impl_->cache) {
        // Cache the final (normalized, if enabled) vector — that's what
        // future callers will receive on hit, so we want bit-identical
        // round-trips.
        impl_->cache->put(text, vec);
    }
    return vec;
}

std::vector<TokenChunk> chunk_by_tokens(const std::string & text,
                                        const Embedder &    embedder,
                                        int                 chunk_tokens,
                                        int                 overlap_tokens) {
    std::vector<TokenChunk> out;
    if (text.empty() || chunk_tokens <= 0) return out;
    if (overlap_tokens < 0 || overlap_tokens >= chunk_tokens) {
        fail(ExitCode::BadInput,
             "chunk overlap must be in [0, chunk_tokens) (got " +
             std::to_string(overlap_tokens) + " vs chunk_tokens=" +
             std::to_string(chunk_tokens) + ")");
    }

    // Clamp to what the embedding context can actually decode. Setting
    // chunk_tokens > n_ctx would silently truncate at embed time, so
    // refuse it here with a clear message.
    const int max_tokens = embedder.n_ctx();
    if (max_tokens > 0 && chunk_tokens > max_tokens) {
        chunk_tokens = max_tokens;
        if (overlap_tokens >= chunk_tokens) {
            overlap_tokens = chunk_tokens / 8;  // 12.5% overlap as a sane fallback
        }
    }

    // Tokenize the whole source once. add_special=false because we slice
    // mid-token-stream; BOS/EOS are model-dependent and the embed()
    // method re-adds them as needed when it tokenizes the chunk text
    // again. parse_special=false treats every byte as content.
    auto tokens = embedder.tokenize(text, /*add_special=*/false,
                                          /*parse_special=*/false);
    if (tokens.empty()) return out;

    const int n_total = static_cast<int>(tokens.size());
    const int step    = chunk_tokens - overlap_tokens;
    int idx           = 0;
    for (int start = 0; start < n_total; start += step) {
        const int end = std::min(start + chunk_tokens, n_total);
        std::vector<int> slice(tokens.begin() + start, tokens.begin() + end);

        std::string chunk_text = embedder.detokenize(slice);
        // Trim leading/trailing whitespace so KNN highlights don't show
        // ragged edges from a mid-token cut.
        auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
        chunk_text.erase(chunk_text.begin(),
                         std::find_if(chunk_text.begin(), chunk_text.end(), not_space));
        chunk_text.erase(std::find_if(chunk_text.rbegin(), chunk_text.rend(), not_space).base(),
                         chunk_text.end());
        if (!chunk_text.empty()) {
            out.push_back({std::move(chunk_text), idx++, end - start});
        }
        if (end >= n_total) break;
    }
    return out;
}

namespace {

// Split `text` into sentence-like spans. A boundary is one of:
//   - sentence-terminator punctuation (. ? !) optionally followed by
//     closing quotes/parens and *required* trailing whitespace
//   - blank line (two or more consecutive newlines)
//   - end-of-input
//
// The returned spans include the terminator and trailing whitespace so
// concatenating them reproduces the original text byte-for-byte. Empty
// spans are dropped (so two consecutive blank lines don't produce
// empties).
//
// This is intentionally a hand-rolled scanner, not a proper sentence
// segmenter (no Punkt-style abbreviation handling). It misclassifies
// "e.g." and decimal numbers as boundaries, which the chunker tolerates
// because oversize chunks fall back to the token-window splitter and
// undersize chunks just pack more sentences together.
std::vector<std::string_view> split_sentences(std::string_view text) {
    std::vector<std::string_view> out;
    if (text.empty()) return out;

    auto is_terminator = [](char c) {
        return c == '.' || c == '?' || c == '!';
    };
    auto is_closer = [](char c) {
        // Closing punctuation that follows a terminator: ")", "]", quotes.
        return c == ')' || c == ']' || c == '"' || c == '\'';
    };

    size_t start = 0;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const char c = text[i];

        // Paragraph break: two or more newlines in a row.
        if (c == '\n') {
            size_t j = i;
            while (j < n && text[j] == '\n') ++j;
            if (j - i >= 2) {
                // Emit the run including the trailing newlines so the
                // next chunk starts after the blank line.
                if (j > start) {
                    out.push_back(text.substr(start, j - start));
                }
                start = j;
                i = j;
                continue;
            }
            i = j;
            continue;
        }

        if (is_terminator(c)) {
            size_t j = i + 1;
            // Repeated terminators ("..." / "?!"): consume them.
            while (j < n && is_terminator(text[j])) ++j;
            // Optional closers.
            while (j < n && is_closer(text[j])) ++j;
            // Require trailing whitespace (or EOF) to count as a real
            // boundary; otherwise we're inside "e.g." or "3.14".
            if (j >= n || std::isspace(static_cast<unsigned char>(text[j]))) {
                // Eat the trailing whitespace so the next sentence
                // doesn't start with " " or "\n".
                while (j < n && std::isspace(static_cast<unsigned char>(text[j]))
                              && text[j] != '\n') {
                    ++j;
                }
                // Single newlines stay with the current sentence; blank
                // lines are handled by the loop above.
                if (j < n && text[j] == '\n' &&
                    (j + 1 >= n || text[j + 1] != '\n')) {
                    ++j;
                }
                if (j > start) {
                    out.push_back(text.substr(start, j - start));
                }
                start = j;
                i = j;
                continue;
            }
            i = j;
            continue;
        }
        ++i;
    }
    if (start < n) {
        out.push_back(text.substr(start, n - start));
    }
    return out;
}

}  // namespace

std::vector<TokenChunk> chunk_by_sentences(const std::string & text,
                                           const Embedder &    embedder,
                                           int                 chunk_tokens,
                                           int                 overlap_tokens) {
    std::vector<TokenChunk> out;
    if (text.empty() || chunk_tokens <= 0) return out;
    if (overlap_tokens < 0 || overlap_tokens >= chunk_tokens) {
        fail(ExitCode::BadInput,
             "chunk overlap must be in [0, chunk_tokens) (got " +
             std::to_string(overlap_tokens) + " vs chunk_tokens=" +
             std::to_string(chunk_tokens) + ")");
    }

    const int max_tokens = embedder.n_ctx();
    if (max_tokens > 0 && chunk_tokens > max_tokens) {
        chunk_tokens = max_tokens;
        if (overlap_tokens >= chunk_tokens) {
            overlap_tokens = chunk_tokens / 8;
        }
    }

    const auto sentences = split_sentences(text);
    if (sentences.empty()) return out;

    // Pre-tokenize each sentence so the pack loop only deals with counts.
    struct Sent { std::string text; int n_tokens; };
    std::vector<Sent> sents;
    sents.reserve(sentences.size());
    for (const auto & sv : sentences) {
        std::string s(sv);
        const int n = static_cast<int>(
            embedder.tokenize(s, /*add_special=*/false,
                                  /*parse_special=*/false).size());
        sents.push_back({std::move(s), n});
    }

    auto emit = [&](std::string chunk_text, int token_count) {
        auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
        chunk_text.erase(chunk_text.begin(),
                         std::find_if(chunk_text.begin(), chunk_text.end(), not_space));
        chunk_text.erase(std::find_if(chunk_text.rbegin(), chunk_text.rend(), not_space).base(),
                         chunk_text.end());
        if (chunk_text.empty()) return;
        out.push_back({std::move(chunk_text), static_cast<int>(out.size()), token_count});
    };

    size_t i = 0;
    while (i < sents.size()) {
        // Oversize singleton: fall back to the token-window splitter for
        // this run-on sentence, then continue with the next sentence.
        if (sents[i].n_tokens > chunk_tokens) {
            auto sub = chunk_by_tokens(sents[i].text, embedder,
                                       chunk_tokens, overlap_tokens);
            for (auto & c : sub) {
                emit(std::move(c.text), c.token_count);
            }
            ++i;
            continue;
        }

        // Greedy pack: accumulate sentences while they fit.
        std::string buf;
        int buf_tokens = 0;
        size_t first = i;
        while (i < sents.size() &&
               buf_tokens + sents[i].n_tokens <= chunk_tokens) {
            buf += sents[i].text;
            buf_tokens += sents[i].n_tokens;
            ++i;
        }
        if (buf.empty()) {
            // Defensive: shouldn't happen given the oversize check above.
            ++i;
            continue;
        }
        emit(std::move(buf), buf_tokens);

        // Compute overlap: walk back from the just-packed range to find
        // the smallest tail whose token count is >= overlap_tokens, then
        // restart the next pack from that sentence. Skip overlap when
        // we've already consumed every sentence.
        if (i >= sents.size() || overlap_tokens == 0) continue;
        int tail_tokens = 0;
        size_t back = i;
        while (back > first && tail_tokens < overlap_tokens) {
            --back;
            tail_tokens += sents[back].n_tokens;
        }
        // Forward progress is the invariant: the next pack must start
        // strictly after the one we just emitted began. `back == first`
        // would restart the identical pack -- and when only one sentence
        // fit (the next one pushes the window over `chunk_tokens`) the
        // walk-back always lands on `first`, so without this guard the
        // same singleton is emitted forever. Two 6-token sentences with
        // chunk_tokens=10 and any positive overlap is the minimal case.
        // Dropping the overlap for that chunk is the right trade: the
        // window is simply too small to carry one.
        if (back <= first || back >= i) continue;
        i = back;
    }
    return out;
}

}  // namespace chimera_embed
