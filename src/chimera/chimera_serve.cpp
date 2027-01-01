// chimera_serve.cpp — OpenAI-compatible HTTP server.
//
// This subcommand links llama.cpp's `server-context` STATIC library (the
// engine behind llama-server: slot scheduler, chat-template handling, mtmd
// integration, streaming SSE, tool-call parsing) and exposes a curated
// subset of its routes. The HTTP frontend is `server_http_context` from
// llama-server's `server-http.{cpp,h}`, which wraps the vendored cpp-httplib.
//
// ----------------------------------------------------------------------------
// Currently exposed routes
// ----------------------------------------------------------------------------
// LLM (text):
//   GET  /health, /v1/health            liveness probe
//   GET  /models, /v1/models            list loaded model + aliases
//   GET  /metrics                       Prometheus-style telemetry
//   GET  /props                         read server props (template kwargs, ...)
//   POST /chat/completions
//        + /v1/chat/completions         OpenAI Chat Completions (streaming + non-streaming SSE)
//   POST /v1/completions                OpenAI legacy text Completions
//   POST /completion, /completions      llama.cpp native completion shape
//   POST /v1/embeddings                 OpenAI Embeddings (only when --embeddings)
//   POST /embedding, /embeddings        llama.cpp native embeddings shape
//   POST /v1/messages                   Anthropic Messages API compat
//   POST /v1/messages/count_tokens      Anthropic token counting
//   POST [/v1]/chat/completions/input_tokens
//        + [/v1]/responses/input_tokens OpenAI-shape token counting
//   GET, POST /tools, /cors-proxy       403, as upstream without its enabling flags
//   GET, POST /storage/settings         403; the web UI keeps settings in the browser
//   GET, DELETE /v1/stream
//        + POST /v1/streams/lookup      resumable SSE: replay, cancel, and find a
//                                       stream started with X-Conversation-Id
//   POST /infill                        fill-in-the-middle for code models
//   POST /tokenize, /detokenize         vocab helpers
//   POST /apply-template                render the chat template against messages
//   POST /responses, /v1/responses      OpenAI Responses API (server-context's
//                                       built-in handler). Stateful within a
//                                       single chimera serve invocation; state
//                                       is held in-process and lost on restart.
//   GET  /slots                         per-slot status (id, state, prompt, ...)
//   POST /slots/:id_slot                save / restore / erase KV-cache snapshots
//                                       (write actions require --slot-save-path)
//   GET  /lora-adapters                 list LoRAs loaded via --lora
//   POST /lora-adapters                 hot-swap which LoRAs are active and
//                                       at what scale, without a model reload
//
// Chat history (only when --persist-chats):
//   GET  /v1/chats                      list persisted chats, sorted by
//                                       updated_at desc; ?limit=N (default 50)
//   GET  /v1/chats/:id                  chat metadata + ordered messages[]
//   GET  /v1/chats/search?q=...         FTS5 search over message content,
//                                       with [word]-highlighted snippets;
//                                       ?limit=N (default 20)
//
// Audio (only when --enable-audio):
//   POST [/v1]/audio/transcriptions     transcribe in source language (whisper.cpp)
//   POST /v1/audio/translations         translate to English regardless of input
//                                       language (whisper's built-in translate mode)
//                                       — both currently WAV-only; see handler comment
//
// Image (only when --enable-image):
//   POST /v1/images/generations         txt2img (stable-diffusion.cpp)
//   POST /v1/images/edits               img2img + optional mask
//   POST /v1/images/variations          img2img with no prompt
//
// Dedicated embedding model (only when --enable-embeddings):
//   POST /v1/embeddings                 (routes here instead of the main LLM's
//                                       embedding handler when this flag is set)
//
// Cross-encoder reranker (only when --reranking):
//   POST [/v1]/rerank, [/v1]/reranking  documents reranked against a query;
//                                       request shape:
//                                       {"model": "...", "query": "...",
//                                        "documents": ["..."], "top_n": N}
//
// Vector store / RAG (only when --enable-rag):
//   GET  /v1/vector_stores              list collections
//   POST /v1/vector_stores              create a collection
//   GET  /v1/vector_stores/:name        collection stats
//   POST /v1/vector_stores/:name/delete drop a collection (POST not DELETE
//                                       because server-http only wraps
//                                       GET/POST; OpenAI SDK clients
//                                       sending DELETE will need to be
//                                       configured to use the POST path)
//   POST /v1/vector_stores/:name/files  ingest text via multipart upload
//                                       or JSON {"text": "..."} body
//   POST /v1/vector_stores/:name/search KNN search; body {"query": "...", "k": N}
//
// ----------------------------------------------------------------------------
// llama-server parity vs chimera-owned surface
// ----------------------------------------------------------------------------
// On the next llama.cpp bump, the question "which of these routes might
// silently change shape" has different answers depending on who owns the
// handler. Three buckets, ordered by upstream-drift risk:
//
// (A) UPSTREAM-OWNED — handler bound from `server_routes` (a typed lambda
//     field on libserver-context). `chimera_pin_check.cpp` static_asserts
//     each handler_t field so a type change fails to compile here.
//     Response JSON shape is whatever upstream emits; chimera does NOT
//     own it. A llama.cpp bump can change a field name / add a key / drop
//     a key without breaking the pin-check. These are the routes where
//     `make test-golden` matters.
//
//       GET  /health, /v1/health                 server_routes.get_health
//       GET  /models, /v1/models                 server_routes.get_models
//       GET  /metrics                            server_routes.get_metrics
//       GET  /props                              server_routes.get_props
//       POST /chat/completions
//            + /v1/chat/completions              server_routes.post_chat_completions
//                                                (wrapped by chimera's persistence
//                                                shim when --persist-chats — see
//                                                make_persisting_chat_handler)
//       POST /v1/chat/completions/control        server_routes.post_control
//                                                (realtime reasoning_end; requires the
//                                                originating request to set
//                                                "reasoning_control": true)
//       POST /v1/completions                     server_routes.post_completions_oai
//       POST /completion, /completions           server_routes.post_completions
//       POST /v1/embeddings                      server_routes.post_embeddings_oai
//       POST /embedding, /embeddings             server_routes.post_embeddings
//                                                (or the dedicated emb_ctx variant
//                                                when --enable-embeddings is set)
//       POST /v1/messages                        server_routes.post_anthropic_messages
//       POST /v1/messages/count_tokens           server_routes.post_anthropic_count_tokens
//       POST [/v1]/responses                     server_routes.post_responses_oai
//       POST [/v1]/chat/completions/input_tokens server_routes.post_chat_completions_tok
//       POST [/v1]/responses/input_tokens        server_routes.post_responses_tok_oai
//       GET  /v1/stream, DELETE /v1/stream       server_stream_make_{get,delete}_handler
//       POST /v1/streams/lookup                  server_stream_make_lookup_handler
//                                                (resumable SSE, opt in via X-Conversation-Id)
//       POST /infill                             server_routes.post_infill
//       POST /tokenize, /detokenize              server_routes.post_{tokenize,detokenize}
//       POST /apply-template                     server_routes.post_apply_template
//       POST /v1/systemone                       server_routes.post_systemone
//       POST /tts                                server_routes.post_tts
//       POST [/v1]/audio/speech                  server_routes.post_speech_oai
//       POST [/v1]/rerank, [/v1]/reranking       rrk_ctx->routes->post_rerank
//       GET  /slots                              server_routes.get_slots
//       POST /slots/:id_slot                     server_routes.post_slots
//       GET  /lora-adapters                      server_routes.get_lora_adapters
//       POST /lora-adapters                      server_routes.post_lora_adapters
//
//     The `--public-path <dir>` CLI flag is also upstream-parity: it
//     drives `common_params.public_path`, which upstream's
//     `server_http_context::init` already handles via
//     cpp-httplib's `set_mount_point`. No chimera-side route binding.
//
// (B) CHIMERA-OWNED HANDLER, EXTERNAL-PROTOCOL SHAPE — chimera wrote the
//     handler, but the request/response JSON is defined by an external
//     spec (OpenAI's Audio / Images / Vector Stores). Upstream llama.cpp
//     either doesn't implement the protocol or implements it through a
//     different pipeline that chimera doesn't want. A llama.cpp bump
//     cannot change these shapes; OpenAI changing their spec can. Drift
//     surface = the external spec, not the vendored library.
//
//       POST [/v1]/audio/transcriptions          chimera_whisper, via
//       POST /v1/audio/translations              make_audio_transcribe_handler
//                                                (upstream routes audio through
//                                                mtmd's audio mmproj — different
//                                                pipeline, intentionally unused)
//       POST /v1/images/generations              chimera_sd, via
//       POST /v1/images/edits                    make_image_{generations,edits,
//       POST /v1/images/variations               variations}_handler
//                                                (no upstream equivalent — llama.cpp
//                                                has no SD)
//       GET  /v1/vector_stores                   chimera_vector_store, via
//       POST /v1/vector_stores                   make_vs_{list,create,get,delete,
//       GET  /v1/vector_stores/:name             ingest,search}_handler
//       POST /v1/vector_stores/:name/{delete,    (OpenAI Vector Stores API shape;
//            files,search}                       no upstream equivalent — llama.cpp
//                                                has no RAG)
//
// (C) CHIMERA-OWNED, CHIMERA-ONLY SHAPE — no external spec at all. Both
//     the route paths and the response shapes are chimera's invention.
//     Stable until *we* change them. The `object: "chimera.<thing>"`
//     namespace prefix is the marker.
//
//       GET  /v1/chats                           make_chats_list_handler
//       GET  /v1/chats/:id                       make_chats_get_handler
//       GET  /v1/chats/search?q=...              make_chats_search_handler
//
//     (Backed by chimera's SQLite chats + messages + messages_fts tables.
//     Upstream llama-server has no persistence at all — its `/v1/responses`
//     state lives in-process and is lost on restart. There is no equivalent
//     `/v1/chats*` surface upstream.)
//
// `X-Chimera-Chat-Id` (request + response header on /v1/chat/completions
// for multi-turn persistence consolidation) is similarly chimera-only;
// no upstream equivalent.
//
// ----------------------------------------------------------------------------
// Scope — what is DELIBERATELY NOT exposed
// ----------------------------------------------------------------------------
// Routes that exist on `server_routes` but are not bound here. Every one is a
// few lines of `ctx_http.post(...)` away if/when we decide to surface it; the
// list is explicit so the omission is a design choice, not an oversight.
//
//   POST /v1/audio/transcriptions       server_routes' built-in handler is NOT
//                                       bound. We expose this path ourselves
//                                       via whisper.cpp when --enable-audio
//                                       is passed. The upstream handler routes
//                                       audio through mtmd's audio mmproj —
//                                       a fundamentally different pipeline
//                                       (LLM-with-audio-tokens vs dedicated ASR).
//   POST /props                         mutating server props at runtime
//                                       conflicts with chimera serve's
//                                       "CLI is the config" stance. Read
//                                       (GET /props) is bound; write is not.
//
// Server-mode features not wired up:
//
//   - Router/multi-model mode (`is_router_server` branch in llama-server's
//     server.cpp). Single-model only here.
//   - Built-in tool plugins (`--tools`). EXPERIMENTAL upstream.
//   - MCP CORS proxy (`--webui-mcp-proxy`). EXPERIMENTAL upstream.
//     Both paths answer 403, matching upstream with the flags unset.
//   - GCP / Vertex AI compat (`ctx_http.register_gcp_compat()`).
//   - Web chat UI (the upstream SvelteKit/PWA dist tree). Experimental:
//     opt in at configure time with `-DCHIMERA_WEBUI_EMBED=ON` to bake
//     upstream's prebuilt bundle (~8 MB) into the chimera binary via the
//     generated ui.cpp (see src/chimera/CMakeLists.txt). When enabled,
//     GET / serves index.html and every embedded asset is served at its
//     relative path (e.g. /_app/immutable/bundle.HASH.js) via upstream's
//     dynamic llama_ui_get_assets() route binding in server-http.cpp,
//     gated by the generated LLAMA_UI_HAS_ASSETS define + params.ui
//     (chimera defaults the latter true; pass `--no-webui` to disable).
//   - Child-server / parent-process sleeping notification.
//   - SSL / TLS (no `--ssl-cert-file` / `--ssl-key-file`). Run behind a
//     reverse proxy for HTTPS.
//
// File organization. The per-modality handlers (audio / images / RAG /
// chat persistence / chat history read) live in sibling TUs to keep
// each file short:
//
//   chimera_serve_audio.cpp        — make_audio_transcribe_handler
//   chimera_serve_images.cpp       — make_image_{generations,edits,variations}_handler,
//                            plus the coerce_* JSON helpers (also linked
//                            from chimera_serve_rag.cpp)
//   chimera_serve_rag.cpp          — make_vs_{list,create,get,delete,ingest,search}_handler
//                            (RagContext)
//   chimera_serve_chat_persist.cpp — make_persisting_chat_handler (ChatPersistContext)
//   chimera_serve_chats_read.cpp   — make_chats_{list,get,search}_handler
//                            (ChatHistoryContext)
//
// chimera_serve_internal.h declares the seams (context structs + handler
// factories). This TU keeps the file-top docstring, ex_wrapper, signal
// handlers, build_common_params, the SecondaryServerCtx + bring_up_secondary
// helpers for --enable-embeddings / --reranking, and command_serve itself.
//
// ----------------------------------------------------------------------------

#include "chimera_serve_internal.h"

#include "chimera.h"
#include "chimera_chat_store.h"
#include "chimera_db.h"
#include "chimera_embed.h"
#include "chimera_embed_cache.h"
#include "chimera_vector_store.h"
#ifdef CHIMERA_HAS_WHISPER
#  include "chimera_whisper.h"
#endif
#ifdef CHIMERA_HAS_SD
#  include "chimera_sd.h"
#endif

#include "arg.h"      // common_init
#include "common.h"   // common_params
#include "log.h"

#include "server-context.h"
#include "server-http.h"
#include "server-stream.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
// SetConsoleCtrlHandler + PHANDLER_ROUTINE live here. We include
// <windows.h> only on Windows because it's enormous (~10 k declarations
// on a typical SDK) and not needed by the POSIX signal path. Define the
// NOMINMAX / WIN32_LEAN_AND_MEAN guards so it doesn't fight nlohmann/json
// or anything else that exposes `min`/`max` as identifiers, and skip the
// Winsock + GDI surface we don't touch.
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <unistd.h>
#endif

namespace chimera_serve {

// Mirrors llama-server's ex_wrapper (server.cpp:40). Ensures handlers never
// throw out of the HTTP layer; converts std::invalid_argument and
// common_json_error (malformed or mistyped request JSON) to 400 and
// every other exception to 500. Declared in chimera_serve_internal.h so the
// per-modality TUs can wrap their own handlers identically — we want
// 400/500 conversion at every boundary, not just on llama-server's routes.
server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        int status = 500;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            status = 400;
            message = e.what();
        } catch (const common_json_error & e) {
            status = 400;
            message = e.what();
        } catch (const ChimeraError & e) {
            // The stores throw BadInput for caller mistakes (duplicate
            // collection, dim mismatch, bad search mode); those are 4xx.
            status = e.code() == ExitCode::BadInput ? 400 : 500;
            message = e.what();
        } catch (const std::exception & e) {
            message = e.what();
        } catch (...) {
            message = "unknown error";
        }
        auto res = std::make_unique<server_http_res>();
        res->status = status;
        json body = { { "error", { { "message", message }, { "code", status } } } };
        res->data = body.dump();
        return res;
    };
}

// JSON-field coercion helpers. multipart text fields arrive as strings in
// the JSON body built by server-http.cpp (everything is `field.content`),
// while application/json bodies preserve their original numeric types.
// These helpers accept either form so the same field-reading code can
// drive both routes. Live here (always compiled) rather than in
// chimera_serve_images.cpp because chimera_serve_rag.cpp also uses them,
// and the RAG handler must keep working when CHIMERA_HAS_SD is undefined.
// Out-of-range numbers are a 400 (ex_wrapper maps invalid_argument), not a
// wrapped or undefined cast: 4294967297 used to read as 1, and 1e300 is UB.
[[noreturn]] static void numeric_out_of_range(const json & v) {
    throw std::invalid_argument("numeric field out of range: " + v.dump().substr(0, 64));
}

int64_t coerce_int64(const json & v, int64_t dflt) {
    if (v.is_number_integer())  return v.get<int64_t>();
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) numeric_out_of_range(v);
        return static_cast<int64_t>(u);
    }
    if (v.is_number_float()) {
        const double d = v.get<double>();
        // 2^63 is exact in double; the negated comparison also rejects NaN.
        if (!(d >= -9223372036854775808.0 && d < 9223372036854775808.0)) numeric_out_of_range(v);
        return static_cast<int64_t>(d);
    }
    if (v.is_string()) {
        try { return std::stoll(v.get<std::string>()); }
        catch (const std::out_of_range &) { numeric_out_of_range(v); }
        catch (...) {}
    }
    return dflt;
}

int coerce_int(const json & v, int dflt) {
    const int64_t i = coerce_int64(v, dflt);
    if (i < std::numeric_limits<int>::min() || i > std::numeric_limits<int>::max()) {
        numeric_out_of_range(v);
    }
    return static_cast<int>(i);
}

float coerce_float(const json & v, float dflt) {
    if (v.is_number()) {
        const double d = v.get<double>();
        if (!(std::fabs(d) <= std::numeric_limits<float>::max())) numeric_out_of_range(v);
        return static_cast<float>(d);
    }
    if (v.is_string()) {
        try { return std::stof(v.get<std::string>()); }
        catch (const std::out_of_range &) { numeric_out_of_range(v); }
        catch (...) {}
    }
    return dflt;
}

std::string coerce_string(const json & v, const std::string & dflt) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_null())   return dflt;
    return v.dump();
}

bool coerce_bool(const json & v, bool dflt) {
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number())  return v.get<double>() != 0.0;
    if (v.is_string()) {
        const auto s = v.get<std::string>();
        return s == "true" || s == "1" || s == "yes" || s == "on";
    }
    return dflt;
}

namespace {

// True for the addresses that only accept connections from this machine.
// Deliberately conservative: anything unrecognized (a hostname, a specific
// interface address, "0.0.0.0", "::") counts as reachable, because the
// only consumer is a warning and a false negative there is the expensive
// direction.
bool is_loopback_host(const std::string & host) {
    if (host == "localhost" || host == "127.0.0.1" || host == "::1" ||
        host == "[::1]") {
        return true;
    }
    // The whole 127.0.0.0/8 block, not just 127.0.0.1.
    return host.rfind("127.", 0) == 0;
}

// Signal handling. The first SIGINT / SIGTERM stops the task queue, which makes
// ctx_server.start_loop() return on the main thread. A second one force-exits
// in case the loop is wedged. SignalScope installs the handlers for one
// command_serve call and removes them when it returns, so a library caller
// gets its own handlers back.
std::atomic_flag g_terminating = ATOMIC_FLAG_INIT;

#if defined(_WIN32)

// Console control handlers run on their own thread, so a mutex is allowed.
std::mutex g_ctrl_mutex;
std::function<void()> g_ctrl_stop;

BOOL WINAPI chimera_serve_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type != CTRL_C_EVENT) return FALSE;
    if (g_terminating.test_and_set()) {
        std::fprintf(stderr, "\nreceived second interrupt, exiting immediately.\n");
        std::exit(1);
    }
    std::lock_guard<std::mutex> lock(g_ctrl_mutex);
    if (g_ctrl_stop) g_ctrl_stop();
    return TRUE;
}

class SignalScope {
public:
    explicit SignalScope(std::function<void()> stop) {
        g_terminating.clear();  // an earlier call in this process may have set it
        {
            std::lock_guard<std::mutex> lock(g_ctrl_mutex);
            g_ctrl_stop = std::move(stop);
        }
        SetConsoleCtrlHandler(chimera_serve_ctrl_handler, TRUE);
    }

    ~SignalScope() {
        SetConsoleCtrlHandler(chimera_serve_ctrl_handler, FALSE);
        // Waits for a handler that is still running `stop`.
        std::lock_guard<std::mutex> lock(g_ctrl_mutex);
        g_ctrl_stop = nullptr;
    }

    SignalScope(const SignalScope &) = delete;
    SignalScope & operator=(const SignalScope &) = delete;
};

#else

// Write end of the live SignalScope's pipe, or -1.
std::atomic<int> g_signal_wfd{-1};

// Async-signal-safe: only write() and _exit(). `stop` locks the task queue's
// mutex, so it runs on SignalScope's watcher thread instead of here.
void chimera_serve_signal_handler(int) {
    const int saved_errno = errno;
    if (g_terminating.test_and_set()) {
        static const char msg[] = "\nreceived second interrupt, exiting immediately.\n";
        (void)!write(STDERR_FILENO, msg, sizeof(msg) - 1);
        _exit(1);
    }
    const int fd = g_signal_wfd.load();
    if (fd >= 0) (void)!write(fd, "s", 1);
    errno = saved_errno;
}

class SignalScope {
public:
    explicit SignalScope(std::function<void()> stop) {
        if (pipe(fds_) != 0) {
            std::fprintf(stderr, "chimera serve: pipe() failed; SIGINT / SIGTERM will not stop the server\n");
            return;
        }
        for (int fd : fds_) fcntl(fd, F_SETFD, FD_CLOEXEC);
        fcntl(fds_[1], F_SETFL, O_NONBLOCK);  // the handler must never block

        // Reads one byte: 's' from the handler, or 'q' from the destructor.
        watcher_ = std::thread([rfd = fds_[0], stop = std::move(stop)] {
            char c = 0;
            ssize_t n;
            while ((n = read(rfd, &c, 1)) < 0 && errno == EINTR) {}
            if (n == 1 && c == 's') stop();
        });

        g_terminating.clear();  // an earlier call in this process may have set it
        g_signal_wfd.store(fds_[1]);
        struct sigaction sa{};
        sa.sa_handler = chimera_serve_signal_handler;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGINT,  &sa, &old_int_);
        sigaction(SIGTERM, &sa, &old_term_);
    }

    ~SignalScope() {
        if (!watcher_.joinable()) return;
        sigaction(SIGINT,  &old_int_,  nullptr);
        sigaction(SIGTERM, &old_term_, nullptr);
        g_signal_wfd.store(-1);
        (void)!write(fds_[1], "q", 1);
        watcher_.join();  // `stop` cannot run after this
        close(fds_[0]);
        close(fds_[1]);
    }

    SignalScope(const SignalScope &) = delete;
    SignalScope & operator=(const SignalScope &) = delete;

private:
    int fds_[2] = {-1, -1};
    std::thread watcher_;
    struct sigaction old_int_{};
    struct sigaction old_term_{};
};

#endif

}  // namespace

// Populate common_params from chimera's ServeOptions. This is the only place
// where chimera's CLI surface meets llama.cpp's giant param struct; keeping
// the mapping centralized makes it easy to add a flag later without hunting
// through the file.
common_params build_common_params(const ServeOptions & opts) {
    common_params params;
    common_init();

    params.model.path           = opts.model;
    params.mmproj.path          = opts.mmproj;
    params.n_ctx                = opts.n_ctx;
    params.n_batch              = opts.n_batch;
    params.n_ubatch             = opts.n_ubatch;
    params.n_gpu_layers         = opts.gpu_layers;
    params.cpuparams.n_threads  = opts.threads;
    // Upstream resolves n_threads == -1 in its arg parser, which chimera
    // bypasses by filling common_params directly. Left unresolved, the
    // threadpool common_init_from_params() now always builds sizes its
    // worker array from -1, so the allocation fails and the memset of it
    // segfaults before any logging happens.
    postprocess_cpu_params(params.cpuparams, nullptr);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);
    params.n_parallel           = opts.parallel;
    params.hostnames            = {opts.host};
    params.port                 = opts.port;
    params.embedding            = opts.embedding;
    if (opts.cpu_moe) {
        params.tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
    }
    llm_add_n_cpu_ffn_overrides(opts.n_cpu_moe, LLM_FFN_EXPS_REGEX, params.tensor_buft_overrides);
    params.moe_cache_size = static_cast<size_t>(opts.moe_cache_mib) * 1024 * 1024;
    // Same padding as upstream's arg parser: it null-terminates the list, and
    // llama_params_fit aborts without slots to write its own overrides into.
    while (params.tensor_buft_overrides.size() < llama_max_tensor_buft_overrides()) {
        params.tensor_buft_overrides.push_back({nullptr, nullptr});
    }
    // HTTP timeouts. Leave the upstream defaults (read/write 3600s, SSE
    // ping 30s) unless the operator overrides. timeout_write tracks
    // timeout_read upstream, so set both from the single knob.
    if (opts.http_timeout > 0) {
        params.timeout_read  = opts.http_timeout;
        params.timeout_write = opts.http_timeout;
    }
    if (opts.sse_ping_interval > 0) {
        params.sse_ping_interval = opts.sse_ping_interval;
    }
    // Server-context's metrics route returns 501 unless this is set.
    // Free to enable: lightweight counters, no external dep on Prometheus.
    params.endpoint_metrics     = true;
    if (!opts.api_key.empty()) {
        params.api_keys.push_back(opts.api_key);
    }
    // Upstream's "*" default skips its CSRF and DNS-rebinding checks, so a
    // browser tab could read and drive a loopback server with no key.
    params.cors_origins          = opts.cors_origins;
    params.cors_origins_explicit = true;
    // Same parsing as upstream's -a/--alias (common/arg.cpp).
    for (auto & alias : string_split<std::string>(opts.alias, ',')) {
        alias = string_strip(alias);
        if (!alias.empty()) {
            params.model_alias.insert(alias);
        }
    }

    // Embedded webui. Only meaningful when the build was configured
    // with CHIMERA_WEBUI_EMBED=1 (see scripts/manage.py); the actual
    // route binding happens inside server_http_context::init based on
    // these fields. In a webui-less build the routes don't exist either
    // way, so the flag is a harmless pass-through.
    //
    // Around b9318 server-http.cpp switched to reading params.ui; the older
    // params.webui became a deprecated alias and was removed entirely around
    // b9741, so `ui` is now the only knob that gates the embedded UI.
    params.ui = opts.webui;

    // External static UI directory. server_http_context::init mounts
    // this at GET / via cpp-httplib's set_mount_point when non-empty.
    // Independent of the xxd-baked variant above; when both are set,
    // the mount point is registered first and takes precedence over
    // the embedded GET / handler.
    params.public_path = opts.public_path;

    // KV-cache slot snapshots. Upstream gates POST /slots/:id on this
    // being non-empty (returns "not supported" otherwise). GET /slots
    // is independent and controlled by params.endpoint_slots, which
    // defaults to true. Upstream concatenates this path with the
    // user-supplied filename without a separator (see handle_slots_save
    // in server-context.cpp), so we have to ensure the trailing slash
    // ourselves — common/arg.cpp does it there, but chimera bypasses
    // common args.
    params.slot_save_path = opts.slot_save_path;
    if (!params.slot_save_path.empty() &&
        params.slot_save_path.back() != '/' &&
        params.slot_save_path.back() != '\\') {
        params.slot_save_path += '/';
    }

    // LoRA adapters: parse "path[:scale]" entries into the upstream
    // struct. Scale defaults to 1.0 when omitted. The HTTP routes
    // (GET/POST /lora-adapters) can re-weight or disable adapters at
    // request time but cannot add new ones — anything callable via
    // POST must be in this list at startup.
    for (const auto & spec : opts.lora_adapters) {
        common_adapter_lora_info lora{};
        lora.scale = 1.0f;
        lora.ptr   = nullptr;
        const auto colon = spec.find_last_of(':');
        if (colon != std::string::npos) {
            try {
                lora.scale = std::stof(spec.substr(colon + 1));
                lora.path  = spec.substr(0, colon);
            } catch (const std::exception &) {
                // No parseable scale suffix — treat the whole string
                // as a path (handles Windows "C:\..." with no scale).
                lora.path = spec;
            }
        } else {
            lora.path = spec;
        }
        params.lora_adapters.push_back(std::move(lora));
    }

    // The next two blocks mirror llama-server's main() defensively-correct
    // setup. They're not optional: server-context asserts on the embedding
    // batch invariant, and n_parallel<0 means "auto" upstream.

    // Embeddings require all tokens in a single ubatch; if the user picked
    // mismatched values we clamp rather than fail. See llama.cpp #12836.
    if (params.embedding && params.n_batch > params.n_ubatch) {
        params.n_batch = params.n_ubatch;
    }

    if (params.n_parallel < 0) {
        params.n_parallel = 4;
        params.kv_unified = true;
    }

    // For consistency between router-mode and single-model paths upstream
    // sets the same name as alias if not provided. /v1/models reads this.
    // Upstream replaced common_params_model::name with a get_name() accessor
    // (derives from hf_repo / docker_repo / path) around b9741.
    if (params.model_alias.empty() && !params.model.get_name().empty()) {
        params.model_alias.insert(params.model.get_name());
    }

    return params;
}

namespace {

// Holds a secondary server_context — dedicated embedding model or
// cross-encoder reranker — that lives alongside the primary LLM. Each
// secondary owns its own task queue / scheduler and runs its
// `start_loop()` on a worker thread. Routes from the secondary's
// `server_routes` are bound onto the shared `ctx_http`. `params` must
// outlive `routes` (server_routes holds it by const reference), so this
// struct is non-movable and always heap-allocated.
struct SecondaryServerCtx {
    common_params                   params;
    std::unique_ptr<server_context> ctx;
    std::unique_ptr<server_routes>  routes;
    std::thread                     loop;
    std::atomic<bool>               loop_done{false};

    SecondaryServerCtx() = default;
    SecondaryServerCtx(const SecondaryServerCtx &)             = delete;
    SecondaryServerCtx & operator=(const SecondaryServerCtx &) = delete;
    SecondaryServerCtx(SecondaryServerCtx &&)                  = delete;
    SecondaryServerCtx & operator=(SecondaryServerCtx &&)      = delete;
};

// Build a server_context tuned for embeddings (or, when `rank` is true,
// for cross-encoder reranking — same code path with pooling_type forced
// to RANK). Returns a heap-allocated instance with the model already
// loaded; caller spawns the loop thread. Returns nullptr on load failure
// so the caller can print a model-specific error message.
//
// Most settings track the primary ServeOptions so that --threads /
// --gpu-layers / --batch-size etc. apply uniformly. We deliberately keep
// `n_parallel = 1` on secondaries: the embed / rerank workloads are
// short and infrequent compared to LLM generation, and adding a slot
// pool there only multiplies KV memory for no throughput gain in the
// common case.
std::unique_ptr<SecondaryServerCtx> bring_up_secondary(
        const ServeOptions & opts,
        const std::string &  model_path,
        bool                 rank,
        const std::string &  mmproj_path = {},
        const std::string &  pooling     = {}) {
    auto sec = std::make_unique<SecondaryServerCtx>();
    common_init();

    common_params & p = sec->params;
    p.model.path           = model_path;
    p.mmproj.path          = mmproj_path;
    p.n_ctx                = 0;       // model's training default
    p.n_batch              = opts.n_batch;
    p.n_ubatch             = opts.n_ubatch;
    p.n_gpu_layers         = opts.gpu_layers;
    p.cpuparams.n_threads  = opts.threads;
    // Same -1 resolution as build_common_params() above.
    postprocess_cpu_params(p.cpuparams, nullptr);
    postprocess_cpu_params(p.cpuparams_batch, &p.cpuparams);
    p.n_parallel           = 1;
    p.embedding            = true;
    p.endpoint_metrics     = false;   // metrics route is bound off primary
    if (!pooling.empty()) {
        p.pooling_type = static_cast<enum llama_pooling_type>(
            chimera_embed::pooling_from_name(pooling));
    }

    if (rank) {
        // Same toggle llama-server uses for --reranking: embedding mode
        // plus the rank-head pooling type. The model must actually be a
        // reranker (typically pooling_type encoded in its GGUF metadata);
        // mismatched models will fail at decode time with a clear message.
        p.pooling_type = LLAMA_POOLING_TYPE_RANK;
    }

    // Embedding decode requires a single ubatch covers the full input;
    // clamp rather than fail. Matches the same guard on the primary.
    if (p.n_batch > p.n_ubatch) {
        p.n_batch = p.n_ubatch;
    }

    sec->ctx    = std::make_unique<server_context>();
    sec->routes = std::make_unique<server_routes>(sec->params, *sec->ctx);

    if (!sec->ctx->load_model(sec->params)) {
        return nullptr;
    }
    sec->routes->update_meta(*sec->ctx);
    return sec;
}

}  // namespace
}  // namespace chimera_serve

void ServeStopper::stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) return;
    requested_ = true;
    if (stop_) stop_();
}

int command_serve(const ServeOptions & opts, ServeStopper * stopper) {
    using namespace chimera_serve;

    // Marks this call as the one `stopper` stops, from here to every return.
    struct StopperRun {
        ServeStopper * s;
        explicit StopperRun(ServeStopper * s_) : s(s_) {
            if (!s) return;
            std::lock_guard<std::mutex> lock(s->mutex_);
            s->running_   = true;
            s->requested_ = false;
        }
        ~StopperRun() {
            if (!s) return;
            std::lock_guard<std::mutex> lock(s->mutex_);
            s->running_ = false;
        }
    } stopper_run(stopper);

    if (opts.model.empty()) {
        fail(ExitCode::BadInput, "--model is required for `chimera serve`");
    }
    if (opts.embed_model.empty() &&
        (!opts.embed_mmproj.empty() || !opts.embed_pooling.empty())) {
        fail(ExitCode::BadInput,
             "--embeddings-mmproj and --embeddings-pooling require --enable-embeddings");
    }
    if (!opts.embed_pooling.empty()) {
        chimera_embed::pooling_from_name(opts.embed_pooling);  // BadInput before any load
    }

    common_params params = build_common_params(opts);

    // llama_backend_init() / llama_backend_free() are handled by main();
    // we only initialize NUMA which depends on per-subcommand params.numa.
    llama_numa_init(params.numa);

    server_context      ctx_server;
    server_http_context ctx_http;

    if (!ctx_http.init(params)) {
        std::cerr << "failed to initialize HTTP server\n";
        return static_cast<int>(ExitCode::Runtime);
    }

    server_routes routes(params, ctx_server);

#ifdef CHIMERA_HAS_WHISPER
    // Opt-in audio. The whisper context and its serializing mutex live for
    // as long as command_serve runs; the route handler captures them by
    // reference. If --enable-audio was not passed, the context stays null
    // and we don't bind the route. With CHIMERA_HAS_WHISPER undefined the
    // whole block is compiled out, and --enable-audio doesn't even exist
    // on the CLI (see bind_serve_cmd).
    WhisperContextPtr whisper_ctx;
    std::mutex        whisper_mutex;
    if (!opts.audio_model.empty()) {
        std::cout << "chimera serve: loading audio model " << opts.audio_model << "...\n";
        // Audio LoadParams routing (step 5a). The simple
        // load_model(path) overload is preserved for back-compat and
        // delegates to this LoadParams form; switching call sites here
        // is what enables the --audio-flash-attn / --audio-no-gpu /
        // --audio-device knobs.
        chimera_whisper::LoadParams alp;
        alp.model      = opts.audio_model;
        alp.flash_attn = opts.audio_flash_attn;
        alp.use_gpu    = !opts.audio_no_gpu;
        alp.gpu_device = opts.audio_gpu_device;
        whisper_ctx = chimera_whisper::load_model(alp);
        if (!whisper_ctx) {
            std::cerr << "chimera serve: failed to load audio model: "
                      << opts.audio_model << "\n";
            ctx_http.stop();
            ctx_server.terminate();
            return static_cast<int>(ExitCode::Load);
        }
    }
#endif

#ifdef CHIMERA_HAS_SD
    // Opt-in image. vae_decode_only=false because /edits and /variations
    // need img2img (the VAE encode path). On txt2img-only workloads this
    // trades some memory for path uniformity. Compiled out entirely when
    // CHIMERA_HAS_SD is undefined.
    SdContextPtr sd_ctx;
    std::mutex   sd_mutex;
    // SD load is gated on either --enable-image (combined checkpoint)
    // or --sd-diffusion-model (split-checkpoint layouts: Flux / SD3 /
    // Z-Image / Qwen-Image). Mirrors the CLI's `chimera sd` allowance
    // — `chimera_sd.cpp:740` enforces the same shape.
    if (!opts.sd_model.empty() || !opts.sd_diffusion_model.empty()) {
        const std::string & shown =
            !opts.sd_model.empty() ? opts.sd_model : opts.sd_diffusion_model;
        std::cout << "chimera serve: loading image model " << shown << "...\n";
        // SD LoadParams routing. Phase 5b plumbed the LoadParams
        // overload through; 5c fills in the split-checkpoint fields.
        // vae_decode_only=false because /v1/images/edits and
        // /variations both need the encode path (img2img).
        chimera_sd::LoadParams slp;
        slp.model                      = opts.sd_model;
        slp.diffusion_model            = opts.sd_diffusion_model;
        slp.vae                        = opts.sd_vae;
        slp.clip_l                     = opts.sd_clip_l;
        slp.clip_g                     = opts.sd_clip_g;
        slp.t5xxl                      = opts.sd_t5xxl;
        slp.llm                        = opts.sd_llm;
        slp.llm_vision                 = opts.sd_llm_vision;
        slp.tokenizer                  = opts.sd_tokenizer;
        slp.clip_vision                = opts.sd_clip_vision;
        slp.taesd                      = opts.sd_taesd;
        slp.embd_dir                   = opts.sd_embd_dir;
        slp.wtype                      = opts.sd_type;
        slp.tensor_type_rules          = opts.sd_tensor_type_rules;
        slp.high_noise_diffusion_model = opts.sd_high_noise_diffusion_model;
        slp.control_net                = opts.sd_control_net;
        slp.photo_maker                = opts.sd_photo_maker;
        slp.vae_decode_only            = false;
        // 5d perf / offload long-tail.
        slp.flash_attn                 = opts.sd_flash_attn;
        slp.diffusion_flash_attn       = opts.sd_diffusion_flash_attn;
        slp.diffusion_conv_direct      = opts.sd_diffusion_conv_direct;
        slp.vae_conv_direct            = opts.sd_vae_conv_direct;
        slp.enable_mmap                = !opts.sd_no_mmap; // chimera default is mmap=on
        slp.max_vram                   = opts.sd_max_vram;
        slp.offload_to_cpu             = opts.sd_offload_to_cpu;
        slp.keep_clip_on_cpu           = opts.sd_keep_clip_on_cpu;
        slp.keep_vae_on_cpu            = opts.sd_keep_vae_on_cpu;
        slp.keep_control_net_on_cpu    = opts.sd_keep_control_net_on_cpu;
        slp.force_sdxl_vae_conv_scale  = opts.sd_force_sdxl_vae_conv_scale;
        slp.disable_prefetch           = opts.sd_disable_prefetch;
        slp.disable_segmented_compute  = opts.sd_disable_segmented_compute;
        slp.eager_load                 = opts.sd_eager_load;
        slp.backend                    = opts.sd_backend;
        slp.params_backend             = opts.sd_params_backend;
        slp.auto_fit                   = opts.sd_auto_fit;
        slp.rng_type                   = opts.sd_rng;
        slp.sampler_rng_type           = opts.sd_sampler_rng;
        slp.prediction                 = opts.sd_prediction;
        slp.lora_apply_mode            = opts.sd_lora_apply_mode;
        slp.vae_format                 = opts.sd_vae_format;
        if (opts.sd_threads > 0) slp.threads = opts.sd_threads;
        sd_ctx = chimera_sd::load_model(slp);
        if (!sd_ctx) {
            std::cerr << "chimera serve: failed to load image model: "
                      << shown << "\n";
            ctx_http.stop();
            ctx_server.terminate();
            return static_cast<int>(ExitCode::Load);
        }
    }

    // PhotoMaker identity-set cache (step 5e, option E). Each
    // subdirectory of --sd-pm-id-dir becomes one named set, addressable
    // per-request via `pm_id_image_set: "<subdir-name>"`. Scanned
    // eagerly at startup so a misconfigured set fails fast instead of
    // surfacing on the first request that references it. Non-image
    // files inside a subdir are skipped silently (README.md, .DS_Store);
    // an empty subdir is an error because the user implicitly meant
    // for the named set to be usable.
    PmIdSetCache pm_id_sets;
    if (!opts.sd_pm_id_dir.empty()) {
        namespace fs = std::filesystem;
        const fs::path root = opts.sd_pm_id_dir;
        std::error_code ec;
        if (!fs::is_directory(root, ec)) {
            std::cerr << "chimera serve: --sd-pm-id-dir is not a directory: "
                      << opts.sd_pm_id_dir << "\n";
            ctx_http.stop(); ctx_server.terminate();
            return static_cast<int>(ExitCode::BadInput);
        }
        for (const auto & sub : fs::directory_iterator(root, ec)) {
            if (!sub.is_directory()) continue;
            std::vector<fs::path> files;
            for (const auto & f : fs::directory_iterator(sub.path(), ec)) {
                if (f.is_regular_file()) files.push_back(f.path());
            }
            std::sort(files.begin(), files.end());
            std::vector<chimera_sd::PixelImage> imgs;
            for (const auto & p : files) {
                try {
                    imgs.push_back(chimera_sd::decode_image_file(p.string(), 3));
                } catch (const ChimeraError &) {
                    // Skip non-image files (README, .DS_Store, etc).
                }
            }
            if (imgs.empty()) {
                std::cerr << "chimera serve: --sd-pm-id-dir subdirectory '"
                          << sub.path().filename().string()
                          << "' contains no decodable images\n";
                ctx_http.stop(); ctx_server.terminate();
                return static_cast<int>(ExitCode::BadInput);
            }
            pm_id_sets.emplace(sub.path().filename().string(), std::move(imgs));
        }
        std::cout << "chimera serve: loaded " << pm_id_sets.size()
                  << " PhotoMaker identity set(s) from " << opts.sd_pm_id_dir << "\n";
    }

    // Step 6 — per-request LoRA aliases. Parse each "<name>=<path>"
    // spec into a closed allowlist; requests then reference adapters
    // by name. SD reloads LoRA tensors on every generate() call, so
    // there's nothing to "load" at server start — the alias map is
    // pure metadata. We fail-fast on malformed specs and duplicate
    // names so a typo doesn't surface as a confusing 400 on the first
    // request.
    LoraAliasMap sd_lora_aliases;
    for (const auto & spec : opts.sd_loras) {
        const auto eq = spec.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == spec.size()) {
            std::cerr << "chimera serve: --sd-lora expects \"<name>=<path>\" "
                         "(got: '" << spec << "')\n";
            ctx_http.stop(); ctx_server.terminate();
            return static_cast<int>(ExitCode::BadInput);
        }
        std::string name = spec.substr(0, eq);
        std::string path = spec.substr(eq + 1);
        if (sd_lora_aliases.count(name)) {
            std::cerr << "chimera serve: --sd-lora name '" << name
                      << "' was supplied more than once\n";
            ctx_http.stop(); ctx_server.terminate();
            return static_cast<int>(ExitCode::BadInput);
        }
        sd_lora_aliases.emplace(std::move(name), std::move(path));
    }
    if (!sd_lora_aliases.empty()) {
        std::cout << "chimera serve: registered " << sd_lora_aliases.size()
                  << " LoRA alias(es) for /v1/images/*\n";
    }
#endif

    // Opt-in dedicated embedding model. When --enable-embeddings is set
    // a second server_context is brought up in embedding mode and bound
    // to /v1/embeddings, overriding the primary's binding. This lets the
    // main LLM stay in generative mode while still serving OpenAI-shaped
    // embedding requests.
    std::unique_ptr<SecondaryServerCtx> emb_ctx;
    if (!opts.embed_model.empty()) {
        std::cout << "chimera serve: loading dedicated embedding model "
                  << opts.embed_model << "...\n";
        emb_ctx = bring_up_secondary(opts, opts.embed_model, /*rank=*/false,
                                     opts.embed_mmproj, opts.embed_pooling);
        if (!emb_ctx) {
            std::cerr << "chimera serve: failed to load embedding model: "
                      << opts.embed_model << "\n";
            ctx_http.stop();
            ctx_server.terminate();
            return static_cast<int>(ExitCode::Load);
        }
    }

    // Opt-in cross-encoder reranker. Same pattern, but the underlying
    // server_context runs with pooling_type=RANK. Bound on /v1/rerank.
    std::unique_ptr<SecondaryServerCtx> rrk_ctx;
    if (!opts.rerank_model.empty()) {
        std::cout << "chimera serve: loading rerank model "
                  << opts.rerank_model << "...\n";
        rrk_ctx = bring_up_secondary(opts, opts.rerank_model, /*rank=*/true);
        if (!rrk_ctx) {
            std::cerr << "chimera serve: failed to load rerank model: "
                      << opts.rerank_model << "\n";
            if (emb_ctx) { emb_ctx->ctx->terminate(); }
            ctx_http.stop();
            ctx_server.terminate();
            return static_cast<int>(ExitCode::Load);
        }
    }

    // Opt-in vector store / RAG (--enable-rag). One embedding model per
    // server in this cut. The chimera SQLite DB is shared with the CLI
    // (same $CHIMERA_DB / platform default); ingest + search hit it via
    // per-request connections.
    RagContext rag_ctx;
    if (!opts.rag_embedding_model.empty()) {
        std::cout << "chimera serve: loading embedding model "
                  << opts.rag_embedding_model << "...\n";
        chimera_embed::Config ecfg;
        ecfg.model     = opts.rag_embedding_model;
        ecfg.normalize = true;
        rag_ctx.embedder     = std::make_unique<chimera_embed::Embedder>(ecfg);
        rag_ctx.loaded_model = opts.rag_embedding_model;
        rag_ctx.db_path      = opts.rag_db_path;
        // Touch the DB once at startup to surface migration failures
        // before the first request rather than mid-request. Also
        // creates the file at $CHIMERA_DB / the platform default if it
        // doesn't exist yet.
        (void) chimera_db::open_and_migrate(
            rag_ctx.db_path.empty() ? chimera_db::default_path() : rag_ctx.db_path);

        // Optional embedding cache. Attaches to the same RAG Embedder
        // that powers /v1/vector_stores/:name/{files,search}, so both
        // ingest and search benefit. The cache owns its own SQLite
        // connection on the same DB.
        if (opts.cache_embeddings) {
            const std::string mid = chimera_embed_cache::compute_model_id(opts.rag_embedding_model);
            if (mid.empty()) {
                std::cerr << "chimera serve: --cache-embeddings: cannot fingerprint "
                          << opts.rag_embedding_model << " (unreadable); cache disabled.\n";
            } else {
                rag_ctx.embed_cache = std::make_unique<chimera_embed_cache::Cache>(
                    rag_ctx.db_path.empty() ? chimera_db::default_path() : rag_ctx.db_path,
                    mid);
                rag_ctx.embedder->set_cache(rag_ctx.embed_cache.get());
            }
        }
    }

    // Route registration. LLM route handlers are pre-built lambdas on
    // server_routes — we just bind them. See the top-of-file comment for the
    // routes we are deliberately NOT exposing.
    ctx_http.get ("/health",              ex_wrapper(routes.get_health));
    ctx_http.get ("/v1/health",           ex_wrapper(routes.get_health));
    ctx_http.get ("/models",              ex_wrapper(routes.get_models));
    ctx_http.get ("/v1/models",           ex_wrapper(routes.get_models));
    ctx_http.get ("/metrics",             ex_wrapper(routes.get_metrics));
    ctx_http.get ("/props",               ex_wrapper(routes.get_props));

    // KV-cache slot management. GET /slots returns slot status (gated
    // upstream by params.endpoint_slots, which we leave at its default
    // of true). POST /slots/:id_slot?action={save,restore,erase} drives
    // snapshot I/O — upstream returns "not supported" with a pointer to
    // --slot-save-path when that flag is unset, so the route is safe to
    // bind unconditionally.
    ctx_http.get ("/slots",               ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",      ex_wrapper(routes.post_slots));

    // LoRA hot-swap. GET lists the adapters loaded via --lora; POST
    // takes a JSON array of {"id": <int>, "scale": <float>} and applies
    // them to subsequent requests. Adapters must be loaded at startup
    // (the routes can only re-weight; they cannot register new files).
    // When --lora was not passed the POST handler still works against
    // the empty adapter list — sending [] is a valid no-op.
    ctx_http.get ("/lora-adapters",       ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",       ex_wrapper(routes.post_lora_adapters));

    // Chat persistence shim. When --persist-chats is set we wrap the
    // upstream chat-completions handler so every successful exchange is
    // recorded in the chats + messages tables. The wrapper handles both
    // non-streaming responses and SSE streams (by mirroring each chunk
    // into a buffer and parsing on stream end). When the
    // flag is off, we bind the upstream handler unchanged.
    ChatPersistContext chat_persist_ctx;
    ChatHistoryContext chat_hist_ctx;
    auto chat_handler = routes.post_chat_completions;  // capture by value
    if (opts.persist_chats) {
        chat_persist_ctx.db_path = opts.chat_db_path;
        chat_hist_ctx.db_path    = opts.chat_db_path;
        // Touch the DB at startup to surface migration failures here
        // rather than mid-request.
        (void) chimera_db::open_and_migrate(
            chat_persist_ctx.db_path.empty()
                ? chimera_db::default_path() : chat_persist_ctx.db_path);
        chat_handler = make_persisting_chat_handler(chat_handler, &chat_persist_ctx);
    }

    // /chat/completions and /v1/chat/completions share one handler; the
    // legacy unprefixed variant is bound for compatibility with older
    // OpenAI clients and self-rolled tools that target llama-server's
    // historical path.
    ctx_http.post("/chat/completions",    ex_wrapper(chat_handler));
    ctx_http.post("/v1/chat/completions", ex_wrapper(chat_handler));
    // Realtime reasoning control (llama.cpp b9528+). A client that started
    // a completion with "reasoning_control": true can POST
    // {"id": "<completion-id>", "action": "reasoning_end"} here to make the
    // model stop thinking and emit its answer immediately. The chat handler
    // above already passes the reasoning_control sampling flag through from
    // request JSON, so binding the upstream control handler is the whole
    // integration. Returns an error if the flag was not armed for that id.
    ctx_http.post("/v1/chat/completions/control", ex_wrapper(routes.post_control));
    // Resumable streams. A request carrying X-Conversation-Id (the embedded
    // web UI sends it) is cancelled only via DELETE /v1/stream, not by
    // client disconnect, so these routes must be bound whenever it can arrive.
    ctx_http.get ("/v1/stream",         ex_wrapper(server_stream_make_get_handler()));
    ctx_http.post("/v1/streams/lookup", ex_wrapper(server_stream_make_lookup_handler()));
    ctx_http.del ("/v1/stream",         ex_wrapper(server_stream_make_delete_handler()));
    ctx_http.post("/v1/completions",      ex_wrapper(routes.post_completions_oai));
    // Legacy llama.cpp completion shape, not the OpenAI one above.
    ctx_http.post("/completion",          ex_wrapper(routes.post_completions));
    ctx_http.post("/completions",         ex_wrapper(routes.post_completions));
    // When --enable-embeddings was passed, route /v1/embeddings to the
    // dedicated embedding context's handler instead of the primary LLM.
    // The primary's handler stays usable when --embeddings was set on
    // the LLM itself (single-model embed mode); the two flags are
    // mutually exclusive in practice — if both are set, the dedicated
    // model wins.
    ctx_http.post("/v1/embeddings",
                  ex_wrapper(emb_ctx ? emb_ctx->routes->post_embeddings_oai
                                     : routes.post_embeddings_oai));
    // Legacy llama.cpp embeddings shape; same model selection as above.
    const auto & emb_legacy = emb_ctx ? emb_ctx->routes->post_embeddings
                                      : routes.post_embeddings;
    ctx_http.post("/embedding",           ex_wrapper(emb_legacy));
    ctx_http.post("/embeddings",          ex_wrapper(emb_legacy));
    // /v1/responses (OpenAI Responses API). The upstream handler holds
    // conversation state in-process — it's *stateful within one chimera
    // serve invocation* but does not persist across restarts. With
    // --persist-chats on, the underlying chat-completions path will still
    // write to the chats table; the Responses API itself is layered on
    // top of that and inherits the same persistence.
    ctx_http.post("/responses",           ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/responses",        ex_wrapper(routes.post_responses_oai));

    // Token counting for the OpenAI shapes, matching the Anthropic route below.
    ctx_http.post("/chat/completions/input_tokens",    ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/v1/chat/completions/input_tokens", ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/responses/input_tokens",           ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/responses/input_tokens",        ex_wrapper(routes.post_responses_tok_oai));

    // Anthropic Messages API compat — lets the Anthropic Python SDK and
    // claude-code-shaped clients point at chimera serve unchanged.
    ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages));
    ctx_http.post("/v1/messages/count_tokens", ex_wrapper(routes.post_anthropic_count_tokens));

    // Fill-in-the-middle for code models (continue.dev, llama.vim, ...).
    ctx_http.post("/infill",          ex_wrapper(routes.post_infill));

    // Tokenize / detokenize / apply-template — small but useful for
    // clients that don't bundle a tokenizer (token counting before send)
    // or want to debug chat-template behavior.
    ctx_http.post("/tokenize",        ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",      ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",  ex_wrapper(routes.post_apply_template));
    // Decision models only; upstream returns 501 for any other model.
    ctx_http.post("/v1/systemone",    ex_wrapper(routes.post_systemone));
    // Audio-generation models only; upstream returns 501 for any other model.
    ctx_http.post("/tts",             ex_wrapper(routes.post_tts));
    ctx_http.post("/v1/audio/speech", ex_wrapper(routes.post_speech_oai));
    ctx_http.post("/audio/speech",    ex_wrapper(routes.post_speech_oai));
#ifdef CHIMERA_HAS_WHISPER
    if (whisper_ctx) {
        auto transcribe = make_audio_transcribe_handler(
            whisper_ctx.get(), whisper_mutex, /*translate=*/false,
            opts.audio_vad_model);
        ctx_http.post("/audio/transcriptions",    ex_wrapper(transcribe));
        ctx_http.post("/v1/audio/transcriptions", ex_wrapper(transcribe));
        ctx_http.post("/v1/audio/translations",
                      ex_wrapper(make_audio_transcribe_handler(
                          whisper_ctx.get(), whisper_mutex, /*translate=*/true,
                          opts.audio_vad_model)));
        ctx_http.post("/v1/audio/detect-language",
                      ex_wrapper(make_audio_detect_language_handler(
                          whisper_ctx.get(), whisper_mutex)));
    }
#endif
#ifdef CHIMERA_HAS_SD
    if (sd_ctx) {
        ctx_http.post("/v1/images/generations",
                      ex_wrapper(make_image_generations_handler(
                          sd_ctx.get(), sd_mutex, !opts.sd_control_net.empty(),
                          PmServeState{
                              /*model_loaded=*/!opts.sd_photo_maker.empty(),
                              opts.sd_pm_id_embed_path,
                              &pm_id_sets,
                          },
                          &sd_lora_aliases)));
        ctx_http.post("/v1/images/edits",
                      ex_wrapper(make_image_edits_handler(
                          sd_ctx.get(), sd_mutex, !opts.sd_control_net.empty(),
                          PmServeState{
                              /*model_loaded=*/!opts.sd_photo_maker.empty(),
                              opts.sd_pm_id_embed_path,
                              &pm_id_sets,
                          },
                          &sd_lora_aliases)));
        ctx_http.post("/v1/images/variations",
                      ex_wrapper(make_image_variations_handler(
                          sd_ctx.get(), sd_mutex, !opts.sd_control_net.empty(),
                          PmServeState{
                              /*model_loaded=*/!opts.sd_photo_maker.empty(),
                              opts.sd_pm_id_embed_path,
                              &pm_id_sets,
                          },
                          &sd_lora_aliases)));
        // GET /v1/images/lora-adapters — list the named aliases the
        // server is willing to honor on per-request `loras: [...]`.
        // Returns names only (paths are server-side state, not part
        // of the public surface). Empty array when no --sd-lora was
        // supplied — matches the LLM-side /lora-adapters shape.
        ctx_http.get("/v1/images/lora-adapters",
            ex_wrapper([&sd_lora_aliases](const server_http_req &) -> server_http_res_ptr {
                // Qualify: `using namespace chimera_serve` in this function puts
                // chimera_serve::json (nlohmann) and llama.cpp's global
                // `using json = common_json` in the same lookup scope.
                chimera_serve::json out = chimera_serve::json::array();
                for (const auto & kv : sd_lora_aliases) {
                    out.push_back({{ "name", kv.first }});
                }
                auto r = std::make_unique<server_http_res>();
                r->status = 200;
                r->data   = out.dump();
                return r;
            }));
    }
#endif
    // /v1/rerank takes {"query": "...", "documents": ["..."]} and returns
    // OpenAI-Cohere-shaped scored results. The handler is implemented by
    // upstream server_routes; we just bind it. Also bound on the legacy
    // /rerank for symmetry with other modalities.
    if (rrk_ctx) {
        ctx_http.post("/v1/rerank",    ex_wrapper(rrk_ctx->routes->post_rerank));
        ctx_http.post("/rerank",       ex_wrapper(rrk_ctx->routes->post_rerank));
        ctx_http.post("/v1/reranking", ex_wrapper(rrk_ctx->routes->post_rerank));
        ctx_http.post("/reranking",    ex_wrapper(rrk_ctx->routes->post_rerank));
    }

    // Upstream answers these with 403 unless --tools / MCP or
    // --webui-mcp-proxy is set; chimera has neither flag.
    server_http_context::handler_t res_403 = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 403;
        res->data = safe_json_to_str({
            {"error", {
                {"message", "this feature is disabled"},
                {"type", "feature_disabled"},
            }}
        });
        return res;
    };
    ctx_http.get ("/tools",      ex_wrapper(res_403));
    ctx_http.post("/tools",      ex_wrapper(res_403));
    ctx_http.get ("/tools/tasks/events", ex_wrapper(res_403));
    ctx_http.get ("/tools/tasks/output", ex_wrapper(res_403));
    ctx_http.post("/tools/tasks",        ex_wrapper(res_403));
    ctx_http.del ("/tools/tasks",        ex_wrapper(res_403));
    // Upstream stores Llama Chat settings in ~/.config/llama/ui.json, shared
    // with llama-server. On an error the UI keeps them in the browser.
    ctx_http.get ("/storage/settings", ex_wrapper(res_403));
    ctx_http.post("/storage/settings", ex_wrapper(res_403));
    ctx_http.get ("/cors-proxy", ex_wrapper(res_403));
    ctx_http.post("/cors-proxy", ex_wrapper(res_403));

    if (rag_ctx.embedder) {
        ctx_http.get ("/v1/vector_stores",              ex_wrapper(make_vs_list_handler(&rag_ctx)));
        ctx_http.post("/v1/vector_stores",              ex_wrapper(make_vs_create_handler(&rag_ctx)));
        ctx_http.get ("/v1/vector_stores/:name",        ex_wrapper(make_vs_get_handler(&rag_ctx)));
        ctx_http.post("/v1/vector_stores/:name/delete", ex_wrapper(make_vs_delete_handler(&rag_ctx)));
        ctx_http.post("/v1/vector_stores/:name/files",  ex_wrapper(make_vs_ingest_handler(&rag_ctx)));
        ctx_http.post("/v1/vector_stores/:name/search", ex_wrapper(make_vs_search_handler(&rag_ctx)));
    }

    // Chat history read endpoints. Paired with --persist-chats so we
    // only expose them when there's a write path producing the data.
    // Order matters: register the literal /v1/chats/search path BEFORE
    // /v1/chats/:id so cpp-httplib's first-match wins doesn't capture
    // "search" as an :id value.
    if (opts.persist_chats) {
        ctx_http.get("/v1/chats",         ex_wrapper(make_chats_list_handler  (&chat_hist_ctx)));
        ctx_http.get("/v1/chats/search",  ex_wrapper(make_chats_search_handler(&chat_hist_ctx)));
        ctx_http.get("/v1/chats/:id",     ex_wrapper(make_chats_get_handler   (&chat_hist_ctx)));
    }

    // Meta endpoints — JSON introspection + graceful shutdown.
    // /v1/chimera/info and /v1/chimera/db are always available (no
    // gating flag). See chimera_serve_meta.cpp.
    ctx_http.get ("/v1/chimera/info",
                  ex_wrapper(make_chimera_info_handler()));
    // For the DB path we prefer the chat-persistence override (since
    // chats + vector_store share one SQLite file in chimera), then
    // fall back to the rag-db override, then to the default
    // resolution (env var / XDG path). All three resolve to the same
    // file in practice; the precedence matches what chat persistence
    // and RAG do above.
    {
        const std::string meta_db_path =
            !opts.chat_db_path.empty() ? opts.chat_db_path :
            !opts.rag_db_path.empty()  ? opts.rag_db_path  : std::string{};
        ctx_http.get("/v1/chimera/db",
                     ex_wrapper(make_chimera_db_handler(meta_db_path)));
    }

    auto clean_up = [&]() {
        // Finalizes live stream sessions and wakes blocked GET /v1/stream readers.
        server_stream_session_manager_stop();
        ctx_http.stop();
        ctx_server.terminate();
    };

    // The one way to stop: SIGINT / SIGTERM, /v1/chimera/shutdown and
    // ServeStopper::stop all call this. start_loop() sets the queue running
    // unconditionally, so a terminate() that lands before it is lost; the
    // flag covers a request made before the loops start.
    std::atomic<bool> stop_requested{false};
    auto request_stop = [&]() {
        stop_requested.store(true);
        // Secondary loops first, so they exit before the primary's
        // start_loop() returns and we begin joining.
        if (emb_ctx) emb_ctx->ctx->terminate();
        if (rrk_ctx) rrk_ctx->ctx->terminate();
        ctx_server.terminate();
    };

    // Hands request_stop to `stopper` until this scope ends, which is before
    // the contexts it captures are destroyed. Declared after them for that.
    struct StopperArm {
        ServeStopper * s;
        StopperArm(ServeStopper * s_, std::function<void()> fn) : s(s_) {
            if (!s) return;
            std::lock_guard<std::mutex> lock(s->mutex_);
            s->stop_ = std::move(fn);
            if (s->requested_) s->stop_();  // stop() arrived during setup
        }
        ~StopperArm() {
            if (!s) return;
            std::lock_guard<std::mutex> lock(s->mutex_);
            s->stop_ = nullptr;
        }
    } stopper_arm(stopper, request_stop);

    // /v1/chimera/shutdown
    std::atomic<bool> shutdown_via_http{false};
    ctx_http.post("/v1/chimera/shutdown",
                  ex_wrapper(make_chimera_shutdown_handler([&]() {
                      shutdown_via_http.store(true);
                      request_stop();
                  })));

    server_stream_session_manager_start();

    // Start HTTP before loading the model so /health responds early.
    if (!ctx_http.start()) {
        clean_up();
        return static_cast<int>(ExitCode::Runtime);
    }

    std::cout << "chimera serve: loading model...\n";
    if (!ctx_server.load_model(params)) {
        std::cerr << "chimera serve: failed to load model: " << opts.model << "\n";
        clean_up();
        ctx_http.join();
        return static_cast<int>(ExitCode::Load);
    }

    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);

    // Secondaries must have their task loop running before the first
    // request lands. Spawning after is_ready=true means ctx_http will
    // start accepting traffic the moment the loops are up.
    for (SecondaryServerCtx * sec : { emb_ctx.get(), rrk_ctx.get() }) {
        if (!sec || stop_requested.load()) continue;
        sec->loop = std::thread([sec] {
            sec->ctx->start_loop();
            sec->loop_done.store(true);
        });
    }

    std::optional<SignalScope> signals;
    if (opts.handle_signals) signals.emplace(request_stop);

    std::cout << "chimera serve: listening on";
    for (const auto & addr : ctx_http.listening_addresses) std::cout << " " << addr;
    std::cout << "\n"
              << "  LLM:   /v1/chat/completions  /v1/completions  /v1/embeddings\n"
              << "  meta:  /v1/models  /health  /metrics  /props  /slots  /lora-adapters\n"
              << "  tools: /infill  /tokenize  /detokenize  /apply-template\n"
#ifdef LLAMA_BUILD_WEBUI
              << (opts.webui
                    ? "  webui: GET /  + embedded UI assets (built with CHIMERA_WEBUI_EMBED=ON)\n"
                    : "  webui: built in but disabled by --no-webui\n")
#endif
              << "  anthropic: /v1/messages  /v1/messages/count_tokens\n";
#ifdef CHIMERA_HAS_WHISPER
    if (whisper_ctx) std::cout << "  audio: /v1/audio/transcriptions  /v1/audio/translations  /v1/audio/detect-language\n";
#endif
#ifdef CHIMERA_HAS_SD
    if (sd_ctx)      std::cout << "  image: /v1/images/generations  /v1/images/edits  /v1/images/variations  /v1/images/lora-adapters\n";
#endif
    if (rag_ctx.embedder) std::cout << "  rag:   /v1/vector_stores  /v1/vector_stores/:name{,/delete,/files,/search}\n";
    if (emb_ctx)     std::cout << "  embed: /v1/embeddings (dedicated model: " << opts.embed_model << ")\n";
    if (rrk_ctx)     std::cout << "  rerank: /v1/rerank (model: " << opts.rerank_model << ")\n";
    if (opts.persist_chats) {
        std::cout << "  persistence: --persist-chats ON (DB: "
                  << (chat_persist_ctx.db_path.empty()
                        ? chimera_db::default_path() : chat_persist_ctx.db_path)
                  << ")\n"
                  << "  chats: /v1/chats  /v1/chats/:id  /v1/chats/search\n";
    }
    if (!opts.public_path.empty()) {
        std::cout << "  webui: serving " << opts.public_path << " at GET /\n";
    }

    // Exposure warning. When --api-key is set, upstream's
    // middleware_validate_api_key gates every route except /health and
    // the UI assets, chimera's own routes included -- but it is opt-in,
    // and with no key the server publishes POST /v1/chimera/shutdown
    // (anyone can stop the process) and, under --persist-chats, GET
    // /v1/chats/:id, whose ids are sequential rowids that authorize by
    // existence alone. That is a defensible default on loopback and a
    // bad surprise off it, so say so once at startup rather than leaving
    // it to the docs.
    if (opts.api_key.empty() && !is_loopback_host(opts.host)) {
        std::cerr << "chimera serve: WARNING: bound to " << opts.host
                  << " with no --api-key; every route is unauthenticated, including "
                     "POST /v1/chimera/shutdown"
                  << (opts.persist_chats
                        ? " and the /v1/chats history endpoints"
                        : "")
                  << ". Pass --api-key, or bind to 127.0.0.1 and put a proxy in front.\n";
    }
    if (opts.api_key.empty() && opts.cors_origins == "*") {
        std::cerr << "chimera serve: WARNING: --cors-origins '*' with no --api-key; "
                     "any web page open in a local browser can call every route.\n";
    }

    // Blocks on the main thread until request_stop terminates the task
    // queue. Worker tasks run on threads owned by server_context; HTTP
    // requests run on threads owned by cpp-httplib inside ctx_http.
    if (!stop_requested.load()) ctx_server.start_loop();

    // Let the shutdown route's 202 reach the client before the listener closes.
    if (shutdown_via_http.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(k_shutdown_delay_ms));
    }
    clean_up();
    ctx_http.join();
    // Wait for the secondary loops to return before tearing down their
    // owning unique_ptrs. request_stop's terminate() is lost if it landed
    // before the loop thread reached start_loop(), so repeat it.
    for (SecondaryServerCtx * sec : { emb_ctx.get(), rrk_ctx.get() }) {
        if (!sec || !sec->loop.joinable()) continue;
        while (!sec->loop_done.load()) {
            sec->ctx->terminate();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        sec->loop.join();
    }
    return 0;
}
