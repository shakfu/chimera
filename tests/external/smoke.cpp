// smoke.cpp - external-consumer smoke test for the three-archive link
// contract (libchimera.a + libchimera_thirdparty.a + libchimera_ggml.a).
//
// What this proves end-to-end:
//   1. All three archives are link-complete (no undefined references).
//   2. The platform whole-archive wrapper on libchimera_ggml.a is
//      doing its job: ggml backends self-register at static init time,
//      so ggml_backend_dev_count() must return >= 1 (CPU) and typically
//      more (Metal on macOS, CUDA on Linux, ...).
//   3. chimera's own symbols resolve: we call a no-op chimera helper
//      to force a reference into libchimera.a.
//   4. (Optional, gated on CHIMERA_SMOKE_MODEL=<path/to/model.gguf>)
//      Actually load a model and run llama_process() once. This proves
//      the linked library can produce compute, not just symbols and
//      backend registrations.
//
// Build via tests/external/CMakeLists.txt. This file is intentionally
// trivial - the link line is the test, not the code.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

#include "chimera.h"
#include "chimera_llama_load_mode.h"
#ifdef CHIMERA_HAS_SD
#include "chimera_sd.h"
#endif

namespace {

int g_failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// (0) Pure-function probes for the two upstream-API translation layers.
// These need no model, so they run on every invocation — and because they
// return before the "inference probe: SKIP" line is printed, a failure here
// is reported as a real failure rather than being folded into ctest's
// Skipped outcome for the model-gated section below.

// llama.cpp b10107 replaced llama_model_params::use_mmap / ::use_mlock with
// `enum llama_load_mode`. chimera keeps the booleans and adds a --load-mode
// string; this pins the mapping between the two.
void probe_load_mode() {
    check(chimera_llama_load_mode("", true,  false) == LLAMA_LOAD_MODE_MMAP,
          "load_mode: default (mmap on, mlock off) should be MMAP");
    check(chimera_llama_load_mode("", false, false) == LLAMA_LOAD_MODE_NONE,
          "load_mode: --no-mmap should be NONE");
    // --mlock wins over the mmap flag either way, matching upstream's own
    // deprecated-flag shim. Since v0.3.0 LLAMA_LOAD_MODE_MLOCK no longer
    // implies mmap -- that is now LLAMA_LOAD_MODE_MMAP_MLOCK -- and upstream's
    // shim moved with it, so chimera keeps tracking it.
    check(chimera_llama_load_mode("", true,  true) == LLAMA_LOAD_MODE_MLOCK,
          "load_mode: --mlock should be MLOCK");
    check(chimera_llama_load_mode("", false, true) == LLAMA_LOAD_MODE_MLOCK,
          "load_mode: --mlock should beat --no-mmap");

    // An explicit --load-mode overrides both booleans.
    check(chimera_llama_load_mode("none",  true, true) == LLAMA_LOAD_MODE_NONE,
          "load_mode: explicit 'none' should override the booleans");
    check(chimera_llama_load_mode("mmap",  false, true) == LLAMA_LOAD_MODE_MMAP,
          "load_mode: explicit 'mmap' should override the booleans");
    check(chimera_llama_load_mode("mlock", false, false) == LLAMA_LOAD_MODE_MLOCK,
          "load_mode: explicit 'mlock' should override the booleans");
    // auto, mmap+mlock and dio are reachable only through --load-mode.
    check(chimera_llama_load_mode("auto",  false, true) == LLAMA_LOAD_MODE_AUTO,
          "load_mode: explicit 'auto' should map to AUTO");
    check(chimera_llama_load_mode("mmap+mlock", false, false) == LLAMA_LOAD_MODE_MMAP_MLOCK,
          "load_mode: explicit 'mmap+mlock' should map to MMAP_MLOCK");
    check(chimera_llama_load_mode("dio",   true, false) == LLAMA_LOAD_MODE_DIRECT_IO,
          "load_mode: explicit 'dio' should map to DIRECT_IO");

    // An unknown name must be rejected, not silently defaulted.
    bool threw_bad_input = false;
    try {
        (void)chimera_llama_load_mode("bogus", true, false);
    } catch (const ChimeraError & e) {
        threw_bad_input = e.code() == ExitCode::BadInput;
    } catch (...) {
    }
    check(threw_bad_input, "load_mode: unknown name should throw BadInput");
}

#ifdef CHIMERA_HAS_SD
// sd master-795 folded increase_ref_index / auto_resize_ref_image into the
// ref_image_args key=value string. Pin the composition and, critically, the
// ordering: sd applies pairs left to right, so the flags must land AFTER the
// caller's passthrough string to override a colliding key.
void probe_ref_image_args() {
    chimera_sd::GenerateRequest req;
    check(chimera_sd::build_ref_image_args(req).empty(),
          "ref_image_args: defaults should produce an empty string");

    req.increase_ref_index = true;
    check(chimera_sd::build_ref_image_args(req) == "ref_index_mode=increase",
          "ref_image_args: --increase-ref-index alone");

    req.increase_ref_index = false;
    req.disable_auto_resize_ref_image = true;
    check(chimera_sd::build_ref_image_args(req) == "resize_before_vae=0",
          "ref_image_args: --no-auto-resize-ref-image alone");

    req.increase_ref_index = true;
    check(chimera_sd::build_ref_image_args(req) ==
              "ref_index_mode=increase,resize_before_vae=0",
          "ref_image_args: both flags should be comma-joined");

    req.increase_ref_index = false;
    req.disable_auto_resize_ref_image = false;
    req.ref_image_args = "preset=qwen,vlm_size=512";
    check(chimera_sd::build_ref_image_args(req) == "preset=qwen,vlm_size=512",
          "ref_image_args: passthrough should survive verbatim");

    req.increase_ref_index = true;
    req.disable_auto_resize_ref_image = true;
    check(chimera_sd::build_ref_image_args(req) ==
              "preset=qwen,vlm_size=512,ref_index_mode=increase,resize_before_vae=0",
          "ref_image_args: flags must be appended after the passthrough");

    // A colliding key: the flag is appended last, so sd resolves it to the flag.
    req.disable_auto_resize_ref_image = false;
    req.ref_image_args = "ref_index_mode=decrease";
    check(chimera_sd::build_ref_image_args(req) ==
              "ref_index_mode=decrease,ref_index_mode=increase",
          "ref_image_args: flag must come after a colliding passthrough key");
}

// sd master-700 replaced the per-component "keep on CPU" booleans with two
// assignment specs. Pin the composition and the ordering: sd's parser is
// last-wins per key, so an explicit --backend / --params-backend must land
// AFTER the flag-derived assignments to override them.
void probe_backend_specs() {
    chimera_sd::LoadParams lp;
    check(chimera_sd::build_backend_spec(lp).empty(),
          "backend_spec: defaults should produce an empty string");
    check(chimera_sd::build_params_backend_spec(lp).empty(),
          "params_backend_spec: defaults should produce an empty string");

    // The three deprecated flags are *compute* placements, per upstream's own
    // deprecation text ("use --backend te=cpu"). They must never reach
    // params_backend, and never reach max_vram.
    lp.keep_clip_on_cpu = true;
    check(chimera_sd::build_backend_spec(lp) == "te=cpu",
          "backend_spec: --clip-on-cpu alone");
    check(chimera_sd::build_params_backend_spec(lp).empty(),
          "backend_spec: --clip-on-cpu must not touch params_backend");

    lp.keep_vae_on_cpu = true;
    lp.keep_control_net_on_cpu = true;
    check(chimera_sd::build_backend_spec(lp) == "te=cpu,vae=cpu,controlnet=cpu",
          "backend_spec: all three CPU flags should be comma-joined");

    // --offload-to-cpu is a residency placement, so it composes into the other
    // spec and the two are independent.
    lp = {};
    lp.offload_to_cpu = true;
    check(chimera_sd::build_params_backend_spec(lp) == "*=cpu",
          "params_backend_spec: --offload-to-cpu alone");
    check(chimera_sd::build_backend_spec(lp).empty(),
          "params_backend_spec: --offload-to-cpu must not touch backend");

    // Explicit specs pass through verbatim when no boolean is set...
    lp = {};
    lp.backend = "diffusion=cuda0,te=cpu";
    lp.params_backend = "te=cpu";
    check(chimera_sd::build_backend_spec(lp) == "diffusion=cuda0,te=cpu",
          "backend_spec: --backend passthrough should survive verbatim");
    check(chimera_sd::build_params_backend_spec(lp) == "te=cpu",
          "params_backend_spec: --params-backend passthrough should survive verbatim");

    // ...and come last when one is, so sd resolves the collision to the
    // explicit spec rather than to the coarse boolean.
    lp.keep_vae_on_cpu = true;
    lp.offload_to_cpu  = true;
    check(chimera_sd::build_backend_spec(lp) == "vae=cpu,diffusion=cuda0,te=cpu",
          "backend_spec: --backend must be appended after the boolean flags");
    check(chimera_sd::build_params_backend_spec(lp) == "*=cpu,te=cpu",
          "params_backend_spec: --params-backend must be appended after --offload-to-cpu");
}
#endif

}  // namespace

int main() {
    // (1) ggml side: count registered backend devices. If the whole-
    // archive wrapper was forgotten the CPU backend constructor would
    // never run and this returns 0, which is the canonical "silent
    // backend disappearance" failure mode the doc warns about.
    const size_t devs = ggml_backend_dev_count();
    std::printf("ggml_backend_dev_count = %zu\n", devs);
    if (devs == 0) {
        std::fprintf(stderr, "FAIL: no ggml backends registered - "
                             "whole-archive wrapper missing?\n");
        return 1;
    }

    // (2) llama side: a cheap symbol-resolution probe. Returns a
    // pointer to a static string describing CPU features the build
    // was compiled with. Forces a reference into libllama.a.
    std::printf("llama_print_system_info:\n  %s\n", llama_print_system_info());

    // (3) chimera side: pull in a chimera symbol so the link includes
    // libchimera.a. CHIMERA_VERSION is a PUBLIC compile define on
    // chimera_lib, but a macro alone doesn't force a link reference.
    // Calling a real function does. These two are cheap no-ops.
#ifdef CHIMERA_HAS_WHISPER
    chimera_silence_whisper_log();
    chimera_restore_whisper_log();
#endif
#ifdef CHIMERA_HAS_SD
    chimera_silence_sd_log();
    chimera_restore_sd_log();
#endif

    std::printf("chimera version: %s\n", CHIMERA_VERSION);

    // (3b) Model-free probes of the upstream-API translation layers. Must
    // run (and bail) before the SKIP line below, or ctest folds a genuine
    // failure into the model-gated Skipped outcome.
    probe_load_mode();
#ifdef CHIMERA_HAS_SD
    probe_ref_image_args();
    probe_backend_specs();
#endif
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: %d translation-layer check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("translation-layer probes: OK\n");

    // (4) Optional inference probe. Gated on CHIMERA_SMOKE_MODEL so the
    // test stays runnable on machines without a model file. The point
    // here is to exercise a real compute path through the linked
    // library, not to validate inference quality.
    const char * model_path = std::getenv("CHIMERA_SMOKE_MODEL");
    if (model_path == nullptr || std::strlen(model_path) == 0) {
        std::printf("inference probe: SKIP (set CHIMERA_SMOKE_MODEL to enable)\n");
        std::printf("PASS\n");
        return 0;
    }

    std::printf("inference probe: loading %s\n", model_path);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    // n_gpu_layers=0 keeps the test deterministic across hardware - we
    // are proving the link works, not benchmarking the GPU path. The
    // CPU backend is registered via the same whole-archive contract.
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "FAIL: llama_model_load_from_file returned null\n");
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 256;
    cparams.n_batch = 256;
    cparams.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "FAIL: llama_init_from_model returned null\n");
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const char * prompt = "Hello";
    // Two-call tokenize: first to size, then to fill.
    int32_t n_tokens = -llama_tokenize(vocab, prompt, (int32_t)std::strlen(prompt),
                                       nullptr, 0, /*add_special=*/true,
                                       /*parse_special=*/false);
    std::vector<llama_token> tokens(n_tokens);
    n_tokens = llama_tokenize(vocab, prompt, (int32_t)std::strlen(prompt),
                              tokens.data(), (int32_t)tokens.size(),
                              /*add_special=*/true, /*parse_special=*/false);
    if (n_tokens <= 0) {
        std::fprintf(stderr, "FAIL: llama_tokenize returned %d\n", (int)n_tokens);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    std::printf("inference probe: tokenized to %d tokens\n", (int)n_tokens);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t   idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_batch_ext_free(batch);
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: llama_process returned %d\n", (int)rc);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    // Validate output. A generative model populates logits, an
    // embedding model run with embeddings=true populates embeddings.
    // We do not know which kind the caller passed, so try logits
    // first and fall through to embeddings if logits are empty (an
    // embedding model with default cparams returns a zero-filled
    // logits buffer, not null - we have to detect by content).
    auto scan = [](const float * buf, int n, int & finite, float & max_abs) {
        finite = 0;
        max_abs = 0.0f;
        if (buf == nullptr) return;
        for (int i = 0; i < n; ++i) {
            if (std::isfinite(buf[i])) {
                ++finite;
                if (std::fabs(buf[i]) > max_abs) max_abs = std::fabs(buf[i]);
            }
        }
    };

    const float * out = llama_get_logits_ith(ctx, n_tokens - 1);
    const char * out_kind = "logits";
    int out_n = llama_vocab_n_tokens(vocab);
    int n_finite = 0;
    float max_abs = 0.0f;
    scan(out, out_n, n_finite, max_abs);

    // Empty logits buffer? Try the embedding side.
    if (out == nullptr || max_abs == 0.0f) {
        const float * emb = llama_get_embeddings_seq(ctx, 0);
        if (emb == nullptr) {
            emb = llama_get_embeddings_ith(ctx, n_tokens - 1);
        }
        if (emb != nullptr) {
            out = emb;
            out_kind = "embeddings";
            out_n = llama_model_n_embd(model);
            scan(out, out_n, n_finite, max_abs);
        }
    }

    if (out == nullptr) {
        std::fprintf(stderr, "FAIL: no logits or embeddings produced\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    std::printf("inference probe: produced %s, n=%d, finite=%d/%d, max|x|=%g\n",
                out_kind, out_n, n_finite, out_n, (double)max_abs);
    if (n_finite != out_n) {
        std::fprintf(stderr, "FAIL: non-finite values in output - broken backend kernel?\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    if (max_abs == 0.0f) {
        std::fprintf(stderr, "FAIL: output is all zeros - backend did not actually compute. "
                             "If this is an embedding model, the consumer must run it with "
                             "cparams.embeddings = true; this smoke test uses defaults.\n");
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    std::printf("PASS\n");
    return 0;
}
