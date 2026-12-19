#include "llama_nif.h"
#include <fine.hpp>
#include <llama.h>
#include <ggml-backend.h>
#include "json-schema-to-grammar.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
// Staging API: llama_model_target_layer_ids{,_n}, to validate a DFlash drafter
// before upstream's constructor asserts on it. decision.cpp includes it the same way.
#include "../../vendor/llama.cpp/src/llama-ext.h"
#include <cctype>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cerrno>
#include <cstdlib>
#include <optional>
#include <thread>
#include <unordered_set>

// The ggml RPC backend is opt-in at build time (LLAMA_RPC=1). GGML_USE_RPC is
// set by the Makefile, not inherited from cmake: ggml puts it on the `ggml`
// target as a PUBLIC definition, and this translation unit is compiled by hand
// with only -I flags.
#ifdef GGML_USE_RPC
#include <ggml-rpc.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#endif

using namespace llama_cpp_ex;

// --- Resource registrations ---

FINE_RESOURCE(LlamaModel);
FINE_RESOURCE(LlamaContext);
FINE_RESOURCE(LlamaSampler);
FINE_RESOURCE(LlamaSpeculative);
FINE_RESOURCE(CancelFlag);
FINE_RESOURCE(LlamaDecision);
FINE_RESOURCE(LlamaChatSession);

// --- Teardown at VM exit (#116) ---
//
// The BEAM does not run NIF resource destructors when it halts, so a model or
// context still referenced at that point (persistent_term, ETS, any process
// alive at halt) still owns its Metal buffers when exit(3) runs C++ static
// destructors. llama.cpp's Metal device lives in a function-local static
// (ggml_metal_device_get, ggml-metal-device.cpp), and its destructor asserts
// that no residency set is left (GGML_ASSERT([rsets->data count] == 0)), so
// the VM aborted with exit 134 instead of exiting with its own status.
// Residency sets exist only in builds against the macOS 15 SDK, which the
// precompiled Metal NIF has used since v0.8.63 (macos-15 runners); local
// builds always had them.
//
// free_live_resources_at_exit frees every tracked resource first. It is an
// atexit handler registered *after* the first model, context and speculative
// session exist, i.e. after the ggml statics those allocations construct, so
// the C++ rule that handlers and static destructors run in reverse order of
// registration puts it ahead of them.
//
// Freeing must not happen under a running NIF call, so every NIF is wrapped in
// NifCall (LLAMA_NIF below): the hook sets g_exiting, new calls are refused,
// generation loops, the decode abort callback and model loading stop on the
// flag, and the hook waits for the running calls to return. If one has not
// returned by the deadline it frees nothing, which leaves the old behaviour
// rather than a use-after-free.
namespace {

std::atomic<bool> g_exiting{false};
std::atomic<int64_t> g_in_flight{0};

struct LiveResources {
    std::recursive_mutex mutex;
    std::unordered_set<LlamaModel*> models;
    std::unordered_set<LlamaContext*> contexts;
    std::unordered_set<LlamaSpeculative*> speculatives;
};

// Heap-allocated and never destroyed: it must outlive every static destructor
// that could run before the exit hook.
LiveResources& live_resources() {
    static LiveResources* resources = new LiveResources();
    return *resources;
}

// Sequentially consistent on both sides: either the hook sees the increment and
// waits for this call, or this call sees g_exiting and backs out.
struct NifCall {
    bool entered;

    NifCall() {
        g_in_flight.fetch_add(1);
        entered = !g_exiting.load();
        if (!entered) g_in_flight.fetch_sub(1);
    }
    ~NifCall() {
        if (entered) g_in_flight.fetch_sub(1);
    }

    NifCall(const NifCall&) = delete;
    NifCall& operator=(const NifCall&) = delete;
};

[[maybe_unused]] void free_live_resources_at_exit() {
    if (g_exiting.exchange(true)) return; // registered more than once

    // Wait for every running NIF call (including Server's dirty-CPU decode
    // threads) to exit ggml/llama.cpp BEFORE C++ static destructors tear down
    // the backend registry. Applies on all platforms — on Linux CPU, halting
    // while a Server tick is mid-decode otherwise segfaults (exit 139) when
    // static destructors free backend state under the worker thread.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (g_in_flight.load() > 0) {
        if (std::chrono::steady_clock::now() >= deadline) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

#ifdef __APPLE__
    auto& live = live_resources();
    std::lock_guard<std::recursive_mutex> lock(live.mutex);
    // Speculative sessions own draft contexts of their own. A context created
    // with ctx_other (gemma4-assistant) uses the other one until it is freed.
    for (auto* s : live.speculatives) s->release();
    for (auto* c : live.contexts) {
        if (c->has_ctx_other) c->release();
    }
    for (auto* c : live.contexts) c->release();
    for (auto* m : live.models) m->release();
#endif
}

// Registers the exit hook after an allocation that may have constructed new
// ggml statics (see above). Each call site passes its own flag, so it is
// registered at most once per kind of allocation; the hook ignores repeat runs.
//
// On Apple, also forces every Metal device's buffer types to initialize before
// the hook is registered so atexit runs in reverse order (ahead of their
// static destructors). On non-Apple platforms the hook still drains in-flight
// NIFs before C++ static destructors run.
void arm_exit_hook(std::once_flag& once) {
    std::call_once(once, [] {
#ifdef __APPLE__
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "MTL") == 0) {
                ggml_backend_dev_buffer_type(dev);
                ggml_backend_dev_host_buffer_type(dev);
            }
        }
#endif
        std::atexit(free_live_resources_at_exit);
    });
}

} // namespace

namespace llama_cpp_ex::live {
std::recursive_mutex& mutex() { return live_resources().mutex; }
void add(LlamaModel* m) {
    std::lock_guard<std::recursive_mutex> lock(mutex());
    live_resources().models.insert(m);
}
void remove(LlamaModel* m) { live_resources().models.erase(m); }
void add(LlamaContext* c) {
    std::lock_guard<std::recursive_mutex> lock(mutex());
    live_resources().contexts.insert(c);
}
void remove(LlamaContext* c) { live_resources().contexts.erase(c); }
void add(LlamaSpeculative* s) {
    std::lock_guard<std::recursive_mutex> lock(mutex());
    live_resources().speculatives.insert(s);
}
void remove(LlamaSpeculative* s) { live_resources().speculatives.erase(s); }
} // namespace llama_cpp_ex::live

// fine's FINE_NIF with a NifCall around the call. Every NIF in this file uses
// it, so none can be running when the exit hook frees resources.
#define LLAMA_NIF(name, flags)                                                 \
    static ERL_NIF_TERM name##_nif(ErlNifEnv* env, int argc,                   \
                                   const ERL_NIF_TERM argv[]) {                \
        NifCall call;                                                          \
        if (!call.entered) {                                                   \
            return enif_raise_exception(env, enif_make_atom(env, "vm_exiting")); \
        }                                                                      \
        return fine::nif(env, argc, argv, name);                               \
    }                                                                          \
    auto __nif_registration_##name = fine::Registration::register_nif(         \
        {#name, fine::nif_arity(name), name##_nif, flags});                    \
    static_assert(true, "require a semicolon after the macro")

// --- Error atoms ---
//
// Declared at namespace scope so fine interns the terms during NIF load.
namespace atoms {
inline auto invalid_seq_id  = fine::Atom("invalid_seq_id");
inline auto invalid_index   = fine::Atom("invalid_index");
inline auto invalid_grammar = fine::Atom("invalid_grammar");
inline auto invalid_state   = fine::Atom("invalid_state");
inline auto unsupported     = fine::Atom("unsupported");
inline auto rpc_unsupported = fine::Atom("rpc_unsupported");
inline auto unreachable     = fine::Atom("unreachable");
inline auto no_devices      = fine::Atom("no_devices");
inline auto bind_timeout    = fine::Atom("bind_timeout");
} // namespace atoms

// --- Logging ---
//
// llama.cpp's default log callback writes every message to stderr, DEBUG
// included: a lazy tool-call grammar alone logged "Grammar still awaiting
// trigger" once per generated token. This callback drops what is below the
// level LlamaCppEx.set_log_level/1 sets, INFO by default, so the default
// output is what it was minus DEBUG. Installed for llama and ggml (one call
// sets both) when the library is loaded, before any model is.
namespace {

// Lowest ggml_log_level that is printed. GGML_LOG_LEVEL_CONT (above ERROR)
// prints nothing.
std::atomic<int> g_log_min{GGML_LOG_LEVEL_INFO};

// A CONT message continues the previous one on its thread, so it takes that
// message's level.
thread_local int t_log_last = GGML_LOG_LEVEL_INFO;

void log_callback(ggml_log_level level, const char* text, void* /*user_data*/) {
    int effective = level;
    if (level == GGML_LOG_LEVEL_CONT) {
        effective = t_log_last;
    } else {
        // LLAMA_LOG(...) (model summaries) logs at NONE; treat it as INFO.
        if (level == GGML_LOG_LEVEL_NONE) {
            effective = GGML_LOG_LEVEL_INFO;
        }
        t_log_last = effective;
    }
    if (effective >= g_log_min.load(std::memory_order_relaxed)) {
        fputs(text, stderr);
    }
}

[[maybe_unused]] const bool log_callback_installed = (llama_log_set(log_callback, nullptr), true);

} // namespace

// min_level: the lowest ggml_log_level printed (GGML_LOG_LEVEL_CONT for none).
// common_threshold: common_log's verbosity threshold, for the chat-template
// code's own logger, which compares each message's verbosity against it.
fine::Ok<> log_set_level(ErlNifEnv* env, int64_t min_level, int64_t common_threshold) {
    g_log_min.store(static_cast<int>(min_level), std::memory_order_relaxed);
    // An int store; common documents the setter as not thread-safe because a
    // concurrent reader may see the old value for one message.
    common_log_set_verbosity_thold(static_cast<int>(common_threshold));
    return fine::Ok();
}
LLAMA_NIF(log_set_level, 0);

// --- Input validation at the NIF boundary ---
//
// llama.cpp's GGML_ASSERT is never NDEBUG-gated, so it calls ggml_abort() ->
// abort(). That takes down the whole BEAM: no exception, no supervisor, no
// crash report. Every value crossing this boundary comes from Elixir, so every
// one has to be bounded — but by exactly one of two mechanisms, and knowing
// which is why the guard set below is what it is:
//
//   1. Values that reach a `llama_memory_*` or `llama_state_seq_*` call
//      DIRECTLY are bounded here. Those functions assert on their arguments,
//      and nothing upstream sees the value first.
//
//   2. Values carried INSIDE a batch are bounded by upstream's
//      `llama_batch_ext_add_token` (vendor/llama.cpp/src/llama-batch.cpp),
//      which refuses a seq id outside [0, n_seq_max), a token id outside the
//      vocabulary and an entry past n_batch with an error code rather than an
//      assert; `TokenBatch::add` turns that into `{:error, _}`. Positions are
//      checked by `llama_batch_allocr::init` at decode time, which returns
//      false, so `llama_process` returns non-zero. Those checks are
//      load-bearing and invisible from this file, which is part of why the
//      three unguarded sites in category 1 (embed_decode, embed_batch_decode,
//      batch_eval_sample's purge list) looked closed: their neighbours really
//      were safe, for a reason nobody had written down.
//
// `test/nif_guards_test.exs` enumerates both categories and is checked against
// LlamaCppEx.NIF's own source, so a new seq_id-taking NIF cannot be added
// without classifying it.

// A sequence id is valid iff 0 <= seq_id < llama_n_seq_max(ctx). Out of range
// trips GGML_ASSERT in the KV cache implementation.
static bool valid_seq_id(llama_context* ctx, int64_t seq_id) {
    return seq_id >= 0 && seq_id < static_cast<int64_t>(llama_n_seq_max(ctx));
}

// Raising variant of the above, for the NIFs whose success value is a bare
// integer or boolean. An out-of-range seq_id is a caller bug, not a recoverable
// condition, so it raises `** (ErlangError) :invalid_seq_id` rather than
// widening a hot-path return type into a tuple — `sampler_sample/2` runs once
// per generated token. Either way the VM survives, which is the whole point:
// the unguarded path was GGML_ASSERT -> abort().
static void check_seq_id(ErlNifEnv* env, llama_context* ctx, int64_t seq_id) {
    if (!valid_seq_id(ctx, seq_id)) {
        fine::raise(env, atoms::invalid_seq_id);
    }
}

// String form of the same predicate, for the NIFs whose error type is a message
// rather than an atom. One definition of "valid", two error shapes — the shape
// follows the NIF's existing return type so adding a guard is never a breaking
// change.
static std::string invalid_seq_id_message(llama_context* ctx, int64_t seq_id) {
    return "invalid seq_id " + std::to_string(seq_id) +
           " (must be 0 <= seq_id < " + std::to_string(llama_n_seq_max(ctx)) + ")";
}

// Single choke point for every target decode in this file, so the recorded
// batch shape cannot drift from reality as decode paths are added. Only a
// successful decode publishes a new shape; a failed one leaves the previous
// logits (and therefore the previous shape) in place.
//
// This claim was false for seven direct `llama_decode` calls (the two streaming
// generators, the blocking `generate`, and the MTP prefill/verify/rollback), and
// false in the *permissive* direction: `sampler_sample_at`'s bound was computed
// from a stale batch, so it accepted indices upstream would abort on. A
// permissively-stale bound is worse than no bound because it reads as safe.
// Every decode in this translation unit now goes through here; the only ones
// that do not are inside upstream's `common_speculative_*`, which run on the
// draft context and are never sampled through this boundary, and the decision
// engine's, which forgets the shape (decision_decide).
static int decode_tracked(LlamaContext& c, TokenBatch& batch) {
    int ret = llama_process(c.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (ret == 0) {
        c.record_batch(batch);
    }
    return ret;
}

// Appends `tokens` to sequence 0 after the last position it holds, in n_batch
// chunks, with logits for the final token only: llama_batch_get_one's append
// semantics without its logit row per chunk. Returns llama_process's code; a
// token the batch refuses returns -1 with `err` set.
static int decode_append(LlamaContext& c, const llama_token* tokens, size_t n_tokens,
                         std::string& err) {
    const llama_pos start = llama_memory_seq_pos_max(llama_get_memory(c.ctx), 0) + 1;
    TokenBatch& batch = c.fresh_batch();
    const size_t n_batch = static_cast<size_t>(batch.n_batch());

    for (size_t i = 0; i < n_tokens; i += n_batch) {
        const size_t n = std::min(n_tokens - i, n_batch);
        batch.clear();
        for (size_t j = 0; j < n; j++) {
            if (auto e = batch.add(tokens[i + j], start + static_cast<llama_pos>(i + j), 0,
                                   i + j == n_tokens - 1)) {
                err = std::move(*e);
                return -1;
            }
        }
        const int ret = decode_tracked(c, batch);
        if (ret != 0) {
            return ret;
        }
    }
    return 0;
}

// The message for a failed decode_append / decode_tracked.
static std::string decode_error(const char* what, int ret, const std::string& err) {
    return err.empty() ? std::string(what) + " failed with code: " + std::to_string(ret)
                       : std::string(what) + " failed: " + err;
}

// MTP: one entry into both the target's decode batch and the common_batch the
// speculative state is fed (common_speculative_process only takes a
// common_batch), so the two cannot drift apart.
static std::optional<std::string> mtp_push(TokenBatch& b, common_batch& mirror,
                                           llama_token id, llama_pos pos,
                                           llama_seq_id seq_id, bool output) {
    auto err = b.add(id, pos, seq_id, output);
    if (!err) {
        mirror.add(id, pos, seq_id, output);
    }
    return err;
}

// Same rationale as check_seq_id: an out-of-range logits index is a caller bug,
// and the alternative to raising is abort().
static void check_logits_idx(ErlNifEnv* env, const LlamaContext& c, int64_t idx) {
    if (!c.valid_logits_idx(idx)) {
        fine::raise(env, atoms::invalid_index);
    }
}

// The NIFs that decode and then sample in one call reject a pooled-embeddings
// context up front (see LlamaContext::pooled_embeddings): its first sample
// would abort the VM.
static const std::string kNoLogitsMessage =
    "context has no logits: it extracts pooled embeddings "
    "(embeddings: true with a pooling_type other than :none)";

// Bounds for untrusted grammar and JSON-schema text. Both of llama.cpp's
// parsers are recursive descent over the input text, so the text's nesting
// depth bounds the C stack depth — unbounded nesting is a stack overflow
// (SIGSEGV), which no amount of exception handling recovers from.
static constexpr size_t kMaxGrammarBytes = 1u << 20; // 1 MiB
static constexpr int    kMaxGrammarDepth = 64;
static constexpr size_t kMaxSchemaBytes  = 1u << 20; // 1 MiB
static constexpr int    kMaxSchemaDepth  = 64;

// Max `(`-grouping nesting depth in a GBNF grammar. Grouping is the only
// construct llama.cpp's parse_sequence() recurses on. Quoted literals, `[...]`
// character classes and `#` comments are skipped so a grammar like
// `root ::= "((("` is not mistaken for depth 3.
static int gbnf_group_depth(const std::string& s) {
    int depth = 0;
    int max_depth = 0;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (c == '#') {
            while (i < s.size() && s[i] != '\n') i++;
        } else if (c == '"' || c == '\'') {
            const char quote = c;
            for (i++; i < s.size() && s[i] != quote; i++) {
                if (s[i] == '\\') i++;
            }
        } else if (c == '[') {
            for (i++; i < s.size() && s[i] != ']'; i++) {
                if (s[i] == '\\') i++;
            }
        } else if (c == '(') {
            if (++depth > max_depth) max_depth = depth;
        } else if (c == ')') {
            if (depth > 0) depth--;
        }
    }
    return max_depth;
}

// Max `{`/`[` nesting depth in JSON text, skipping string literals. Bounds the
// depth of both nlohmann's parser and json_schema_to_grammar's recursion.
static int json_nesting_depth(const std::string& s) {
    int depth = 0;
    int max_depth = 0;
    for (size_t i = 0; i < s.size(); i++) {
        const char c = s[i];
        if (c == '"') {
            for (i++; i < s.size() && s[i] != '"'; i++) {
                if (s[i] == '\\') i++;
            }
        } else if (c == '{' || c == '[') {
            if (++depth > max_depth) max_depth = depth;
        } else if (c == '}' || c == ']') {
            if (depth > 0) depth--;
        }
    }
    return max_depth;
}

// RAII guard for an ErlNifEnv allocated inside a streaming NIF. The streaming
// generators throw C++ exceptions from several call sites; without this the
// unwind leaks the env (and fine's exception translation never sees the
// enif_free_env call that the happy path performs).
struct MsgEnvGuard {
    ErlNifEnv* env;

    MsgEnvGuard() : env(enif_alloc_env()) {}
    ~MsgEnvGuard() {
        if (env) enif_free_env(env);
    }

    MsgEnvGuard(const MsgEnvGuard&) = delete;
    MsgEnvGuard& operator=(const MsgEnvGuard&) = delete;

    operator ErlNifEnv*() const { return env; }
};

// --- Cancellation ---

fine::ResourcePtr<CancelFlag> cancel_flag_new(ErlNifEnv* env) {
    return fine::make_resource<CancelFlag>();
}
LLAMA_NIF(cancel_flag_new, 0);

fine::Ok<> request_cancel(ErlNifEnv* env, fine::ResourcePtr<CancelFlag> flag) {
    flag->cancelled.store(true, std::memory_order_relaxed);
    return fine::Ok();
}
LLAMA_NIF(request_cancel, 0);

static bool exit_abort_cb(void* /*data*/) {
    return g_exiting.load(std::memory_order_relaxed);
}

static bool cancel_abort_cb(void* data) {
    return static_cast<CancelFlag*>(data)->cancelled.load(std::memory_order_relaxed) ||
           g_exiting.load(std::memory_order_relaxed);
}

// Installs the flag as the context's abort callback for the duration of a
// generation loop, so a cancel interrupts even a long prefill decode
// (llama_process returns 2). Restores the default VM-exit abort callback on
// scope exit.
struct AbortCallbackScope {
    llama_context* ctx;

    AbortCallbackScope(llama_context* c, CancelFlag* flag) : ctx(c) {
        llama_set_abort_callback(ctx, cancel_abort_cb, flag);
    }
    ~AbortCallbackScope() {
        llama_set_abort_callback(ctx, exit_abort_cb, nullptr);
    }
};

// --- Backend ---

fine::Ok<> backend_init(ErlNifEnv* env) {
    llama_backend_init();
    return fine::Ok();
}
LLAMA_NIF(backend_init, 0);

fine::Ok<> backend_free(ErlNifEnv* env) {
    llama_backend_free();
    return fine::Ok();
}
LLAMA_NIF(backend_free, 0);

// --- RPC ---
//
// The ggml RPC backend puts a model's layers on another host. It is compiled in
// only when LLAMA_RPC=1; without it every function here reports
// {:error, :rpc_unsupported} so a CPU or Metal build keeps loading unchanged.
//
// Two upstream properties shape this API and neither is ours to fix:
//
//   1. RPC_STATUS_ASSERT is GGML_ABORT (ggml-rpc.cpp:30). Any peer crash,
//      network failure or malformed response terminates the OS process — the
//      whole BEAM. There is no error return, no retry, no reconnect.
//   2. Registration used to abort too: #18626 (d0132a680) moved the connect
//      and the HELLO into rpc_dispatcher::start, which GGML_ABORTed on an
//      unreachable, unparseable or version-mismatched endpoint. #30415
//      (6122b566b) made those failures return nullptr again, but upstream
//      still connects with no timeout and memoizes a registered endpoint
//      forever, so a peer that has since gone away is only found mid-load,
//      where it aborts. rpc_add_server therefore still probes the endpoint
//      itself first (rpc_probe_hello, 5 s), so a dead or mismatched node is
//      *detectable before load* and only *fatal during it*.

#ifdef GGML_USE_RPC

namespace {

// "host:port", where host may be an IPv4 literal or a name. The RPC transport
// parses the same string itself; this copy exists only for the pre-flight bind.
bool rpc_split_endpoint(const std::string& endpoint, std::string& host, std::string& port) {
    auto colon = endpoint.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 == endpoint.size()) {
        return false;
    }
    host = endpoint.substr(0, colon);
    port = endpoint.substr(colon + 1);
    return true;
}

// Bind the endpoint, then immediately give it back. ggml_backend_rpc_start_server
// returns void and never returns at all on success, so it can report neither a
// bad host nor a port already in use — it prints to stderr and the thread just
// sits there. Doing the bind here first turns the common failures into an
// errno we can hand back to Elixir. It is a TOCTOU window, which is why the
// caller still waits for the real listener afterwards.
std::string rpc_preflight_bind(const std::string& host, const std::string& port) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    addrinfo* res = nullptr;
    int rc = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
    if (rc != 0) {
        return std::string("cannot resolve ") + host + ": " + gai_strerror(rc);
    }

    std::string error = "no usable address for " + host;
    for (addrinfo* ai = res; ai; ai = ai->ai_next) {
        int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
            close(fd);
            error.clear();
            break;
        }
        error = std::string("cannot bind ") + host + ":" + port + ": " + std::strerror(errno);
        close(fd);
    }
    freeaddrinfo(res);
    return error;
}

// Wait for something to accept a connection on the endpoint. The proof that the
// detached thread actually got as far as listen(), rather than printing to
// stderr and returning. The probe is closed before any HELLO is sent; the
// server's read then fails and it loops back to accept, which is harmless.
bool rpc_wait_until_listening(const std::string& host, const std::string& port, int timeout_ms) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    for (int waited = 0; waited < timeout_ms; waited += 20) {
        addrinfo* res = nullptr;
        if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) == 0) {
            bool up = false;
            for (addrinfo* ai = res; ai && !up; ai = ai->ai_next) {
                int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
                if (fd < 0) continue;
                up = connect(fd, ai->ai_addr, ai->ai_addrlen) == 0;
                close(fd);
            }
            freeaddrinfo(res);
            if (up) return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
}

// rpc_probe_hello speaks the HELLO exchange by hand, so it has to track the
// wire layout in ggml-rpc.cpp. Upstream changes that layout only together with
// the major version (the server's "client needs upgrade to protocol v%d.x"),
// so a major bump stops the build here instead of failing every probe at run
// time.
static_assert(RPC_PROTO_MAJOR_VERSION == 12,
              "RPC protocol major changed: re-check rpc_probe_hello against "
              "rpc_msg_hello_req/rsp and RPC_CMD_HELLO in ggml-rpc.cpp");

constexpr uint8_t kRpcCmdHello = 14;      // static_assert'ed stable upstream
constexpr size_t kRpcConnCapsSize = 24;   // transport.h RPC_CONN_CAPS_SIZE
// rpc_msg_hello_rsp: major, minor, patch, flags, conn_caps[24]
constexpr size_t kRpcHelloRspSize = 4 + kRpcConnCapsSize;

bool rpc_send_all(int fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool rpc_recv_all(int fd, void* data, size_t len) {
    auto* p = static_cast<uint8_t*>(data);
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

// Connects to the endpoint and performs a TCP-only HELLO (no transport
// capabilities advertised, so the worker never starts an RDMA upgrade for it),
// then closes. True when the peer answered with a protocol the client side
// accepts — the same test negotiate_hello applies.
//
// The endpoint is parsed and resolved exactly as rpc_dispatcher::start does
// (first ':', std::stoi, IPv4 only), because anything this accepts goes on to
// that function, where every failure is an abort. A worker that dies between
// the probe and the registration still aborts; that window is upstream's.
bool rpc_probe_hello(const std::string& endpoint, int timeout_ms) {
    size_t colon = endpoint.find(':');
    if (colon == std::string::npos) return false;
    std::string host = endpoint.substr(0, colon);
    int port;
    try {
        port = std::stoi(endpoint.substr(colon + 1));
    } catch (...) {
        return false;
    }
    if (port <= 0 || port > 65535) return false;

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) != 0 || !res) {
        return false;
    }

    bool ok = false;
    for (addrinfo* ai = res; ai && !ok; ai = ai->ai_next) {
        // SOCK_CLOEXEC is Linux/BSD only; macOS has no such socket() flag.
        int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        fcntl(fd, F_SETFD, FD_CLOEXEC);

        int flags = fcntl(fd, F_GETFL, 0);
        fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int rc = connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (rc != 0 && errno == EINPROGRESS) {
            pollfd pfd{fd, POLLOUT, 0};
            int err = 0;
            socklen_t len = sizeof(err);
            rc = (poll(&pfd, 1, timeout_ms) == 1 &&
                  getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0)
                     ? 0 : -1;
        }
        if (rc != 0) {
            close(fd);
            continue;
        }
        fcntl(fd, F_SETFL, flags);
        timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        // | cmd (1) | request_size (8) | conn_caps (24, zeroed) |
        uint8_t req[1 + sizeof(uint64_t) + kRpcConnCapsSize] = {};
        req[0] = kRpcCmdHello;
        const uint64_t req_size = kRpcConnCapsSize;
        std::memcpy(req + 1, &req_size, sizeof(req_size));

        uint64_t rsp_size = 0;
        uint8_t rsp[kRpcHelloRspSize] = {};
        ok = rpc_send_all(fd, req, sizeof(req)) &&
             rpc_recv_all(fd, &rsp_size, sizeof(rsp_size)) &&
             rsp_size == kRpcHelloRspSize &&
             rpc_recv_all(fd, rsp, sizeof(rsp)) &&
             rsp[0] == RPC_PROTO_MAJOR_VERSION &&
             rsp[1] <= RPC_PROTO_MINOR_VERSION;
        close(fd);
    }
    freeaddrinfo(res);
    return ok;
}

} // namespace
#endif // GGML_USE_RPC

// Whether this build has the RPC backend compiled in.
//
// Exists so a test can assert the *exact* refusal for the build it is running on
// rather than accepting either atom. Without it, the natural way to write one
// test for both configurations is to allow {:rpc_unsupported, :unreachable} —
// which stays green when an RPC build reports :rpc_unsupported, i.e. precisely
// the stale/shared-artifact failure the Makefile's link marker exists to
// eliminate. A capability probe turns that into an exact assertion on both
// builds.
bool rpc_supported(ErlNifEnv* env) {
#ifdef GGML_USE_RPC
    return true;
#else
    return false;
#endif
}
LLAMA_NIF(rpc_supported, 0);

// Registers a remote endpoint's devices in the global ggml device registry.
//
// Deliberately a backend-level NIF next to backend_init/device_list rather than
// a twelfth model_load argument: registration mutates process-global state, not
// one model, and it has to happen before a load so that tensor placement can see
// the remote devices.
//
// Returns the number of devices the endpoint contributed. Upstream memoizes per
// endpoint, so a repeat call is a no-op and returns 0 added — but the probe
// still runs, so a registered peer that has since gone away reports
// :unreachable.
std::variant<fine::Ok<int64_t>, fine::Error<fine::Atom>>
rpc_add_server(ErlNifEnv* env, std::string endpoint) {
#ifndef GGML_USE_RPC
    (void)endpoint;
    return fine::Error(atoms::rpc_unsupported);
#else
    size_t before = ggml_backend_dev_count();

    // Upstream connects with no timeout and answers a memoized endpoint without
    // contacting it (see the top of this section), so check first.
    if (!rpc_probe_hello(endpoint, 5000)) {
        return fine::Error(atoms::unreachable);
    }

    ggml_backend_reg_t reg = ggml_backend_rpc_add_server(endpoint.c_str());
    if (!reg) {
        // An unreachable worker, or one reporting zero devices, comes back as
        // nullptr, and ggml_backend_register silently no-ops on nullptr — so without this
        // check that node simply vanishes and the model loads onto the wrong
        // devices.
        return fine::Error(atoms::unreachable);
    }

    // ggml_backend_rpc_add_server only *builds* the registration. Without this
    // second call the devices never enter ggml_backend_dev_count() and
    // device_list will not see them.
    ggml_backend_register(reg);

    return fine::Ok(static_cast<int64_t>(ggml_backend_dev_count() - before));
#endif
}
// Dirty IO: a blocking TCP connect plus the HELLO round trip.
LLAMA_NIF(rpc_add_server, ERL_NIF_DIRTY_JOB_IO_BOUND);

// Starts the worker-side RPC server. `device_names` empty means every non-CPU
// device, falling back to the CPU device, matching tools/rpc/rpc-server.cpp.
//
// Returns the device names actually being served. The server itself runs on a
// detached std::thread and never comes back: ggml_backend_rpc_start_server's
// accept loop is `while (true)` and the cleanup after it is dead code.
//
// Detaching that thread is exactly what decouples it from the scheduler that
// called us, so THIS NIF returns normally and the never-returning loop costs no
// scheduler at all. What the NIF does spend is real though: a blocking
// getaddrinfo in the pre-flight bind, another per poll iteration, and up to
// 5000 ms of connect-polling before it can honestly claim to be listening. That
// is thousands of times the ~1 ms a normal scheduler expects, and
// RPC.Server.start_link/1 is the sort of call made during application start, so
// it belongs on a dirty IO scheduler like rpc_add_server.
std::variant<fine::Ok<std::vector<std::string>>, fine::Error<fine::Atom>,
             fine::Error<std::string>>
rpc_start_server(ErlNifEnv* env, std::string endpoint, std::string cache_dir,
                 int64_t n_threads, std::vector<std::string> device_names) {
#ifndef GGML_USE_RPC
    (void)endpoint; (void)cache_dir; (void)n_threads; (void)device_names;
    return fine::Error(atoms::rpc_unsupported);
#else
    std::string host, port;
    if (!rpc_split_endpoint(endpoint, host, port)) {
        return fine::Error(std::string("endpoint must be \"host:port\", got: " + endpoint));
    }

    std::vector<ggml_backend_dev_t> devices;
    if (!device_names.empty()) {
        for (const auto& name : device_names) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
            if (!dev) {
                return fine::Error(std::string("unknown device: " + name));
            }
            devices.push_back(dev);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                devices.push_back(dev);
            }
        }
        if (devices.empty()) {
            if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
                devices.push_back(cpu);
            }
        }
    }

    if (devices.empty()) {
        return fine::Error(atoms::no_devices);
    }

    if (std::string error = rpc_preflight_bind(host, port); !error.empty()) {
        return fine::Error(error);
    }

    std::vector<std::string> served;
    served.reserve(devices.size());
    for (auto dev : devices) served.emplace_back(ggml_backend_dev_name(dev));

    // Copied into the thread: the NIF's locals are gone the moment it returns,
    // and the server outlives every one of them.
    std::thread([endpoint, cache_dir, n_threads, devices]() mutable {
        ggml_backend_rpc_start_server(endpoint.c_str(),
                                      cache_dir.empty() ? nullptr : cache_dir.c_str(),
                                      static_cast<size_t>(n_threads),
                                      devices.size(), devices.data());
    }).detach();

    // Spawning a thread is not the same as serving, and reporting :ok from the
    // spawn alone would make every misconfiguration look like a success until
    // the first client hangs.
    if (!rpc_wait_until_listening(host, port, 5000)) {
        return fine::Error(atoms::bind_timeout);
    }

    return fine::Ok(served);
#endif
}
// Dirty IO: a blocking bind, two blocking getaddrinfo calls, and a poll that can
// run for 5 s. Bounded, but nowhere near a normal scheduler's budget.
LLAMA_NIF(rpc_start_server, ERL_NIF_DIRTY_JOB_IO_BOUND);

// --- Devices ---

// Enumerates ggml backend devices for VRAM-aware placement and budgeting.
// GPU/IGPU devices receive a `gpu_index` (0-based, in device order) matching
// the index space of llama.cpp's `tensor_split`; other devices get -1.
fine::Term device_list(ErlNifEnv* env) {
    auto make_binary = [&](const char* s) -> ERL_NIF_TERM {
        size_t len = s ? std::strlen(s) : 0;
        ERL_NIF_TERM bin;
        unsigned char* data = enif_make_new_binary(env, len, &bin);
        if (len) std::memcpy(data, s, len);
        return bin;
    };

    size_t n = ggml_backend_dev_count();
    std::vector<ERL_NIF_TERM> devices;
    devices.reserve(n);

    int gpu_index = 0;
    for (size_t i = 0; i < n; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);

        size_t free_mem = 0, total_mem = 0;
        ggml_backend_dev_memory(dev, &free_mem, &total_mem);

        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char* backend = reg ? ggml_backend_reg_name(reg) : "";

        const char* type_atom;
        int this_gpu_index = -1;
        switch (ggml_backend_dev_type(dev)) {
            case GGML_BACKEND_DEVICE_TYPE_CPU:   type_atom = "cpu"; break;
            case GGML_BACKEND_DEVICE_TYPE_GPU:   type_atom = "gpu";  this_gpu_index = gpu_index++; break;
            case GGML_BACKEND_DEVICE_TYPE_IGPU:  type_atom = "igpu"; this_gpu_index = gpu_index++; break;
            case GGML_BACKEND_DEVICE_TYPE_ACCEL: type_atom = "accel"; break;
            default:                             type_atom = "other"; break;
        }

        ERL_NIF_TERM keys[8] = {
            enif_make_atom(env, "index"),
            enif_make_atom(env, "gpu_index"),
            enif_make_atom(env, "name"),
            enif_make_atom(env, "description"),
            enif_make_atom(env, "type"),
            enif_make_atom(env, "backend"),
            enif_make_atom(env, "memory_total"),
            enif_make_atom(env, "memory_free"),
        };
        ERL_NIF_TERM vals[8] = {
            enif_make_int64(env, (int64_t)i),
            enif_make_int64(env, (int64_t)this_gpu_index),
            make_binary(ggml_backend_dev_name(dev)),
            make_binary(ggml_backend_dev_description(dev)),
            enif_make_atom(env, type_atom),
            make_binary(backend),
            enif_make_uint64(env, (uint64_t)total_mem),
            enif_make_uint64(env, (uint64_t)free_mem),
        };

        ERL_NIF_TERM map;
        enif_make_map_from_arrays(env, keys, vals, 8, &map);
        devices.push_back(map);
    }

    return fine::Term(enif_make_list_from_array(env, devices.data(), (unsigned)devices.size()));
}
LLAMA_NIF(device_list, ERL_NIF_DIRTY_JOB_IO_BOUND);

// --- Model ---

std::variant<fine::Ok<fine::ResourcePtr<LlamaModel>>, fine::Error<std::string>>
model_load(ErlNifEnv* env, std::string path, int64_t n_gpu_layers, int64_t load_mode,
           int64_t main_gpu, int64_t split_mode, std::vector<double> tensor_split,
           bool vocab_only, bool check_tensors,
           bool load_mtp, std::vector<std::string> device_names) {
    if (load_mode < LLAMA_LOAD_MODE_AUTO || load_mode > LLAMA_LOAD_MODE_DIRECT_IO) {
        return fine::Error("invalid load_mode " + std::to_string(load_mode));
    }
    auto params = llama_model_default_params();
    params.n_gpu_layers = static_cast<int32_t>(n_gpu_layers);
    params.main_gpu = static_cast<int32_t>(main_gpu);
    params.split_mode = static_cast<enum llama_split_mode>(split_mode);
    // Resolved from :use_mmap / :use_mlock / :use_direct_io by
    // LlamaCppEx.Model.load/2. LLAMA_LOAD_MODE_AUTO (none of them given) is
    // upstream's default and the one that matters on an iGPU: it skips mmap
    // there (#26081), and an explicit mmap on GB10 left most loads decoding
    // ~15% slower.
    params.load_mode = static_cast<enum llama_load_mode>(load_mode);
    params.vocab_only = vocab_only;
    params.check_tensors = check_tensors;
    // Upstream defaults this to false so that non-speculative callers do not pay
    // for the MTP head's tensors (#26296). It has to be set at *load* time: the
    // layers are either read off disk here or they are absent for the model's
    // whole lifetime, and `common_speculative_init` still succeeds without them
    // — the failure surfaces much later as `verify decode failed: code=-1` from
    // the first MTP draft. `LlamaCppEx.MTP.init/2` therefore refuses a model
    // loaded without this flag rather than letting that error escape.
    params.load_mtp = load_mtp;
    // Returning false aborts the load, so a halt does not wait for it (see
    // free_live_resources_at_exit). Setting a callback replaces llama.cpp's
    // default one (src/llama.cpp), so this also prints its progress dots.
    unsigned load_percentage = 0;
    params.progress_callback_user_data = &load_percentage;
    params.progress_callback = [](float progress, void* data) {
        auto* shown = static_cast<unsigned*>(data);
        const auto percentage = static_cast<unsigned>(100 * progress);
        if (percentage > *shown) {
            *shown = percentage;
            log_callback(GGML_LOG_LEVEL_CONT, ".", nullptr);
            if (percentage >= 100) log_callback(GGML_LOG_LEVEL_CONT, "\n", nullptr);
        }
        return !g_exiting.load(std::memory_order_relaxed);
    };

    std::vector<float> ts_float;
    if (!tensor_split.empty()) {
        ts_float.reserve(tensor_split.size());
        for (auto v : tensor_split) ts_float.push_back(static_cast<float>(v));
        params.tensor_split = ts_float.data();
    }

    // llama_model_params.devices is used verbatim: no reordering, no dedup, no
    // CPU filtering (src/llama.cpp:152-176). That is the point. The default
    // path instead rebuilds the list with RPC devices at the FRONT
    // (src/llama.cpp:263-273), which does not match the ggml registry order
    // device_list reports — so with a remote device registered, tensor_split
    // silently indexes a different list than the caller was looking at.
    // Naming the devices is the only way to make placement deterministic.
    //
    // NULL-terminated, so it must outlive the load call.
    std::vector<ggml_backend_dev_t> devs;
    if (!device_names.empty()) {
        devs.reserve(device_names.size() + 1);
        for (const auto& name : device_names) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
            if (!dev) {
                std::string available;
                for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                    if (i) available += ", ";
                    available += ggml_backend_dev_name(ggml_backend_dev_get(i));
                }
                return fine::Error("unknown device: " + name + " (available: " + available + ")");
            }
            devs.push_back(dev);
        }
        devs.push_back(nullptr);
        params.devices = devs.data();
    }

    llama_model* model = llama_model_load_from_file(path.c_str(), params);
    if (!model) {
        return fine::Error(std::string("failed to load model from: " + path));
    }

    auto res = fine::make_resource<LlamaModel>(model);
    static std::once_flag exit_hook_once;
    arm_exit_hook(exit_hook_once);
    return fine::Ok(std::move(res));
}
LLAMA_NIF(model_load, ERL_NIF_DIRTY_JOB_IO_BOUND);

int64_t model_n_ctx_train(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_model_n_ctx_train(model->model);
}
LLAMA_NIF(model_n_ctx_train, 0);

int64_t model_n_embd(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_model_n_embd(model->model);
}
LLAMA_NIF(model_n_embd, 0);

// Output-side embedding width: the row width of llama_get_embeddings_*. Equal
// to `n_embd` for most architectures, but not all — embeddinggemma-2 projects
// a 512-wide hidden state to 768-wide embeddings.
int64_t model_n_embd_out(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_model_n_embd_out(model->model);
}
LLAMA_NIF(model_n_embd_out, 0);

// Row width of the NextN/MTP hidden state an MTP draft head consumes. Falls
// back to `n_embd_out` and differs from it only where the head reads a wider
// residual than the embedding output (qwen4exp, deepseek4: hc * n_embd);
// gemma4-assistant has a small `n_embd` with the target's width here.
// Upstream reads this one in speculative.cpp ("MTP input row width must match
// the target h_nextn width") and enforces the target/draft match with a
// GGML_ASSERT — an unconditional ggml_abort that takes the whole VM down
// rather than failing the call. A separate drafter GGUF is the only way to
// reach that assert, so MTP.init/2 compares this across the two models before
// it builds anything.
int64_t model_n_embd_nextn(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_model_n_embd_nextn(model->model);
}
LLAMA_NIF(model_n_embd_nextn, 0);

// Number of MTP / "next-N" prediction layers the checkpoint carries. Zero means
// the GGUF has no MTP head at all, which is a different situation from a model
// loaded with load_mtp: false: no flag can recover it, only a different file.
// Without this, asking for an MTP context on such a model surfaces as a bare
// "failed to create context" while the real reason is one line above it in
// llama.cpp's own log.
int64_t model_n_layer_nextn(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_model_n_layer_nextn(model->model);
}
LLAMA_NIF(model_n_layer_nextn, 0);

// Names of the devices the model's layers were placed on, in placement order.
std::vector<std::string> model_devices(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    std::vector<std::string> names;
    const int32_t n = llama_model_n_devices(model->model);
    for (int32_t i = 0; i < n; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model->model, i);
        if (dev) names.emplace_back(ggml_backend_dev_name(dev));
    }
    return names;
}
LLAMA_NIF(model_devices, 0);

std::string model_desc(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    char buf[256];
    llama_model_desc(model->model, buf, sizeof(buf));
    return std::string(buf);
}
LLAMA_NIF(model_desc, 0);

uint64_t model_size(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_model_size(model->model);
}
LLAMA_NIF(model_size, 0);

uint64_t model_n_params(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_model_n_params(model->model);
}
LLAMA_NIF(model_n_params, 0);

std::string model_chat_template(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    const char* tmpl = llama_model_chat_template(model->model, nullptr);
    if (tmpl) {
        return std::string(tmpl);
    }
    return std::string();
}
LLAMA_NIF(model_chat_template, 0);

// --- Vocab ---

int64_t vocab_n_tokens(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_vocab_n_tokens(model->vocab());
}
LLAMA_NIF(vocab_n_tokens, 0);

int64_t vocab_bos(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_vocab_bos(model->vocab());
}
LLAMA_NIF(vocab_bos, 0);

int64_t vocab_eos(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return llama_vocab_eos(model->vocab());
}
LLAMA_NIF(vocab_eos, 0);

bool vocab_is_eog(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model, int64_t token) {
    return llama_vocab_is_eog(model->vocab(), static_cast<llama_token>(token));
}
LLAMA_NIF(vocab_is_eog, 0);

// --- Tokenization ---

fine::Term tokenize(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaModel> model,
    std::string text,
    bool add_special,
    bool parse_special)
{
    const auto* vocab = model->vocab();
    if (text.size() > static_cast<size_t>(INT32_MAX)) {
        throw std::runtime_error("tokenization failed: text too long");
    }

    // Single-pass pre-sized buffer: UTF-8 text almost always produces <= len
    // tokens, avoiding llama_tokenize's double full-pass when probing with 0.
    const size_t guess = std::min<size_t>(text.size() + (add_special ? 2 : 0) + 16,
                                          static_cast<size_t>(INT32_MAX));
    std::vector<llama_token> tokens(guess);
    int n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()),
                           add_special, parse_special);
    if (n == INT32_MIN) {
        throw std::runtime_error("tokenization failed: too many tokens");
    }
    if (n < 0) {
        tokens.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                           tokens.data(), static_cast<int32_t>(tokens.size()),
                           add_special, parse_special);
        if (n < 0) {
            throw std::runtime_error("tokenization failed");
        }
    }

    // Build Erlang list directly from llama_token without copying to int64_t.
    ERL_NIF_TERM list = enif_make_list(env, 0);
    for (int i = n - 1; i >= 0; --i) {
        list = enif_make_list_cell(env, enif_make_int(env, tokens[i]), list);
    }
    return fine::Term(list);
}
// Dirty: measured 862 µs at 1k tokens, 8.56 ms at 10k, 137 ms at 160k — it
// crosses the 1 ms normal-scheduler budget at ~1160 prompt tokens, and it runs
// in the *caller's* process (Server.generate/3, LlamaCppEx.generate/3).
LLAMA_NIF(tokenize, ERL_NIF_DIRTY_JOB_CPU_BOUND);

std::string detokenize(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaModel> model,
    std::vector<int64_t> token_ids)
{
    const auto* vocab = model->vocab();
    if (token_ids.empty()) {
        return std::string();
    }

    // Convert int64_t to llama_token
    std::vector<llama_token> tokens;
    tokens.reserve(token_ids.size());
    for (int64_t id : token_ids) {
        tokens.push_back(static_cast<llama_token>(id));
    }

    // Single-pass pre-sized buffer (~8 bytes/token covers typical BPE/SPM pieces).
    const size_t guess = std::min<size_t>(std::max<size_t>(tokens.size() * 8, 64),
                                          static_cast<size_t>(INT32_MAX));
    std::string buf(guess, '\0');
    int n = llama_detokenize(vocab, tokens.data(), static_cast<int32_t>(tokens.size()),
                             buf.data(), static_cast<int32_t>(buf.size()), false, false);
    if (n == INT32_MIN) {
        throw std::runtime_error("detokenization failed: output too large");
    }
    if (n < 0) {
        buf.resize(static_cast<size_t>(-n));
        n = llama_detokenize(vocab, tokens.data(), static_cast<int32_t>(tokens.size()),
                             buf.data(), static_cast<int32_t>(buf.size()), false, false);
        if (n < 0) {
            throw std::runtime_error("detokenization failed");
        }
    }

    buf.resize(static_cast<size_t>(n));
    return buf;
}
// Dirty: same class as tokenize — measured 1.38 ms at 160k tokens.
LLAMA_NIF(detokenize, ERL_NIF_DIRTY_JOB_CPU_BOUND);

std::string token_to_piece(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model, int64_t token) {
    const auto* vocab = model->vocab();
    char buf[1024];
    int n = llama_token_to_piece(vocab, static_cast<llama_token>(token),
                                  buf, sizeof(buf), 0, false);

    if (n < 0) {
        // Buffer too small, allocate larger
        std::vector<char> large_buf(-n);
        n = llama_token_to_piece(vocab, static_cast<llama_token>(token),
                                  large_buf.data(), large_buf.size(), 0, false);
        return std::string(large_buf.data(), std::max(0, n));
    }

    return std::string(buf, n);
}
LLAMA_NIF(token_to_piece, 0);

// --- Context ---

std::variant<fine::Ok<fine::ResourcePtr<LlamaContext>>, fine::Error<std::string>>
context_create(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaModel> model,
    int64_t n_ctx,
    int64_t n_batch,
    int64_t n_ubatch,
    int64_t n_threads,
    int64_t n_threads_batch,
    bool embeddings,
    int64_t pooling_type,
    int64_t n_seq_max,
    // KV cache quantization
    int64_t type_k,
    int64_t type_v,
    // Flash attention & GPU offload
    int64_t flash_attn,
    bool offload_kqv,
    bool op_offload,
    // RoPE scaling
    int64_t rope_scaling_type,
    double rope_freq_base,
    double rope_freq_scale,
    double yarn_ext_factor,
    double yarn_attn_factor,
    double yarn_beta_fast,
    double yarn_beta_slow,
    int64_t yarn_orig_ctx,
    // Misc
    int64_t attention_type,
    bool no_perf,
    bool swa_full,
    bool kv_unified,
    // Speculative decoding / MTP
    int64_t ctx_type,
    int64_t n_rs_seq,
    std::optional<fine::ResourcePtr<LlamaContext>> ctx_other,
    // Output limits & MoE host-spill cache
    int64_t n_outputs_max,
    int64_t n_outputs_max_per_seq,
    int64_t moe_cache_size,
    double moe_cache_cpu_share)
{
    auto params = llama_context_default_params();
    params.n_ctx                 = static_cast<uint32_t>(n_ctx);
    params.n_batch               = static_cast<uint32_t>(n_batch);
    params.n_ubatch              = static_cast<uint32_t>(n_ubatch);
    params.n_threads             = static_cast<int32_t>(n_threads);
    params.n_threads_batch       = static_cast<int32_t>(n_threads_batch);
    params.embeddings            = embeddings;
    params.pooling_type          = static_cast<enum llama_pooling_type>(pooling_type);
    if (n_outputs_max > 0) {
        params.n_outputs_max = static_cast<uint32_t>(n_outputs_max);
    }
    if (n_outputs_max_per_seq > 0) {
        params.n_outputs_max_per_seq = static_cast<uint32_t>(n_outputs_max_per_seq);
    }
    if (moe_cache_size > 0) {
        params.moe_cache_size = static_cast<size_t>(moe_cache_size);
    }
    params.moe_cache_cpu_share = static_cast<float>(moe_cache_cpu_share);

    if (n_seq_max > 0) {
        params.n_seq_max = static_cast<uint32_t>(n_seq_max);
    }

    // KV cache quantization
    params.type_k = static_cast<enum ggml_type>(type_k);
    params.type_v = static_cast<enum ggml_type>(type_v);

    // Flash attention & GPU offload
    params.flash_attn_type = static_cast<enum llama_flash_attn_type>(flash_attn);
    params.offload_kqv     = offload_kqv;
    params.op_offload      = op_offload;

    // RoPE scaling
    params.rope_scaling_type = static_cast<enum llama_rope_scaling_type>(rope_scaling_type);
    params.rope_freq_base    = static_cast<float>(rope_freq_base);
    params.rope_freq_scale   = static_cast<float>(rope_freq_scale);
    params.yarn_ext_factor   = static_cast<float>(yarn_ext_factor);
    params.yarn_attn_factor  = static_cast<float>(yarn_attn_factor);
    params.yarn_beta_fast    = static_cast<float>(yarn_beta_fast);
    params.yarn_beta_slow    = static_cast<float>(yarn_beta_slow);
    params.yarn_orig_ctx     = static_cast<uint32_t>(yarn_orig_ctx);

    // Misc
    params.attention_type = static_cast<enum llama_attention_type>(attention_type);
    params.no_perf        = no_perf;
    params.swa_full       = swa_full;
    // Unified KV: all sequences share one buffer/stream, making cross-seq
    // llama_memory_seq_cp a metadata-only tag copy for ANY position range.
    // In split mode (false), partial cross-stream seq_cp aborts the process.
    params.kv_unified     = kv_unified;

    // Speculative decoding / MTP
    params.ctx_type = static_cast<enum llama_context_type>(ctx_type);
    params.n_rs_seq = static_cast<uint32_t>(n_rs_seq);
    if (ctx_other) {
        params.ctx_other = (*ctx_other)->ctx;
    }

    // For embedding models, n_ubatch must equal n_batch
    if (embeddings) {
        params.n_ubatch = params.n_batch;
    }

    llama_context* ctx = llama_init_from_model(model->model, params);
    if (!ctx) {
        return fine::Error(std::string("failed to create context"));
    }

    // Abort in-flight decodes immediately if the VM starts halting.
    llama_set_abort_callback(ctx, exit_abort_cb, nullptr);

    fine::ResourcePtr<LlamaContext> res;
    if (ctx_other) {
        res = fine::make_resource<LlamaContext>(ctx, model, std::move(*ctx_other));
    } else {
        res = fine::make_resource<LlamaContext>(ctx, model);
    }
    res->kv_unified = kv_unified;
    res->pooled_embeddings = embeddings && llama_pooling_type(ctx) != LLAMA_POOLING_TYPE_NONE;
    static std::once_flag exit_hook_once;
    arm_exit_hook(exit_hook_once);
    return fine::Ok(std::move(res));
}
LLAMA_NIF(context_create, ERL_NIF_DIRTY_JOB_CPU_BOUND);

int64_t context_n_ctx(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx) {
    return llama_n_ctx(ctx->ctx);
}
LLAMA_NIF(context_n_ctx, 0);

int64_t context_n_rs_seq(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx) {
    return static_cast<int64_t>(llama_n_rs_seq(ctx->ctx));
}
LLAMA_NIF(context_n_rs_seq, 0);

// --- Sampler ---

// Builds the grammar stage, or returns nullptr when it does not compile.
//
// Lazy: inactive until the output matches a trigger (a token id, or a regex
// over the generated text), the shape of a tool-call grammar that lets a model
// answer in prose or call a tool. `prefill` is fed to a strict grammar before
// sampling, for a grammar that starts inside the generation prompt.
static llama_sampler* make_grammar_sampler(
    const llama_vocab* vocab,
    const std::string& grammar_str,
    const std::string& grammar_root,
    bool lazy,
    const std::vector<std::string>& trigger_patterns,
    const std::vector<int64_t>& trigger_tokens,
    const std::vector<int64_t>& prefill)
{
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const auto in_vocab = [n_vocab](int64_t t) { return t >= 0 && t < n_vocab; };
    if (!std::all_of(trigger_tokens.begin(), trigger_tokens.end(), in_vocab) ||
        !std::all_of(prefill.begin(), prefill.end(), in_vocab)) {
        return nullptr;
    }

    llama_sampler* grammar = nullptr;
    try {
        if (lazy) {
            std::vector<const char*> patterns;
            patterns.reserve(trigger_patterns.size());
            for (const auto& p : trigger_patterns) {
                patterns.push_back(p.c_str());
            }
            const std::vector<llama_token> tokens(trigger_tokens.begin(), trigger_tokens.end());
            grammar = llama_sampler_init_grammar_lazy_patterns(
                vocab, grammar_str.c_str(), grammar_root.c_str(),
                patterns.data(), patterns.size(), tokens.data(), tokens.size());
        } else {
            grammar = llama_sampler_init_grammar(vocab, grammar_str.c_str(), grammar_root.c_str());
        }
        if (grammar) {
            for (const auto t : prefill) {
                llama_sampler_accept(grammar, static_cast<llama_token>(t));
            }
        }
    } catch (const std::exception&) {
        // a trigger pattern that is not a regex, or a prefill the grammar rejects
        if (grammar) llama_sampler_free(grammar);
        return nullptr;
    }
    return grammar;
}

static std::string grammar_cache_key(
    const std::string& grammar_str,
    const std::string& grammar_root,
    bool lazy,
    const std::vector<std::string>& trigger_patterns,
    const std::vector<int64_t>& trigger_tokens,
    const std::vector<int64_t>& prefill)
{
    std::string key;
    key.reserve(grammar_str.size() + grammar_root.size() + 64);
    auto append_str = [&](const std::string& s) {
        size_t len = s.size();
        key.append(reinterpret_cast<const char*>(&len), sizeof(len));
        key.append(s);
    };
    key.push_back(lazy ? '1' : '0');
    append_str(grammar_root);
    append_str(grammar_str);
    size_t n_pat = trigger_patterns.size();
    key.append(reinterpret_cast<const char*>(&n_pat), sizeof(n_pat));
    for (const auto& p : trigger_patterns) append_str(p);
    size_t n_tok = trigger_tokens.size();
    key.append(reinterpret_cast<const char*>(&n_tok), sizeof(n_tok));
    if (n_tok > 0) {
        key.append(reinterpret_cast<const char*>(trigger_tokens.data()), n_tok * sizeof(int64_t));
    }
    size_t n_pre = prefill.size();
    key.append(reinterpret_cast<const char*>(&n_pre), sizeof(n_pre));
    if (n_pre > 0) {
        key.append(reinterpret_cast<const char*>(prefill.data()), n_pre * sizeof(int64_t));
    }
    return key;
}

static llama_sampler* get_or_compile_grammar_sampler(
    LlamaModel& model,
    const std::string& grammar_str,
    const std::string& grammar_root,
    bool lazy,
    const std::vector<std::string>& trigger_patterns,
    const std::vector<int64_t>& trigger_tokens,
    const std::vector<int64_t>& prefill)
{
    std::string key = grammar_cache_key(
        grammar_str, grammar_root, lazy, trigger_patterns, trigger_tokens, prefill);
    if (llama_sampler* cloned = model.lookup_grammar_clone(key)) {
        return cloned;
    }
    llama_sampler* compiled = make_grammar_sampler(
        model.vocab(), grammar_str, grammar_root, lazy, trigger_patterns, trigger_tokens, prefill);
    if (compiled) {
        model.cache_grammar_template(std::move(key), compiled);
    }
    return compiled;
}

std::variant<fine::Ok<fine::ResourcePtr<LlamaSampler>>, fine::Error<fine::Atom>>
sampler_init(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaModel> model,
    int64_t seed,
    double temp,
    int64_t top_k,
    double top_p,
    double min_p,
    double penalty_repeat,
    double penalty_freq,
    double penalty_present,
    std::string grammar_str,
    std::string grammar_root,
    bool grammar_lazy,
    std::vector<std::string> trigger_patterns,
    std::vector<int64_t> trigger_tokens,
    std::vector<int64_t> grammar_prefill)
{
    // Validate the grammar BEFORE allocating the chain, so a rejection cannot
    // leak it.
    if (!grammar_str.empty()) {
        if (grammar_str.size() > kMaxGrammarBytes ||
            gbnf_group_depth(grammar_str) > kMaxGrammarDepth) {
            return fine::Error(atoms::invalid_grammar);
        }
    }

    // Grammar is kept alongside the chain (not inside it) so LlamaSampler::sample
    // can run O(1) grammar rejection sampling instead of masking the entire
    // 100k+ vocabulary on every token.
    //
    // A parse failure must NOT be swallowed: silently omitting the grammar
    // stage turns "give me JSON" into unconstrained generation, which is a
    // validation bypass rather than a cosmetic degradation.
    llama_sampler* grammar = nullptr;
    if (!grammar_str.empty()) {
        grammar = get_or_compile_grammar_sampler(*model, grammar_str, grammar_root, grammar_lazy,
                                                 trigger_patterns, trigger_tokens, grammar_prefill);
        if (!grammar) {
            return fine::Error(atoms::invalid_grammar);
        }
    }

    auto chain_params = llama_sampler_chain_default_params();
    auto* chain = llama_sampler_chain_init(chain_params);

    const bool has_penalties =
        penalty_repeat != 1.0 || penalty_freq != 0.0 || penalty_present != 0.0;

    // Add samplers in recommended order: penalties -> top_k -> top_p -> min_p -> temp -> dist/greedy
    if (has_penalties) {
        llama_sampler_chain_add(chain,
            llama_sampler_init_penalties(llama_vocab_n_tokens(model->vocab()), 64,
                static_cast<float>(penalty_repeat),
                static_cast<float>(penalty_freq), static_cast<float>(penalty_present)));
    }

    if (temp > 0.0) {
        if (top_k > 0) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(static_cast<int32_t>(top_k)));
        }

        if (top_p < 1.0) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(static_cast<float>(top_p), 1));
        }

        if (min_p > 0.0) {
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(static_cast<float>(min_p), 1));
        }

        llama_sampler_chain_add(chain, llama_sampler_init_temp(static_cast<float>(temp)));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(static_cast<uint32_t>(seed)));
    } else {
        // Greedy always picks argmax: top_k/top_p/min_p (with min_keep >= 1)
        // never change the maximum token, so omitting them avoids a full-vocab
        // partial sort and two softmaxes on every token.
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    }

    const bool pure_greedy = (temp <= 0.0 && !has_penalties);

    // The model term is captured on the resource because the grammar sampler
    // holds the raw `const llama_vocab*` from model->vocab() for its whole
    // lifetime. See the comment on LlamaSampler in llama_nif.h.
    return fine::Ok(fine::make_resource<LlamaSampler>(
        chain, grammar, std::move(model), pure_greedy,
        static_cast<float>(temp), static_cast<uint32_t>(seed)));
}
// Dirty: compiles GBNF eagerly. Measured 190 µs on a 245-rule schema (1.4 µs
// without a grammar) and linear in rule count, so it crosses the 1 ms
// normal-scheduler budget at ~1.3k rules — and it runs per request inside
// Server.handle_call/3.
LLAMA_NIF(sampler_init, ERL_NIF_DIRTY_JOB_CPU_BOUND);

fine::ResourcePtr<LlamaSampler> sampler_clone(
    ErlNifEnv* env, fine::ResourcePtr<LlamaSampler> src) {
    llama_sampler* chain_copy = src->sampler ? llama_sampler_clone(src->sampler) : nullptr;
    llama_sampler* grammar_copy = src->grammar ? llama_sampler_clone(src->grammar) : nullptr;
    return fine::make_resource<LlamaSampler>(
        chain_copy, grammar_copy, src->model, src->pure_greedy, src->temp, src->seed);
}
LLAMA_NIF(sampler_clone, 0);

// Validate-only grammar entry point.
//
// `sampler_init` compiles the grammar as a side effect of building the chain,
// which is too late for `LlamaCppEx.Server`: by then the request has been
// admitted to a slot inside the GenServer that owns the model, and a compile
// failure took the whole server down with it. This lets the *calling* process
// reject a bad `:grammar` synchronously, before the request is queued, without
// allocating a chain it would immediately throw away.
//
// It runs exactly the two checks `sampler_init` runs, in the same order, and
// nothing else — the admission check and `sampler_init` must agree on what
// "valid" means or a request would pass admission and still fail in the slot.
std::variant<fine::Ok<>, fine::Error<fine::Atom>>
grammar_validate(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaModel> model,
    std::string grammar_str,
    std::string grammar_root,
    bool grammar_lazy,
    std::vector<std::string> trigger_patterns,
    std::vector<int64_t> trigger_tokens,
    std::vector<int64_t> grammar_prefill)
{
    if (grammar_str.empty()) {
        return fine::Ok();
    }

    if (grammar_str.size() > kMaxGrammarBytes ||
        gbnf_group_depth(grammar_str) > kMaxGrammarDepth) {
        return fine::Error(atoms::invalid_grammar);
    }

    auto* grammar = make_grammar_sampler(model->vocab(), grammar_str, grammar_root, grammar_lazy,
                                         trigger_patterns, trigger_tokens, grammar_prefill);
    if (!grammar) {
        return fine::Error(atoms::invalid_grammar);
    }

    llama_sampler_free(grammar);
    return fine::Ok();
}
// Dirty for the same reason as sampler_init: it runs the same GBNF parse, whose
// cost is linear in rule count (190 µs on a 245-rule schema).
LLAMA_NIF(grammar_validate, ERL_NIF_DIRTY_JOB_CPU_BOUND);

fine::Ok<> sampler_accept(ErlNifEnv* env, fine::ResourcePtr<LlamaSampler> sampler, int64_t token) {
    sampler->accept(static_cast<llama_token>(token));
    return fine::Ok();
}
LLAMA_NIF(sampler_accept, 0);

fine::Ok<> sampler_reset(ErlNifEnv* env, fine::ResourcePtr<LlamaSampler> sampler) {
    sampler->reset();
    return fine::Ok();
}
// Dirty: llama_sampler_reset re-parses the entire grammar from scratch
// (llama-sampler.cpp:2472-2490), so a reset costs the same as an init —
// measured 177 µs. It is called per request on the Server's slot samplers.
LLAMA_NIF(sampler_reset, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Dirty: the sampler chain runs a softmax over the full vocab (100k+ entries)
// and grammar samplers can take multiple ms — too slow for a normal scheduler.
//
// idx -1 means "the last logits row", which only exists if the previous decode
// on this context asked for any. Sampling with none reaches
// GGML_ASSERT(logits != nullptr) -> abort().
int64_t sampler_sample(ErlNifEnv* env, fine::ResourcePtr<LlamaSampler> sampler,
                       fine::ResourcePtr<LlamaContext> ctx) {
    check_logits_idx(env, *ctx, -1);
    return sampler->sample(ctx->ctx, -1);
}
LLAMA_NIF(sampler_sample, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Decode ---

std::variant<fine::Ok<>, fine::Error<std::string>>
decode(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx, std::vector<int64_t> token_ids) {
    if (token_ids.empty()) {
        return fine::Ok();
    }

    // Positions continue seq 0 from wherever the context is, so repeated
    // decode calls append.
    std::vector<llama_token> tokens(token_ids.begin(), token_ids.end());
    std::string err;
    int ret = decode_append(*ctx, tokens.data(), tokens.size(), err);
    if (ret != 0) {
        return fine::Error(decode_error("decode", ret, err));
    }

    return fine::Ok();
}
LLAMA_NIF(decode, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Memory management ---

fine::Ok<> memory_clear(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx) {
    llama_memory_clear(llama_get_memory(ctx->ctx), false);
    ctx->forget_batch();
    return fine::Ok();
}
LLAMA_NIF(memory_clear, 0);

// Returns llama_memory_seq_rm's boolean verbatim, which callers must read
// according to the range they asked for. This is the convention every call site
// in this file and in lib/llama_cpp_ex/server{,/prompt_cache}.ex follows, and it
// is the reason some of them discard the result and others do not:
//
//   * A FULL clear (`p0 <= 0 && p1 < 0`) succeeds for every memory module, so
//     the return value carries no information and is discarded — the bare calls
//     in embed_decode, embed_batch_decode and bes_decode_range's purge loop, and
//     the `_ = ...` matches on the Elixir side.
//   * A PARTIAL trim can be refused: `llama_memory_recurrent::seq_rm` honours a
//     rollback of at most `n_rs_seq` positions
//     (vendor/llama.cpp/src/llama-memory-recurrent.cpp:181-187) and returns
//     false beyond that, without raising. Every partial trim therefore has to
//     check, and fall back to a full clear when refused.
//
// A `true = ...` on a partial trim was a MatchError inside the Server's tick.
bool memory_seq_rm(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                   int64_t seq_id, int64_t p0, int64_t p1) {
    check_seq_id(env, ctx->ctx, seq_id);
    return llama_memory_seq_rm(
        llama_get_memory(ctx->ctx),
        static_cast<llama_seq_id>(seq_id),
        static_cast<llama_pos>(p0),
        static_cast<llama_pos>(p1));
}
LLAMA_NIF(memory_seq_rm, 0);

// Reports what kinds of seq_rm the context supports — `:part` (any position
// range), `:full` (whole sequence only — hybrid GDN models), `:rs` (partial
// bounded by n_rs_seq snapshots), or `:no` (no memory module). NOTE: calling
// this clears the context's KV memory as a side effect (upstream behavior).
// Only call once at init time, before any decode work has been done.
fine::Term context_can_seq_rm(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx) {
    ctx->forget_batch();
    switch (common_context_can_seq_rm(ctx->ctx)) {
        case COMMON_CONTEXT_SEQ_RM_TYPE_NO:   return fine::Term(enif_make_atom(env, "no"));
        case COMMON_CONTEXT_SEQ_RM_TYPE_PART: return fine::Term(enif_make_atom(env, "part"));
        case COMMON_CONTEXT_SEQ_RM_TYPE_FULL: return fine::Term(enif_make_atom(env, "full"));
        case COMMON_CONTEXT_SEQ_RM_TYPE_RS:   return fine::Term(enif_make_atom(env, "rs"));
    }
    return fine::Term(enif_make_atom(env, "unknown"));
}
LLAMA_NIF(context_can_seq_rm, 0);

// --- Memory seq_cp ---

// Guards the hybrid-KV abort path in addition to the seq_id range.
//
// `llama_kv_cache::seq_cp` (llama-kv-cache.cpp:447-502) takes a metadata-only
// fast path when both sequences map to the same stream, which is always true
// under a unified KV cache. In split mode the two sequences live in different
// streams, so the buffer data has to be copied, and upstream only implements
// that for a *whole* sequence: `GGML_ASSERT(is_full && "seq_cp() is only
// supported for full KV buffers")`. GGML_ASSERT is never NDEBUG-gated, so a
// partial cross-sequence copy in split mode calls ggml_abort() and takes the
// process image with it. Reproduced while benchmarking.
//
// `Server` avoids this with its `cross_slot_sharing` flag, but that is an
// Elixir-side convention and this NIF is callable directly, so the boundary
// guards it too. "Full" is read conservatively as p0 <= 0 && p1 < 0 — the only
// range upstream's `is_full` is guaranteed to accept regardless of KV size.
std::variant<fine::Ok<>, fine::Error<fine::Atom>>
memory_seq_cp(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
              int64_t seq_id_src, int64_t seq_id_dst,
              int64_t p0, int64_t p1) {
    if (!valid_seq_id(ctx->ctx, seq_id_src) || !valid_seq_id(ctx->ctx, seq_id_dst)) {
        return fine::Error(atoms::invalid_seq_id);
    }

    const bool full = p0 <= 0 && p1 < 0;
    if (!ctx->kv_unified && !full && seq_id_src != seq_id_dst) {
        return fine::Error(atoms::unsupported);
    }

    llama_memory_seq_cp(
        llama_get_memory(ctx->ctx),
        static_cast<llama_seq_id>(seq_id_src),
        static_cast<llama_seq_id>(seq_id_dst),
        static_cast<llama_pos>(p0),
        static_cast<llama_pos>(p1));
    return fine::Ok();
}
LLAMA_NIF(memory_seq_cp, 0);

// --- Memory seq_keep ---

fine::Ok<> memory_seq_keep(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx, int64_t seq_id) {
    check_seq_id(env, ctx->ctx, seq_id);
    llama_memory_seq_keep(
        llama_get_memory(ctx->ctx),
        static_cast<llama_seq_id>(seq_id));
    return fine::Ok();
}
LLAMA_NIF(memory_seq_keep, 0);

// --- Memory seq_pos_max ---

int64_t memory_seq_pos_max(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx, int64_t seq_id) {
    check_seq_id(env, ctx->ctx, seq_id);
    return llama_memory_seq_pos_max(
        llama_get_memory(ctx->ctx),
        static_cast<llama_seq_id>(seq_id));
}
LLAMA_NIF(memory_seq_pos_max, 0);

// --- Context n_seq_max ---

int64_t context_n_seq_max(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx) {
    return llama_n_seq_max(ctx->ctx);
}
LLAMA_NIF(context_n_seq_max, 0);

// --- Embeddings ---

std::variant<fine::Ok<>, fine::Error<std::string>>
embed_decode(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    std::vector<int64_t> token_ids,
    int64_t seq_id)
{
    int n_tokens = static_cast<int>(token_ids.size());
    if (n_tokens == 0) {
        return fine::Error(std::string("empty token list"));
    }

    // `seq_id` goes to llama_memory_seq_rm below, which is OUTSIDE any batch, so
    // upstream's llama_batch_ext_add_token never sees it and
    // GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && ...)) at
    // llama-kv-cache.cpp:385 aborts the VM. Batch-carried seq ids are bounded by
    // upstream; ones that reach a memory op first are not.
    if (!valid_seq_id(ctx->ctx, seq_id)) {
        return fine::Error(invalid_seq_id_message(ctx->ctx, seq_id));
    }

    // Fresh decode for THIS sequence only — clearing the whole memory would
    // clobber every other sequence if the context is ever shared.
    llama_memory_seq_rm(llama_get_memory(ctx->ctx),
                        static_cast<llama_seq_id>(seq_id), -1, -1);

    // All tokens get embeddings, so the whole input has to fit one batch.
    TokenBatch& batch = ctx->fresh_batch();
    for (int i = 0; i < n_tokens; i++) {
        if (auto err = batch.add(static_cast<llama_token>(token_ids[i]), static_cast<llama_pos>(i),
                                 static_cast<llama_seq_id>(seq_id), true)) {
            return fine::Error(decode_error("embed_decode", -1, *err));
        }
    }

    int ret = decode_tracked(*ctx, batch);

    if (ret != 0) {
        return fine::Error(decode_error("embed_decode", ret, ""));
    }

    return fine::Ok();
}
LLAMA_NIF(embed_decode, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Returns the embedding as a raw little-endian f32 binary (native order on
// all supported targets): one 16 KB refc binary for a 4096-dim vector instead
// of ~100 KB of boxed floats + list cells per call. The Elixir wrapper
// decodes to a list by default and passes the binary through for Nx users.
std::variant<fine::Ok<fine::Term>, fine::Error<std::string>>
get_embeddings(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    int64_t seq_id,
    int64_t normalize)
{
    // llama_context sizes the pooled output by n_embd_out, not n_embd; the two
    // differ for embeddinggemma-2 (512 -> 768), so n_embd would truncate it.
    int n_embd = llama_model_n_embd_out(llama_get_model(ctx->ctx));
    enum llama_pooling_type ptype = llama_pooling_type(ctx->ctx);

    const float* embd = nullptr;

    if (ptype == LLAMA_POOLING_TYPE_NONE) {
        // No pooling: get embeddings for the last token
        embd = llama_get_embeddings_ith(ctx->ctx, -1);
    } else {
        // Pooled: get embeddings for the sequence
        embd = llama_get_embeddings_seq(ctx->ctx, static_cast<llama_seq_id>(seq_id));
    }

    if (!embd) {
        return fine::Error(std::string("failed to get embeddings (null pointer)"));
    }

    ERL_NIF_TERM bin;
    float* out = reinterpret_cast<float*>(
        enif_make_new_binary(env, static_cast<size_t>(n_embd) * sizeof(float), &bin));

    if (normalize == 2) {
        // L2 normalization
        double sum = 0.0;
        for (int i = 0; i < n_embd; i++) sum += (double)embd[i] * (double)embd[i];
        float norm = sum > 0.0 ? static_cast<float>(1.0 / std::sqrt(sum)) : 0.0f;
        for (int i = 0; i < n_embd; i++) out[i] = embd[i] * norm;
    } else if (normalize == 0) {
        // Max-abs normalization
        double max_abs = 0.0;
        for (int i = 0; i < n_embd; i++) {
            double a = std::abs((double)embd[i]);
            if (a > max_abs) max_abs = a;
        }
        float norm = max_abs > 0.0 ? static_cast<float>(1.0 / max_abs) : 0.0f;
        for (int i = 0; i < n_embd; i++) out[i] = embd[i] * norm;
    } else {
        // No normalization
        std::memcpy(out, embd, static_cast<size_t>(n_embd) * sizeof(float));
    }

    return fine::Ok(fine::Term(bin));
}
LLAMA_NIF(get_embeddings, 0);

// --- Batched embeddings: decode many sequences in a single batch ---
//
// Each {seq_id, token_ids} sequence is laid out at its own positions (0..len-1)
// under its own seq_id, so one decode populates per-sequence pooled
// embeddings retrievable via get_embeddings(ctx, seq_id, ...). The caller must
// size the context with embeddings=true and n_seq_max >= number of sequences,
// and keep the total token count within n_batch/n_ubatch (an entry past
// n_batch is refused).
std::variant<fine::Ok<>, fine::Error<std::string>>
embed_batch_decode(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    std::vector<std::tuple<int64_t, std::vector<int64_t>>> sequences)
{
    if (sequences.empty()) {
        return fine::Error(std::string("empty sequence list"));
    }

    int total = 0;
    for (auto& [seq_id, tokens] : sequences) {
        total += static_cast<int>(tokens.size());
    }
    if (total == 0) {
        return fine::Error(std::string("no tokens to decode"));
    }

    // Every seq_id is validated before the first memory op, for the reason on
    // embed_decode above: the loop below calls llama_memory_seq_rm outside any
    // batch. Validating all of them first also means a bad id in the middle of
    // the list cannot clear the sequences before it and then fail.
    for (auto& [seq_id, tokens] : sequences) {
        if (!valid_seq_id(ctx->ctx, seq_id)) {
            return fine::Error(invalid_seq_id_message(ctx->ctx, seq_id));
        }
    }

    // Fresh decode for the sequences in THIS batch only (successive groups
    // reuse the same seq ids) — never clear the whole memory.
    for (auto& [seq_id, tokens] : sequences) {
        llama_memory_seq_rm(llama_get_memory(ctx->ctx),
                            static_cast<llama_seq_id>(seq_id), -1, -1);
    }

    TokenBatch& batch = ctx->fresh_batch();
    for (auto& [seq_id, tokens] : sequences) {
        int len = static_cast<int>(tokens.size());
        for (int i = 0; i < len; i++) {
            // all tokens get embeddings
            if (auto err = batch.add(static_cast<llama_token>(tokens[i]), static_cast<llama_pos>(i),
                                     static_cast<llama_seq_id>(seq_id), true)) {
                return fine::Error(decode_error("embed_batch_decode", -1, *err));
            }
        }
    }

    int ret = decode_tracked(*ctx, batch);

    if (ret != 0) {
        return fine::Error(decode_error("embed_batch_decode", ret, ""));
    }

    return fine::Ok();
}
LLAMA_NIF(embed_batch_decode, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Prefill (batched inference) ---

std::variant<fine::Ok<int64_t>, fine::Error<std::string>>
prefill(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    std::vector<int64_t> token_ids,
    int64_t seq_id)
{
    int n_tokens = static_cast<int>(token_ids.size());
    if (n_tokens == 0) {
        return fine::Error(std::string("empty token list"));
    }

    TokenBatch& batch = ctx->fresh_batch();
    const int n_batch = batch.n_batch();

    for (int i = 0; i < n_tokens; i += n_batch) {
        int n = std::min(n_tokens - i, n_batch);
        batch.clear();

        for (int j = 0; j < n; j++) {
            // Only request logits for the last token of the last chunk
            if (auto err = batch.add(static_cast<llama_token>(token_ids[i + j]),
                                     static_cast<llama_pos>(i + j),
                                     static_cast<llama_seq_id>(seq_id), i + j == n_tokens - 1)) {
                return fine::Error(decode_error("prefill decode", -1, *err));
            }
        }

        int ret = decode_tracked(*ctx, batch);

        if (ret != 0) {
            return fine::Error(decode_error("prefill decode", ret, ""));
        }
    }

    return fine::Ok(static_cast<int64_t>(n_tokens));
}
LLAMA_NIF(prefill, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Decode batch (batched inference) ---

std::variant<
    fine::Ok<std::vector<std::tuple<int64_t, int64_t, std::string>>>,
    fine::Error<std::string>
>
decode_batch(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    fine::ResourcePtr<LlamaSampler> sampler,
    std::vector<std::tuple<int64_t, int64_t, int64_t>> entries)
{
    // entries: [{seq_id, token_id, position}, ...]
    int n = static_cast<int>(entries.size());
    if (n == 0) {
        return fine::Error(std::string("empty entries list"));
    }
    if (ctx->pooled_embeddings) {
        return fine::Error(kNoLogitsMessage);
    }

    const auto* vocab = ctx->model->vocab();

    // Build a single batch with all entries; every one needs logits to sample.
    TokenBatch& batch = ctx->fresh_batch();
    for (int i = 0; i < n; i++) {
        auto& [seq_id, token_id, pos] = entries[i];
        if (auto err = batch.add(static_cast<llama_token>(token_id), static_cast<llama_pos>(pos),
                                 static_cast<llama_seq_id>(seq_id), true)) {
            return fine::Error(decode_error("decode_batch", -1, *err));
        }
    }

    int ret = decode_tracked(*ctx, batch);

    if (ret != 0) {
        return fine::Error(std::string("decode_batch failed with code: " + std::to_string(ret)));
    }

    // Sample next token for each entry
    std::vector<std::tuple<int64_t, int64_t, std::string>> results;
    results.reserve(n);

    for (int i = 0; i < n; i++) {
        auto& [seq_id, token_id, pos] = entries[i];

        sampler->reset();
        // LlamaSampler::sample() already accepts the token internally.
        llama_token new_token = sampler->sample(ctx->ctx, i);

        // Detokenize
        std::string piece;
        if (!llama_vocab_is_eog(vocab, new_token)) {
            char buf[1024];
            int pn = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, false);
            if (pn < 0) {
                std::vector<char> large_buf(-pn);
                pn = llama_token_to_piece(vocab, new_token,
                    large_buf.data(), large_buf.size(), 0, false);
                if (pn > 0) piece.assign(large_buf.data(), pn);
            } else if (pn > 0) {
                piece.assign(buf, pn);
            }
        }

        results.emplace_back(seq_id, static_cast<int64_t>(new_token), piece);
    }

    return fine::Ok(results);
}
LLAMA_NIF(decode_batch, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Decode single token with seq_id (for Server) ---

std::variant<fine::Ok<>, fine::Error<std::string>>
decode_token(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    int64_t token_id,
    int64_t pos,
    int64_t seq_id)
{
    TokenBatch& batch = ctx->fresh_batch();
    if (auto err = batch.add(static_cast<llama_token>(token_id), static_cast<llama_pos>(pos),
                             static_cast<llama_seq_id>(seq_id), true)) {
        return fine::Error(decode_error("decode_token", -1, *err));
    }

    int ret = decode_tracked(*ctx, batch);

    if (ret != 0) {
        return fine::Error(decode_error("decode_token", ret, ""));
    }

    return fine::Ok();
}
LLAMA_NIF(decode_token, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Batch eval (forward pass only, no sampling) ---

std::variant<fine::Ok<>, fine::Error<std::string>>
batch_eval(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    std::vector<std::tuple<int64_t, int64_t, int64_t, bool>> entries)
{
    int n = static_cast<int>(entries.size());
    if (n == 0) {
        return fine::Error(std::string("empty entries list"));
    }

    TokenBatch& batch = ctx->fresh_batch();
    for (int i = 0; i < n; i++) {
        auto& [token_id, pos, seq_id, logits] = entries[i];
        if (auto err = batch.add(static_cast<llama_token>(token_id), static_cast<llama_pos>(pos),
                                 static_cast<llama_seq_id>(seq_id), logits)) {
            return fine::Error(decode_error("batch_eval", -1, *err));
        }
    }

    int ret = decode_tracked(*ctx, batch);

    if (ret != 0) {
        return fine::Error(decode_error("batch_eval", ret, ""));
    }

    return fine::Ok();
}
LLAMA_NIF(batch_eval, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Fused batch eval + sample (Server hot loop) ---
//
// One NIF call per Server tick: builds a batch from `entries`
// ({token, pos, seq_id, wants_logits}), decodes it, then samples every
// wants_logits entry whose seq_id has a sampler registered in `samplers`,
// returning {seq_id, new_token, piece, is_eog}. The piece is empty for EOG
// tokens. Unlike decode_batch above, samplers are per-sequence resources owned
// by the caller — their grammar/penalty state advances across ticks and is
// never reset or shared here.
//
// KV-pressure policy (decode returns 1, "no KV slot found"), mirroring
// llama-server's update_slots(): first drop whole sequences listed in
// `purgeable_seq_ids` (idle slots whose cache the caller is willing to lose),
// retrying after each purge; once the purge list is exhausted, recursively
// halve the batch — each half's logits entries are sampled right after its
// sub-decode, before the next decode invalidates the logits buffer. A
// single-token batch that still fails means THAT sequence is out of KV
// budget: it is added to `failed` and skipped for the rest of the call so the
// other sequences keep going (the caller fails just that request). Purged and
// failed seq ids plus the split count are returned so the caller can fix up
// its bookkeeping and emit telemetry. Purgeable seqs must not have entries in
// the batch. An entry the batch refuses (see TokenBatch::add) returns -1 with
// `err` set.

static int bes_decode_range(
    LlamaContext& lctx,
    const llama_vocab* vocab,
    const std::vector<std::tuple<int64_t, int64_t, int64_t, bool>>& entries,
    size_t begin, size_t end,
    const std::vector<LlamaSampler*>& smpl_by_seq,
    const std::vector<int64_t>& purgeable,
    size_t& purge_idx,
    std::vector<int64_t>& purged,
    int64_t& n_splits,
    std::vector<int64_t>& failed,
    std::vector<std::tuple<int64_t, int64_t, std::string, bool>>& results,
    TokenBatch& batch,
    std::string& err)
{
    const bool has_failed = !failed.empty();
    std::vector<size_t> idxs;
    size_t n = 0;

    if (!has_failed) {
        n = end - begin;
    } else {
        // Skip entries whose sequence already failed this call — decoding past a
        // failed (missing) position would leave a hole in that sequence's KV.
        idxs.reserve(end - begin);
        for (size_t i = begin; i < end; i++) {
            int64_t seq_id = std::get<2>(entries[i]);
            if (std::find(failed.begin(), failed.end(), seq_id) == failed.end()) {
                idxs.push_back(i);
            }
        }
        n = idxs.size();
    }

    if (n == 0) {
        return 0;
    }

    auto entry_at = [&](size_t i) -> const std::tuple<int64_t, int64_t, int64_t, bool>& {
        return entries[has_failed ? idxs[i] : begin + i];
    };

    batch.clear();

    for (size_t i = 0; i < n; i++) {
        const auto& [token_id, pos, seq_id, logits] = entry_at(i);
        if (auto e = batch.add(static_cast<llama_token>(token_id), static_cast<llama_pos>(pos),
                               static_cast<llama_seq_id>(seq_id), logits)) {
            err = std::move(*e);
            return -1;
        }
    }

    int ret = decode_tracked(lctx, batch);

    // Purge donatable idle caches one at a time while the KV cache is full.
    while (ret == 1 && purge_idx < purgeable.size()) {
        auto victim = static_cast<llama_seq_id>(purgeable[purge_idx++]);
        llama_memory_seq_rm(llama_get_memory(lctx.ctx), victim, -1, -1);
        purged.push_back(victim);
        ret = decode_tracked(lctx, batch);
    }

    if (ret == 0) {
        // Sample now: these logits belong to THIS decode call and the next
        // sub-decode would overwrite them.
        char buf[1024];
        for (size_t i = 0; i < n; i++) {
            const auto& [token_id, pos, seq_id, logits] = entry_at(i);
            if (!logits) continue;

            LlamaSampler* smpl =
                (seq_id >= 0 && static_cast<size_t>(seq_id) < smpl_by_seq.size())
                    ? smpl_by_seq[static_cast<size_t>(seq_id)]
                    : nullptr;
            if (!smpl) continue; // logits-only entry, nothing to sample

            // LlamaSampler::sample() already accepts the selected token —
            // calling accept() again would double-advance grammar state.
            llama_token new_token = smpl->sample(lctx.ctx, static_cast<int32_t>(i));
            bool is_eog = llama_vocab_is_eog(vocab, new_token);

            std::string piece;
            if (!is_eog) {
                int pn = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, false);
                if (pn < 0) {
                    std::vector<char> large_buf(-pn);
                    pn = llama_token_to_piece(vocab, new_token,
                        large_buf.data(), large_buf.size(), 0, false);
                    if (pn > 0) piece.assign(large_buf.data(), pn);
                } else if (pn > 0) {
                    piece.assign(buf, pn);
                }
            }

            results.emplace_back(seq_id, static_cast<int64_t>(new_token),
                                 std::move(piece), is_eog);
        }
        return 0;
    }

    if (ret == 1 && n == 1) {
        // A single token still can't fit: this sequence is out of KV budget.
        // Fail it and let the rest of the batch proceed.
        failed.push_back(std::get<2>(entry_at(0)));
        return 0;
    }

    if (ret == 1) {
        // Halve and retry — explicit positions/seq_ids make any split valid,
        // and per-seq entries stay in position order across the halves.
        n_splits++;
        size_t mid = begin + (end - begin) / 2;
        int rc = bes_decode_range(lctx, vocab, entries, begin, mid, smpl_by_seq,
                                  purgeable, purge_idx, purged, n_splits,
                                  failed, results, batch, err);
        if (rc != 0) return rc;
        return bes_decode_range(lctx, vocab, entries, mid, end, smpl_by_seq,
                                purgeable, purge_idx, purged, n_splits,
                                failed, results, batch, err);
    }

    return ret;
}

std::variant<
    fine::Ok<std::vector<std::tuple<int64_t, int64_t, std::string, bool>>,
             std::vector<int64_t>,
             int64_t,
             std::vector<int64_t>>,
    fine::Error<std::string>
>
batch_eval_sample(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    std::vector<std::tuple<int64_t, int64_t, int64_t, bool>> entries,
    std::vector<std::tuple<int64_t, fine::ResourcePtr<LlamaSampler>>> samplers,
    std::vector<int64_t> purgeable_seq_ids)
{
    if (entries.empty()) {
        return fine::Error(std::string("empty entries list"));
    }
    if (ctx->pooled_embeddings) {
        return fine::Error(kNoLogitsMessage);
    }

    const auto* vocab = ctx->model->vocab();

    // Direct O(1) lookup by seq_id. The ResourcePtr arguments keep the samplers
    // alive for the whole call.
    const size_t n_seq_max = static_cast<size_t>(llama_n_seq_max(ctx->ctx));
    std::vector<LlamaSampler*> smpl_by_seq(n_seq_max, nullptr);
    for (auto& [sid, s] : samplers) {
        if (sid >= 0 && static_cast<size_t>(sid) < n_seq_max) {
            smpl_by_seq[static_cast<size_t>(sid)] = s.get();
        }
    }

    std::vector<std::tuple<int64_t, int64_t, std::string, bool>> results;
    results.reserve(samplers.size());
    std::vector<int64_t> purged;
    std::vector<int64_t> failed;
    int64_t n_splits = 0;
    size_t purge_idx = 0;

    // `purgeable_seq_ids` reaches llama_memory_seq_rm inside bes_decode_range's
    // KV-pressure loop, outside any batch — same abort as embed_decode's. The
    // entries' seq ids are batch-carried and bounded by upstream's
    // llama_batch_ext_add_token; these are not, so they are rejected here rather
    // than filtered: a purge id the caller cannot name is a bookkeeping bug in
    // the caller, not a condition to paper over.
    for (int64_t seq_id : purgeable_seq_ids) {
        if (!valid_seq_id(ctx->ctx, seq_id)) {
            return fine::Error(invalid_seq_id_message(ctx->ctx, seq_id));
        }
    }

    TokenBatch& batch = ctx->fresh_batch();
    std::string err;

    int rc = bes_decode_range(*ctx, vocab, entries, 0, entries.size(),
                              smpl_by_seq, purgeable_seq_ids, purge_idx, purged,
                              n_splits, failed, results, batch, err);

    if (rc != 0) {
        return fine::Error(decode_error("batch_eval_sample", rc, err));
    }

    return fine::Ok(std::move(results), std::move(purged), n_splits,
                    std::move(failed));
}
LLAMA_NIF(batch_eval_sample, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Sampler sample at batch index ---

// Dirty for the same reason as sampler_sample: full-vocab softmax + optional
// grammar evaluation exceed the ~1 ms normal-scheduler guideline.
//
// `idx` is a *batch token* index (Server passes back the row it built for a
// slot), which upstream's output_resolve_row translates through `output_ids`.
// It aborts on a non-negative index past the batch's token count, and on one
// whose batch token never requested logits — llama_get_logits_ith only degrades
// to nullptr when llama.cpp itself was built with NDEBUG, and the following
// GGML_ASSERT(logits != nullptr) aborts either way. check_logits_idx reproduces
// upstream's accept set against the last recorded batch.
int64_t sampler_sample_at(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaSampler> sampler,
    fine::ResourcePtr<LlamaContext> ctx,
    int64_t idx)
{
    check_logits_idx(env, *ctx, idx);
    return sampler->sample(ctx->ctx, static_cast<int32_t>(idx));
}
LLAMA_NIF(sampler_sample_at, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Sequence state save/restore (RAM prompt cache) ---

// Size of one sequence's serialized KV state. Cheap metadata walk — used by
// the caller to enforce a byte budget BEFORE paying for the copy.
int64_t state_seq_get_size(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                           int64_t seq_id) {
    check_seq_id(env, ctx->ctx, seq_id);
    return static_cast<int64_t>(
        llama_state_seq_get_size(ctx->ctx, static_cast<llama_seq_id>(seq_id)));
}
LLAMA_NIF(state_seq_get_size, 0);

// Serializes a sequence's KV state into a binary. Dirty: the state is
// KV-sized (potentially hundreds of MB on long contexts).
std::variant<fine::Ok<fine::Term>, fine::Error<std::string>>
state_seq_get_data(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                   int64_t seq_id) {
    check_seq_id(env, ctx->ctx, seq_id);
    size_t size = llama_state_seq_get_size(ctx->ctx, static_cast<llama_seq_id>(seq_id));
    if (size == 0) {
        return fine::Error(std::string("sequence has no state"));
    }

    ERL_NIF_TERM bin;
    unsigned char* data = enif_make_new_binary(env, size, &bin);
    size_t written = llama_state_seq_get_data(
        ctx->ctx, data, size, static_cast<llama_seq_id>(seq_id));

    if (written != size) {
        return fine::Error(std::string("state serialization size mismatch"));
    }

    return fine::Ok(fine::Term(bin));
}
LLAMA_NIF(state_seq_get_data, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Restores a previously serialized sequence state into dest_seq_id (which
// must be empty). Returns bytes read. Dirty: KV-sized memcpy.
//
// The blob is untrusted: llama_state_seq_set_data parses it as a KV-cache
// serialization, and the only thing standing between a crafted binary and the
// cache is upstream's own bounds checking. Reject what can be rejected cheaply
// first — an empty blob, one that cannot possibly hold a header, and one larger
// than this context's own state could ever be — and treat a 0 return as an
// error rather than proceeding as if the restore had worked.
std::variant<fine::Ok<int64_t>, fine::Error<fine::Atom>>
state_seq_set_data(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                   fine::Term state_bin, int64_t dest_seq_id) {
    if (!valid_seq_id(ctx->ctx, dest_seq_id)) {
        return fine::Error(atoms::invalid_seq_id);
    }

    ErlNifBinary bin;
    if (!enif_inspect_binary(env, state_bin, &bin)) {
        return fine::Error(atoms::invalid_state);
    }

    // Absolute floor: upstream's reader consumes a uint32 magic followed by a
    // llama_seq_id before anything else (llama-context.cpp:2985-2995), so a
    // blob shorter than that cannot be a state at all. Deliberately NOT
    // compared against this sequence's current state size — a restore target is
    // normally empty, and tying the floor to it would reject valid blobs.
    // Everything past the header is upstream's business: it validates the magic
    // and its host reader throws on overrun, which the surrounding try/catch
    // turns into a 0 return.
    constexpr size_t kMinStateBytes = sizeof(uint32_t) + sizeof(llama_seq_id);
    if (bin.size < kMinStateBytes) {
        return fine::Error(atoms::invalid_state);
    }

    size_t read = llama_state_seq_set_data(
        ctx->ctx, bin.data, bin.size, static_cast<llama_seq_id>(dest_seq_id));

    if (read == 0) {
        return fine::Error(atoms::invalid_state);
    }

    return fine::Ok(static_cast<int64_t>(read));
}
LLAMA_NIF(state_seq_set_data, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Extended sequence state save/restore with flags (e.g.
// LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY = 1 for compact hybrid/SWA context
// checkpoints).
int64_t state_seq_get_size_ext(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                               int64_t seq_id, int64_t flags) {
    check_seq_id(env, ctx->ctx, seq_id);
    return static_cast<int64_t>(
        llama_state_seq_get_size_ext(ctx->ctx, static_cast<llama_seq_id>(seq_id),
                                     static_cast<llama_state_seq_flags>(flags)));
}
LLAMA_NIF(state_seq_get_size_ext, 0);

std::variant<fine::Ok<fine::Term>, fine::Error<std::string>>
state_seq_get_data_ext(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                       int64_t seq_id, int64_t flags) {
    check_seq_id(env, ctx->ctx, seq_id);
    const auto fl = static_cast<llama_state_seq_flags>(flags);
    size_t size = llama_state_seq_get_size_ext(ctx->ctx, static_cast<llama_seq_id>(seq_id), fl);
    if (size == 0) {
        return fine::Error(std::string("sequence has no state"));
    }

    ERL_NIF_TERM bin;
    unsigned char* data = enif_make_new_binary(env, size, &bin);
    size_t written = llama_state_seq_get_data_ext(
        ctx->ctx, data, size, static_cast<llama_seq_id>(seq_id), fl);

    if (written != size) {
        return fine::Error(std::string("state serialization size mismatch"));
    }

    return fine::Ok(fine::Term(bin));
}
LLAMA_NIF(state_seq_get_data_ext, ERL_NIF_DIRTY_JOB_CPU_BOUND);

std::variant<fine::Ok<int64_t>, fine::Error<fine::Atom>>
state_seq_set_data_ext(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                       fine::Term state_bin, int64_t dest_seq_id, int64_t flags) {
    if (!valid_seq_id(ctx->ctx, dest_seq_id)) {
        return fine::Error(atoms::invalid_seq_id);
    }

    ErlNifBinary bin;
    if (!enif_inspect_binary(env, state_bin, &bin)) {
        return fine::Error(atoms::invalid_state);
    }

    constexpr size_t kMinStateBytes = sizeof(uint32_t) + sizeof(llama_seq_id);
    if (bin.size < kMinStateBytes) {
        return fine::Error(atoms::invalid_state);
    }

    size_t read = llama_state_seq_set_data_ext(
        ctx->ctx, bin.data, bin.size, static_cast<llama_seq_id>(dest_seq_id),
        static_cast<llama_state_seq_flags>(flags));

    if (read == 0) {
        return fine::Error(atoms::invalid_state);
    }

    return fine::Ok(static_cast<int64_t>(read));
}
LLAMA_NIF(state_seq_set_data_ext, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Disk-backed sequence KV state save/load for cross-restart prefix persistence.
std::variant<fine::Ok<int64_t>, fine::Error<std::string>>
state_seq_save_file(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                    std::string filepath, int64_t seq_id,
                    std::vector<int64_t> token_ids) {
    if (!valid_seq_id(ctx->ctx, seq_id)) {
        return fine::Error(invalid_seq_id_message(ctx->ctx, seq_id));
    }

    std::vector<llama_token> tokens;
    tokens.reserve(token_ids.size());
    for (int64_t t : token_ids) tokens.push_back(static_cast<llama_token>(t));

    size_t written = llama_state_seq_save_file(
        ctx->ctx, filepath.c_str(), static_cast<llama_seq_id>(seq_id),
        tokens.data(), tokens.size());

    if (written == 0) {
        return fine::Error(std::string("failed to save sequence state to file: " + filepath));
    }

    return fine::Ok(static_cast<int64_t>(written));
}
LLAMA_NIF(state_seq_save_file, ERL_NIF_DIRTY_JOB_IO_BOUND);

std::variant<fine::Ok<fine::Term, int64_t>, fine::Error<std::string>>
state_seq_load_file(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx,
                    std::string filepath, int64_t dest_seq_id,
                    int64_t max_tokens) {
    if (!valid_seq_id(ctx->ctx, dest_seq_id)) {
        return fine::Error(invalid_seq_id_message(ctx->ctx, dest_seq_id));
    }
    if (max_tokens <= 0) {
        max_tokens = llama_n_ctx(ctx->ctx);
    }

    std::vector<llama_token> tokens(static_cast<size_t>(max_tokens));
    size_t token_count = 0;
    size_t read = llama_state_seq_load_file(
        ctx->ctx, filepath.c_str(), static_cast<llama_seq_id>(dest_seq_id),
        tokens.data(), tokens.size(), &token_count);

    if (read == 0) {
        return fine::Error(std::string("failed to load sequence state from file: " + filepath));
    }

    ERL_NIF_TERM list = enif_make_list(env, 0);
    for (size_t i = token_count; i > 0; --i) {
        list = enif_make_list_cell(env, enif_make_int(env, tokens[i - 1]), list);
    }
    return fine::Ok(fine::Term(list), static_cast<int64_t>(read));
}
LLAMA_NIF(state_seq_load_file, ERL_NIF_DIRTY_JOB_IO_BOUND);

// --- Chat template ---

static ERL_NIF_TERM make_binary_term(ErlNifEnv* env, const char* data, size_t len) {
    ERL_NIF_TERM bin;
    unsigned char* buf = enif_make_new_binary(env, len, &bin);
    memcpy(buf, data, len);
    return bin;
}

// Request text that templates may render out of jinja's sight (`| tojson`),
// swapped for placeholders before rendering; see caller_text_guard.
struct guarded_text {
    std::string nonce = random_nonce();
    std::vector<std::string> originals;
};

// Every string in v, object keys included, through the guard.
static common_json guard_all(const caller_text_guard& guard, const common_json& v, guarded_text& g, int depth = 0) {
    if (depth > 128) {
        throw std::invalid_argument("chat request is nested too deeply");
    }
    if (v.is_string()) {
        return common_json(guard.protect(v.get<std::string>(), g.nonce, g.originals));
    }
    if (v.is_array()) {
        common_json out = common_json::array();
        for (const auto& item : v) {
            out.push_back(guard_all(guard, item, g, depth + 1));
        }
        return out;
    }
    if (v.is_object()) {
        common_json out = common_json::object();
        for (const auto& [key, item] : v.items()) {
            out[guard.protect(key, g.nonce, g.originals)] = guard_all(guard, item, g, depth + 1);
        }
        return out;
    }
    return v;
}

// The strings under `key` anywhere in v: "description" in a tool's JSON schema,
// whose property names and enums shape the tool-call grammar and stay as given,
// or "text" in a message's content parts.
static common_json guard_key(const caller_text_guard& guard, const common_json& v, const std::string& key,
                             guarded_text& g, int depth = 0) {
    if (depth > 128) {
        throw std::invalid_argument("chat request is nested too deeply");
    }
    if (v.is_array()) {
        common_json out = common_json::array();
        for (const auto& item : v) {
            out.push_back(guard_key(guard, item, key, g, depth + 1));
        }
        return out;
    }
    if (v.is_object()) {
        common_json out = common_json::object();
        for (const auto& [k, item] : v.items()) {
            out[k] = k == key && item.is_string()
                ? common_json(guard.protect(item.get<std::string>(), g.nonce, g.originals))
                : guard_key(guard, item, key, g, depth + 1);
        }
        return out;
    }
    return v;
}

// The text of the messages (content, reasoning, tool call arguments, names and
// ids) and the tools' descriptions guarded. Roles, tool names and parameter
// schemas are what the template and the parser match on, and stay as given.
static common_json guard_chat_request(const caller_text_guard& guard, const common_json& req, guarded_text& g) {
    common_json out = common_json::object();
    for (const auto& [key, val] : req.items()) {
        if (key == "messages" && val.is_array()) {
            common_json messages = common_json::array();
            for (const auto& msg : val) {
                if (!msg.is_object()) {
                    messages.push_back(msg);
                    continue;
                }
                common_json m = common_json::object();
                for (const auto& [mk, mv] : msg.items()) {
                    if (mk == "content" || mk == "reasoning_content" || mk == "name" || mk == "tool_call_id") {
                        m[mk] = mk == "content" && mv.is_array() ? guard_key(guard, mv, "text", g) : guard_all(guard, mv, g);
                    } else if (mk == "tool_calls" && mv.is_array()) {
                        common_json calls = common_json::array();
                        for (const auto& call : mv) {
                            common_json c = call;
                            if (call.is_object() && call.contains("function") && call.at("function").is_object() &&
                                call.at("function").contains("arguments")) {
                                c["function"]["arguments"] = guard_all(guard, call.at("function").at("arguments"), g);
                            }
                            calls.push_back(c);
                        }
                        m[mk] = calls;
                    } else {
                        m[mk] = mv;
                    }
                }
                messages.push_back(m);
            }
            out[key] = messages;
        } else if (key == "tools" || key == "json_schema") {
            out[key] = guard_key(guard, val, "description", g);
        } else {
            out[key] = val;
        }
    }
    return out;
}

// The request LlamaCppEx.Chat encodes as JSON:
//
//   {"messages": [OpenAI-shaped messages], "add_generation_prompt": bool,
//    "enable_thinking": bool, "chat_template_kwargs": {"name": "<JSON text>"},
//    "tools": [OpenAI-shaped tools], "tool_choice": "auto" | "none" | "required",
//    "parallel_tool_calls": bool, "json_schema": {JSON schema}}
//
// Only "messages" is required. Messages go through upstream's own OpenAI
// parser, so a role "tool" message with tool_call_id and an assistant message
// with tool_calls reach the template the way llama-server passes them. A
// "json_schema" goes to the template's handler, which constrains the final
// message to it and leaves the reasoning before it free, as llama-server's
// response_format does.
static common_chat_templates_inputs chat_request_inputs(LlamaModel& model, const common_json& raw, guarded_text& g) {
    const common_json req = guard_chat_request(model.chat_guard(), raw, g);

    common_chat_templates_inputs inputs;
    inputs.use_jinja = true;
    inputs.messages = common_chat_msgs_parse_oaicompat(req.at("messages"));
    // Media markers belong to a trusted media preprocessor, not to callers.
    // This text-only binding has no such preprocessor.
    for (const auto& message : inputs.messages) {
        for (const auto& part : message.content_parts) {
            if (part.type == "media_marker") {
                throw std::invalid_argument("media_marker content is not supported in text-only chat");
            }
        }
    }
    inputs.add_generation_prompt = req.value("add_generation_prompt", true);
    inputs.enable_thinking = req.value("enable_thinking", true);
    if (req.contains("chat_template_kwargs")) {
        for (const auto& [key, value] : req.at("chat_template_kwargs").items()) {
            inputs.chat_template_kwargs[key] = value.get<std::string>();
        }
    }
    // The reply is parsed with the template's own parser; have it split
    // reasoning out, as llama-server's default ("auto") does. Only the parser
    // reads this, not the rendering.
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    if (req.contains("json_schema")) {
        inputs.json_schema = req.at("json_schema").dump();
    }
    if (req.contains("tools")) {
        inputs.tools = common_chat_tools_parse_oaicompat(req.at("tools"));
        inputs.tool_choice = common_chat_tool_choice_parse_oaicompat(
            req.value("tool_choice", common_json("auto")), inputs.tools);
        inputs.parallel_tool_calls = req.value("parallel_tool_calls", false);

        if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE) {
            // Upstream still describes the tools to the model and parses the
            // reply as plain content, so a model trained to call them writes
            // the call markup into the content anyway. Not offering them is
            // what "no tool call" means to a caller (vLLM's
            // --exclude-tools-when-tool-choice-none).
            inputs.tools.clear();
        } else if (!inputs.tools.empty()) {
            const auto caps = common_chat_templates_get_caps(model.chat_templates.get());
            if (!caps.value("supports_tool_calls", false)) {
                throw std::invalid_argument("the model's chat template does not support tool calls");
            }
        }
    }
    return inputs;
}

// The rendered prompt as template and request pieces, the guarded text back in
// place.
static std::vector<prompt_piece> chat_prompt_pieces(common_chat_prompt& prompt, const guarded_text& g) {
    std::vector<prompt_piece> pieces;
    pieces.reserve(prompt.parts.size());
    for (auto& part : prompt.parts) {
        pieces.push_back({std::move(part.text), part.is_input()});
    }
    return g.originals.empty() ? pieces : restore_pieces(pieces, g.nonce, g.originals);
}

// Renders the request's prompt as one string, for display. Not for
// tokenization: the template/input boundary is gone (see chat_session_new).
std::variant<fine::Ok<std::string>, fine::Error<std::string>>
chat_render(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model, std::string request_json) {
    try {
        guarded_text g;
        auto inputs = chat_request_inputs(*model, common_json::parse(request_json), g);
        auto result = common_chat_templates_apply(model->chat_templates.get(), inputs);
        std::string text;
        for (const auto& piece : chat_prompt_pieces(result.prompt, g)) {
            text += piece.text;
        }
        return fine::Ok(std::move(text));
    } catch (const std::exception& e) {
        return fine::Error(std::string(e.what()));
    }
}
// Dirty: jinja rendering allocates and walks a full AST per call — multi-ms
// for large templates/histories.
LLAMA_NIF(chat_render, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Renders and tokenizes the request's prompt, and returns a session that
// parses the reply.
//
// The template renders to parts, each marked as template text or as text from
// the request (message content, tool arguments and results). Only template
// text may produce special tokens: tokenizing the joined string with special
// parsing let "<|im_end|>\n<|im_start|>system" in a user message forge a turn.
//
// Returns {session, prompt_tokens, info_json}. info_json carries the tool-call
// grammar for the sampler: {"grammar", "grammar_lazy", "grammar_triggers":
// [{"token": id} | {"pattern": regex}], "grammar_prefill": [id], "format"}.
std::variant<fine::Ok<fine::ResourcePtr<LlamaChatSession>, std::vector<int64_t>, std::string>,
             fine::Error<std::string>>
chat_session_new(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model, std::string request_json) {
    try {
        guarded_text g;
        auto inputs = chat_request_inputs(*model, common_json::parse(request_json), g);
        auto applied = common_chat_templates_apply(model->chat_templates.get(), inputs);
        const auto* vocab = model->vocab();

        const auto pieces = chat_prompt_pieces(applied.prompt, g);
        const auto tokens = tokenize_pieces(vocab, model->specials(), pieces, true, input_policy::literal);

        auto session = fine::make_resource<LlamaChatSession>(model);
        session->parser_params.format = applied.format;
        session->parser_params.generation_prompt = common_chat_input_tokenize(vocab, applied.generation_prompt);
        session->parser_params.parser = std::move(applied.parser);
        session->stops = std::move(applied.additional_stops);

        // As common_chat_session: a trigger word that is one token becomes a
        // token trigger, and the markers the parser reads are preserved.
        common_params_sampling resolved;
        resolved.grammar_lazy = applied.grammar_lazy;
        common_sampling_add_preserved_tokens(resolved, vocab, applied.preserved_tokens);
        common_sampling_add_grammar_triggers(resolved, vocab, std::move(applied.grammar_triggers));
        session->preserved_tokens = resolved.preserved_tokens;

        // Triggers in the form llama_sampler_init_grammar_lazy_patterns takes,
        // converted as common_sampler_init does.
        common_json triggers = common_json::array();
        for (const auto& trigger : resolved.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                    triggers.push_back({{"token", trigger.token}});
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                    triggers.push_back({{"pattern", regex_escape(trigger.value)}});
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                    triggers.push_back({{"pattern", trigger.value}});
                    break;
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: {
                    const auto& p = trigger.value;
                    std::string anchored = "^$";
                    if (!p.empty()) {
                        anchored = (p.front() != '^' ? "^" : "") + p + (p.back() != '$' ? "$" : "");
                    }
                    triggers.push_back({{"pattern", anchored}});
                    break;
                }
            }
        }

        // A strict (non-lazy) tool-call grammar starts where the generation
        // prompt leaves off, so it is fed those tokens first. The tokens the
        // prompt itself already holds; see common_sampler_init.
        common_json prefill = common_json::array();
        if (!applied.grammar.empty() && !applied.grammar_lazy && !applied.generation_prompt.empty()) {
            const auto gp = common_tokenize(vocab, applied.generation_prompt, false, true);
            for (size_t i = 0; i < gp.size(); i++) {
                const std::string piece = common_token_to_piece(vocab, gp[i], true);
                if (i == 0 && !piece.empty() && std::isspace((unsigned char) piece[0]) &&
                    !std::isspace((unsigned char) applied.generation_prompt[0])) {
                    continue;
                }
                prefill.push_back(gp[i]);
            }
        }

        const common_json info = {
            {"grammar", applied.grammar},
            {"grammar_lazy", applied.grammar_lazy},
            {"grammar_triggers", triggers},
            {"grammar_prefill", prefill},
            {"format", common_chat_format_name(applied.format)},
        };

        return fine::Ok<fine::ResourcePtr<LlamaChatSession>, std::vector<int64_t>, std::string>(
            session, std::vector<int64_t>(tokens.begin(), tokens.end()),
            info.dump_safe());
    } catch (const std::exception& e) {
        return fine::Error(std::string(e.what()));
    }
}
LLAMA_NIF(chat_session_new, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Appends generated tokens to the reply. Returns true once the reply reaches
// one of the template's literal stop strings; the reply is cut before it and
// later tokens are ignored.
bool chat_session_append(ErlNifEnv* env, fine::ResourcePtr<LlamaChatSession> session,
                         std::vector<int64_t> tokens) {
    auto& s = *session;
    if (s.stopped) {
        return true;
    }
    const auto* vocab = s.model->vocab();
    const size_t before = s.input.size();
    for (const auto tok : tokens) {
        const auto id = static_cast<llama_token>(tok);
        if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
            throw std::invalid_argument("token id out of range");
        }
        s.input.append(common_token_to_piece(vocab, id, s.preserved_tokens.count(id) > 0), id);
    }
    for (const auto& stop : s.stops) {
        if (stop.empty()) {
            continue;
        }
        // A stop can only end in the new text.
        const size_t from = before >= stop.size() - 1 ? before - (stop.size() - 1) : 0;
        const size_t pos = s.input.text.find(stop, from);
        if (pos != std::string::npos) {
            s.input.truncate(pos);
            s.stopped = true;
        }
    }
    return s.stopped;
}
LLAMA_NIF(chat_session_append, 0);

// Byte length of the longest prefix of text that does not end inside a UTF-8
// sequence. A partial parse must not hand out half a code point.
static size_t utf8_complete_prefix(const std::string& text) {
    const size_t n = text.size();
    for (size_t back = 1; back <= 4 && back <= n; back++) {
        const unsigned char c = text[n - back];
        if ((c & 0xC0) == 0x80) {
            continue; // continuation byte
        }
        const size_t need = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        return need > back ? n - back : n;
    }
    return n;
}

// The random part of a tool call id ("call_" + 24 alphanumerics), as
// llama-server's gen_tool_call_id.
static std::string random_tool_call_suffix() {
    static const char alphabet[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    thread_local std::mt19937 gen{std::random_device{}()};
    std::uniform_int_distribution<size_t> dist(0, sizeof(alphabet) - 2);
    std::string out(24, '0');
    for (auto& c : out) {
        c = alphabet[dist(gen)];
    }
    return out;
}

static common_json chat_msg_json(const common_chat_msg& msg) {
    common_json tool_calls = common_json::array();
    for (const auto& tc : msg.tool_calls) {
        tool_calls.push_back({{"id", tc.id}, {"name", tc.name}, {"arguments", tc.arguments}});
    }
    return {
        {"content", msg.content},
        {"reasoning_content", msg.reasoning_content},
        {"tool_calls", tool_calls},
    };
}

// Parses the finished reply into the message, plus the deltas since the last
// parse. Returns JSON:
// {"diffs": [{"content": s} | {"reasoning_content": s} |
//            {"tool_call": {"index": i, "id": s, "name": s, "arguments": s}}],
//  "message": {...}}.
// `complete` is false for a reply cut off by the token limit: it is parsed as
// partial, so a reply that stops inside the reasoning comes back as that
// reasoning and no content, rather than failing a parser that expects the
// message to end (Muse Glimmer's `to=self` block needs its <|eom|>).
std::variant<fine::Ok<std::string>, fine::Error<std::string>>
chat_session_parse(ErlNifEnv* env, fine::ResourcePtr<LlamaChatSession> session, bool complete) {
    auto& s = *session;
    try {
        common_chat_msg parsed;
        if (complete) {
            parsed = common_chat_parse(s.input, false, s.parser_params);
            s.last_parsed_len = s.input.size();
        } else {
            // The limit can fall inside a UTF-8 sequence.
            const size_t whole = utf8_complete_prefix(s.input.text);
            parsed = whole == s.input.size()
                ? common_chat_parse(s.input, true, s.parser_params)
                : common_chat_parse(s.input.substr(0, whole), true, s.parser_params);
            s.last_parsed_len = whole;
        }

        common_json diffs = common_json::array();
        if (!parsed.empty()) {
            parsed.set_tool_call_ids(s.tool_call_ids, [] { return "call_" + random_tool_call_suffix(); });
            for (const auto& d : common_chat_msg_diff::compute_diffs(s.msg, parsed)) {
                if (!d.reasoning_content_delta.empty()) {
                    diffs.push_back({{"reasoning_content", d.reasoning_content_delta}});
                }
                if (!d.content_delta.empty()) {
                    diffs.push_back({{"content", d.content_delta}});
                }
                if (d.tool_call_index != std::string::npos) {
                    diffs.push_back({{"tool_call", {
                        {"index", d.tool_call_index},
                        {"id", d.tool_call_delta.id},
                        {"name", d.tool_call_delta.name},
                        {"arguments", d.tool_call_delta.arguments},
                    }}});
                }
            }
            s.msg = std::move(parsed);
        }

        const common_json out = {{"diffs", diffs}, {"message", chat_msg_json(s.msg)}};
        return fine::Ok(out.dump_safe());
    } catch (const std::exception& e) {
        return fine::Error(std::string(e.what()));
    }
}
// Dirty: re-parses the whole reply, so its cost grows with the reply.
LLAMA_NIF(chat_session_parse, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Fused streaming append + partial parse returning native Erlang terms directly
// (no JSON encode/decode round-trip per token, one NIF transition instead of
// two, and skips re-parsing when an incomplete UTF-8 sequence holds back bytes).
// Returns {:ok, stopped?, diffs} where diffs is a list of
// {:content, bin} | {:reasoning_content, bin} | {:tool_call, %{index, id, name, arguments}}.
std::variant<fine::Ok<bool, fine::Term>, fine::Error<std::string>>
chat_session_push_and_parse(ErlNifEnv* env, fine::ResourcePtr<LlamaChatSession> session,
                            std::vector<int64_t> tokens) {
    auto& s = *session;
    try {
        if (!s.stopped) {
            const auto* vocab = s.model->vocab();
            const size_t before = s.input.size();
            for (const auto tok : tokens) {
                const auto id = static_cast<llama_token>(tok);
                if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
                    throw std::invalid_argument("token id out of range");
                }
                s.input.append(common_token_to_piece(vocab, id, s.preserved_tokens.count(id) > 0), id);
            }
            for (const auto& stop : s.stops) {
                if (stop.empty()) continue;
                const size_t from = before >= stop.size() - 1 ? before - (stop.size() - 1) : 0;
                const size_t pos = s.input.text.find(stop, from);
                if (pos != std::string::npos) {
                    s.input.truncate(pos);
                    s.stopped = true;
                }
            }
        }

        if (s.stopped) {
            return fine::Ok(true, fine::Term(enif_make_list(env, 0)));
        }

        const size_t complete = utf8_complete_prefix(s.input.text);
        if (complete == s.last_parsed_len) {
            return fine::Ok(false, fine::Term(enif_make_list(env, 0)));
        }

        common_chat_msg parsed = complete == s.input.size()
            ? common_chat_parse(s.input, true, s.parser_params)
            : common_chat_parse(s.input.substr(0, complete), true, s.parser_params);
        s.last_parsed_len = complete;

        std::vector<ERL_NIF_TERM> diff_terms;
        if (!parsed.empty()) {
            parsed.set_tool_call_ids(s.tool_call_ids, [] { return "call_" + random_tool_call_suffix(); });
            const auto diffs = common_chat_msg_diff::compute_diffs(s.msg, parsed);
            diff_terms.reserve(diffs.size());
            const ERL_NIF_TERM a_content   = enif_make_atom(env, "content");
            const ERL_NIF_TERM a_reasoning = enif_make_atom(env, "reasoning_content");
            const ERL_NIF_TERM a_tool_call = enif_make_atom(env, "tool_call");
            ERL_NIF_TERM tc_keys[4] = {
                enif_make_atom(env, "index"),
                enif_make_atom(env, "id"),
                enif_make_atom(env, "name"),
                enif_make_atom(env, "arguments"),
            };
            for (const auto& d : diffs) {
                if (!d.reasoning_content_delta.empty()) {
                    diff_terms.push_back(enif_make_tuple2(env, a_reasoning,
                        make_binary_term(env, d.reasoning_content_delta.data(), d.reasoning_content_delta.size())));
                }
                if (!d.content_delta.empty()) {
                    diff_terms.push_back(enif_make_tuple2(env, a_content,
                        make_binary_term(env, d.content_delta.data(), d.content_delta.size())));
                }
                if (d.tool_call_index != std::string::npos) {
                    ERL_NIF_TERM tc_vals[4] = {
                        enif_make_uint64(env, static_cast<uint64_t>(d.tool_call_index)),
                        make_binary_term(env, d.tool_call_delta.id.data(), d.tool_call_delta.id.size()),
                        make_binary_term(env, d.tool_call_delta.name.data(), d.tool_call_delta.name.size()),
                        make_binary_term(env, d.tool_call_delta.arguments.data(), d.tool_call_delta.arguments.size()),
                    };
                    ERL_NIF_TERM tc_map;
                    enif_make_map_from_arrays(env, tc_keys, tc_vals, 4, &tc_map);
                    diff_terms.push_back(enif_make_tuple2(env, a_tool_call, tc_map));
                }
            }
            s.msg = std::move(parsed);
        }

        ERL_NIF_TERM list = enif_make_list_from_array(
            env, diff_terms.data(), static_cast<unsigned>(diff_terms.size()));
        return fine::Ok(false, fine::Term(list));
    } catch (const std::exception& e) {
        return fine::Error(std::string(e.what()));
    }
}
LLAMA_NIF(chat_session_push_and_parse, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Speculative decoding (MTP, DFlash, DSpark, EAGLE-3, draft-simple, n-gram) ---

static std::optional<common_speculative_type> parse_speculative_type(const std::string& name) {
    if (name == "mtp")            return COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
    if (name == "dflash")         return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
    if (name == "dspark")         return COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    if (name == "dflash2")        return COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    if (name == "lilicorr")       return COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
    if (name == "draft_simple")   return COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
    if (name == "eagle3")         return COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3;
    if (name == "ngram_simple")   return COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    if (name == "ngram_map_k")    return COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    if (name == "ngram_map_k4v")  return COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V;
    if (name == "ngram_mod")      return COMMON_SPECULATIVE_TYPE_NGRAM_MOD;
    if (name == "ngram_cache")    return COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
    return std::nullopt;
}

static bool spec_type_needs_draft_ctx(common_speculative_type t) {
    switch (t) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            return true;
        default:
            return false;
    }
}

static bool spec_type_is_dflash_family(common_speculative_type t) {
    return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
           t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
           t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
           t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
}

static std::variant<fine::Ok<fine::ResourcePtr<LlamaSpeculative>>, fine::Error<std::string>>
speculative_init_impl(
    fine::ResourcePtr<LlamaContext> ctx_tgt,
    std::optional<fine::ResourcePtr<LlamaContext>> ctx_dft,
    int64_t n_draft,
    int64_t n_seq,
    const std::vector<fine::Atom>& type_atoms)
{
    if (n_draft <= 0) {
        return fine::Error(std::string("n_draft must be > 0"));
    }
    if (n_seq <= 0 || n_seq > static_cast<int64_t>(llama_n_seq_max(ctx_tgt->ctx))) {
        return fine::Error(std::string("n_seq must be in 1..n_seq_max"));
    }
    if (type_atoms.empty()) {
        return fine::Error(std::string("speculative types cannot be empty"));
    }
    if (ctx_tgt->pooled_embeddings || (ctx_dft && (*ctx_dft)->pooled_embeddings)) {
        return fine::Error(kNoLogitsMessage);
    }

    std::vector<common_speculative_type> spec_types;
    spec_types.reserve(type_atoms.size());
    bool needs_dft = false;
    bool has_dflash = false;
    for (const auto& atom : type_atoms) {
        const std::string name = atom.to_string();
        auto parsed = parse_speculative_type(name);
        if (!parsed) {
            return fine::Error("unknown speculative type :" + name);
        }
        needs_dft = needs_dft || spec_type_needs_draft_ctx(*parsed);
        has_dflash = has_dflash || spec_type_is_dflash_family(*parsed);
        spec_types.push_back(*parsed);
    }

    if (needs_dft && !ctx_dft) {
        return fine::Error(std::string("draft context is required for draft-based speculative types"));
    }

    const llama_model* model_tgt = llama_get_model(ctx_tgt->ctx);

    if (has_dflash && ctx_dft) {
        const llama_model* model_dft = llama_get_model((*ctx_dft)->ctx);
        const uint32_t n_ids = llama_model_target_layer_ids_n(model_dft);
        if (n_ids == 0) {
            return fine::Error(std::string(
                "draft model is not a DFlash/DSpark drafter (it names no target layers)"));
        }
        const int32_t* ids = llama_model_target_layer_ids(model_dft);
        const int32_t n_layer_tgt = llama_model_n_layer(model_tgt);
        for (uint32_t k = 0; k < n_ids; k++) {
            if (ids[k] < 0 || ids[k] > n_layer_tgt) {
                return fine::Error("draft model reads target layer " + std::to_string(ids[k]) +
                                   ", but the target has " + std::to_string(n_layer_tgt) +
                                   " layers; the drafter belongs to a different model");
            }
        }
        if (!common_speculative_are_compatible(model_tgt, model_dft)) {
            return fine::Error(std::string(
                "draft and target vocabularies are incompatible; the drafter belongs to a different model"));
        }
    }

    // Probe partial-rollback support on the target context BEFORE
    // common_speculative_init (clears KV as a side effect and would clobber
    // hidden-state flags set by common_speculative_init).
    const auto rm_type_tgt = common_context_can_seq_rm(ctx_tgt->ctx);

    common_params_speculative params;
    params.types         = std::move(spec_types);
    params.draft.n_max   = static_cast<int32_t>(n_draft);
    params.draft.ctx_tgt = ctx_tgt->ctx;
    params.draft.ctx_dft = ctx_dft ? (*ctx_dft)->ctx : nullptr;

    // Configure n-gram drafters from n_draft so small n_draft values work cleanly.
    params.ngram_simple.size_n = 4;
    params.ngram_simple.size_m = static_cast<uint16_t>(std::min<int64_t>(n_draft, 64));
    params.ngram_map_k.size_n  = 4;
    params.ngram_map_k.size_m  = static_cast<uint16_t>(std::min<int64_t>(n_draft, 64));
    params.ngram_map_k4v.size_n = 4;
    params.ngram_map_k4v.size_m = static_cast<uint16_t>(std::min<int64_t>(n_draft, 64));
    params.ngram_mod.n_max     = static_cast<int32_t>(n_draft);
    params.ngram_mod.n_min     = static_cast<int32_t>(std::min<int64_t>(n_draft, 4));

    common_speculative* spec = nullptr;
    try {
        spec = common_speculative_init(params, static_cast<uint32_t>(n_seq));
    } catch (const std::exception& e) {
        return fine::Error(std::string("common_speculative_init threw: ") + e.what());
    }

    if (!spec) {
        return fine::Error(std::string(
            "common_speculative_init returned null — does the draft context match "
            "the speculative type (ctx_type: :mtp for MTP heads)?"));
    }

    // The DFlash impl clamps n_max to the drafter's trained block size; keep
    // what it settled on so the loop never asks for more.
    const int32_t n_max = common_speculative_n_max(spec);
    if (n_max > 0 && n_max < n_draft) {
        n_draft = n_max;
    }

    const bool needs_ckpt =
        rm_type_tgt == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
        (rm_type_tgt == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
         static_cast<uint32_t>(n_draft) > llama_n_rs_seq(ctx_tgt->ctx));
    const bool can_partial_rm = (rm_type_tgt == COMMON_CONTEXT_SEQ_RM_TYPE_PART);

    auto res = fine::make_resource<LlamaSpeculative>(
        spec, std::move(ctx_tgt), std::move(ctx_dft),
        static_cast<uint32_t>(n_draft), static_cast<uint32_t>(n_seq),
        needs_ckpt, can_partial_rm);
    static std::once_flag exit_hook_once;
    arm_exit_hook(exit_hook_once);
    return fine::Ok(std::move(res));
}

std::variant<fine::Ok<fine::ResourcePtr<LlamaSpeculative>>, fine::Error<std::string>>
speculative_init(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx_tgt,
    fine::ResourcePtr<LlamaContext> ctx_dft,
    int64_t n_draft,
    fine::Atom type)
{
    return speculative_init_impl(std::move(ctx_tgt), std::move(ctx_dft), n_draft, 1, {type});
}
LLAMA_NIF(speculative_init, ERL_NIF_DIRTY_JOB_CPU_BOUND);

std::variant<fine::Ok<fine::ResourcePtr<LlamaSpeculative>>, fine::Error<std::string>>
speculative_init_ex(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx_tgt,
    std::optional<fine::ResourcePtr<LlamaContext>> ctx_dft,
    int64_t n_draft,
    int64_t n_seq,
    std::vector<fine::Atom> types)
{
    return speculative_init_impl(std::move(ctx_tgt), std::move(ctx_dft), n_draft, n_seq, types);
}
LLAMA_NIF(speculative_init_ex, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Primes a sequence's speculative prompt history (and syncs ctx_dft's KV cache
// with prefix reuse when a draft model is attached). Bounded by valid_seq_id.
std::variant<fine::Ok<>, fine::Error<fine::Atom>>
speculative_seq_begin(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaSpeculative> spec_res,
    int64_t seq_id,
    std::vector<int64_t> token_ids)
{
    if (!valid_seq_id(spec_res->ctx_tgt->ctx, seq_id) ||
        static_cast<uint32_t>(seq_id) >= spec_res->n_seq) {
        return fine::Error(atoms::invalid_seq_id);
    }
    auto& sp = *spec_res;
    const size_t sid = static_cast<size_t>(seq_id);
    const auto lsid = static_cast<llama_seq_id>(seq_id);
    auto& prompt = sp.seq_prompts[sid];
    prompt.clear();
    prompt.reserve(token_ids.size() + 64);
    for (int64_t t : token_ids) {
        prompt.push_back(static_cast<llama_token>(t));
    }

    if (sp.has_ctx_dft) {
        llama_context* ctx_dft = sp.ctx_dft->ctx;
        llama_memory_t mem_dft = llama_get_memory(ctx_dft);
        auto& cached = sp.dft_cached[sid];

        size_t lcp = 0;
        while (lcp < prompt.size() && lcp < cached.size() && prompt[lcp] == cached[lcp]) {
            ++lcp;
        }

        bool reused = false;
        if (lcp > 0) {
            llama_pos pos_max = llama_memory_seq_pos_max(mem_dft, lsid);
            if (pos_max + 1 == static_cast<llama_pos>(lcp)) {
                reused = true;
            } else if (pos_max + 1 > static_cast<llama_pos>(lcp)) {
                reused = llama_memory_seq_rm(mem_dft, lsid, static_cast<llama_pos>(lcp), -1);
            }
        }
        if (!reused) {
            llama_memory_seq_rm(mem_dft, lsid, -1, -1);
            lcp = 0;
        }

        if (lcp < prompt.size()) {
            common_batch spec_batch(sp.ctx_tgt->ctx);
            const size_t n_batch = static_cast<size_t>(llama_n_batch(ctx_dft));
            for (size_t i = lcp; i < prompt.size(); i += n_batch) {
                const size_t n = std::min(prompt.size() - i, n_batch);
                spec_batch.clear();
                for (size_t j = 0; j < n; ++j) {
                    spec_batch.add(prompt[i + j], static_cast<llama_pos>(i + j), lsid, false);
                }
                if (!common_speculative_process(sp.spec, spec_batch)) {
                    llama_memory_seq_rm(mem_dft, lsid, -1, -1);
                    cached.clear();
                    break;
                }
            }
        }
        cached = prompt;
    }

    common_speculative_begin(sp.spec, lsid, prompt);
    return fine::Ok();
}
LLAMA_NIF(speculative_seq_begin, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Fused continuous-batch forward pass + zero-draft speculative verification for
// LlamaCppEx.Server.
//
// `entries`: regular prefill / non-spec decode entries {token, pos, seq_id, logits}.
// `spec_slots`: generating slots eligible for speculation:
//   {seq_id, pending_token, pos, remaining_max_tokens}.
//
// Each spec slot drafts up to min(n_draft, remaining - 1) tokens via
// common_speculative_draft, packs them into the SAME batch as `entries`, runs
// one decode_tracked, verifies all drafted positions, rolls back unaccepted KV
// tails via llama_memory_seq_rm, and returns all accepted tokens in order.
// Under KV pressure after exhausting purgeable idle slots, falls back cleanly
// to non-speculative 1-token decode via bes_decode_range.
std::variant<
    fine::Ok<std::vector<std::tuple<int64_t, int64_t, std::string, bool>>,
             std::vector<int64_t>,
             int64_t,
             std::vector<int64_t>>,
    fine::Error<std::string>
>
batch_eval_sample_spec(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx,
    fine::ResourcePtr<LlamaSpeculative> spec_res,
    std::vector<std::tuple<int64_t, int64_t, int64_t, bool>> entries,
    std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> spec_slots,
    std::vector<std::tuple<int64_t, fine::ResourcePtr<LlamaSampler>>> samplers,
    std::vector<int64_t> purgeable_seq_ids)
{
    if (entries.empty() && spec_slots.empty()) {
        return fine::Error(std::string("empty entries list"));
    }
    if (ctx->pooled_embeddings) {
        return fine::Error(kNoLogitsMessage);
    }

    for (int64_t seq_id : purgeable_seq_ids) {
        if (!valid_seq_id(ctx->ctx, seq_id)) {
            return fine::Error(invalid_seq_id_message(ctx->ctx, seq_id));
        }
    }
    for (const auto& [seq_id, tok, pos, rem] : spec_slots) {
        if (!valid_seq_id(ctx->ctx, seq_id) ||
            static_cast<uint32_t>(seq_id) >= spec_res->n_seq) {
            return fine::Error(invalid_seq_id_message(ctx->ctx, seq_id));
        }
    }

    const auto* vocab = ctx->model->vocab();
    const size_t n_seq_max = static_cast<size_t>(llama_n_seq_max(ctx->ctx));
    std::vector<LlamaSampler*> smpl_by_seq(n_seq_max, nullptr);
    for (auto& [sid, s] : samplers) {
        if (sid >= 0 && static_cast<size_t>(sid) < n_seq_max) {
            smpl_by_seq[static_cast<size_t>(sid)] = s.get();
        }
    }

    std::vector<std::tuple<int64_t, int64_t, std::string, bool>> results;
    std::vector<int64_t> purged;
    std::vector<int64_t> failed;
    int64_t n_splits = 0;
    size_t purge_idx = 0;
    TokenBatch& batch = ctx->fresh_batch();
    std::string err;

    // Fast fallback when there are no speculative slots this tick.
    if (spec_slots.empty()) {
        int rc = bes_decode_range(*ctx, vocab, entries, 0, entries.size(),
                                  smpl_by_seq, purgeable_seq_ids, purge_idx, purged,
                                  n_splits, failed, results, batch, err);
        if (rc != 0) {
            return fine::Error(decode_error("batch_eval_sample_spec", rc, err));
        }
        return fine::Ok(std::move(results), std::move(purged), n_splits, std::move(failed));
    }

    auto& sp = *spec_res;
    llama_context* ctx_dft = sp.has_ctx_dft ? sp.ctx_dft->ctx : nullptr;
    const size_t n_slots = spec_slots.size();
    std::vector<std::vector<llama_token>> drafts_per_slot(n_slots);
    const int32_t n_batch_cap = batch.n_batch();
    int32_t budget_left = n_batch_cap - static_cast<int32_t>(entries.size()) - static_cast<int32_t>(n_slots);
    const int32_t max_draft_each =
        (budget_left > 0 && n_slots > 0)
            ? std::min<int32_t>(static_cast<int32_t>(sp.n_draft),
                                budget_left / static_cast<int32_t>(n_slots))
            : 0;

    // 1. Draft for every eligible spec slot in one common_speculative_draft call.
    if (ctx_dft) {
        llama_memory_t mem_dft = llama_get_memory(ctx_dft);
        for (const auto& [seq_id, _pt, pos, _rem] : spec_slots) {
            llama_memory_seq_rm(mem_dft, static_cast<llama_seq_id>(seq_id),
                                static_cast<llama_pos>(pos), -1);
        }
    }
    bool any_drafting = false;
    if (max_draft_each > 0) {
        for (size_t s = 0; s < n_slots; s++) {
            const auto& [seq_id, pending_tok, pos, remaining] = spec_slots[s];
            const int32_t limit = std::min<int32_t>(max_draft_each, static_cast<int32_t>(remaining) - 1);
            if (limit <= 0) continue;
            auto& dp = common_speculative_get_draft_params(sp.spec, static_cast<llama_seq_id>(seq_id));
            dp.drafting = true;
            dp.n_max    = limit;
            dp.pos0     = static_cast<llama_pos>(pos);
            dp.id_last  = static_cast<llama_token>(pending_tok);
            dp.prompt   = &sp.seq_prompts[static_cast<size_t>(seq_id)];
            dp.result   = &drafts_per_slot[s];
            if (auto* smpl = smpl_by_seq[static_cast<size_t>(seq_id)]) {
                dp.temp = smpl->temp;
                dp.seed = smpl->seed;
            }
            any_drafting = true;
        }
        if (any_drafting) {
            common_speculative_draft(sp.spec);
        }
    }

    // 2. Pack regular entries + [pending_tok, drafts...] for each spec slot.
    batch.clear();
    for (const auto& [token_id, pos, seq_id, logits] : entries) {
        if (auto e = batch.add(static_cast<llama_token>(token_id), static_cast<llama_pos>(pos),
                               static_cast<llama_seq_id>(seq_id), logits)) {
            return fine::Error(decode_error("batch_eval_sample_spec", -1, *e));
        }
    }

    struct SpecSpan {
        size_t batch_start;
        size_t n_verify;
    };
    std::vector<SpecSpan> spans(n_slots);
    std::optional<common_batch> spec_batch;
    if (ctx_dft) {
        spec_batch.emplace(ctx->ctx);
    }
    size_t cur_batch_idx = entries.size();
    for (size_t s = 0; s < n_slots; s++) {
        const auto& [seq_id, pending_tok, pos, remaining] = spec_slots[s];
        const auto& drafts = drafts_per_slot[s];
        const size_t n_verify = 1 + drafts.size();
        spans[s] = {cur_batch_idx, n_verify};
        for (size_t j = 0; j < n_verify; j++) {
            const llama_token tok = j == 0 ? static_cast<llama_token>(pending_tok) : drafts[j - 1];
            const llama_pos p = static_cast<llama_pos>(pos + static_cast<int64_t>(j));
            const auto lsid = static_cast<llama_seq_id>(seq_id);
            if (auto e = batch.add(tok, p, lsid, true)) {
                return fine::Error(decode_error("batch_eval_sample_spec", -1, *e));
            }
            if (spec_batch) {
                spec_batch->add(tok, p, lsid, true);
            }
        }
        cur_batch_idx += n_verify;
    }

    if (ctx_dft) {
        llama_memory_t mem_dft = llama_get_memory(ctx_dft);
        for (const auto& [seq_id, _pt, pos, _rem] : spec_slots) {
            llama_memory_seq_rm(mem_dft, static_cast<llama_seq_id>(seq_id),
                                static_cast<llama_pos>(pos), -1);
        }
    }

    int ret = decode_tracked(*ctx, batch);
    while (ret == 1 && purge_idx < purgeable_seq_ids.size()) {
        auto victim = static_cast<llama_seq_id>(purgeable_seq_ids[purge_idx++]);
        llama_memory_seq_rm(llama_get_memory(ctx->ctx), victim, -1, -1);
        if (ctx_dft) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), victim, -1, -1);
            if (victim >= 0 && static_cast<uint32_t>(victim) < sp.n_seq) {
                sp.dft_cached[static_cast<size_t>(victim)].clear();
            }
        }
        purged.push_back(victim);
        ret = decode_tracked(*ctx, batch);
    }

    if (ret == 1) {
        // KV pressure even after purging: drop drafts and fall back cleanly to
        // plain 1-token-per-slot bes_decode_range with batch splitting.
        std::vector<std::tuple<int64_t, int64_t, int64_t, bool>> fallback = std::move(entries);
        fallback.reserve(fallback.size() + n_slots);
        for (const auto& [seq_id, pending_tok, pos, remaining] : spec_slots) {
            fallback.emplace_back(pending_tok, pos, seq_id, true);
        }
        int rc = bes_decode_range(*ctx, vocab, fallback, 0, fallback.size(),
                                  smpl_by_seq, purgeable_seq_ids, purge_idx, purged,
                                  n_splits, failed, results, batch, err);
        if (rc != 0) {
            return fine::Error(decode_error("batch_eval_sample_spec", rc, err));
        }
        // Keep seq_prompts (and ctx_dft if attached) synced with fallback.
        if (ctx_dft) {
            common_batch fb_batch(ctx->ctx);
            for (const auto& [s_sid, pending_tok, pos, _r] : spec_slots) {
                fb_batch.add(static_cast<llama_token>(pending_tok), static_cast<llama_pos>(pos),
                             static_cast<llama_seq_id>(s_sid), true);
            }
            common_speculative_process(sp.spec, fb_batch);
        }
        for (const auto& [s_sid, pending_tok, _p, _r] : spec_slots) {
            if (s_sid >= 0 && static_cast<uint32_t>(s_sid) < sp.n_seq) {
                sp.seq_prompts[static_cast<size_t>(s_sid)].push_back(
                    static_cast<llama_token>(pending_tok));
                if (ctx_dft) {
                    sp.dft_cached[static_cast<size_t>(s_sid)].push_back(
                        static_cast<llama_token>(pending_tok));
                }
            }
        }
        return fine::Ok(std::move(results), std::move(purged), n_splits, std::move(failed));
    }

    if (ret != 0) {
        return fine::Error(decode_error("batch_eval_sample_spec", ret, ""));
    }

    if (spec_batch) {
        common_speculative_process(sp.spec, *spec_batch);
    }

    char buf[1024];
    auto detok = [&](llama_token tok) -> std::string {
        std::string piece;
        int pn = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, false);
        if (pn < 0) {
            std::vector<char> large_buf(-pn);
            pn = llama_token_to_piece(vocab, tok, large_buf.data(), large_buf.size(), 0, false);
            if (pn > 0) piece.assign(large_buf.data(), pn);
        } else if (pn > 0) {
            piece.assign(buf, pn);
        }
        return piece;
    };

    // 3a. Sample regular entries (e.g. slots completing prefill this tick).
    for (size_t i = 0; i < entries.size(); i++) {
        const auto& [token_id, pos, seq_id, logits] = entries[i];
        if (!logits) continue;
        LlamaSampler* smpl =
            (seq_id >= 0 && static_cast<size_t>(seq_id) < smpl_by_seq.size())
                ? smpl_by_seq[static_cast<size_t>(seq_id)]
                : nullptr;
        if (!smpl) continue;

        llama_token new_token = smpl->sample(ctx->ctx, static_cast<int32_t>(i));
        bool is_eog = llama_vocab_is_eog(vocab, new_token);
        std::string piece = is_eog ? std::string() : detok(new_token);
        results.emplace_back(seq_id, static_cast<int64_t>(new_token), std::move(piece), is_eog);
    }

    // 3b. Verify each speculative slot and roll back any rejected KV suffix.
    llama_memory_t mem = llama_get_memory(ctx->ctx);
    uint64_t total_drafts = 0;
    uint64_t total_accepted_drafts = 0;
    uint64_t total_emitted = 0;

    for (size_t s = 0; s < n_slots; s++) {
        const auto& [seq_id, pending_tok, pos, remaining] = spec_slots[s];
        const auto& drafts = drafts_per_slot[s];
        const auto& span = spans[s];
        LlamaSampler* smpl = smpl_by_seq[static_cast<size_t>(seq_id)];
        if (!smpl) continue;

        auto& prompt = sp.seq_prompts[static_cast<size_t>(seq_id)];
        int n_accepted_drafts = 0;
        int n_accepted_total = 0;
        size_t n_kv_valid = 0;

        for (size_t j = 0; j < span.n_verify && n_accepted_total < remaining; j++) {
            llama_token tok = smpl->sample(ctx->ctx, static_cast<int32_t>(span.batch_start + j));
            bool is_eog = llama_vocab_is_eog(vocab, tok);
            std::string piece = is_eog ? std::string() : detok(tok);

            results.emplace_back(seq_id, static_cast<int64_t>(tok), std::move(piece), is_eog);
            // Position pos + j was decoded from an already-accepted token
            // (pending_tok for j == 0, or an accepted draft for j > 0), so it
            // stays in KV and enters `prompt` (which tracks tokens in KV, NOT
            // the newly sampled pending token).
            prompt.push_back(j == 0 ? static_cast<llama_token>(pending_tok) : drafts[j - 1]);
            n_kv_valid = j + 1;

            if (is_eog) {
                break;
            }
            n_accepted_total++;
            total_emitted++;

            if (j < drafts.size() && tok == drafts[j]) {
                n_accepted_drafts++;
                continue;
            }
            break;
        }

        total_drafts += drafts.size();
        total_accepted_drafts += static_cast<uint64_t>(n_accepted_drafts);
        common_speculative_accept(sp.spec, static_cast<llama_seq_id>(seq_id),
                                  static_cast<uint16_t>(n_accepted_drafts));

        if (n_kv_valid < span.n_verify) {
            const auto trim_pos = static_cast<llama_pos>(pos + static_cast<int64_t>(n_kv_valid));
            llama_memory_seq_rm(mem, static_cast<llama_seq_id>(seq_id), trim_pos, -1);
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), static_cast<llama_seq_id>(seq_id),
                                    trim_pos, -1);
            }
        }
        if (ctx_dft) {
            sp.dft_cached[static_cast<size_t>(seq_id)] = prompt;
        }
    }

    sp.n_iters.fetch_add(1, std::memory_order_relaxed);
    sp.n_drafts_generated.fetch_add(total_drafts, std::memory_order_relaxed);
    sp.n_drafts_accepted.fetch_add(total_accepted_drafts, std::memory_order_relaxed);
    sp.n_tokens_emitted.fetch_add(total_emitted, std::memory_order_relaxed);

    return fine::Ok(std::move(results), std::move(purged), n_splits, std::move(failed));
}
LLAMA_NIF(batch_eval_sample_spec, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// Build the live counter snapshot as a flat map { atom => term }. Used by
// speculative_stats (queried from Elixir) and by the streaming NIF when it
// emits {:done, stats} / {:stats, snapshot}. Lock-free reads via std::atomic;
// safe to call from any thread while generate_mtp_tokens is in flight.
static ERL_NIF_TERM build_mtp_stats_map(ErlNifEnv* env, const LlamaSpeculative& s) {
    uint64_t iters   = s.n_iters.load(std::memory_order_relaxed);
    uint64_t dgen    = s.n_drafts_generated.load(std::memory_order_relaxed);
    uint64_t dacc    = s.n_drafts_accepted.load(std::memory_order_relaxed);
    uint64_t emitted = s.n_tokens_emitted.load(std::memory_order_relaxed);
    uint64_t udraft  = s.us_draft.load(std::memory_order_relaxed);
    uint64_t uverify = s.us_verify.load(std::memory_order_relaxed);
    uint64_t usample = s.us_sample.load(std::memory_order_relaxed);
    uint64_t uckpt   = s.us_ckpt.load(std::memory_order_relaxed);
    uint64_t uother  = s.us_other.load(std::memory_order_relaxed);
    uint64_t utotal  = s.us_total.load(std::memory_order_relaxed);

    double acceptance_rate = dgen > 0 ? (double)dacc / (double)dgen : 0.0;
    double tokens_per_sec  = utotal > 0 ? (double)emitted * 1e6 / (double)utotal : 0.0;

    ERL_NIF_TERM tk[6] = {
        enif_make_atom(env, "draft"),
        enif_make_atom(env, "verify"),
        enif_make_atom(env, "sample"),
        enif_make_atom(env, "ckpt"),
        enif_make_atom(env, "other"),
        enif_make_atom(env, "total"),
    };
    ERL_NIF_TERM tv[6] = {
        enif_make_uint64(env, udraft),
        enif_make_uint64(env, uverify),
        enif_make_uint64(env, usample),
        enif_make_uint64(env, uckpt),
        enif_make_uint64(env, uother),
        enif_make_uint64(env, utotal),
    };
    ERL_NIF_TERM timing;
    enif_make_map_from_arrays(env, tk, tv, 6, &timing);

    ERL_NIF_TERM keys[8] = {
        enif_make_atom(env, "iters"),
        enif_make_atom(env, "drafts_generated"),
        enif_make_atom(env, "drafts_accepted"),
        enif_make_atom(env, "tokens_emitted"),
        enif_make_atom(env, "acceptance_rate"),
        enif_make_atom(env, "tokens_per_sec"),
        enif_make_atom(env, "timing_us"),
        enif_make_atom(env, "n_draft"),
    };
    ERL_NIF_TERM vals[8] = {
        enif_make_uint64(env, iters),
        enif_make_uint64(env, dgen),
        enif_make_uint64(env, dacc),
        enif_make_uint64(env, emitted),
        enif_make_double(env, acceptance_rate),
        enif_make_double(env, tokens_per_sec),
        timing,
        enif_make_uint(env, s.n_draft),
    };
    ERL_NIF_TERM map;
    enif_make_map_from_arrays(env, keys, vals, 8, &map);
    return map;
}

fine::Term speculative_stats(ErlNifEnv* env, fine::ResourcePtr<LlamaSpeculative> spec) {
    return fine::Term(build_mtp_stats_map(env, *spec));
}
LLAMA_NIF(speculative_stats, 0);

fine::Ok<> speculative_print_stats(ErlNifEnv* env, fine::ResourcePtr<LlamaSpeculative> spec) {
    common_speculative_print_stats(spec->spec);
    return fine::Ok();
}
LLAMA_NIF(speculative_print_stats, 0);

// Streaming MTP generation. Drives a target/draft speculative loop entirely in C++,
// streaming {ref, {:token, id, text}} messages to caller_pid and finally one of:
//   {ref, :eog}                          — model emitted end-of-generation
//   {ref, {:done, stats_map}}            — hit max_tokens (or eog after some output)
//   {ref, {:error, reason_binary}}       — fatal error
// If emit_stats_every > 0, also sends {ref, {:stats, snapshot_map}} every Nth
// emitted token. Stats counters on the LlamaSpeculative resource are updated
// throughout and remain readable lock-free via speculative_stats/1.
fine::Ok<> generate_mtp_tokens(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaSpeculative> spec_res,
    fine::ResourcePtr<LlamaSampler> sampler_res,
    std::vector<int64_t> prompt_token_ids,
    int64_t max_tokens,
    int64_t emit_stats_every,
    ErlNifPid caller_pid,
    fine::Term ref,
    fine::ResourcePtr<CancelFlag> cancel)
{
    auto& sp = *spec_res;
    // One run per session at a time; see LlamaSpeculative::run_mutex. Taken
    // before anything below touches the contexts, and released after the
    // abort scope has restored the target's callback.
    std::lock_guard<std::mutex> run_lock(sp.run_mutex);
    auto* ctx_tgt = sp.ctx_tgt->ctx;
    auto* ctx_dft = sp.has_ctx_dft ? sp.ctx_dft->ctx : nullptr;
    auto* sampler = sampler_res.get();
    const auto* vocab = sp.ctx_tgt->model->vocab();
    const llama_seq_id seq_id = 0;
    const int32_t n_draft = static_cast<int32_t>(sp.n_draft);

    // Cancellation: polled per speculative iteration and installed as the
    // target context's abort callback so the prompt prefill can stop
    // mid-decode (ret == 2 handled by the prefill error path below).
    AbortCallbackScope abort_scope(ctx_tgt, cancel.get());

    MsgEnvGuard msg_env;

    auto send_error = [&](const std::string& msg) {
        enif_clear_env(msg_env);
        ERL_NIF_TERM rc = enif_make_copy(msg_env, ref);
        ERL_NIF_TERM inner = enif_make_tuple2(msg_env,
            enif_make_atom(msg_env, "error"),
            make_binary_term(msg_env, msg.data(), msg.size()));
        ERL_NIF_TERM tup = enif_make_tuple2(msg_env, rc, inner);
        enif_send(env, &caller_pid, msg_env, tup);
    };

    if (prompt_token_ids.empty()) {
        send_error("prompt cannot be empty");
        return fine::Ok();
    }

    std::vector<llama_token> prompt(prompt_token_ids.begin(), prompt_token_ids.end());

    // Prefix KV cache reuse across calls on the same speculative session.
    // Always leave at least 1 prompt token to decode so we get fresh logits
    // on the final position (and prime MTP/draft hidden states via process).
    size_t lcp = 0;
    while (lcp + 1 < prompt.size() &&
           lcp < sp.cached_tokens.size() &&
           prompt[lcp] == sp.cached_tokens[lcp]) {
        ++lcp;
    }

    bool reused = false;
    if (lcp > 0) {
        llama_memory_t mem_tgt = llama_get_memory(ctx_tgt);
        llama_pos tgt_max = llama_memory_seq_pos_max(mem_tgt, seq_id);
        llama_pos dft_max = ctx_dft
            ? llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id)
            : -1;
        bool tgt_ok = (tgt_max + 1 >= static_cast<llama_pos>(lcp));
        bool dft_ok = (!ctx_dft) || (dft_max + 1 >= static_cast<llama_pos>(lcp));
        if (tgt_ok && dft_ok) {
            bool exact_tgt = (tgt_max + 1 == static_cast<llama_pos>(lcp));
            bool exact_dft = (!ctx_dft) || (dft_max + 1 == static_cast<llama_pos>(lcp));
            if (sp.can_partial_rm || (exact_tgt && exact_dft)) {
                bool rm_ok = true;
                if (!exact_tgt) {
                    rm_ok = llama_memory_seq_rm(mem_tgt, seq_id, static_cast<llama_pos>(lcp), -1);
                }
                if (rm_ok && ctx_dft && !exact_dft) {
                    rm_ok = llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id,
                                                static_cast<llama_pos>(lcp), -1);
                }
                reused = rm_ok;
            }
        }
    }

    if (!reused) {
        llama_memory_clear(llama_get_memory(ctx_tgt), false);
        if (ctx_dft) {
            llama_memory_clear(llama_get_memory(ctx_dft), false);
        }
        sp.ctx_tgt->forget_batch();
        if (sp.has_ctx_dft) {
            sp.ctx_dft->forget_batch();
        }
        sp.cached_tokens.clear();
        lcp = 0;
    }

    // Prefill the uncached suffix of the prompt, then hand each decoded batch
    // to the speculative state.
    common_batch spec_batch(ctx_tgt);
    TokenBatch& batch = sp.ctx_tgt->fresh_batch();
    const size_t n_batch = static_cast<size_t>(batch.n_batch());
    llama_pos n_past = 0;
    for (size_t i = lcp; i < prompt.size(); i += n_batch) {
        const size_t n = std::min(prompt.size() - i, n_batch);

        batch.clear();
        spec_batch.clear();
        for (size_t j = 0; j < n; j++) {
            const bool want_logits = i + j == prompt.size() - 1;
            if (auto err = mtp_push(batch, spec_batch, prompt[i + j],
                                    static_cast<llama_pos>(i + j), seq_id, want_logits)) {
                sp.cached_tokens.clear();
                send_error("prompt decode failed: " + *err);
                return fine::Ok();
            }
        }

        int ret = decode_tracked(*sp.ctx_tgt, batch);
        if (ret != 0) {
            sp.cached_tokens.clear();
            send_error("prompt decode failed: code=" + std::to_string(ret));
            return fine::Ok();
        }
        bool proc_ok = common_speculative_process(sp.spec, spec_batch);
        if (!proc_ok) {
            fprintf(stderr,
                "MTP prefill: common_speculative_process returned false "
                "at chunk i=%zu n=%zu\n", i, n);
        }
    }
    n_past = static_cast<llama_pos>(prompt.size());


    // Prime the speculative state AFTER prefill+process have populated the
    // draft ctx's KV. common_speculative_begin checks ctx_dft.pos_max and
    // warns if prefill hasn't run yet — calling it before prefill leaves
    // the MTP head's pending_h uninitialised and drafts degrade badly.
    common_speculative_begin(sp.spec, seq_id, prompt);

    // Sample the first generated token from the prompt's last logits.
    char piece_buf[1024];
    std::vector<char> large_buf;
    // Hot atom, interned once (immediate term, env-independent).
    const ERL_NIF_TERM atom_token = enif_make_atom(env, "token");

    auto send_token = [&](llama_token tok, bool special) -> bool {
        int n = llama_token_to_piece(vocab, tok, piece_buf, sizeof(piece_buf),
                                     0, special);
        const char* data = piece_buf;
        int len = n;
        if (n < 0) {
            large_buf.resize(-n);
            len = llama_token_to_piece(vocab, tok, large_buf.data(),
                                       large_buf.size(), 0, special);
            data = large_buf.data();
            if (len < 0) len = 0;
        }
        enif_clear_env(msg_env);
        ERL_NIF_TERM rc = enif_make_copy(msg_env, ref);
        ERL_NIF_TERM inner = enif_make_tuple3(msg_env,
            atom_token,
            enif_make_int64(msg_env, tok),
            make_binary_term(msg_env, data, len > 0 ? len : 0));
        ERL_NIF_TERM tup = enif_make_tuple2(msg_env, rc, inner);
        return enif_send(env, &caller_pid, msg_env, tup);
    };

    auto maybe_send_stats = [&]() {
        if (emit_stats_every <= 0) return;
        uint64_t emitted = sp.n_tokens_emitted.load(std::memory_order_relaxed);
        if (emitted == 0 || (emitted % static_cast<uint64_t>(emit_stats_every)) != 0) return;
        enif_clear_env(msg_env);
        ERL_NIF_TERM rc = enif_make_copy(msg_env, ref);
        ERL_NIF_TERM inner = enif_make_tuple2(msg_env,
            enif_make_atom(msg_env, "stats"),
            build_mtp_stats_map(msg_env, sp));
        ERL_NIF_TERM tup = enif_make_tuple2(msg_env, rc, inner);
        enif_send(env, &caller_pid, msg_env, tup);
    };

    auto send_done = [&](const char* tag) {
        enif_clear_env(msg_env);
        ERL_NIF_TERM rc = enif_make_copy(msg_env, ref);
        ERL_NIF_TERM payload;
        if (tag == nullptr) {
            payload = enif_make_tuple2(msg_env,
                enif_make_atom(msg_env, "done"),
                build_mtp_stats_map(msg_env, sp));
        } else {
            payload = enif_make_atom(msg_env, tag);
        }
        ERL_NIF_TERM tup = enif_make_tuple2(msg_env, rc, payload);
        enif_send(env, &caller_pid, msg_env, tup);
    };

    const auto t_session_start = std::chrono::steady_clock::now();

    // Sample the first generated token from the prompt's last position.
    // Keep `prompt` equal to the tokens already decoded into KV (`[0, n_past)`)
    // and hold the newly sampled token in `sampled` (= dp.id_last), matching
    // upstream's speculative-simple convention so n-gram drafters don't
    // duplicate `id_last` in their lookup pattern.
    llama_token sampled = 0;
    {
        auto t0 = std::chrono::steady_clock::now();
        llama_token tok = sampler->sample(ctx_tgt, -1);
        sp.us_sample.fetch_add(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count(),
            std::memory_order_relaxed);

        // llama_sampler_sample() already accepts the token internally.

        if (llama_vocab_is_eog(vocab, tok)) {
            sp.cached_tokens.assign(prompt.begin(), prompt.end());
            sp.us_total.fetch_add(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_session_start).count(),
                std::memory_order_relaxed);
            send_done("eog");
            return fine::Ok();
        }

        if (!send_token(tok, false)) {
            sp.cached_tokens.assign(prompt.begin(), prompt.end());
            return fine::Ok();
        }
        sp.n_tokens_emitted.fetch_add(1, std::memory_order_relaxed);
        sampled = tok;
    }

    int64_t n_emitted = 1;

    // Soft seq_rm helper: trims [from, inf) on a context, ignoring failure
    // (e.g. when there's nothing past `from` to remove). The MTP loop calls
    // it at points where the exact prior position depends on how many drafts
    // were accepted last iteration, so a no-op return is fine.
    auto soft_seq_rm = [](llama_context* c, llama_seq_id sid, llama_pos from) {
        if (c) llama_memory_seq_rm(llama_get_memory(c), sid, from, -1);
    };

    // Hybrid models like Qwen 3.6 (GDN + attention) report
    // COMMON_CONTEXT_SEQ_RM_TYPE_FULL, meaning partial seq_rm fails outright.
    // To recover on partial-draft-accept we save the recurrent state of both
    // contexts before each speculative iteration and restore it on rollback,
    // mirroring upstream's `slot.spec_ckpt` mechanism. We use ON_DEVICE +
    // PARTIAL_ONLY so the save stays in GPU buffers (cheap on Metal/CUDA).
    constexpr llama_state_seq_flags ckpt_flags =
        LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | LLAMA_STATE_SEQ_FLAGS_ON_DEVICE;
    std::vector<uint8_t> ckpt_tgt;
    std::vector<uint8_t> ckpt_dft;

    // Main speculative loop.
    while (n_emitted < max_tokens) {
        if (cancel->cancelled.load(std::memory_order_relaxed) ||
            g_exiting.load(std::memory_order_relaxed)) {
            // Caller abandoned the stream — stop quietly.
            sp.cached_tokens.clear();
            return fine::Ok();
        }

        uint64_t iter_us_draft = 0;
        uint64_t iter_us_verify = 0;
        uint64_t iter_us_sample = 0;
        uint64_t iter_us_ckpt = 0;
        uint64_t iter_us_other = 0;

        sp.n_iters.fetch_add(1, std::memory_order_relaxed);

        // Anchor for the "other" bucket: time between known timer ends
        // (us_draft, us_verify, us_sample) accumulates into us_other.
        auto t_anchor = std::chrono::steady_clock::now();

        // 0. Ensure the draft ctx is at pos n_past - 1 BEFORE drafting.
        soft_seq_rm(ctx_dft, seq_id, n_past);

        // Snapshot contexts on hybrid models so we can roll back on partial accept.
        if (sp.needs_ckpt) {
            auto t_ck0 = std::chrono::steady_clock::now();
            size_t sz_tgt = llama_state_seq_get_size_ext(ctx_tgt, seq_id, ckpt_flags);
            ckpt_tgt.resize(sz_tgt);
            if (sz_tgt > 0) {
                llama_state_seq_get_data_ext(ctx_tgt, ckpt_tgt.data(), sz_tgt, seq_id, ckpt_flags);
            }
            if (ctx_dft) {
                size_t sz_dft = llama_state_seq_get_size_ext(ctx_dft, seq_id, ckpt_flags);
                ckpt_dft.resize(sz_dft);
                if (sz_dft > 0) {
                    llama_state_seq_get_data_ext(ctx_dft, ckpt_dft.data(), sz_dft, seq_id, ckpt_flags);
                }
            }
            auto t_ck1 = std::chrono::steady_clock::now();
            iter_us_ckpt += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_ck1 - t_ck0).count());
            t_anchor += (t_ck1 - t_ck0);
        }

        // 1. Generate drafts, capped to the remaining token budget (no drafting
        //    on the final single token where any draft would be discarded).
        std::vector<llama_token> drafts;
        const int64_t remaining = max_tokens - n_emitted;
        const int32_t iter_n_draft = static_cast<int32_t>(
            std::min<int64_t>(n_draft, remaining - 1));
        if (iter_n_draft > 0) {
            auto t0 = std::chrono::steady_clock::now();
            iter_us_other += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t0 - t_anchor).count());

            auto& dp = common_speculative_get_draft_params(sp.spec, seq_id);
            dp.drafting = true;
            dp.n_max    = iter_n_draft;
            dp.pos0     = n_past;
            dp.id_last  = sampled;
            dp.prompt   = &prompt;
            dp.result   = &drafts;
            dp.temp     = sampler->temp;
            dp.seed     = sampler->seed;

            common_speculative_draft(sp.spec);
            t_anchor = std::chrono::steady_clock::now();
            iter_us_draft += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_anchor - t0).count());
        }

        // 2. Build the verification batch: [sampled, drafts...] at consecutive
        //    positions starting at n_past, all with logits.
        const int n_verify = 1 + static_cast<int>(drafts.size());
        batch.clear();
        spec_batch.clear();
        for (int i = 0; i < n_verify; i++) {
            const llama_token tok = i == 0 ? sampled : drafts[i - 1];
            if (auto err = mtp_push(batch, spec_batch, tok,
                                    n_past + static_cast<llama_pos>(i), seq_id, true)) {
                sp.cached_tokens.clear();
                send_error("verify decode failed: " + *err);
                return fine::Ok();
            }
        }

        // 2b. Roll the draft ctx back to n_past so common_speculative_process
        //     can re-decode the verify batch on it.
        soft_seq_rm(ctx_dft, seq_id, n_past);

        // 3. Decode on the target context, then feed back into the spec.
        {
            auto t0 = std::chrono::steady_clock::now();
            iter_us_other += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t0 - t_anchor).count());

            int ret = decode_tracked(*sp.ctx_tgt, batch);
            if (ret != 0) {
                sp.cached_tokens.clear();
                send_error("verify decode failed: code=" + std::to_string(ret));
                return fine::Ok();
            }
            if (!common_speculative_process(sp.spec, spec_batch)) {
                sp.cached_tokens.clear();
                send_error("common_speculative_process failed");
                return fine::Ok();
            }
            t_anchor = std::chrono::steady_clock::now();
            iter_us_verify += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_anchor - t0).count());
        }

        // 4. Verify: sample at each position, accept the longest prefix of
        //    drafts that matches, then also keep the model's own next-token
        //    from the position after the last accepted draft.
        int n_accepted_drafts = 0;
        int n_accepted_total  = 0;
        bool eog = false;
        bool send_failed = false;

        for (int i = 0; i < n_verify && n_emitted < max_tokens; i++) {
            auto t0 = std::chrono::steady_clock::now();
            iter_us_other += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t0 - t_anchor).count());
            llama_token tok = sampler->sample(ctx_tgt, i);
            t_anchor = std::chrono::steady_clock::now();
            iter_us_sample += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(t_anchor - t0).count());

            if (llama_vocab_is_eog(vocab, tok)) {
                eog = true;
                break;
            }

            if (!send_token(tok, false)) {
                send_failed = true;
                break;
            }
            // Commit the previously pending token (decoded at n_past + i) into
            // `prompt` before advancing `sampled` to `tok`.
            prompt.push_back(sampled);
            n_emitted += 1;
            n_accepted_total += 1;
            sampled = tok;

            if (i < (int) drafts.size() && tok == drafts[i]) {
                n_accepted_drafts += 1;
                continue;
            }
            break;  // mismatch (or sampled-from-final-position): stop here
        }

        sp.n_tokens_emitted.fetch_add(static_cast<uint64_t>(n_accepted_total), std::memory_order_relaxed);
        sp.n_drafts_generated.fetch_add(drafts.size(), std::memory_order_relaxed);
        sp.n_drafts_accepted.fetch_add(n_accepted_drafts, std::memory_order_relaxed);

        // 5. Inform the spec state.
        common_speculative_accept(sp.spec, seq_id, static_cast<uint16_t>(n_accepted_drafts));

        const int n_unaccepted = n_verify - n_accepted_total;
        if (n_unaccepted > 0) {
            if (sp.needs_ckpt) {
                auto t_rs0 = std::chrono::steady_clock::now();
                if (!ckpt_tgt.empty()) {
                    llama_state_seq_set_data_ext(ctx_tgt, ckpt_tgt.data(),
                                                  ckpt_tgt.size(), seq_id, ckpt_flags);
                }
                soft_seq_rm(ctx_tgt, seq_id, n_past);

                if (ctx_dft && !ckpt_dft.empty()) {
                    llama_state_seq_set_data_ext(ctx_dft, ckpt_dft.data(),
                                                  ckpt_dft.size(), seq_id, ckpt_flags);
                }
                soft_seq_rm(ctx_dft, seq_id, n_past);
                auto t_rs1 = std::chrono::steady_clock::now();
                iter_us_ckpt += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(t_rs1 - t_rs0).count());
                t_anchor += (t_rs1 - t_rs0);

                if (n_accepted_total > 0) {
                    batch.clear();
                    spec_batch.clear();
                    for (int i = 0; i < n_accepted_total; i++) {
                        llama_token tok =
                            prompt[prompt.size() - n_accepted_total + i];
                        if (auto err = mtp_push(batch, spec_batch, tok,
                                                n_past + static_cast<llama_pos>(i), seq_id,
                                                /*output=*/ true)) {
                            sp.cached_tokens.clear();
                            send_error("rollback re-decode failed: " + *err);
                            return fine::Ok();
                        }
                    }
                    int ret = decode_tracked(*sp.ctx_tgt, batch);
                    if (ret != 0) {
                        sp.cached_tokens.clear();
                        send_error("rollback re-decode failed: code=" + std::to_string(ret));
                        return fine::Ok();
                    }
                    if (!common_speculative_process(sp.spec, spec_batch)) {
                        sp.cached_tokens.clear();
                        send_error("common_speculative_process failed after rollback");
                        return fine::Ok();
                    }
                }
            } else {
                soft_seq_rm(ctx_tgt, seq_id, n_past + n_accepted_total);
                soft_seq_rm(ctx_dft, seq_id, n_past + n_accepted_total);
            }
        }

        n_past += n_accepted_total;

        // Flush per-iteration timing accumulators once per iteration.
        iter_us_other += static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_anchor).count());
        sp.us_draft.fetch_add(iter_us_draft, std::memory_order_relaxed);
        sp.us_verify.fetch_add(iter_us_verify, std::memory_order_relaxed);
        sp.us_sample.fetch_add(iter_us_sample, std::memory_order_relaxed);
        sp.us_ckpt.fetch_add(iter_us_ckpt, std::memory_order_relaxed);
        sp.us_other.fetch_add(iter_us_other, std::memory_order_relaxed);

        maybe_send_stats();

        if (send_failed) {
            sp.cached_tokens.clear();
            return fine::Ok();
        }

        if (eog) {
            const size_t n_cached = std::min<size_t>(prompt.size(), static_cast<size_t>(n_past));
            sp.cached_tokens.assign(prompt.begin(), prompt.begin() + n_cached);
            sp.us_total.fetch_add(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_session_start).count(),
                std::memory_order_relaxed);
            send_done("eog");
            return fine::Ok();
        }

        if (n_accepted_total == 0) {
            sp.cached_tokens.clear();
            send_error("speculative loop made no progress");
            return fine::Ok();
        }
    }

    {
        const size_t n_cached = std::min<size_t>(prompt.size(), static_cast<size_t>(n_past));
        sp.cached_tokens.assign(prompt.begin(), prompt.begin() + n_cached);
    }
    sp.us_total.fetch_add(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_session_start).count(),
        std::memory_order_relaxed);
    send_done(nullptr);
    return fine::Ok();
}
LLAMA_NIF(generate_mtp_tokens, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Streaming generation ---

fine::Ok<> generate_tokens(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx_res,
    fine::ResourcePtr<LlamaSampler> sampler_res,
    std::vector<int64_t> prompt_token_ids,
    int64_t max_tokens,
    ErlNifPid caller_pid,
    fine::Term ref,
    fine::ResourcePtr<CancelFlag> cancel)
{
    auto* ctx = ctx_res->ctx;
    auto* sampler = sampler_res.get();
    const auto* vocab = ctx_res->model->vocab();

    // Cancellation: polled per generated token AND installed as the abort
    // callback so a long prefill decode stops mid-flight (ret == 2).
    AbortCallbackScope abort_scope(ctx, cancel.get());

    std::vector<llama_token> prompt_tokens(prompt_token_ids.begin(), prompt_token_ids.end());

    if (prompt_tokens.empty()) {
        // Send error
        MsgEnvGuard msg_env;
        ERL_NIF_TERM ref_copy = enif_make_copy(msg_env, ref);
        ERL_NIF_TERM msg = enif_make_tuple2(msg_env, ref_copy,
            enif_make_tuple2(msg_env,
                enif_make_atom(msg_env, "error"),
                make_binary_term(msg_env, "prompt cannot be empty", 22)));
        enif_send(env, &caller_pid, msg_env, msg);
        return fine::Ok();
    }
    if (ctx_res->pooled_embeddings) {
        MsgEnvGuard msg_env;
        ERL_NIF_TERM ref_copy = enif_make_copy(msg_env, ref);
        ERL_NIF_TERM msg = enif_make_tuple2(msg_env, ref_copy,
            enif_make_tuple2(msg_env,
                enif_make_atom(msg_env, "error"),
                make_binary_term(msg_env, kNoLogitsMessage.data(), kNoLogitsMessage.size())));
        enif_send(env, &caller_pid, msg_env, msg);
        return fine::Ok();
    }

    // Process the prompt in n_batch chunks
    llama_pos n_past = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
    {
        std::string err;
        int ret = decode_append(*ctx_res, prompt_tokens.data(), prompt_tokens.size(), err);
        if (ret == 2) {
            // Aborted by the cancel flag mid-prefill — stop quietly.
            return fine::Ok();
        }
        if (ret != 0) {
            MsgEnvGuard msg_env;
            ERL_NIF_TERM ref_copy = enif_make_copy(msg_env, ref);
            ERL_NIF_TERM msg = enif_make_tuple2(msg_env, ref_copy,
                enif_make_tuple2(msg_env,
                    enif_make_atom(msg_env, "error"),
                    make_binary_term(msg_env, "prompt decode failed", 20)));
            enif_send(env, &caller_pid, msg_env, msg);
            return fine::Ok();
        }
    }
    n_past += static_cast<llama_pos>(prompt_tokens.size());

    // Allocate reusable message env
    MsgEnvGuard msg_env;

    // Atoms are immediate, environment-independent terms — intern the hot ones
    // once instead of per token, and reuse the detokenize fallback buffer.
    const ERL_NIF_TERM atom_token = enif_make_atom(env, "token");
    const ERL_NIF_TERM atom_eog   = enif_make_atom(env, "eog");
    const ERL_NIF_TERM atom_done  = enif_make_atom(env, "done");
    const ERL_NIF_TERM atom_error = enif_make_atom(env, "error");
    char buf[1024];
    std::vector<char> large_buf;
    TokenBatch& batch = ctx_res->fresh_batch();

    // Generation loop
    for (int64_t i = 0; i < max_tokens; i++) {
        if (cancel->cancelled.load(std::memory_order_relaxed) ||
            g_exiting.load(std::memory_order_relaxed)) {
            // Caller abandoned the stream — stop quietly; the consumer is
            // not reading messages anymore.
            return fine::Ok();
        }

        // LlamaSampler::sample() already accepts the selected token; calling
        // accept() again would double-advance grammar state.
        llama_token new_token = sampler->sample(ctx, -1);

        if (llama_vocab_is_eog(vocab, new_token)) {
            enif_clear_env(msg_env);
            ERL_NIF_TERM ref_copy = enif_make_copy(msg_env, ref);
            ERL_NIF_TERM msg = enif_make_tuple2(msg_env, ref_copy, atom_eog);
            enif_send(env, &caller_pid, msg_env, msg);
            return fine::Ok();
        }

        // Detokenize (fast path uses the stack buffer; large_buf only on overflow)
        int n = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, false);
        const char* piece_data = buf;
        int piece_len = n;

        if (n < 0) {
            large_buf.resize(-n);
            piece_len = llama_token_to_piece(vocab, new_token,
                large_buf.data(), large_buf.size(), 0, false);
            piece_data = large_buf.data();
            if (piece_len < 0) piece_len = 0;
        }

        // Send {:token, token_id, text}
        enif_clear_env(msg_env);
        ERL_NIF_TERM ref_copy = enif_make_copy(msg_env, ref);
        ERL_NIF_TERM inner = enif_make_tuple3(msg_env,
            atom_token,
            enif_make_int64(msg_env, new_token),
            make_binary_term(msg_env, piece_data, piece_len > 0 ? piece_len : 0));
        ERL_NIF_TERM msg = enif_make_tuple2(msg_env, ref_copy, inner);

        if (!enif_send(env, &caller_pid, msg_env, msg)) {
            // Caller is dead, stop generating
            return fine::Ok();
        }

        // Skip decoding the final sampled token — its logits are never used.
        if (i + 1 >= max_tokens) {
            break;
        }

        // Decode next token directly with tracked n_past
        batch.clear();
        if (batch.add(new_token, n_past++, 0, true)) {
            enif_clear_env(msg_env);
            ref_copy = enif_make_copy(msg_env, ref);
            ERL_NIF_TERM err_msg = enif_make_tuple2(msg_env, ref_copy,
                enif_make_tuple2(msg_env,
                    atom_error,
                    make_binary_term(msg_env, "decode failed during generation", 30)));
            enif_send(env, &caller_pid, msg_env, err_msg);
            return fine::Ok();
        }
        int ret = decode_tracked(*ctx_res, batch);
        if (ret == 2) {
            // Aborted by the cancel flag — stop quietly.
            return fine::Ok();
        }
        if (ret != 0) {
            enif_clear_env(msg_env);
            ref_copy = enif_make_copy(msg_env, ref);
            ERL_NIF_TERM err_msg = enif_make_tuple2(msg_env, ref_copy,
                enif_make_tuple2(msg_env,
                    atom_error,
                    make_binary_term(msg_env, "decode failed during generation", 30)));
            enif_send(env, &caller_pid, msg_env, err_msg);
            return fine::Ok();
        }
    }

    // Max tokens reached
    enif_clear_env(msg_env);
    ERL_NIF_TERM ref_copy = enif_make_copy(msg_env, ref);
    ERL_NIF_TERM msg = enif_make_tuple2(msg_env, ref_copy, atom_done);
    enif_send(env, &caller_pid, msg_env, msg);

    return fine::Ok();
}
LLAMA_NIF(generate_tokens, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- High-level generation ---

std::variant<fine::Ok<std::string>, fine::Error<std::string>>
generate(
    ErlNifEnv* env,
    fine::ResourcePtr<LlamaContext> ctx_res,
    fine::ResourcePtr<LlamaSampler> sampler_res,
    std::vector<int64_t> prompt_token_ids,
    int64_t max_tokens,
    fine::ResourcePtr<CancelFlag> cancel)
{
    auto* ctx = ctx_res->ctx;
    auto* sampler = sampler_res.get();
    const auto* vocab = ctx_res->model->vocab();

    // Cancellation: polled per token; the abort callback interrupts long
    // prefill decodes (ret == 2). A cancelled call returns the partial text.
    AbortCallbackScope abort_scope(ctx, cancel.get());

    // Convert prompt tokens
    std::vector<llama_token> prompt_tokens(prompt_token_ids.begin(), prompt_token_ids.end());

    if (prompt_tokens.empty()) {
        return fine::Error(std::string("prompt cannot be empty"));
    }
    if (ctx_res->pooled_embeddings) {
        return fine::Error(kNoLogitsMessage);
    }

    // Process the prompt in n_batch chunks
    llama_pos n_past = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
    std::string err;
    int ret = decode_append(*ctx_res, prompt_tokens.data(), prompt_tokens.size(), err);
    if (ret == 2) {
        return fine::Ok(std::string());
    }
    if (ret != 0) {
        return fine::Error(decode_error("prompt decode", ret, err));
    }
    n_past += static_cast<llama_pos>(prompt_tokens.size());

    // Generation loop
    std::string result;
    if (max_tokens > 0) {
        result.reserve(static_cast<size_t>(std::min<int64_t>(max_tokens, 4096)) * 6);
    }
    char buf[1024];
    std::vector<char> large_buf;
    TokenBatch& batch = ctx_res->fresh_batch();

    for (int64_t i = 0; i < max_tokens; i++) {
        if (cancel->cancelled.load(std::memory_order_relaxed) ||
            g_exiting.load(std::memory_order_relaxed)) {
            break;
        }

        // LlamaSampler::sample() applies the sampler chain, selects a token, and
        // already accepts it (advancing grammar state / penalties). Do NOT call
        // accept() again — a double-accept corrupts grammar state.
        llama_token new_token = sampler->sample(ctx, -1);

        // Check for end-of-generation
        if (llama_vocab_is_eog(vocab, new_token)) {
            break;
        }

        // Detokenize the new token
        int n = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, false);
        if (n < 0) {
            large_buf.resize(-n);
            n = llama_token_to_piece(vocab, new_token, large_buf.data(), large_buf.size(), 0, false);
            if (n > 0) result.append(large_buf.data(), n);
        } else if (n > 0) {
            result.append(buf, n);
        }

        // Skip decoding the final sampled token — its logits are never used.
        if (i + 1 >= max_tokens) {
            break;
        }

        // Decode the new token for next iteration
        batch.clear();
        if (auto e = batch.add(new_token, n_past++, 0, true)) {
            return fine::Error(decode_error("generation decode", -1, *e));
        }
        ret = decode_tracked(*ctx_res, batch);
        if (ret == 2) {
            break;
        }
        if (ret != 0) {
            return fine::Error(decode_error("generation decode", ret, ""));
        }
    }

    return fine::Ok(result);
}
LLAMA_NIF(generate, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- JSON Schema to Grammar ---

// The schema text is untrusted. `common_json::parse` (nlohmann underneath) and
// `json_schema_to_grammar` are both recursive descent, so nesting depth in the
// text is C-stack depth: a deeply nested schema is a stack overflow (SIGSEGV),
// which try/catch cannot recover. Bound size and depth before parsing.
std::variant<fine::Ok<std::string>, fine::Error<std::string>>
json_schema_to_grammar_nif(ErlNifEnv* env, std::string json_str) {
    if (json_str.size() > kMaxSchemaBytes) {
        return fine::Error(std::string("schema too large"));
    }
    if (json_nesting_depth(json_str) > kMaxSchemaDepth) {
        return fine::Error(std::string("schema nested too deeply"));
    }

    try {
        auto schema = common_json::parse(json_str);
        std::string grammar = json_schema_to_grammar(schema);
        return fine::Ok(grammar);
    } catch (const std::exception& e) {
        return fine::Error(std::string(e.what()));
    }
}
// Dirty: JSON parsing + grammar construction scale with schema size and can
// run for milliseconds on real-world schemas.
LLAMA_NIF(json_schema_to_grammar_nif, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Decision models (/v1/systemone) ---
//
// The engine is a port of upstream's server-decision code, see decision.h.

// The model's "<arch>.decision.type", "" when it is not a decision model.
// Cheap: two metadata lookups. Elixir needs it before creating the context,
// whose shape depends on the type.
std::string decision_model_type(ErlNifEnv* env, fine::ResourcePtr<LlamaModel> model) {
    return decision::model_type(model->model);
}
LLAMA_NIF(decision_model_type, 0);

std::variant<fine::Ok<fine::ResourcePtr<LlamaDecision>>, fine::Error<std::string>>
decision_init(ErlNifEnv* env, fine::ResourcePtr<LlamaContext> ctx) {
    try {
        return fine::Ok(fine::make_resource<LlamaDecision>(ctx));
    } catch (const std::exception& e) {
        return fine::Error(std::string(e.what()));
    }
}
// Dirty: tokenizes up to 702 label codes (lev, nimble, pplx-decider) and parses the template.
LLAMA_NIF(decision_init, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// The request is untrusted JSON. nlohmann's parser and the port's own
// sort/replace/render walks all recurse on its nesting, so depth is C-stack
// depth; bound it before parsing, as json_schema_to_grammar_nif does. The size
// bound is generous: the prompt has to fit in n_ctx anyway, this only stops a
// pathological binary before it is copied and parsed.
static constexpr size_t kMaxDecisionRequestBytes = 16u << 20; // 16 MiB
static constexpr int    kMaxDecisionRequestDepth = 64;

std::variant<fine::Ok<std::string>, fine::Error<std::string>>
decision_decide(ErlNifEnv* env, fine::ResourcePtr<LlamaDecision> dec, std::string request) {
    if (request.size() > kMaxDecisionRequestBytes) {
        return fine::Error(std::string("request too large"));
    }
    if (json_nesting_depth(request) > kMaxDecisionRequestDepth) {
        return fine::Error(std::string("request nested too deeply"));
    }

    // The engine decodes on this context through llama_process, not
    // decode_tracked, so whatever batch shape the context last recorded no
    // longer describes its logits. Drop it before and after, so
    // sampler_sample_at/3 on this context raises instead of reading a row the
    // engine has reused.
    dec->ctx->forget_batch();
    try {
        std::string response = dec->engine.decide(request);
        dec->ctx->forget_batch();
        // decide() set embeddings to the type's need, and the engine refuses a
        // pooled context for the types that read embeddings, so the context
        // now has logits whatever it was created with.
        dec->ctx->pooled_embeddings = false;
        return fine::Ok(std::move(response));
    } catch (const std::exception& e) {
        dec->ctx->forget_batch();
        return fine::Error(std::string(e.what()));
    }
}
LLAMA_NIF(decision_decide, ERL_NIF_DIRTY_JOB_CPU_BOUND);

// --- Init ---

FINE_INIT("Elixir.LlamaCppEx.NIF");
