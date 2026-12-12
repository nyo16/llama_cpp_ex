#pragma once

#include <fine.hpp>
#include <llama.h>
#include "chat.h"
#include "speculative.h"
#include "decision.h"
#include "input_tokenize.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace llama_cpp_ex {

class LlamaModel;
class LlamaContext;
class LlamaSpeculative;

// Every live model, context and speculative session, so that
// free_live_resources_at_exit (llama_nif.cpp) can free what the BEAM never
// destroys at halt. Each constructor adds itself and each destructor removes
// itself and frees its llama object while holding the lock, so a destructor
// running on a GC'ing scheduler cannot race the exit hook. Recursive because a
// destructor can drop the last reference to another tracked resource
// (LlamaContext's ctx_other) while it still holds the lock.
namespace live {
std::recursive_mutex& mutex();
void add(LlamaModel* m);
void remove(LlamaModel* m);
void add(LlamaContext* c);
void remove(LlamaContext* c);
void add(LlamaSpeculative* s);
void remove(LlamaSpeculative* s);
} // namespace live

// RAII wrapper for llama_model*
class LlamaModel {
public:
    llama_model* model;
    common_chat_templates_ptr chat_templates;

    explicit LlamaModel(llama_model* m)
        : model(m)
        , chat_templates(common_chat_templates_init(m, ""))
    {
        live::add(this);
    }
    ~LlamaModel() {
        std::lock_guard<std::recursive_mutex> lock(live::mutex());
        live::remove(this);
        release();
    }

    // Frees the llama model, leaving this object empty. Called by the
    // destructor, or by the exit hook for a model the BEAM still references.
    void release() {
        // Release cached compiled grammars before freeing the model (they hold
        // raw `const llama_vocab*` pointers into `model`).
        {
            std::lock_guard<std::mutex> g_lock(grammar_cache_mutex);
            for (auto& entry : grammar_cache) {
                if (entry.grammar) llama_sampler_free(entry.grammar);
            }
            grammar_cache.clear();
        }
        // Release chat_templates before freeing the model
        chat_templates.reset();
        if (model) llama_model_free(model);
        model = nullptr;
    }

    // Per-model bounded LRU cache of compiled grammar samplers. Tied strictly
    // to this LlamaModel's lifetime (zero leaks, zero pinning of unloaded
    // models). Returns a fresh independent clone on hit, or nullptr on miss.
    llama_sampler* lookup_grammar_clone(const std::string& key) {
        std::lock_guard<std::mutex> g_lock(grammar_cache_mutex);
        for (size_t i = 0; i < grammar_cache.size(); ++i) {
            if (grammar_cache[i].key == key) {
                if (i + 1 < grammar_cache.size()) {
                    auto hit = std::move(grammar_cache[i]);
                    grammar_cache.erase(grammar_cache.begin() + static_cast<ptrdiff_t>(i));
                    grammar_cache.push_back(std::move(hit));
                }
                return llama_sampler_clone(grammar_cache.back().grammar);
            }
        }
        return nullptr;
    }

    void cache_grammar_template(std::string key, llama_sampler* compiled) {
        if (!compiled) return;
        llama_sampler* tmpl = llama_sampler_clone(compiled);
        if (!tmpl) return;

        std::lock_guard<std::mutex> g_lock(grammar_cache_mutex);
        for (size_t i = 0; i < grammar_cache.size(); ++i) {
            if (grammar_cache[i].key == key) {
                llama_sampler_free(tmpl);
                return;
            }
        }
        if (grammar_cache.size() >= kMaxGrammarCache) {
            if (grammar_cache.front().grammar) {
                llama_sampler_free(grammar_cache.front().grammar);
            }
            grammar_cache.erase(grammar_cache.begin());
        }
        grammar_cache.push_back({std::move(key), tmpl});
    }

    LlamaModel(const LlamaModel&) = delete;
    LlamaModel& operator=(const LlamaModel&) = delete;

    const llama_vocab* vocab() const {
        return llama_model_get_vocab(model);
    }

    // The vocabulary's special tokens, for tokenizing a prompt whose input
    // pieces must not produce them, and the guard for chat request text (see
    // caller_text_guard). Built on first use: they walk the whole vocabulary,
    // and most models never render a chat template.
    const special_tokens& specials() {
        build_specials();
        return *specials_table;
    }

    const caller_text_guard& chat_guard() {
        build_specials();
        return *chat_guard_table;
    }

private:
    struct GrammarCacheEntry {
        std::string key;
        llama_sampler* grammar;
    };
    static constexpr size_t kMaxGrammarCache = 32;
    std::mutex grammar_cache_mutex;
    std::vector<GrammarCacheEntry> grammar_cache;

    std::once_flag specials_once;
    std::unique_ptr<special_tokens> specials_table;
    std::unique_ptr<caller_text_guard> chat_guard_table;

    void build_specials() {
        std::call_once(specials_once, [this] {
            specials_table = std::make_unique<special_tokens>(vocab());
            chat_guard_table = std::make_unique<caller_text_guard>(*specials_table, input_policy::literal);
        });
    }
};

// A llama_batch_ext of single-sequence token entries, plus the per-entry output
// flags the opaque batch does not expose (decode_tracked records them).
// llama_batch_ext_init sizes it to the context's n_batch, so add() refuses an
// entry past that instead of llama_context::decode's
// GGML_ASSERT(n_tokens_all <= n_batch) aborting the VM. It also refuses a token
// id outside the vocabulary and a seq id outside [0, n_seq_max), which is what
// bounds the batch-carried ids coming from Elixir.
class TokenBatch {
public:
    explicit TokenBatch(llama_context* ctx)
        : ext_(llama_batch_ext_init(ctx))
        , n_batch_(llama_n_batch(ctx))
        , n_seq_max_(llama_n_seq_max(ctx)) {}
    ~TokenBatch() { llama_batch_ext_free(ext_); }

    TokenBatch(const TokenBatch&) = delete;
    TokenBatch& operator=(const TokenBatch&) = delete;

    void clear() {
        llama_batch_ext_clear(ext_);
        outputs_.clear();
    }

    // Appends one entry. Returns the reason on refusal; the batch is unchanged.
    std::optional<std::string> add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output) {
        const int32_t idx = llama_batch_ext_add_token(ext_, seq_id, id);
        if (idx < 0) {
            return add_error(idx, id, seq_id);
        }
        llama_batch_ext_set_pos(ext_, idx, &pos);
        if (output) {
            llama_batch_ext_set_output_logits(ext_, idx, true);
        }
        outputs_.push_back(output ? 1 : 0);
        return std::nullopt;
    }

    llama_batch_ext* get() { return ext_; }
    const std::vector<char>& outputs() const { return outputs_; }
    int32_t n_batch() const { return n_batch_; }

private:
    llama_batch_ext* ext_;
    std::vector<char> outputs_;
    int32_t n_batch_;
    uint32_t n_seq_max_;

    std::string add_error(int32_t code, llama_token id, llama_seq_id seq_id) const {
        switch (code) {
        case -1:
            return "batch exceeds n_batch (" + std::to_string(n_batch_) + " tokens)";
        case -2:
            return "invalid token id " + std::to_string(id);
        case -3:
            return "invalid seq_id " + std::to_string(seq_id) +
                   " (must be 0 <= seq_id < " + std::to_string(n_seq_max_) + ")";
        default:
            return "llama_batch_ext_add_token failed with code: " + std::to_string(code);
        }
    }
};

// RAII wrapper for llama_context*
// Holds a ResourcePtr to the model to prevent premature GC.
//
// INVARIANT: a context is driven by a single process (the Server GenServer or
// one owning caller). The reusable `batch_` below relies on that — decode-side
// NIFs must never run concurrently on the same context from multiple
// processes. (A single process can't overlap NIF calls, so no locking.)
class LlamaContext {
public:
    llama_context* ctx;
    fine::ResourcePtr<LlamaModel> model;
    // Fine keep for the raw llama_context* passed as params.ctx_other.
    // gemma4-assistant stores that pointer in cparams; Qwen does not.
    fine::ResourcePtr<LlamaContext> ctx_other;
    // Whether ctx_other is set (ResourcePtr has no null test). The exit hook
    // frees such a context before the one it points at.
    bool has_ctx_other = false;

    // Reusable batch for every decode on this context, created on first use.
    // Its capacity is fixed at n_batch, so one allocation serves all calls.
    std::unique_ptr<TokenBatch> batch_;

    // Whether this context was created with kv_unified: true. Captured because
    // llama_kv_cache::seq_cp aborts (GGML_ASSERT(is_full),
    // llama-kv-cache.cpp:502) on a *partial* cross-sequence copy when the two
    // sequences live in different streams, which is the split (non-unified)
    // case. There is no public getter, and the only upstream probe
    // (common_context_can_seq_rm) clears KV memory and decodes two tokens as a
    // side effect, so it must never be called on a live context.
    bool kv_unified = false;

    // embeddings: true with a pooling type other than NONE. Since cb55ffe6e
    // such a context skips the LM head and keeps no logits buffer, so every
    // llama_sampler_sample on it aborts (GGML_ASSERT(logits != nullptr)). Set
    // at creation; only llama_set_embeddings changes it afterwards, and its one
    // caller, the decision engine, leaves either embeddings off or pooling NONE.
    bool pooled_embeddings = false;

    // Shape of the last *successful* decode on this context.
    //
    // `sampler_sample_at/3` takes its index straight from Elixir, and
    // llama_sampler_sample -> llama_get_logits_ith aborts on anything upstream's
    // output_resolve_row (llama-context.cpp:841-866) rejects. That function
    // throws in exactly three cases: a negative index past `n_outputs`, a
    // non-negative index past the batch's token count, and an index whose batch
    // token did not request logits. The abort is un-gated GGML_ASSERT ->
    // abort(), i.e. the whole VM, so the boundary has to reproduce all three
    // checks — which needs the batch shape, not just a row count.
    //
    // `logits_last` is per *batch token* (upstream's `output_ids` domain), not
    // per output row. Both reset whenever KV memory is cleared, since the logits
    // go with it.
    int32_t n_outputs_last = 0;
    std::vector<char> logits_last;

    void record_batch(const TokenBatch& b) {
        logits_last = b.outputs();
        n_outputs_last = static_cast<int32_t>(
            std::count(logits_last.begin(), logits_last.end(), 1));
    }

    void forget_batch() {
        n_outputs_last = 0;
        logits_last.clear();
    }

    // Mirrors output_resolve_row's accept set, plus get_logits_ith's "no
    // logits" for a pooled-embeddings context. -1 means "last output row".
    bool valid_logits_idx(int64_t idx) const {
        if (pooled_embeddings) {
            return false;
        }
        if (idx < 0) {
            return idx == -1 && n_outputs_last > 0;
        }
        return idx < static_cast<int64_t>(logits_last.size()) &&
               logits_last[static_cast<size_t>(idx)] != 0;
    }

    LlamaContext(llama_context* c, fine::ResourcePtr<LlamaModel> m)
        : ctx(c), model(std::move(m)) {
        live::add(this);
    }

    LlamaContext(llama_context* c, fine::ResourcePtr<LlamaModel> m,
                 fine::ResourcePtr<LlamaContext> other)
        : ctx(c), model(std::move(m)), ctx_other(std::move(other)), has_ctx_other(true) {
        live::add(this);
    }

    // The reusable batch, emptied. Contents of the previous call are dropped.
    TokenBatch& fresh_batch() {
        if (!batch_) batch_ = std::make_unique<TokenBatch>(ctx);
        batch_->clear();
        return *batch_;
    }

    ~LlamaContext() {
        std::lock_guard<std::recursive_mutex> lock(live::mutex());
        live::remove(this);
        release();
        // llama_free the draft first: gemma4-assistant still holds
        // cparams.ctx_other until that returns. Then drop the Fine keep.
        ctx_other = {};
    }

    // Frees the llama context, leaving this object empty. Called by the
    // destructor, or by the exit hook for a context the BEAM still references.
    void release() {
        batch_.reset();
        if (ctx) llama_free(ctx);
        ctx = nullptr;
    }

    LlamaContext(const LlamaContext&) = delete;
    LlamaContext& operator=(const LlamaContext&) = delete;
};

// Cooperative cancellation flag for the stateless generation loops. The
// owning Elixir process holds the resource and sets it via request_cancel/1;
// the generating NIF polls it per iteration and also installs it as the
// context's abort callback so a long prefill aborts mid-decode.
class CancelFlag {
public:
    std::atomic<bool> cancelled{false};
};

// RAII wrapper for llama_sampler*
// Holds a ResourcePtr to the model for the same reason LlamaContext and
// LlamaSpeculative do: llama_sampler_init_grammar captures the raw
// `const llama_vocab*` returned by model->vocab() and keeps dereferencing it on
// every accept/reset/sample. Without this link, dropping the model term in
// Elixir frees the vocab under a live sampler and the next Sampler.reset/1 or
// accept/2 reads freed heap. `model` is null for samplers built without a
// vocab-dependent stage, which is why it is a plain ResourcePtr and not a
// constructor requirement.
//
// `grammar` is held alongside `sampler` rather than placed first inside the
// chain so `sample()` can use upstream's grammar-based rejection sampling:
// sample from `sampler` first and validate only the 1 selected token against
// `grammar` in O(1), falling back to a full-vocab grammar mask only when that
// token is rejected (~1-5% of tokens).
class LlamaSampler {
public:
    llama_sampler* sampler = nullptr;
    llama_sampler* grammar = nullptr;
    fine::ResourcePtr<LlamaModel> model;
    bool pure_greedy = false;
    float temp = 0.0f;
    uint32_t seed = 0;
    std::vector<llama_token_data> cur;

    explicit LlamaSampler(llama_sampler* s) : sampler(s) {}
    LlamaSampler(llama_sampler* s, llama_sampler* g, fine::ResourcePtr<LlamaModel> m,
                 bool greedy, float t, uint32_t sd)
        : sampler(s), grammar(g), model(std::move(m)),
          pure_greedy(greedy), temp(t), seed(sd) {}
    ~LlamaSampler() {
        if (grammar) llama_sampler_free(grammar);
        if (sampler) llama_sampler_free(sampler);
    }

    void accept(llama_token token) {
        if (grammar) llama_sampler_accept(grammar, token);
        if (sampler) llama_sampler_accept(sampler, token);
    }

    void reset() {
        if (grammar) llama_sampler_reset(grammar);
        if (sampler) llama_sampler_reset(sampler);
    }

    llama_token sample(llama_context* ctx, int32_t idx) {
        const llama_token backend_tok = llama_get_sampled_token_ith(ctx, idx);
        if (backend_tok != LLAMA_TOKEN_NULL) {
            accept(backend_tok);
            return backend_tok;
        }

        if (pure_greedy) {
            const float* logits = llama_get_logits_ith(ctx, idx);
            const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
            llama_token best_id = 0;
            float best_val = logits[0];
            for (int32_t i = 1; i < n_vocab; ++i) {
                if (logits[i] > best_val) {
                    best_val = logits[i];
                    best_id = i;
                }
            }
            if (!grammar) {
                return best_id;
            }
            llama_token_data single{best_id, 1.0f, 0.0f};
            llama_token_data_array single_arr{&single, 1, -1, false};
            llama_sampler_apply(grammar, &single_arr);
            if (single.logit != -INFINITY) {
                llama_sampler_accept(grammar, best_id);
                return best_id;
            }
            // Rare fallback: greedy token violated the grammar; mask full vocab.
            cur.resize(static_cast<size_t>(n_vocab));
            for (int32_t i = 0; i < n_vocab; ++i) {
                cur[i] = llama_token_data{i, logits[i], 0.0f};
            }
            llama_token_data_array cur_p{cur.data(), cur.size(), -1, false};
            llama_sampler_apply(grammar, &cur_p);
            size_t best_idx = 0;
            float masked_best = cur_p.data[0].logit;
            for (size_t i = 1; i < cur_p.size; ++i) {
                if (cur_p.data[i].logit > masked_best) {
                    masked_best = cur_p.data[i].logit;
                    best_idx = i;
                }
            }
            best_id = cur_p.data[best_idx].id;
            llama_sampler_accept(grammar, best_id);
            return best_id;
        }

        if (!grammar) {
            return llama_sampler_sample(sampler, ctx, idx);
        }

        const float* logits = llama_get_logits_ith(ctx, idx);
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        cur.resize(static_cast<size_t>(n_vocab));
        for (int32_t i = 0; i < n_vocab; ++i) {
            cur[i] = llama_token_data{i, logits[i], 0.0f};
        }
        llama_token_data_array cur_p{cur.data(), cur.size(), -1, false};
        llama_sampler_apply(sampler, &cur_p);
        llama_token id = cur_p.data[cur_p.selected].id;

        // O(1) grammar check on the single sampled token.
        llama_token_data single{id, 1.0f, 0.0f};
        llama_token_data_array single_arr{&single, 1, -1, false};
        llama_sampler_apply(grammar, &single_arr);
        if (single.logit == -INFINITY) {
            // Rejected: apply full-vocab grammar mask first, then resample.
            cur.resize(static_cast<size_t>(n_vocab));
            for (int32_t i = 0; i < n_vocab; ++i) {
                cur[i] = llama_token_data{i, logits[i], 0.0f};
            }
            cur_p = llama_token_data_array{cur.data(), cur.size(), -1, false};
            llama_sampler_apply(grammar, &cur_p);
            llama_sampler_apply(sampler, &cur_p);
            id = cur_p.data[cur_p.selected].id;
        }

        accept(id);
        return id;
    }

    LlamaSampler(const LlamaSampler&) = delete;
    LlamaSampler& operator=(const LlamaSampler&) = delete;
};

// The output side of one chat request: what is needed to parse the generated
// text back into content, reasoning and tool calls (upstream's
// common_chat_session, whose preserved-token set is private, so its few fields
// are kept here instead). Driven by the one process that generates the reply.
class LlamaChatSession {
public:
    fine::ResourcePtr<LlamaModel> model;
    common_chat_parser_params parser_params;
    std::set<llama_token> preserved_tokens; // rendered as text, the parser reads them
    std::vector<std::string> stops;         // literal stop strings, however tokenized
    common_chat_input input;                // the reply so far
    common_chat_msg msg;                    // its last successful parse
    std::vector<std::string> tool_call_ids; // ids handed out, by tool call index
    size_t last_parsed_len = 0;             // avoids redundant partial parses mid-UTF-8
    bool stopped = false;

    explicit LlamaChatSession(fine::ResourcePtr<LlamaModel> m) : model(std::move(m)) {
        msg.role = "assistant";
    }

    LlamaChatSession(const LlamaChatSession&) = delete;
    LlamaChatSession& operator=(const LlamaChatSession&) = delete;
};

// RAII wrapper for common_speculative* (MTP, DFlash, DSpark, EAGLE-3,
// draft-simple, and zero-draft n-gram self-speculation).
// Holds ResourcePtrs to the target context and (when present) draft context so
// they stay alive while a speculative session is in flight. Zero-draft n-gram
// types leave `has_ctx_dft == false`.
class LlamaSpeculative {
public:
    common_speculative* spec;
    fine::ResourcePtr<LlamaContext> ctx_tgt;
    fine::ResourcePtr<LlamaContext> ctx_dft;
    bool has_ctx_dft = false;
    uint32_t n_draft;
    uint32_t n_seq = 1;

    // True when ctx_tgt requires checkpointing for partial draft rollback
    // (e.g. hybrid models like Qwen 3.6 MoE with GDN layers). Captured once
    // at speculative_init time. Dense attention-only models report
    // COMMON_CONTEXT_SEQ_RM_TYPE_PART and skip the checkpoint path entirely.
    bool needs_ckpt;

    // True when ctx_tgt supports arbitrary partial seq_rm (for prefix reuse
    // across calls on a reused single-sequence speculative session).
    bool can_partial_rm = false;

    // Prefix cache for seq 0 in generate_mtp_tokens: tracks the exact tokens
    // currently resident in ctx_tgt (and ctx_dft when present).
    std::vector<llama_token> cached_tokens;

    // Per-sequence token history for multi-sequence Server speculation
    // (n-gram self-speculation and draft-model speculation in batch_eval_sample_spec).
    std::vector<std::vector<llama_token>> seq_prompts;
    // Per-sequence cached token history on ctx_dft (when has_ctx_dft is true)
    // so speculative_seq_begin reuses matching prefixes in the draft KV cache.
    std::vector<std::vector<llama_token>> dft_cached;

    std::atomic<uint64_t> n_iters{0};
    std::atomic<uint64_t> n_drafts_generated{0};
    std::atomic<uint64_t> n_drafts_accepted{0};
    std::atomic<uint64_t> n_tokens_emitted{0};
    std::atomic<uint64_t> us_draft{0};
    std::atomic<uint64_t> us_verify{0};
    std::atomic<uint64_t> us_sample{0};
    std::atomic<uint64_t> us_ckpt{0};
    std::atomic<uint64_t> us_other{0};
    std::atomic<uint64_t> us_total{0};

    // Held by generate_mtp_tokens for its whole run. A session is reusable
    // across calls, and a cancelled stream is fire-and-forget: the consumer
    // returns while the cancelled loop can still be inside a target or draft
    // decode, and only notices the flag at its next check. A second call
    // waits here instead of decoding into the same two contexts at once.
    std::mutex run_mutex;

    LlamaSpeculative(common_speculative* s,
                     fine::ResourcePtr<LlamaContext> tgt,
                     std::optional<fine::ResourcePtr<LlamaContext>> dft,
                     uint32_t n,
                     uint32_t seqs,
                     bool ckpt,
                     bool partial_rm)
        : spec(s)
        , ctx_tgt(std::move(tgt))
        , ctx_dft(dft ? std::move(*dft) : fine::ResourcePtr<LlamaContext>{})
        , has_ctx_dft(dft.has_value())
        , n_draft(n)
        , n_seq(seqs)
        , needs_ckpt(ckpt)
        , can_partial_rm(partial_rm)
        , seq_prompts(seqs)
        , dft_cached(seqs)
    {
        live::add(this);
    }
    ~LlamaSpeculative() {
        std::lock_guard<std::recursive_mutex> lock(live::mutex());
        live::remove(this);
        release();
    }

    // Frees the speculative state, including the draft contexts
    // common_speculative creates for itself. Called by the destructor, or by
    // the exit hook, which runs it before freeing any context.
    void release() {
        if (spec) common_speculative_free(spec);
        spec = nullptr;
    }

    LlamaSpeculative(const LlamaSpeculative&) = delete;
    LlamaSpeculative& operator=(const LlamaSpeculative&) = delete;
};

// A decision engine bound to the context it evaluates on. The ResourcePtr keeps
// the context (and through it the model, whose vocab and template the engine
// holds raw pointers into) alive for as long as the engine is.
//
// Same single-process invariant as LlamaContext: decide mutates the context's
// memory and reusable batch, so one engine must never be driven by two
// processes at once.
class LlamaDecision {
public:
    fine::ResourcePtr<LlamaContext> ctx;
    decision::Engine engine;

    explicit LlamaDecision(fine::ResourcePtr<LlamaContext> c)
        : ctx(std::move(c)), engine(ctx->ctx) {}

    LlamaDecision(const LlamaDecision&) = delete;
    LlamaDecision& operator=(const LlamaDecision&) = delete;
};

} // namespace llama_cpp_ex
