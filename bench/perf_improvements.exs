# Benchmark suite for decoding, tokenization, speculative decoding, prefix caching,
# and embedding optimizations on local GGUF models.
#
# Run with:
#   LLAMA_BACKEND=metal mix run --no-deps-check bench/perf_improvements.exs

alias LlamaCppEx.{Context, Embedding, Grammar, MTP, Model, Server, Tokenizer, UTF8Stream}
alias LlamaCppEx.Server.PromptCache

defmodule PerfBench do
  def measure_us(fun, iters \\ 1) do
    t0 = System.monotonic_time(:microsecond)
    res = Enum.reduce(1..iters, nil, fn _, _ -> fun.() end)
    dt = System.monotonic_time(:microsecond) - t0
    {dt / iters, res}
  end

  def fmt_ms(us), do: "#{Float.round(us / 1000, 2)} ms"
  def fmt_us(us), do: "#{Float.round(us * 1.0, 1)} µs"

  def section(title) do
    IO.puts("\n" <> String.duplicate("=", 72))
    IO.puts("  #{title}")
    IO.puts(String.duplicate("=", 72))
  end
end

:ok = LlamaCppEx.init()
LlamaCppEx.NIF.log_set_level(4, 4)

qwen_path = "models/Qwen3-0.6B-Q8_0.gguf"
emb_path = "models/bge-small-en-v1.5-q8_0.gguf"

IO.puts("Loading models on Metal...")
{:ok, qwen} = Model.load(qwen_path, n_gpu_layers: -1)
{:ok, emb_model} = Model.load(emb_path, n_gpu_layers: -1)

# ---------------------------------------------------------------------------
# 1. Tokenization & Detokenization (Single-pass pre-sized buffers, direct list)
# ---------------------------------------------------------------------------
PerfBench.section("1. Tokenization & Detokenization (Qwen3 151k vocab)")

base_para =
  "Elixir runs on the BEAM virtual machine with lightweight processes, preemptive scheduling, " <>
    "and immutable data structures. Prefix caching and speculative decoding accelerate local LLM inference. "

for {label, reps} <- [{"~1 KB", 6}, {"~8 KB", 45}, {"~32 KB", 180}] do
  text = String.duplicate(base_para, reps)
  {:ok, tokens} = Tokenizer.encode(qwen, text)
  iters = if reps >= 180, do: 20, else: 50
  {enc_us, _} = PerfBench.measure_us(fn -> {:ok, _} = Tokenizer.encode(qwen, text) end, iters)
  {dec_us, _} = PerfBench.measure_us(fn -> {:ok, _} = Tokenizer.decode(qwen, tokens) end, iters)
  tok_per_sec = Float.round(length(tokens) * 1_000_000 / enc_us, 0)

  IO.puts(
    "  #{String.pad_trailing(label, 8)} (#{String.pad_leading(Integer.to_string(length(tokens)), 5)} tok): " <>
      "encode #{PerfBench.fmt_us(enc_us)} (#{trunc(tok_per_sec)} tok/s) | decode #{PerfBench.fmt_us(dec_us)}"
  )
end

# ---------------------------------------------------------------------------
# 2. Greedy & Grammar-Constrained Decoding (O(1) Rejection Sampling, 151k vocab)
# ---------------------------------------------------------------------------
PerfBench.section("2. Decode Throughput: Greedy vs JSON-Schema Grammar (Qwen3-0.6B, 151k vocab)")

schema = %{
  "type" => "object",
  "properties" => %{
    "summary" => %{"type" => "string"},
    "language" => %{"type" => "string"},
    "tags" => %{"type" => "array", "items" => %{"type" => "string"}},
    "score" => %{"type" => "integer"}
  },
  "required" => ["summary", "language", "tags", "score"],
  "additionalProperties" => false
}

{:ok, gbnf} = Grammar.from_json_schema(schema)

json_prompt =
  "Output a JSON object describing the Elixir programming language with summary, language, tags (5 items), and score:"

# Warmup
{:ok, _} = LlamaCppEx.generate(qwen, json_prompt, temp: 0.0, max_tokens: 16)

for {label, opts} <- [
      {"Greedy (temp: 0.0, pure argmax fast path)", [temp: 0.0, max_tokens: 96]},
      {"Sampling (temp: 0.7, top_k: 40, top_p: 0.9)",
       [temp: 0.7, top_k: 40, top_p: 0.9, seed: 42, max_tokens: 96]},
      {"Greedy + JSON Schema Grammar (O(1) rejection)",
       [temp: 0.0, grammar: gbnf, max_tokens: 96]},
      {"Sampling + JSON Schema Grammar (O(1) rejection)",
       [temp: 0.7, top_k: 40, grammar: gbnf, seed: 42, max_tokens: 96]}
    ] do
  {:ok, ctx} =
    Context.create(qwen, n_ctx: 1024, n_batch: 512, n_outputs_max: 1, n_outputs_max_per_seq: 1)

  {:ok, smpl} = LlamaCppEx.Sampler.create(qwen, Keyword.drop(opts, [:max_tokens]))
  {:ok, prompt_toks} = Tokenizer.encode(qwen, json_prompt)
  max_t = opts[:max_tokens]

  {us, {:ok, out}} =
    PerfBench.measure_us(
      fn ->
        Context.clear(ctx)
        LlamaCppEx.Sampler.reset(smpl)
        Context.generate(ctx, smpl, prompt_toks, max_tokens: max_t)
      end,
      3
    )

  {:ok, out_toks} = Tokenizer.encode(qwen, out, add_special: false)
  n_out = max(length(out_toks), 1)
  tps = Float.round(n_out * 1_000_000 / us, 1)

  IO.puts(
    "  #{String.pad_trailing(label, 48)} -> #{n_out} tok in #{PerfBench.fmt_ms(us)} (#{tps} tok/s)"
  )
end

# ---------------------------------------------------------------------------
# 3. Zero-Draft N-Gram Speculative Decoding (MTP & Server)
# ---------------------------------------------------------------------------
PerfBench.section("3. Zero-Draft N-Gram Speculative Decoding (Qwen3-0.6B)")

code_prompt = """
Refactor the following Elixir module by adding @doc comments while keeping the exact function signatures and bodies intact:

```elixir
defmodule MetricsPipeline do
  def ingest_event(state, %{source: source, kind: kind, value: value, timestamp: ts}) do
    bucket = {source, kind, div(ts, 60_000)}
    Map.update(state, bucket, %{count: 1, sum: value, min: value, max: value}, fn acc ->
      %{
        count: acc.count + 1,
        sum: acc.sum + value,
        min: min(acc.min, value),
        max: max(acc.max, value)
      }
    end)
  end

  def flush_window(state, cutoff_minute) do
    {expired, active} =
      Enum.split_with(state, fn {{_source, _kind, minute}, _stats} ->
        minute < cutoff_minute
      end)

    {Map.new(expired), Map.new(active)}
  end
end
```

Refactored module:
```elixir
"""

{:ok, plain_ctx} =
  Context.create(qwen, n_ctx: 2048, n_batch: 512, n_outputs_max: 1, n_outputs_max_per_seq: 1)

{:ok, plain_smpl} = LlamaCppEx.Sampler.create(qwen, temp: 0.0)
{:ok, code_toks} = Tokenizer.encode(qwen, code_prompt)

# Warmup
{:ok, _} = Context.generate(plain_ctx, plain_smpl, code_toks, max_tokens: 16)

{plain_us, {:ok, plain_out}} =
  PerfBench.measure_us(
    fn ->
      Context.clear(plain_ctx)
      LlamaCppEx.Sampler.reset(plain_smpl)
      Context.generate(plain_ctx, plain_smpl, code_toks, max_tokens: 160)
    end,
    3
  )

{:ok, plain_out_toks} = Tokenizer.encode(qwen, plain_out, add_special: false)
plain_n = length(plain_out_toks)
plain_tps = Float.round(plain_n * 1_000_000 / plain_us, 1)

IO.puts(
  "  Plain greedy decode (Context):              #{plain_n} tok in #{PerfBench.fmt_ms(plain_us)} (#{plain_tps} tok/s)"
)

for spec_type <- [:ngram_simple, :ngram_mod] do
  {:ok, spec} = MTP.init(qwen, type: spec_type, n_draft: 12, n_ctx: 2048)
  # Warmup (also warms KV prefix)
  {:ok, _} = MTP.generate(spec, code_prompt, temp: 0.0, max_tokens: 16)

  # Measure 3 runs (reusing prefix cache across calls)
  {spec_us, {:ok, spec_out}} =
    PerfBench.measure_us(
      fn ->
        MTP.generate(spec, code_prompt, temp: 0.0, max_tokens: 160)
      end,
      3
    )

  stats = MTP.stats(spec)
  match_str = if spec_out == plain_out, do: "EXACT MATCH", else: "DIFF"
  spec_tps = Float.round(plain_n * 1_000_000 / spec_us, 1)
  speedup = Float.round(plain_us / spec_us, 2)
  acc_pct = Float.round(stats.acceptance_rate * 100, 1)

  IO.puts(
    "  MTP (#{spec_type}, n_draft: 12):         #{plain_n} tok in #{PerfBench.fmt_ms(spec_us)} " <>
      "(#{spec_tps} tok/s, #{speedup}x, accept #{acc_pct}%, #{match_str})"
  )
end

# Also compare Server plain vs Server speculative (:ngram_simple & :ngram_mod)
{:ok, srv_plain} =
  Server.start_link(
    model_path: qwen_path,
    n_gpu_layers: -1,
    n_parallel: 2,
    n_ctx: 2048,
    cache_prompt: false
  )

{:ok, srv_spec_simple} =
  Server.start_link(
    model_path: qwen_path,
    n_gpu_layers: -1,
    n_parallel: 2,
    n_ctx: 2048,
    cache_prompt: false,
    speculative: :ngram_simple,
    n_draft: 12
  )

{:ok, srv_spec_mod} =
  Server.start_link(
    model_path: qwen_path,
    n_gpu_layers: -1,
    n_parallel: 2,
    n_ctx: 2048,
    cache_prompt: false,
    speculative: :ngram_mod,
    n_draft: 12
  )

{:ok, _} = Server.generate(srv_plain, code_prompt, temp: 0.0, max_tokens: 16)
{:ok, _} = Server.generate(srv_spec_simple, code_prompt, temp: 0.0, max_tokens: 16)
{:ok, _} = Server.generate(srv_spec_mod, code_prompt, temp: 0.0, max_tokens: 16)

{sp_us, {:ok, sp_out}} =
  PerfBench.measure_us(
    fn -> Server.generate(srv_plain, code_prompt, temp: 0.0, max_tokens: 160) end,
    3
  )

IO.puts(
  "  Server plain decode:                        #{plain_n} tok in #{PerfBench.fmt_ms(sp_us)} (#{Float.round(plain_n * 1_000_000 / sp_us, 1)} tok/s)"
)

for {label, srv} <- [{"ngram_simple", srv_spec_simple}, {"ngram_mod", srv_spec_mod}] do
  {ss_us, {:ok, ss_out}} =
    PerfBench.measure_us(
      fn -> Server.generate(srv, code_prompt, temp: 0.0, max_tokens: 160) end,
      3
    )

  srv_stats = Server.get_stats(srv).speculative
  srv_speedup = Float.round(sp_us / ss_us, 2)
  srv_match = if sp_out == ss_out, do: "EXACT MATCH", else: "DIFF"

  IO.puts(
    "  Server speculative (:#{String.pad_trailing(label, 12)}, 12):   #{plain_n} tok in #{PerfBench.fmt_ms(ss_us)} " <>
      "(#{Float.round(plain_n * 1_000_000 / ss_us, 1)} tok/s, #{srv_speedup}x, accept #{Float.round(srv_stats.acceptance_rate * 100, 1)}%, #{srv_match})"
  )
end

GenServer.stop(srv_plain)
GenServer.stop(srv_spec_simple)
GenServer.stop(srv_spec_mod)

# ---------------------------------------------------------------------------
# 4. Prefix Caching: PromptCache 64-tok Block Hash, warm_prefix & Disk KV Load
# ---------------------------------------------------------------------------
PerfBench.section("4. Caching: PromptCache Lookup (100 × 2048 tok), warm_prefix & Disk KV")

shared_2k = Enum.to_list(1..2000)

ram_cache_shared =
  Enum.reduce(1..100, %{PromptCache.new(100) | budget_bytes: 100_000_000}, fn i, acc ->
    toks = shared_2k ++ [10_000 + i, 20_000 + i, 30_000 + i, 40_000 + i]
    {acc, _, _} = PromptCache.put_entry(acc, toks, <<i>>, :tenant_a, :part)
    acc
  end)

# True legacy baseline: no index map AND no precomputed 64-token block hashes.
legacy_shared = %{
  ram_cache_shared
  | index: %{},
    entries: Enum.map(ram_cache_shared.entries, &Map.delete(&1, :blocks))
}

query_2k = shared_2k ++ [10_073, 20_073, 30_073, 40_073, 99_999]

{idx_us, {_, 2004}} =
  PerfBench.measure_us(
    fn -> PromptCache.best_candidate(ram_cache_shared, query_2k, :tenant_a, :part, 2005) end,
    100
  )

{lin_us, {_, 2004}} =
  PerfBench.measure_us(
    fn -> PromptCache.best_candidate(legacy_shared, query_2k, :tenant_a, :part, 2005) end,
    20
  )

IO.puts(
  "  PromptCache 100×2004-tok (same prefix):  block-hashed #{PerfBench.fmt_us(idx_us)} vs legacy linear #{PerfBench.fmt_us(lin_us)} (#{Float.round(lin_us / idx_us, 1)}x faster)"
)

# Multi-tenant / diverse-prefix workload (20 tenants × 5 entries each)
ram_cache_multi =
  Enum.reduce(1..100, %{PromptCache.new(100) | budget_bytes: 100_000_000}, fn i, acc ->
    tenant = rem(i, 20)
    toks = [tenant + 1 | Enum.to_list(2..2000)] ++ [10_000 + i, 20_000 + i]
    {acc, _, _} = PromptCache.put_entry(acc, toks, <<i>>, {:tenant, tenant}, :part)
    acc
  end)

legacy_multi = %{
  ram_cache_multi
  | index: %{},
    entries: Enum.map(ram_cache_multi.entries, &Map.delete(&1, :blocks))
}

query_multi = [14 | Enum.to_list(2..2000)] ++ [10_073, 20_073, 99_999]

{midx_us, {_, 2002}} =
  PerfBench.measure_us(
    fn ->
      PromptCache.best_candidate(ram_cache_multi, query_multi, {:tenant, 13}, :part, 2003)
    end,
    200
  )

{mlin_us, {_, 2002}} =
  PerfBench.measure_us(
    fn -> PromptCache.best_candidate(legacy_multi, query_multi, {:tenant, 13}, :part, 2003) end,
    50
  )

IO.puts(
  "  PromptCache 100×2002-tok (20 tenants):   indexed #{PerfBench.fmt_us(midx_us)} vs legacy linear #{PerfBench.fmt_us(mlin_us)} (#{Float.round(mlin_us / midx_us, 1)}x faster)"
)

# warm_prefix + disk KV load TTFT on ~1000-token system prompt
long_sys = String.duplicate(base_para <> "\n", 32)
{:ok, sys_toks} = Tokenizer.encode(qwen, long_sys)
kv_path = Path.join(System.tmp_dir!(), "bench_warm_prefix.kv")

{:ok, srv_cold} =
  Server.start_link(
    model_path: qwen_path,
    n_gpu_layers: -1,
    n_parallel: 2,
    n_ctx: 4096,
    cache_prompt: false
  )

{:ok, srv_warm} =
  Server.start_link(
    model_path: qwen_path,
    n_gpu_layers: -1,
    n_parallel: 2,
    n_ctx: 4096,
    cache_prompt: true
  )

# Warmup metal graph
{:ok, _} = Server.generate(srv_cold, "hi", max_tokens: 2)
{:ok, _} = Server.generate(srv_warm, "hi", max_tokens: 2)

{cold_ttft_us, _} =
  PerfBench.measure_us(
    fn ->
      {:ok, _} =
        Server.generate(srv_cold, long_sys <> "Question: Summarize in one word.",
          max_tokens: 1,
          temp: 0.0
        )
    end,
    3
  )

{:ok, warm_info} = Server.warm_prefix(srv_warm, long_sys)
{:ok, kv_bytes} = Server.save_slot_cache(srv_warm, warm_info.seq_id, kv_path)

{warm_ttft_us, _} =
  PerfBench.measure_us(
    fn ->
      {:ok, _} =
        Server.generate(srv_warm, long_sys <> "Question: Summarize in one word.",
          max_tokens: 1,
          temp: 0.0
        )
    end,
    5
  )

{:ok, srv_disk} =
  Server.start_link(
    model_path: qwen_path,
    n_gpu_layers: -1,
    n_parallel: 2,
    n_ctx: 4096,
    cache_prompt: true
  )

{:ok, _} = Server.generate(srv_disk, "hi", max_tokens: 2)

{disk_load_us, {:ok, _}} =
  PerfBench.measure_us(fn -> Server.load_slot_cache(srv_disk, kv_path) end, 1)

{disk_ttft_us, _} =
  PerfBench.measure_us(
    fn ->
      {:ok, _} =
        Server.generate(srv_disk, long_sys <> "Question: Summarize in one word.",
          max_tokens: 1,
          temp: 0.0
        )
    end,
    1
  )

IO.puts(
  "  System prompt (#{length(sys_toks)} tokens, KV file #{Float.round(kv_bytes / 1_048_576, 2)} MiB):"
)

IO.puts("    Cold prefill TTFT:      #{PerfBench.fmt_ms(cold_ttft_us)}")

IO.puts(
  "    warm_prefix hit TTFT:   #{PerfBench.fmt_ms(warm_ttft_us)} (#{Float.round(cold_ttft_us / warm_ttft_us, 1)}x faster)"
)

IO.puts(
  "    Disk KV load + TTFT:    load #{PerfBench.fmt_ms(disk_load_us)} + TTFT #{PerfBench.fmt_ms(disk_ttft_us)}"
)

GenServer.stop(srv_cold)
GenServer.stop(srv_warm)
GenServer.stop(srv_disk)
File.rm(kv_path)

# ---------------------------------------------------------------------------
# 5. Reusable Embedding Context vs One-Shot Model Path
# ---------------------------------------------------------------------------
PerfBench.section("5. Embeddings: Reusable Context vs One-Shot (bge-small-en-v1.5)")

sample_texts =
  for i <- 1..32 do
    "Document ##{i}: Elixir continuous batching server with prefix caching and Metal GPU acceleration."
  end

{:ok, emb_ctx} = Embedding.create_context(emb_model, n_ctx: 2048, max_batch_sequences: 32)
# Warmup
{:ok, _} = Embedding.embed(emb_model, hd(sample_texts))
{:ok, _} = Embedding.embed(emb_ctx, hd(sample_texts))

{one_single_us, _} =
  PerfBench.measure_us(fn -> {:ok, _} = Embedding.embed(emb_model, hd(sample_texts)) end, 20)

{reuse_single_us, _} =
  PerfBench.measure_us(fn -> {:ok, _} = Embedding.embed(emb_ctx, hd(sample_texts)) end, 20)

{one_batch_us, _} =
  PerfBench.measure_us(fn -> {:ok, _} = Embedding.embed_batch(emb_model, sample_texts) end, 10)

{reuse_batch_us, _} =
  PerfBench.measure_us(fn -> {:ok, _} = Embedding.embed_batch(emb_ctx, sample_texts) end, 10)

IO.puts(
  "  Single embed:      one-shot #{PerfBench.fmt_ms(one_single_us)} vs reusable ctx #{PerfBench.fmt_ms(reuse_single_us)} (#{Float.round(one_single_us / reuse_single_us, 2)}x faster)"
)

IO.puts(
  "  Batch (32 texts):  one-shot #{PerfBench.fmt_ms(one_batch_us)} vs reusable ctx #{PerfBench.fmt_ms(reuse_batch_us)} (#{Float.round(one_batch_us / reuse_batch_us, 2)}x faster)"
)

# ---------------------------------------------------------------------------
# 6. Context Creation & Output Logits Buffer Cap + UTF8Stream ASCII Fast Path
# ---------------------------------------------------------------------------
PerfBench.section("6. Output Buffer Cap (n_outputs_max) & UTF8Stream Fast Path")

{uncapped_us, {:ok, _c1}} =
  PerfBench.measure_us(
    fn -> Context.create(qwen, n_ctx: 8192, n_batch: 2048, n_outputs_max: 0) end,
    3
  )

{capped_us, {:ok, _c2}} =
  PerfBench.measure_us(
    fn ->
      Context.create(qwen, n_ctx: 8192, n_batch: 2048, n_outputs_max: 1, n_outputs_max_per_seq: 1)
    end,
    3
  )

IO.puts("  Qwen3 (151k vocab, n_ctx=8192, n_batch=2048) Context.create:")

IO.puts(
  "    n_outputs_max: 0 (default): #{PerfBench.fmt_ms(uncapped_us)} | n_outputs_max: 1: #{PerfBench.fmt_ms(capped_us)} (#{Float.round(uncapped_us / capped_us, 2)}x faster)"
)

{utf8_ascii_us, _} =
  PerfBench.measure_us(
    fn ->
      Enum.reduce(1..10_000, "", fn _, _ ->
        {_, p} = UTF8Stream.push("", "token")
        p
      end)
    end,
    10
  )

IO.puts(
  "  UTF8Stream.push/2 (10,000 ASCII tokens): #{PerfBench.fmt_us(utf8_ascii_us)} (#{Float.round(utf8_ascii_us / 10_000, 3)} µs/token)"
)

# ---------------------------------------------------------------------------
# 7. GrammarCache (ETS JSON Schema -> GBNF) & C++ Compiled-Grammar LRU Clone
# ---------------------------------------------------------------------------
PerfBench.section("7. GrammarCache (JSON Schema ETS + C++ Per-Model Grammar LRU)")

complex_schema = %{
  "type" => "object",
  "properties" => %{
    "title" => %{"type" => "string"},
    "author" => %{
      "type" => "object",
      "properties" => %{"name" => %{"type" => "string"}, "email" => %{"type" => "string"}},
      "required" => ["name", "email"]
    },
    "items" => %{
      "type" => "array",
      "items" => %{
        "type" => "object",
        "properties" => %{
          "id" => %{"type" => "integer"},
          "label" => %{"type" => "string"},
          "score" => %{"type" => "number"},
          "active" => %{"type" => "boolean"}
        },
        "required" => ["id", "label", "score", "active"]
      }
    }
  },
  "required" => ["title", "author", "items"],
  "additionalProperties" => false
}

LlamaCppEx.GrammarCache.clear()

{schema_cold_us, {:ok, complex_gbnf}} =
  PerfBench.measure_us(fn -> Grammar.from_json_schema(complex_schema) end, 1)

{schema_warm_us, {:ok, _}} =
  PerfBench.measure_us(fn -> Grammar.from_json_schema(complex_schema) end, 200)

IO.puts(
  "  Grammar.from_json_schema/1:  cold #{PerfBench.fmt_us(schema_cold_us)} vs ETS hit #{PerfBench.fmt_us(schema_warm_us)} (#{Float.round(schema_cold_us / max(schema_warm_us, 0.1), 1)}x faster)"
)

{:ok, fresh_qwen} = Model.load(qwen_path, n_gpu_layers: -1)

{smpl_cold_us, {:ok, _}} =
  PerfBench.measure_us(
    fn -> LlamaCppEx.Sampler.create(fresh_qwen, grammar: complex_gbnf, temp: 0.0) end,
    1
  )

{smpl_warm_us, {:ok, _}} =
  PerfBench.measure_us(
    fn -> LlamaCppEx.Sampler.create(fresh_qwen, grammar: complex_gbnf, temp: 0.0) end,
    100
  )

IO.puts(
  "  Sampler.create (grammar):    cold compile #{PerfBench.fmt_us(smpl_cold_us)} vs C++ clone hit #{PerfBench.fmt_us(smpl_warm_us)} (#{Float.round(smpl_cold_us / max(smpl_warm_us, 0.1), 1)}x faster)"
)

# ---------------------------------------------------------------------------
# 8. Long-Context KV Cache Quantization (:f16 vs :q8_0, ~4000-token context)
# ---------------------------------------------------------------------------
PerfBench.section("8. Long-Context KV Cache Quantization (Qwen3-0.6B, ~4,000-tok context)")

long_4k = String.duplicate(base_para <> "\n", 110) <> "Summarize the key architectural points:"
{:ok, toks_4k} = Tokenizer.encode(qwen, long_4k)

for {label, kv_opts} <- [
      {"KV f16  (type_k: :f16,  type_v: :f16 )",
       [type_k: :f16, type_v: :f16, flash_attn: :enabled]},
      {"KV q8_0 (type_k: :q8_0, type_v: :q8_0)",
       [type_k: :q8_0, type_v: :q8_0, flash_attn: :enabled]}
    ] do
  {:ok, ctx} =
    Context.create(
      qwen,
      [n_ctx: 4608, n_batch: 2048, n_outputs_max: 1, n_outputs_max_per_seq: 1] ++ kv_opts
    )

  {:ok, smpl} = LlamaCppEx.Sampler.create(qwen, temp: 0.0)
  :ok = Context.decode(ctx, Enum.drop(toks_4k, -1))
  last_tok = List.last(toks_4k)

  {dec_us, {:ok, _}} =
    PerfBench.measure_us(fn -> Context.generate(ctx, smpl, [last_tok], max_tokens: 64) end, 1)

  IO.puts(
    "  #{label} (#{length(toks_4k)} prompt tok): 64 decode tok in #{PerfBench.fmt_ms(dec_us)} (#{Float.round(64 * 1_000_000 / dec_us, 1)} tok/s)"
  )
end

IO.puts("\nDone.")
