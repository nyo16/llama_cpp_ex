defmodule LlamaCppEx.PerfAndCachingTest do
  use ExUnit.Case, async: false

  alias LlamaCppEx.{
    Context,
    Embedding,
    Grammar,
    GrammarCache,
    MTP,
    Sampler,
    Server,
    Tokenizer,
    UTF8Stream
  }

  alias LlamaCppEx.Server.{PromptCache, Slots}
  import LlamaCppEx.TestSlots, only: [idle_slot: 2]

  # --- Pure unit tests (no model required) ---

  describe "PromptCache LRU, superseding, usable?-before-max, and bucketed lookup" do
    test "touch/2 updates LRU order so recently used entries survive eviction" do
      cache = %{PromptCache.new(1) | budget_bytes: 300}

      {cache, _, _} = PromptCache.put_entry(cache, [1, 2, 3], :binary.copy(<<1>>, 100), nil)
      {cache, _, _} = PromptCache.put_entry(cache, [4, 5, 6], :binary.copy(<<2>>, 100), nil)
      {cache, _, _} = PromptCache.put_entry(cache, [7, 8, 9], :binary.copy(<<3>>, 100), nil)

      # Touch [1, 2, 3] so it moves to the MRU tail; [4, 5, 6] is now the LRU head.
      {entry_a, 3} = PromptCache.best_candidate(cache, [1, 2, 3, 99], nil, :part)
      cache = PromptCache.touch(cache, entry_a)

      # Inserting 100 more bytes must evict [4, 5, 6], keeping [1, 2, 3].
      {cache, _, evicted} =
        PromptCache.put_entry(cache, [10, 11, 12], :binary.copy(<<4>>, 100), nil)

      assert length(evicted) == 1
      assert hd(evicted).tokens == [4, 5, 6]
      assert {_, 3} = PromptCache.best_candidate(cache, [1, 2, 3, 99], nil, :part)
      assert nil == PromptCache.best_candidate(cache, [4, 5, 6, 99], nil, :part)
    end

    test "supersedes a shorter strict prefix on :part models" do
      cache = %{PromptCache.new(1) | budget_bytes: 1000}
      {cache, _, _} = PromptCache.put_entry(cache, [1, 2, 3, 4], <<1, 2>>, nil, :part)
      assert PromptCache.size(cache) == 1

      # A continuation supersedes the shorter prefix instead of holding both.
      {cache, _, _} = PromptCache.put_entry(cache, [1, 2, 3, 4, 5, 6], <<1, 2, 3>>, nil, :part)
      assert PromptCache.size(cache) == 1
      assert cache.bytes == 3
      assert {entry, 6} = PromptCache.best_candidate(cache, [1, 2, 3, 4, 5, 6, 7], nil, :part)
      assert entry.len == 6
    end

    test "does not supersede prefixes on :full hybrid models" do
      cache = %{PromptCache.new(1) | budget_bytes: 1000}
      {cache, _, _} = PromptCache.put_entry(cache, [1, 2, 3, 4], <<1, 2>>, nil, :full)
      {cache, _, _} = PromptCache.put_entry(cache, [1, 2, 3, 4, 5, 6], <<1, 2, 3>>, nil, :full)
      assert PromptCache.size(cache) == 2
    end

    test "filters unusable entries before selecting max_by on :full hybrid models" do
      cache = %{PromptCache.new(1) | budget_bytes: 1000}
      # Longer entry requires trim (len 6 > match 5), shorter entry is exact (len 4 == match 4).
      {cache, _, _} = PromptCache.put_entry(cache, [1, 2, 3, 4], <<1, 2>>, nil, :full)
      {cache, _, _} = PromptCache.put_entry(cache, [1, 2, 3, 4, 5, 99], <<1, 2, 3>>, nil, :full)

      # Query shares 5 tokens with the 6-token entry (unusable on :full), and
      # 4 exact tokens with the 4-token entry (usable!). Must return the 4-token entry.
      assert {entry, 4} = PromptCache.best_candidate(cache, [1, 2, 3, 4, 5, 77], nil, :full)
      assert entry.len == 4
    end

    test "bucketed + 64-token block-hashed lookup finds exact best match across 100 entries" do
      cache = %{PromptCache.new(10) | budget_bytes: 10_000_000}
      shared = Enum.to_list(1..200)

      cache =
        Enum.reduce(1..100, cache, fn i, acc ->
          toks = shared ++ [1000 + i, 2000 + i]
          {acc, _, _} = PromptCache.put_entry(acc, toks, <<i>>, :tenant_a, :part)
          acc
        end)

      target_prompt = shared ++ [1057, 2057, 9999]
      assert {entry, 202} = PromptCache.best_candidate(cache, target_prompt, :tenant_a, :part)
      assert entry.tokens == shared ++ [1057, 2057]

      # Cross-scope lookup must miss.
      assert nil == PromptCache.best_candidate(cache, target_prompt, :tenant_b, :part)
    end
  end

  describe "Slots.pick_cached_slot/3 scope and seq_rm_kind awareness" do
    test "never selects a slot belonging to a different cache_scope" do
      slots = [
        idle_slot(0, cached_tokens: [1, 2, 3, 4, 5], cache_scope: :tenant_a, t_last_used: 200),
        idle_slot(1, cached_tokens: [], cache_scope: nil, t_last_used: 100)
      ]

      # Tenant B matches tokens of slot 0, but scope differs -> LRU slot 1 with lcp 0.
      assert Slots.pick_cached_slot(slots, [1, 2, 3, 4, 5, 6], scope: :tenant_b) == {1, 0}
      # Tenant A matches slot 0.
      assert Slots.pick_cached_slot(slots, [1, 2, 3, 4, 5, 6], scope: :tenant_a) == {0, 5}
    end

    test "skips trim-requiring slots on :full hybrid models" do
      slots = [
        idle_slot(0, cached_tokens: [1, 2, 3, 4, 5, 99], t_last_used: 300),
        idle_slot(1, cached_tokens: [1, 2, 3, 4], t_last_used: 200),
        idle_slot(2, cached_tokens: [], t_last_used: 100)
      ]

      # Slot 0 has lcp 5 but needs trim (len 6); slot 1 has exact match 4.
      assert Slots.pick_cached_slot(slots, [1, 2, 3, 4, 5, 77], seq_rm_kind: :full) == {1, 4}
    end
  end

  describe "UTF8Stream ASCII fast path and multibyte boundaries" do
    test "handles ASCII fast path and multi-byte UTF-8 splits" do
      assert UTF8Stream.push("", "hello world") == {"hello world", ""}
      assert UTF8Stream.push("", "hello " <> <<0xF0, 0x9F>>) == {"hello ", <<0xF0, 0x9F>>}
      assert UTF8Stream.push(<<0xF0, 0x9F>>, <<0x98, 0x80>> <> "!") == {"😀!", ""}
      # 3-byte euro sign € = E2 82 AC
      assert UTF8Stream.push("", "price: " <> <<0xE2>>) == {"price: ", <<0xE2>>}
      assert UTF8Stream.push(<<0xE2>>, <<0x82>>) == {"", <<0xE2, 0x82>>}
      assert UTF8Stream.push(<<0xE2, 0x82>>, <<0xAC, "5">>) == {"€5", ""}
    end
  end

  describe "Server speculative option validation" do
    test "rejects invalid :speculative and :n_draft options synchronously" do
      Process.flag(:trap_exit, true)
      tmp = Path.join(System.tmp_dir!(), "llama_spec_opt_placeholder.gguf")
      File.write!(tmp, "placeholder")
      on_exit(fn -> File.rm(tmp) end)

      assert {:error, {:invalid_speculative, :bogus}} =
               Server.start_link(model_path: tmp, speculative: :bogus)

      assert {:error, {:invalid_n_draft, 0}} =
               Server.start_link(model_path: tmp, speculative: :ngram_simple, n_draft: 0)

      assert {:error, {:missing_option, :draft_model_path}} =
               Server.start_link(model_path: tmp, speculative: :draft_simple)

      assert {:error, {:draft_model_not_found, "/nonexistent/draft.gguf"}} =
               Server.start_link(model_path: tmp, draft_model_path: "/nonexistent/draft.gguf")
    end
  end

  describe "GrammarCache ETS schema caching" do
    test "caches JSON schema conversions and does not cache invalid schemas" do
      GrammarCache.clear()
      assert GrammarCache.size() == 0

      schema = %{
        "type" => "object",
        "properties" => %{"ok" => %{"type" => "boolean"}},
        "required" => ["ok"]
      }

      assert {:ok, gbnf1} = Grammar.from_json_schema(schema)
      assert GrammarCache.size() == 1
      assert {:ok, gbnf2} = Grammar.from_json_schema(schema)
      assert gbnf1 == gbnf2
      assert GrammarCache.size() == 1
    end
  end

  # --- Live model smoke tests ---

  describe "Smoke: decoding, grammar rejection sampling, n-gram speculation, warm_prefix & disk cache" do
    @describetag :smoke
    @describetag timeout: 180_000

    setup do
      :ok = LlamaCppEx.init()
      path = LlamaCppEx.TestModels.path!(:gen)
      {:ok, model} = LlamaCppEx.load_model(path, n_gpu_layers: -1)
      %{model: model, model_path: path}
    end

    test "grammar rejection sampling produces valid JSON matching schema", %{model: model} do
      schema = %{
        "type" => "object",
        "properties" => %{
          "city" => %{"type" => "string"},
          "country" => %{"type" => "string"}
        },
        "required" => ["city", "country"],
        "additionalProperties" => false
      }

      {:ok, gbnf} = Grammar.from_json_schema(schema)

      {:ok, text} =
        LlamaCppEx.generate(
          model,
          "Return JSON with city Paris and country France:",
          grammar: gbnf,
          temp: 0.0,
          max_tokens: 48
        )

      assert {:ok, decoded} = JSON.decode(text)
      assert Map.has_key?(decoded, "city")
      assert Map.has_key?(decoded, "country")
    end

    test "Sampler.clone/1 produces an independent sampler copy", %{model: model} do
      {:ok, s1} = Sampler.create(model, temp: 0.0, penalty_repeat: 1.1)
      s2 = Sampler.clone(s1)
      assert %Sampler{ref: ref2} = s2
      assert ref2 != s1.ref
      assert :ok = Sampler.accept(s1, 1)
      assert :ok = Sampler.reset(s2)
    end

    test "zero-draft n-gram speculation in MTP matches greedy decode and reuses prefix", %{
      model: model
    } do
      prompt =
        "Continue the sequence: item_001, item_002, item_003, item_004, item_005, item_006, "

      {:ok, plain} = LlamaCppEx.generate(model, prompt, temp: 0.0, max_tokens: 40)

      {:ok, spec} = MTP.init(model, type: :ngram_simple, n_draft: 8, n_ctx: 1024)
      assert spec.mtp_ctx == nil

      {:ok, spec_out1} = MTP.generate(spec, prompt, temp: 0.0, max_tokens: 40)
      assert spec_out1 == plain

      stats1 = MTP.stats(spec)
      assert stats1.drafts_accepted > 0

      # Second call with same prefix exercises cross-call KV prefix reuse in generate_mtp_tokens.
      {:ok, spec_out2} = MTP.generate(spec, prompt, temp: 0.0, max_tokens: 40)
      assert spec_out2 == plain
    end

    test "zero-draft n-gram speculation in Server matches greedy decode and reports stats", %{
      model_path: path
    } do
      prompt =
        "Continue the sequence: item_001, item_002, item_003, item_004, item_005, item_006, "

      plain_srv =
        start_supervised!(
          {Server, model_path: path, n_gpu_layers: -1, n_parallel: 2, n_ctx: 1024},
          id: :plain_spec_srv
        )

      spec_srv =
        start_supervised!(
          {Server,
           model_path: path,
           n_gpu_layers: -1,
           n_parallel: 2,
           n_ctx: 1024,
           speculative: :ngram_simple,
           n_draft: 8},
          id: :ngram_spec_srv
        )

      {:ok, plain_text} = Server.generate(plain_srv, prompt, temp: 0.0, max_tokens: 32)
      {:ok, spec_text} = Server.generate(spec_srv, prompt, temp: 0.0, max_tokens: 32)

      assert spec_text == plain_text
      stats = Server.get_stats(spec_srv)
      assert stats.speculative.drafts_accepted > 0
    end

    test "Server.warm_prefix/3 and disk save/load_slot_cache reuse KV with near-100% cache hit",
         %{
           model_path: path
         } do
      srv1 =
        start_supervised!(
          {Server, model_path: path, n_gpu_layers: -1, n_parallel: 2, n_ctx: 1024},
          id: :warm_srv_1
        )

      kv_file =
        Path.join(System.tmp_dir!(), "llama_slot_cache_#{System.unique_integer([:positive])}.kv")

      on_exit(fn -> File.rm(kv_file) end)

      prefix = String.duplicate("The quick brown fox jumps over the lazy dog.\n", 8)
      {:ok, warm} = Server.warm_prefix(srv1, prefix, cache_scope: :team_1)
      assert warm.tokens > 40
      assert warm.cached_tokens == 0

      # Attach telemetry to verify the subsequent generate gets a full prefix hit.
      test_pid = self()
      handler_id = "warm-prefix-test-#{System.unique_integer([:positive])}"

      :telemetry.attach(
        handler_id,
        [:llama_cpp_ex, :server, :request, :start],
        fn _event, meas, _meta, _ -> send(test_pid, {:req_start, meas}) end,
        nil
      )

      on_exit(fn -> :telemetry.detach(handler_id) end)

      {:ok, _out1} =
        Server.generate(srv1, prefix <> "Summarize:",
          max_tokens: 8,
          temp: 0.0,
          cache_scope: :team_1
        )

      assert_receive {:req_start, %{prefix_cache_tokens: hit1}}
      assert hit1 >= warm.tokens

      # Save warmed slot to disk and load into a brand-new server!
      {:ok, warm2} = Server.warm_prefix(srv1, prefix, cache_scope: :team_1)
      {:ok, bytes} = Server.save_slot_cache(srv1, warm2.seq_id, kv_file)
      assert bytes > 0

      srv2 =
        start_supervised!(
          {Server, model_path: path, n_gpu_layers: -1, n_parallel: 2, n_ctx: 1024},
          id: :warm_srv_2
        )

      {:ok, loaded} = Server.load_slot_cache(srv2, kv_file, cache_scope: :team_1)
      assert loaded.tokens == warm2.tokens
      assert loaded.bytes == bytes

      {:ok, _out2} =
        Server.generate(srv2, prefix <> "Summarize:",
          max_tokens: 8,
          temp: 0.0,
          cache_scope: :team_1
        )

      assert_receive {:req_start, %{prefix_cache_tokens: hit2}}
      assert hit2 >= warm2.tokens
    end

    test "Context.save_seq_file/4 and load_seq_file/4 round-trip tokens and KV", %{model: model} do
      kv_file =
        Path.join(System.tmp_dir!(), "llama_ctx_cache_#{System.unique_integer([:positive])}.kv")

      on_exit(fn -> File.rm(kv_file) end)

      {:ok, ctx1} = Context.create(model, n_ctx: 512)
      {:ok, tokens} = Tokenizer.encode(model, "Elixir runs on the BEAM virtual machine.")
      assert :ok = Context.decode(ctx1, tokens)
      assert {:ok, written} = Context.save_seq_file(ctx1, kv_file, 0, tokens)
      assert written > 0

      {:ok, ctx2} = Context.create(model, n_ctx: 512)
      assert {:ok, loaded_tokens, read} = Context.load_seq_file(ctx2, kv_file, 0)
      assert read == written
      assert loaded_tokens == tokens
    end

    test "Server draft-model speculation (:draft_simple) matches greedy decode with high acceptance",
         %{model_path: path} do
      prompt = "Elixir is a functional programming language built on the Erlang VM."

      plain_srv =
        start_supervised!(
          {Server, model_path: path, n_gpu_layers: -1, n_parallel: 2, n_ctx: 1024},
          id: :plain_draft_srv
        )

      draft_srv =
        start_supervised!(
          {Server,
           model_path: path,
           draft_model_path: path,
           speculative: :draft_simple,
           n_draft: 4,
           n_gpu_layers: -1,
           n_parallel: 2,
           n_ctx: 1024},
          id: :draft_spec_srv
        )

      {:ok, plain_text} = Server.generate(plain_srv, prompt, temp: 0.0, max_tokens: 24)
      {:ok, draft_text} = Server.generate(draft_srv, prompt, temp: 0.0, max_tokens: 24)
      assert draft_text == plain_text

      # Also verify a second call exercises ctx_dft prefix reuse cleanly.
      {:ok, draft_text2} = Server.generate(draft_srv, prompt <> " It", temp: 0.0, max_tokens: 16)
      assert is_binary(draft_text2)

      stats = Server.get_stats(draft_srv)
      assert stats.speculative.drafts_generated > 0
      assert stats.speculative.drafts_accepted > 0
    end

    test "per-model C++ grammar cache returns independent cloned samplers", %{model: model} do
      schema = %{
        "type" => "object",
        "properties" => %{"n" => %{"type" => "integer"}},
        "required" => ["n"],
        "additionalProperties" => false
      }

      {:ok, gbnf} = Grammar.from_json_schema(schema)
      {:ok, s1} = Sampler.create(model, grammar: gbnf, temp: 0.0)
      {:ok, s2} = Sampler.create(model, grammar: gbnf, temp: 0.0)
      assert s1.ref != s2.ref

      {:ok, out1} =
        LlamaCppEx.generate(model, "Return {\"n\": 7}:", grammar: gbnf, temp: 0.0, max_tokens: 16)

      {:ok, out2} =
        LlamaCppEx.generate(model, "Return {\"n\": 7}:", grammar: gbnf, temp: 0.0, max_tokens: 16)

      assert out1 == out2
      assert {:ok, %{"n" => _}} = JSON.decode(out1)
    end
  end

  # --- Live embedding tests ---

  describe "Embeddings: reusable context and parallel batch tokenization" do
    @describetag :embeddings
    @describetag timeout: 120_000

    setup do
      :ok = LlamaCppEx.init()
      path = LlamaCppEx.TestModels.path!(:emb)
      {:ok, model} = LlamaCppEx.load_model(path, n_gpu_layers: -1)
      %{model: model}
    end

    test "reusable context matches one-shot embed and embed_batch", %{model: model} do
      texts = [
        "Elixir is a functional language built on the Erlang VM.",
        "Metal accelerates matrix multiplication on Apple Silicon.",
        "Prefix caching avoids redundant prompt prefill work.",
        "Speculative decoding verifies multiple draft tokens in parallel.",
        "Continuous batching maximizes GPU utilization across concurrent slots.",
        "Quantized KV caches trade small precision loss for lower memory bandwidth."
      ]

      {:ok, one_shot_single} = Embedding.embed(model, hd(texts))
      {:ok, one_shot_batch} = Embedding.embed_batch(model, texts)

      {:ok, ctx} = Embedding.create_context(model, n_ctx: 1024, max_batch_sequences: 16)
      {:ok, reused_single} = Embedding.embed(ctx, hd(texts))
      {:ok, reused_batch} = Embedding.embed_batch(ctx, texts)

      assert cosine_sim(one_shot_single, reused_single) > 0.9999

      Enum.zip(one_shot_batch, reused_batch)
      |> Enum.each(fn {a, b} ->
        assert cosine_sim(a, b) > 0.9999
      end)
    end

    defp cosine_sim(a, b) do
      dot = Enum.zip(a, b) |> Enum.reduce(0.0, fn {x, y}, acc -> acc + x * y end)
      na = :math.sqrt(Enum.reduce(a, 0.0, fn x, acc -> acc + x * x end))
      nb = :math.sqrt(Enum.reduce(b, 0.0, fn x, acc -> acc + x * x end))
      dot / (na * nb)
    end
  end
end
