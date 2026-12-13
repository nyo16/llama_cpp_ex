defmodule LlamaCppEx.Server.PromptCache do
  @moduledoc false
  # Level-2 prompt cache for `LlamaCppEx.Server`: KV states of evicted slots kept
  # in RAM under a byte budget, with LRU eviction, prefix superseding, and a
  # chunk-hashed prefix index for fast multi-entry lookup.
  #
  # ## Entries
  #
  # `%{tokens: [token_id], len: n, bin: binary, bytes: n, scope: term}`. `len` is
  # the number of KV positions the blob holds, which equals `length(tokens)`.
  # `entries` is kept in LRU order (oldest / least recently used at the head,
  # newest / most recently used at the tail), so `evict_to_budget/1` always drops
  # from the head. Entries created via `save/5` also carry `:blocks` (64-token
  # block hashes + tail pointers) and are indexed in `:index` by
  # `{scope, first_token}` for O(1) scope/first-token filtering and
  # O(lcp / 64 + 64) prefix matching across many entries.

  require Logger

  alias LlamaCppEx.Server.Slots

  # Evicted caches below this many tokens are not worth a KV-sized state copy.
  @min_tokens 32

  # Restore an entry only when the usable fraction clears this bar
  # (llama-server's f_keep heuristic) — restoring is a KV-sized memcpy.
  @min_keep 0.25

  # Token block size for chunk-hashed prefix acceleration.
  @block_size 64
  @hash_range 0xFFFFFFFF

  defstruct entries: [], bytes: 0, budget_bytes: 0, index: %{}

  @type entry :: %{
          required(:tokens) => [integer()],
          required(:len) => non_neg_integer(),
          required(:bin) => binary(),
          required(:bytes) => non_neg_integer(),
          required(:scope) => term(),
          optional(:id) => reference(),
          optional(:blocks) => tuple()
        }

  @type t :: %__MODULE__{
          entries: [entry()],
          bytes: non_neg_integer(),
          budget_bytes: non_neg_integer(),
          index: %{{term(), integer()} => [entry()]}
        }

  @doc "A cache with a budget of `mb` megabytes. `0` disables it."
  @spec new(non_neg_integer()) :: t()
  def new(mb) when is_integer(mb) and mb >= 0 do
    %__MODULE__{budget_bytes: mb * 1024 * 1024}
  end

  @doc "Whether the cache is enabled at all."
  @spec enabled?(t()) :: boolean()
  def enabled?(%__MODULE__{budget_bytes: 0}), do: false
  def enabled?(%__MODULE__{}), do: true

  @doc "Number of resident entries."
  @spec size(t()) :: non_neg_integer()
  def size(%__MODULE__{entries: entries}), do: length(entries)

  @doc """
  Marks `entry` as most-recently-used (moves it to the tail of `entries`).
  Called on a RAM cache hit so hot prefixes are not evicted before cold ones.
  """
  @spec touch(t(), entry()) :: t()
  def touch(%__MODULE__{entries: entries} = cache, entry) do
    case extract_entry(entries, entry, []) do
      {:found, matched, rest} ->
        %{cache | entries: rest ++ [matched]}

      :not_found ->
        cache
    end
  end

  defp extract_entry([], _target, _acc), do: :not_found

  defp extract_entry([h | t], target, acc) do
    if same_entry?(h, target) do
      {:found, h, Enum.reverse(acc, t)}
    else
      extract_entry(t, target, [h | acc])
    end
  end

  defp same_entry?(%{id: id}, %{id: id}) when is_reference(id), do: true
  defp same_entry?(a, b), do: a == b

  @doc """
  Whether an existing entry already covers `cached_pos` tokens of `cached_tokens`
  within `scope`.

  Scope is part of the key, not just the token prefix: an entry is a KV blob, so
  serving one caller's blob to another because their prompts happen to share a
  prefix is a cross-request leak. `nil` is the shared pool — the default, and only
  safe when every caller of the server is in one trust domain.
  """
  @spec covers?(t() | [entry()], [integer()], non_neg_integer(), term()) :: boolean()
  def covers?(cache_or_entries, cached_tokens, cached_pos, scope \\ nil)

  def covers?(%__MODULE__{entries: []}, _cached_tokens, _cached_pos, _scope), do: false

  def covers?(%__MODULE__{} = cache, cached_tokens, cached_pos, scope) do
    candidates = lookup_candidates(cache, cached_tokens, scope)
    covers_candidates?(candidates, cached_tokens, cached_pos, scope)
  end

  def covers?(entries, cached_tokens, cached_pos, scope) when is_list(entries) do
    covers_candidates?(entries, cached_tokens, cached_pos, scope)
  end

  defp covers_candidates?(entries, cached_tokens, cached_pos, scope) do
    eligible =
      Enum.filter(entries, fn entry ->
        entry.scope == scope and entry.len >= cached_pos
      end)

    case eligible do
      [] ->
        false

      [single] ->
        Slots.common_prefix_length(cached_tokens, single.tokens) == cached_pos

      many ->
        prompt_blocks =
          if cached_pos >= @block_size, do: build_blocks(cached_tokens), else: nil

        Enum.any?(many, fn entry ->
          lcp_with_blocks(cached_tokens, prompt_blocks, entry) == cached_pos
        end)
    end
  end

  @doc """
  Offers a slot's about-to-be-destroyed KV to the cache.

  Returns the updated cache and the entries it evicted, so the caller can emit
  telemetry. A no-op when the cache is disabled, the slot's cache is too small to
  be worth a KV-sized copy, an existing entry already covers it, or the blob is
  bigger than the whole budget (degrade to disabled, never OOM).

  When `seq_rm_kind != :full`, any existing same-scope entry that is a strict
  prefix of the new entry is superseded and removed immediately so multi-turn
  conversations do not occupy multiple redundant copies of their own history.

  The checks are ordered cheapest-first on purpose: `state_seq_get_size` alone is
  ~60 µs at `n_ctx=131072`, and `state_seq_get_data` copies the whole blob, so
  neither runs until the free checks have failed to rule the save out.
  """
  @spec save(t(), reference(), non_neg_integer(), map(), atom()) ::
          {t(), saved :: entry() | nil, evicted :: [entry()]}
  def save(cache, ctx_ref, seq_id, slot, seq_rm_kind \\ :part)

  def save(%__MODULE__{budget_bytes: 0} = cache, _ctx_ref, _seq_id, _slot, _seq_rm_kind),
    do: {cache, nil, []}

  def save(%__MODULE__{} = cache, ctx_ref, seq_id, slot, seq_rm_kind) do
    with true <- slot.cached_pos >= @min_tokens,
         false <- covers?(cache, slot.cached_tokens, slot.cached_pos, slot.cache_scope),
         bytes = LlamaCppEx.NIF.state_seq_get_size(ctx_ref, seq_id),
         true <- bytes > 0 and bytes <= cache.budget_bytes,
         {:ok, bin} <- LlamaCppEx.NIF.state_seq_get_data(ctx_ref, seq_id) do
      entry = make_entry(slot.cached_tokens, slot.cached_pos, bin, bytes, slot.cache_scope)
      {cache, superseded} = drop_superseded(cache, entry, seq_rm_kind)
      cache = insert_entry(cache, entry)
      {cache, evicted} = evict_to_budget(cache)
      {cache, entry, superseded ++ evicted}
    else
      {:error, reason} ->
        Logger.warning(
          "LlamaCppEx.Server.PromptCache: state_seq_get_data failed for seq #{seq_id} " <>
            "(#{inspect(reason)}); this slot's KV was not saved to the RAM prompt cache"
        )

        {cache, nil, []}

      _declined ->
        {cache, nil, []}
    end
  end

  @doc """
  Inserts an already-built entry into the cache (superseding redundant shorter
  prefixes when `seq_rm_kind != :full` and evicting LRU entries down to budget).
  """
  @spec put_entry(t(), [integer()], binary(), term(), atom()) :: {t(), entry(), [entry()]}
  def put_entry(%__MODULE__{} = cache, tokens, bin, scope \\ nil, seq_rm_kind \\ :part)
      when is_list(tokens) and is_binary(bin) do
    entry = make_entry(tokens, length(tokens), bin, byte_size(bin), scope)
    {cache, superseded} = drop_superseded(cache, entry, seq_rm_kind)
    cache = insert_entry(cache, entry)
    {cache, evicted} = evict_to_budget(cache)
    {cache, entry, superseded ++ evicted}
  end

  defp make_entry(tokens, len, bin, bytes, scope) do
    %{
      id: make_ref(),
      tokens: tokens,
      len: len,
      bin: bin,
      bytes: bytes,
      scope: scope,
      blocks: build_blocks(tokens)
    }
  end

  # On models that support partial seq_rm, a newly saved entry strictly subsumes
  # any existing same-scope entry whose tokens are a prefix of it. Dropping
  # superseded prefixes prevents a multi-turn conversation from filling the RAM
  # cache with N overlapping copies of itself.
  defp drop_superseded(cache, _entry, :full), do: {cache, []}
  defp drop_superseded(%__MODULE__{entries: []} = cache, _entry, _kind), do: {cache, []}

  defp drop_superseded(%__MODULE__{} = cache, new_entry, _kind) do
    {superseded, kept} =
      Enum.split_with(cache.entries, fn existing ->
        existing.scope == new_entry.scope and existing.len <= new_entry.len and
          lcp_with_blocks(new_entry.tokens, new_entry.blocks, existing) == existing.len
      end)

    case superseded do
      [] ->
        {cache, []}

      dropped ->
        dropped_bytes = Enum.reduce(dropped, 0, &(&1.bytes + &2))
        index = remove_from_index(cache.index, dropped)
        {%{cache | entries: kept, bytes: cache.bytes - dropped_bytes, index: index}, dropped}
    end
  end

  defp insert_entry(%__MODULE__{} = cache, entry) do
    index = add_to_index(cache.index, entry)
    %{cache | entries: cache.entries ++ [entry], bytes: cache.bytes + entry.bytes, index: index}
  end

  @doc """
  LRU eviction down to the budget. Drops entries from the head of `entries`
  (least recently used first) and returns the updated cache and dropped entries.

  The empty-cache clause is defensive: entries larger than the whole budget are
  never stored, so over-budget implies non-empty today.
  """
  @spec evict_to_budget(t()) :: {t(), [entry()]}
  def evict_to_budget(%__MODULE__{} = cache), do: evict_to_budget(cache, [])

  defp evict_to_budget(%__MODULE__{bytes: bytes, budget_bytes: budget} = cache, acc)
       when bytes <= budget do
    case acc do
      [] ->
        {cache, []}

      dropped ->
        evicted = Enum.reverse(dropped)
        {%{cache | index: remove_from_index(cache.index, evicted)}, evicted}
    end
  end

  defp evict_to_budget(%__MODULE__{entries: []} = cache, acc) do
    {%{cache | bytes: 0, index: %{}}, Enum.reverse(acc)}
  end

  defp evict_to_budget(%__MODULE__{entries: [evicted | rest]} = cache, acc) do
    evict_to_budget(%{cache | entries: rest, bytes: cache.bytes - evicted.bytes}, [evicted | acc])
  end

  @doc """
  Best entry for `tokens` within `scope`, or `nil`.

  Returns `{entry, lcp}`. Requires the reusable fraction to clear the f_keep bar
  (restoring is a KV-sized memcpy — not worth it for a sliver) and the unusable
  tail to be trimmable on this model: `seq_rm_kind` `:full` (hybrid GDN) cannot
  trim a partial range, so only an exact-length match is usable there.

  Usability is checked *before* selecting the longest match, so an unusable
  longer entry (e.g. failing f_keep or requiring a partial trim on `:full`)
  never shadows a usable shorter entry. Ties in `lcp` prefer the smaller blob
  for faster restore.

  `lcp` is capped at `n_tokens - 1`: the last prompt token must still be decoded
  to produce logits for the first sampled token.
  """
  @spec best_candidate(t(), [integer()], term(), atom(), non_neg_integer() | nil) ::
          {entry(), non_neg_integer()} | nil
  def best_candidate(cache, tokens, scope, seq_rm_kind, n_tokens \\ nil)

  def best_candidate(%__MODULE__{entries: []}, _tokens, _scope, _seq_rm_kind, _n_tokens), do: nil
  def best_candidate(%__MODULE__{}, [], _scope, _seq_rm_kind, _n_tokens), do: nil

  def best_candidate(%__MODULE__{} = cache, tokens, scope, seq_rm_kind, n_tokens) do
    prompt_len = n_tokens || length(tokens)
    max_reuse = prompt_len - 1

    if max_reuse <= 0 do
      nil
    else
      candidates =
        cache
        |> lookup_candidates(tokens, scope)
        |> Enum.filter(&(&1.scope == scope))

      case candidates do
        [] -> nil
        list -> pick_candidate(list, tokens, max_reuse, seq_rm_kind)
      end
    end
  end

  defp pick_candidate(candidates, tokens, max_reuse, seq_rm_kind) do
    prompt_blocks = maybe_build_prompt_blocks(candidates, tokens, max_reuse)

    Enum.reduce(candidates, nil, fn entry, best ->
      lcp = min(lcp_with_blocks(tokens, prompt_blocks, entry), max_reuse)
      choose_better_candidate(best, entry, lcp, seq_rm_kind)
    end)
  end

  defp maybe_build_prompt_blocks([_single], _tokens, _max_reuse), do: nil

  defp maybe_build_prompt_blocks(_many, tokens, max_reuse) when max_reuse >= @block_size,
    do: build_blocks(tokens)

  defp maybe_build_prompt_blocks(_many, _tokens, _max_reuse), do: nil

  defp choose_better_candidate(best, entry, lcp, seq_rm_kind) do
    if candidate_usable?(entry, lcp, seq_rm_kind) and beats_best?(best, entry, lcp) do
      {entry, lcp}
    else
      best
    end
  end

  defp candidate_usable?(entry, lcp, seq_rm_kind) do
    lcp > 0 and lcp / entry.len >= @min_keep and (lcp == entry.len or seq_rm_kind != :full)
  end

  defp beats_best?(nil, _entry, _lcp), do: true
  defp beats_best?({_best_entry, best_lcp}, _entry, lcp) when lcp > best_lcp, do: true

  defp beats_best?({best_entry, best_lcp}, entry, lcp)
       when lcp == best_lcp and entry.bytes < best_entry.bytes,
       do: true

  defp beats_best?(_best, _entry, _lcp), do: false

  @doc """
  Restores `entry` into an (empty) `seq_id` and trims the unusable tail.

  Returns `{:ok, reusable_prefix_len}`, or `{:error, reason}` after clearing the
  sequence — a partial restore would otherwise leave garbage KV behind, which the
  next decode reads as real positions.
  """
  @spec restore(reference(), non_neg_integer(), entry(), non_neg_integer()) ::
          {:ok, non_neg_integer()} | {:error, term()}
  def restore(ctx_ref, seq_id, entry, lcp) do
    case LlamaCppEx.NIF.state_seq_set_data(ctx_ref, entry.bin, seq_id) do
      {:ok, _bytes} -> trim_restored_tail(ctx_ref, seq_id, entry, lcp)
      {:error, reason} -> clear_and_fail(ctx_ref, seq_id, reason)
    end
  end

  defp trim_restored_tail(_ctx_ref, _seq_id, entry, lcp) when lcp >= entry.len, do: {:ok, lcp}

  defp trim_restored_tail(ctx_ref, seq_id, _entry, lcp) do
    if LlamaCppEx.NIF.memory_seq_rm(ctx_ref, seq_id, lcp, -1) do
      {:ok, lcp}
    else
      clear_and_fail(ctx_ref, seq_id, :seq_rm_refused)
    end
  end

  defp clear_and_fail(ctx_ref, seq_id, reason) do
    _ = LlamaCppEx.NIF.memory_seq_rm(ctx_ref, seq_id, 0, -1)
    {:error, reason}
  end

  # --- Bucket index + chunk-hashed prefix matching ---

  # When `index` is populated (all caches built via `save/5` / `put_entry/5`),
  # look up only entries sharing `{scope, first_token}` in O(1). When `index` is
  # empty on a non-empty cache (e.g. a hand-constructed `%PromptCache{}` struct
  # in unit tests), fall back cleanly to scanning `entries`.
  defp lookup_candidates(%__MODULE__{index: index}, [first | _], scope)
       when map_size(index) > 0 do
    case Map.get(index, {scope, first}) do
      nil -> []
      bucket -> bucket
    end
  end

  defp lookup_candidates(%__MODULE__{entries: entries}, _tokens, _scope), do: entries

  defp add_to_index(index, %{tokens: [first | _], scope: scope} = entry) do
    key = {scope, first}
    Map.update(index, key, [entry], &[entry | &1])
  end

  defp add_to_index(index, _entry), do: index

  defp remove_from_index(index, _dropped) when map_size(index) == 0, do: index

  defp remove_from_index(index, dropped) do
    Enum.reduce(dropped, index, &delete_entry_from_index/2)
  end

  defp delete_entry_from_index(%{tokens: [first | _], scope: scope} = entry, acc) do
    key = {scope, first}

    case Map.get(acc, key) do
      nil -> acc
      bucket -> put_or_delete_bucket(acc, key, Enum.reject(bucket, &same_entry?(&1, entry)))
    end
  end

  defp delete_entry_from_index(_entry, acc), do: acc

  defp put_or_delete_bucket(acc, key, []), do: Map.delete(acc, key)
  defp put_or_delete_bucket(acc, key, rest), do: Map.put(acc, key, rest)

  # Builds a tuple of `{hash64, tail_ptr}` for each full `@block_size`-token
  # block, plus a trailing `{:tail, tail_ptr}` entry pointing at the remainder
  # after the last full block. `tail_ptr` is a direct reference into `tokens`
  # (zero token copying).
  defp build_blocks(tokens) do
    tokens
    |> chunk_blocks([])
    |> Enum.reverse()
    |> List.to_tuple()
  end

  defp chunk_blocks(tokens, acc) do
    case take_block(tokens, @block_size, []) do
      {:full, block, rest} ->
        h1 = :erlang.phash2(block, @hash_range)
        h2 = :erlang.phash2({0x9E3779B9, block}, @hash_range)
        chunk_blocks(rest, [{{h1, h2}, tokens} | acc])

      :short ->
        [{:tail, tokens} | acc]
    end
  end

  defp take_block(rest, 0, acc), do: {:full, acc, rest}
  defp take_block([], _n, _acc), do: :short
  defp take_block([h | t], n, acc), do: take_block(t, n - 1, [h | acc])

  # Uses block-hash skipping when both prompt and entry carry `:blocks`, falling
  # back to plain `Slots.common_prefix_length/2` otherwise.
  defp lcp_with_blocks(_tokens, prompt_blocks, %{blocks: entry_blocks})
       when is_tuple(prompt_blocks) and is_tuple(entry_blocks) do
    skip_matching_blocks(
      prompt_blocks,
      entry_blocks,
      0,
      min(tuple_size(prompt_blocks), tuple_size(entry_blocks))
    )
  end

  defp lcp_with_blocks(tokens, _prompt_blocks, entry) do
    Slots.common_prefix_length(tokens, entry.tokens)
  end

  defp skip_matching_blocks(pb, eb, idx, limit) when idx < limit do
    case {elem(pb, idx), elem(eb, idx)} do
      {{hash, _tail_a}, {hash, _tail_b}} when is_tuple(hash) ->
        skip_matching_blocks(pb, eb, idx + 1, limit)

      {{_, tail_a}, {_, tail_b}} ->
        idx * @block_size + Slots.common_prefix_length(tail_a, tail_b)
    end
  end

  defp skip_matching_blocks(_pb, _eb, idx, _limit), do: idx * @block_size
end
