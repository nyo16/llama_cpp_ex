defmodule LlamaCppEx.Server.Slots do
  @moduledoc false
  # Slot selection and prefix matching for `LlamaCppEx.Server`.
  #
  # Every function here is state-free: they take slot maps, token lists or the
  # session map, never the server's state struct. That is what makes them safe
  # to unit-test directly, and it is why the RAM prompt-cache helpers stayed in
  # `LlamaCppEx.Server` — those take and return the state struct and emit the
  # server's telemetry, so moving them would relocate code without decoupling
  # anything.
  #
  # `idle_slots` is always a list of `{seq_id, slot}` tuples.

  @doc """
  Length of the longest common prefix of two token lists.
  """
  def common_prefix_length(a, b), do: common_prefix_length(a, b, 0)

  defp common_prefix_length([x | a], [x | b], n), do: common_prefix_length(a, b, n + 1)
  defp common_prefix_length(_, _, n), do: n

  # Walks `tokens` against `list` in step. `{:cont, n, rest}` means `list` was
  # consumed with every element matching, so the caller may continue matching
  # `rest` against whatever logically follows `list` — this is what lets
  # donor_prefix_match/2 treat two lists as one without concatenating them.
  # Clause order matters: the match clause first, then list-exhausted, then any
  # mismatch (which includes `tokens` running out).
  defp walk_prefix([x | a], [x | b], n), do: walk_prefix(a, b, n + 1)
  defp walk_prefix(a, [], n), do: {:cont, n, a}
  defp walk_prefix(_, _, n), do: {:halt, n}

  @doc """
  Session affinity: the slot that served this session last, if it is idle.

  Overrides the similarity rule — the session's cache lives there. Takes the
  server's `sessions` map (key => seq_id) rather than the whole state.

  The key is opaque here. `LlamaCppEx.Server` supplies `{cache_scope, session}`
  rather than the bare session id, because affinity that routed on the session
  alone let a guessed id steal another scope's slot and evict its cache.
  """
  def session_slot_if_idle(_sessions, nil, _idle_slots), do: nil

  def session_slot_if_idle(sessions, session, idle_slots) do
    with seq_id when seq_id != nil <- Map.get(sessions, session),
         true <- Enum.any?(idle_slots, fn {id, _} -> id == seq_id end) do
      seq_id
    else
      _ -> nil
    end
  end

  @doc """
  llama-server's slot-pick rule (server-context.cpp).

  Reuses the slot with the best cached-prefix similarity only when it clears a
  threshold (LCP/prompt_len > 0.1); otherwise takes the least-recently-used idle
  slot, so a tiny unrelated request doesn't evict a valuable long cache.

  Returns `{seq_id, lcp}` — the caller needs the match length too, and used to
  recompute it against the chosen slot (~69 µs wasted per request at a 32k
  prompt). `nil` when there are no idle slots.

  ## Options

    * `:prompt_len` - Precomputed `length(tokens)` to avoid recounting.
    * `:scope` - When provided via `{:scope, term}`, only idle slots with the
      same `:cache_scope` are considered for prefix reuse (preventing one tenant
      from picking and evicting another tenant's hot cache); LRU fallback still
      considers all idle slots.
    * `:seq_rm_kind` - When `:full` (hybrid GDN models), partial trims cannot be
      reused, so only exact-prefix slots (`lcp == slot.cached_pos`) qualify for
      similarity reuse.
  """
  def pick_cached_slot(idle_slots, tokens, opts \\ [])

  def pick_cached_slot([], _tokens, _opts), do: nil

  # No prompt means no prefix to match, and `lcp / prompt_len` below would be a
  # division by zero. Reachable only through direct use of this module —
  # `LlamaCppEx.Server` rejects an empty prompt at its call boundary — but the
  # guard belongs with the arithmetic, not with one of its callers.
  def pick_cached_slot(idle_slots, [], _opts), do: {pick_lru_slot(idle_slots), 0}

  def pick_cached_slot(idle_slots, tokens, opts) do
    prompt_len = Keyword.get_lazy(opts, :prompt_len, fn -> length(tokens) end)
    filter_scope? = Keyword.has_key?(opts, :scope)
    scope = Keyword.get(opts, :scope)
    seq_rm_kind = Keyword.get(opts, :seq_rm_kind, :part)

    candidates =
      if filter_scope? do
        Enum.filter(idle_slots, fn {_id, slot} -> slot.cache_scope == scope end)
      else
        idle_slots
      end

    case best_similarity_slot(candidates, tokens, prompt_len, seq_rm_kind) do
      {best_id, best_lcp} when best_lcp / prompt_len > 0.1 ->
        {best_id, best_lcp}

      _ ->
        {pick_lru_slot(idle_slots), 0}
    end
  end

  defp best_similarity_slot([], _tokens, _prompt_len, _seq_rm_kind), do: nil

  defp best_similarity_slot(candidates, tokens, prompt_len, seq_rm_kind) do
    max_reuse = prompt_len - 1

    Enum.reduce(candidates, nil, fn {id, slot}, best ->
      lcp = common_prefix_length(tokens, slot.cached_tokens)

      usable? =
        if seq_rm_kind == :full do
          capped = min(lcp, max_reuse)
          capped > 0 and capped == slot.cached_pos
        else
          lcp > 0
        end

      cond do
        not usable? -> best
        best == nil or lcp > elem(best, 1) -> {id, lcp}
        true -> best
      end
    end)
  end

  @doc """
  The least-recently-used idle slot, or `nil` when there are none.
  """
  def pick_lru_slot([]), do: nil

  def pick_lru_slot(idle_slots) do
    {seq_id, _} = Enum.min_by(idle_slots, fn {_id, slot} -> slot.t_last_used end)
    seq_id
  end

  @doc """
  How many leading tokens of `tokens` this slot already has in its KV cache.

  Only tokens actually fed to the model count, which is why each slot state is
  bounded differently.
  """
  def donor_prefix_match(%{state: :idle} = slot, tokens) do
    common_prefix_length(tokens, slot.cached_tokens)
  end

  def donor_prefix_match(%{state: :prefilling} = slot, tokens) do
    # Only positions 0..prefill_pos-1 are in the KV so far.
    min(common_prefix_length(tokens, slot.prompt_tokens), slot.prefill_pos)
  end

  def donor_prefix_match(%{state: :generating} = slot, tokens) do
    # The fed history is `prompt_tokens ++ Enum.reverse(generated_token_ids)`.
    # Materialising it copied the whole prompt for every candidate slot on every
    # request — 85.4 µs and ~460 KB of garbage per candidate at a 32k prompt,
    # inside the process that runs every forward pass, so ~600 µs/request at
    # n_parallel: 8. Walk the two lists in sequence instead, and only reverse the
    # generated tail when the entire prompt matched: a candidate that diverges
    # anywhere in the prompt (the common case) never touches it.
    lcp =
      case walk_prefix(tokens, slot.prompt_tokens, 0) do
        {:cont, n, rest} ->
          elem(walk_prefix(rest, Enum.reverse(slot.generated_token_ids), n), 1)

        {:halt, n} ->
          n
      end

    min(lcp, slot.pos)
  end
end
