defmodule LlamaCppEx.Server.Strategy.Batch do
  @moduledoc """
  Shared batch-assembly helpers used by the batching strategies.

  The strategies (`DecodeMaximal`, `PrefillPriority`, `Balanced`) only differ in
  the order and budget split between decode and prefill — the per-slot assembly
  of decode tokens and prefill chunks is identical, so it lives here.

  Sampling, detokenization, and stream delivery all happen after the forward
  pass (fused into the `batch_eval_sample` NIF and the server's post-tick
  result handling) — these helpers only assemble batch entries and update
  slot bookkeeping.

  ## Performance notes

  These helpers run on every tick of the server loop, once per active slot, and
  the prefill helper runs once per token of every prompt. To keep the loop linear
  in the number of entries:

    * A running `n_entries` count is threaded through the accumulators instead of
      calling `length/1` on the growing `entries` list. Entries are prepended and
      reversed once by the caller, so a freshly appended entry's final batch index
      is exactly the current `n_entries`.
    * Prompt length comes from the cached `slot.n_prompt_tokens` rather than
      `length(slot.prompt_tokens)`.
    * Prefill chunks are consumed sequentially from `slot.prefill_remaining`
      (a zero-copy tail pointer into `slot.prompt_tokens`), avoiding any
      `List.to_tuple/1` copy on the Server process.

  All helpers take and return the 4-tuple `{entries, n_entries, slots, budget}`.
  """

  @doc """
  Adds one decode token for each generating slot (lowest seq_id first) until the
  budget is exhausted.

  `generated_token_ids` is updated here — at feed time — so it tracks exactly
  the tokens present in the slot's KV cache (the prefix-cache bookkeeping
  depends on that invariant; a sampled-but-never-fed final token must not
  appear in `cached_tokens`).
  """
  def add_decode_tokens(slots, entries, n_entries, budget) do
    generating_slots =
      slots
      |> Enum.filter(fn {_id, slot} ->
        slot.state == :generating and slot.pending_token != nil
      end)
      |> Enum.sort_by(&elem(&1, 0))

    Enum.reduce(generating_slots, {entries, n_entries, slots, budget}, fn
      {_seq_id, _slot}, {entries, n_entries, slots, budget} when budget <= 0 ->
        {entries, n_entries, slots, budget}

      {seq_id, _slot}, {entries, n_entries, slots, budget} ->
        slot = slots[seq_id]
        token = slot.pending_token

        slot = %{
          slot
          | batch_idx: n_entries,
            generated_token_ids: [token | slot.generated_token_ids]
        }

        entry = {token, slot.pos, seq_id, true}
        slots = Map.put(slots, seq_id, slot)

        {[entry | entries], n_entries + 1, slots, budget - 1}
    end)
  end

  @doc """
  Fills the remaining budget with prefill chunks for each prefilling slot
  (lowest seq_id first). Only the last token of a slot's final chunk requests
  logits.
  """
  def add_prefill_chunks(slots, entries, n_entries, budget, chunk_size) do
    prefilling_slots =
      slots
      |> Enum.filter(fn {_id, slot} -> slot.state == :prefilling end)
      |> Enum.sort_by(&elem(&1, 0))

    Enum.reduce(prefilling_slots, {entries, n_entries, slots, budget}, fn
      {_seq_id, _slot}, {entries, n_entries, slots, budget} when budget <= 0 ->
        {entries, n_entries, slots, budget}

      {seq_id, _slot}, {entries, n_entries, slots, budget} ->
        slot = slots[seq_id]
        remaining = slot.n_prompt_tokens - slot.prefill_pos
        chunk_len = min(budget, min(chunk_size, remaining))
        is_last_chunk = slot.prefill_pos + chunk_len >= slot.n_prompt_tokens

        # Consume `chunk_len` tokens sequentially from `slot.prefill_remaining`
        # in O(chunk_len) with zero tuple/range allocations.
        {rest_tokens, entries, n_entries, last_batch_idx} =
          take_prefill_chunk(
            slot.prefill_remaining,
            chunk_len,
            slot.prefill_pos,
            seq_id,
            is_last_chunk,
            entries,
            n_entries,
            -1
          )

        batch_idx = if is_last_chunk, do: last_batch_idx, else: -1

        slot = %{
          slot
          | batch_idx: batch_idx,
            prefill_pos: slot.prefill_pos + chunk_len,
            prefill_remaining: rest_tokens
        }

        slots = Map.put(slots, seq_id, slot)
        {entries, n_entries, slots, budget - chunk_len}
    end)
  end

  defp take_prefill_chunk(rem, 0, _pos, _seq_id, _is_last, entries, n_entries, last_idx),
    do: {rem, entries, n_entries, last_idx}

  defp take_prefill_chunk(
         [token | rest],
         1,
         pos,
         seq_id,
         is_last_chunk,
         entries,
         n_entries,
         _last_idx
       ) do
    entry = {token, pos, seq_id, is_last_chunk}
    {rest, [entry | entries], n_entries + 1, n_entries}
  end

  defp take_prefill_chunk(
         [token | rest],
         left,
         pos,
         seq_id,
         is_last_chunk,
         entries,
         n_entries,
         _last_idx
       ) do
    entry = {token, pos, seq_id, false}

    take_prefill_chunk(
      rest,
      left - 1,
      pos + 1,
      seq_id,
      is_last_chunk,
      [entry | entries],
      n_entries + 1,
      n_entries
    )
  end
end
