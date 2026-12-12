defmodule LlamaCppEx.Embedding do
  @moduledoc "Generate embeddings from text using an embedding model."

  alias LlamaCppEx.{Context, Model, Tokenizer}

  @type t :: [float()]

  # Default cap on sequences packed into a single decode batch, bounding the
  # context's n_seq_max and KV-cache fan-out.
  @default_max_batch_sequences 64

  @doc """
  Creates a reusable embedding context for `model`.

  Pass the returned `%LlamaCppEx.Context{}` to `embed/3` or `embed_batch/3`
  across repeated calls to avoid re-allocating GPU/CPU buffers and KV/compute
  scratchpad memory on every request.

  ## Options

    * `:n_ctx` - Token budget per batch. Defaults to `2048`. Rounded up to a
      multiple of `:n_seq_max` so pooled graphs satisfy llama.cpp's batch
      alignment invariant.
    * `:n_seq_max` / `:max_batch_sequences` - Max texts packed into a single
      batch decode. Defaults to `64`.
    * `:pooling_type` - Pooling type (`:unspecified`, `:none`, `:mean`, `:cls`,
      `:last`, `:rank`). Defaults to `:unspecified`.
    * Any `LlamaCppEx.Context.tuning_option_keys/0` option.

  """
  @spec create_context(Model.t(), keyword()) :: {:ok, Context.t()} | {:error, String.t()}
  def create_context(%Model{} = model, opts \\ []) do
    n_ctx_req = Keyword.get(opts, :n_ctx, 2048)
    pooling_type = Keyword.get(opts, :pooling_type, :unspecified)

    n_seq_max =
      opts
      |> Keyword.get(
        :n_seq_max,
        Keyword.get(opts, :max_batch_sequences, @default_max_batch_sequences)
      )
      |> max(1)

    n_ctx = div(n_ctx_req + n_seq_max - 1, n_seq_max) * n_seq_max
    tuning_opts = Keyword.take(opts, Context.tuning_option_keys())

    Context.create(
      model,
      [
        n_ctx: n_ctx,
        n_batch: n_ctx,
        embeddings: true,
        pooling_type: pooling_type,
        n_seq_max: n_seq_max
      ] ++ tuning_opts
    )
  end

  @doc """
  Computes an embedding for a single text.

  Accepts either a `%LlamaCppEx.Model{}` (creates a one-shot context) or a
  reusable `%LlamaCppEx.Context{}` created via `create_context/2`.

  ## Options

    * `:n_ctx` - Context size (model path only). Defaults to `2048`.
    * `:pooling_type` - Pooling type (model path only). Defaults to `:unspecified`.
      Values: `:unspecified`, `:none`, `:mean`, `:cls`, `:last`.
    * `:normalize` - Normalization mode. `2` = L2 (default), `0` = max-abs, `-1` = none.
    * `:format` - `:list` (default) returns a list of floats; `:binary`
      returns the raw native-endian f32 binary as produced by the NIF —
      zero-copy and directly loadable via `Nx.from_binary(bin, :f32)`.

  """
  @spec embed(Model.t() | Context.t(), String.t(), keyword()) ::
          {:ok, t() | binary()} | {:error, String.t()}
  def embed(model_or_ctx, text, opts \\ [])

  def embed(%Context{} = ctx, text, opts) when is_binary(text) do
    normalize = Keyword.get(opts, :normalize, 2)
    format = Keyword.get(opts, :format, :list)

    with {:ok, tokens} <- Tokenizer.encode(ctx.model, text),
         :ok <- embed_decode(ctx, tokens, 0) do
      get_embeddings(ctx, 0, normalize, format)
    end
  end

  def embed(%Model{} = model, text, opts) when is_binary(text) do
    n_ctx = Keyword.get(opts, :n_ctx, 2048)
    pooling_type = Keyword.get(opts, :pooling_type, :unspecified)
    normalize = Keyword.get(opts, :normalize, 2)
    format = Keyword.get(opts, :format, :list)

    with {:ok, tokens} <- Tokenizer.encode(model, text) do
      ctx_size = max(n_ctx, length(tokens) + 8)

      with {:ok, ctx} <-
             Context.create(model,
               n_ctx: ctx_size,
               embeddings: true,
               pooling_type: pooling_type
             ),
           :ok <- embed_decode(ctx, tokens, 0) do
        get_embeddings(ctx, 0, normalize, format)
      end
    end
  end

  @doc """
  Computes embeddings for multiple texts.

  Accepts either a `%LlamaCppEx.Model{}` (allocates one batched context for the
  call) or a reusable `%LlamaCppEx.Context{}` from `create_context/2` (avoids
  context allocation across repeated batches).

  Packs multiple texts into a single context as distinct sequences and decodes
  them in batches. Accepts the same options as `embed/3`, plus:

    * `:max_batch_sequences` - Max texts per decode batch. Defaults to `64`.

  Pooled embeddings only. When `:pooling_type` is `:none` (no per-sequence pooled
  vector exists), falls back to one decode per text.
  """
  @spec embed_batch(Model.t() | Context.t(), [String.t()], keyword()) ::
          {:ok, [t() | binary()]} | {:error, String.t()}
  def embed_batch(model_or_ctx, texts, opts \\ [])

  def embed_batch(_model_or_ctx, [], _opts), do: {:ok, []}

  def embed_batch(%Context{} = ctx, texts, opts) when is_list(texts) do
    pooling_type = Keyword.get(opts, :pooling_type, :unspecified)

    if pooling_type == :none do
      map_while_ok(texts, &embed(ctx, &1, opts))
    else
      embed_batch_with_context(ctx, texts, opts)
    end
  end

  def embed_batch(%Model{} = model, texts, opts) when is_list(texts) do
    pooling_type = Keyword.get(opts, :pooling_type, :unspecified)

    if pooling_type == :none do
      embed_batch_sequential(model, texts, opts)
    else
      embed_batch_pooled(model, texts, opts)
    end
  end

  # --- Batched (single context, multiple sequences) ---

  defp embed_batch_with_context(%Context{} = ctx, texts, opts) do
    normalize = Keyword.get(opts, :normalize, 2)
    format = Keyword.get(opts, :format, :list)
    budget = Context.n_ctx(ctx)

    max_seqs =
      min(Keyword.get(opts, :max_batch_sequences, Context.n_seq_max(ctx)), Context.n_seq_max(ctx))

    with {:ok, tokenized} <- tokenize_texts(ctx.model, texts) do
      longest = tokenized |> Enum.map(&length/1) |> Enum.max()

      if longest > budget do
        {:error, "input has #{longest} tokens, exceeding embedding context n_ctx=#{budget}"}
      else
        groups = group_by_budget(tokenized, budget, max_seqs)
        decode_groups(ctx, groups, normalize, format)
      end
    end
  end

  defp embed_batch_pooled(model, texts, opts) do
    n_ctx = Keyword.get(opts, :n_ctx, 2048)
    pooling_type = Keyword.get(opts, :pooling_type, :unspecified)
    normalize = Keyword.get(opts, :normalize, 2)
    format = Keyword.get(opts, :format, :list)
    max_seqs = Keyword.get(opts, :max_batch_sequences, @default_max_batch_sequences)

    # texts is non-empty here (embed_batch handles the [] case), so tokenized
    # and groups are non-empty and Enum.max/1 is safe.
    with {:ok, tokenized} <- tokenize_texts(model, texts) do
      longest = tokenized |> Enum.map(&length/1) |> Enum.max()
      budget = max(n_ctx, longest + 8)
      groups = group_by_budget(tokenized, budget, max_seqs)
      n_seq_max = groups |> Enum.map(&length/1) |> Enum.max() |> max(1)

      # llama_context reserves its prompt graph for n_ubatch tokens rounded up to
      # a multiple of n_seq_max but keeps n_outputs at n_ubatch; mean pooling
      # multiplies the two and GGML_ASSERTs — aborting the VM — when they differ
      # (any model: Qwen3-Embedding with pooling_type: :mean and 5 texts). A
      # context that is already a multiple of n_seq_max leaves nothing to round.
      # n_batch follows n_ctx (llama clamps it to n_ctx for causal models) and
      # the NIF sets n_ubatch = n_batch for embedding contexts.
      n_ctx = div(budget + n_seq_max - 1, n_seq_max) * n_seq_max

      with {:ok, ctx} <-
             Context.create(model,
               n_ctx: n_ctx,
               n_batch: n_ctx,
               embeddings: true,
               pooling_type: pooling_type,
               n_seq_max: n_seq_max
             ) do
        decode_groups(ctx, groups, normalize, format)
      end
    end
  end

  # Parallelize tokenization across BEAM schedulers for multi-text batches;
  # the underlying model vocab is read-only and thread-safe.
  defp tokenize_texts(model, texts) do
    if length(texts) >= 4 do
      texts
      |> Task.async_stream(&Tokenizer.encode(model, &1),
        ordered: true,
        max_concurrency: System.schedulers_online()
      )
      |> Enum.reduce_while({:ok, []}, fn
        {:ok, {:ok, tokens}}, {:ok, acc} -> {:cont, {:ok, [tokens | acc]}}
        {:ok, {:error, _} = err}, _acc -> {:halt, err}
        {:exit, reason}, _acc -> {:halt, {:error, "tokenization failed: #{inspect(reason)}"}}
      end)
      |> case do
        {:ok, acc} -> {:ok, Enum.reverse(acc)}
        {:error, _} = err -> err
      end
    else
      map_while_ok(texts, &Tokenizer.encode(model, &1))
    end
  end

  # Greedy bin-packing: each group's total tokens stays within `budget` and its
  # size within `max_seqs`. A single text longer than the budget gets its own
  # group (the context is sized to fit the longest text).
  defp group_by_budget(tokenized, budget, max_seqs) do
    {groups, current, _count, _sum} =
      Enum.reduce(tokenized, {[], [], 0, 0}, fn tokens, {groups, current, count, sum} ->
        len = length(tokens)
        new_sum = sum + len

        cond do
          count == 0 ->
            {groups, [tokens], 1, len}

          count >= max_seqs or new_sum > budget ->
            {[Enum.reverse(current) | groups], [tokens], 1, len}

          true ->
            {groups, [tokens | current], count + 1, new_sum}
        end
      end)

    groups = if current == [], do: groups, else: [Enum.reverse(current) | groups]
    Enum.reverse(groups)
  end

  # Decodes each group in one batch and extracts per-sequence embeddings,
  # preserving the original text order.
  defp decode_groups(ctx, groups, normalize, format) do
    with {:ok, nested} <- map_while_ok(groups, &decode_group(ctx, &1, normalize, format)) do
      {:ok, Enum.concat(nested)}
    end
  end

  defp decode_group(ctx, group, normalize, format) do
    sequences = Enum.with_index(group, fn tokens, i -> {i, tokens} end)

    with :ok <- embed_batch_decode(ctx, sequences) do
      map_while_ok(0..(length(group) - 1)//1, &get_embeddings(ctx, &1, normalize, format))
    end
  end

  # --- Sequential fallback (one context per text) ---

  defp embed_batch_sequential(model, texts, opts) do
    map_while_ok(texts, &embed(model, &1, opts))
  end

  # Maps `fun` (returning {:ok, value} | {:error, _}) over `enum`, preserving
  # order and short-circuiting on the first error.
  defp map_while_ok(enum, fun) do
    enum
    |> Enum.reduce_while({:ok, []}, fn item, {:ok, acc} ->
      case fun.(item) do
        {:ok, value} -> {:cont, {:ok, [value | acc]}}
        {:error, _} = err -> {:halt, err}
      end
    end)
    |> then(fn
      {:ok, acc} -> {:ok, Enum.reverse(acc)}
      {:error, _} = err -> err
    end)
  end

  # --- NIF wrappers ---

  defp embed_decode(%Context{ref: ref}, tokens, seq_id),
    do: LlamaCppEx.NIF.embed_decode(ref, tokens, seq_id)

  defp embed_batch_decode(%Context{ref: ref}, sequences),
    do: LlamaCppEx.NIF.embed_batch_decode(ref, sequences)

  # The NIF returns a raw native-endian f32 binary; decode to a float list
  # unless the caller asked for the binary itself (Nx interop).
  defp get_embeddings(%Context{ref: ref}, seq_id, normalize, format) do
    with {:ok, bin} <- LlamaCppEx.NIF.get_embeddings(ref, seq_id, normalize) do
      case format do
        :binary -> {:ok, bin}
        :list -> {:ok, for(<<f::float-32-native <- bin>>, do: f)}
      end
    end
  end
end
