defmodule LlamaCppEx.ModelManager.EmbedWorker do
  @moduledoc false
  # Serializes access to a reusable `LlamaCppEx.Embedding` context for a single
  # resident embedding model managed by `LlamaCppEx.ModelManager`.
  #
  # Because a `llama_context` is single-threaded, concurrent callers of
  # `ModelManager.embed/3` and `ModelManager.embed_batch/3` route through this
  # lightweight GenServer so they reuse the same GPU/CPU embedding buffers
  # across calls instead of reallocating a context per request.

  use GenServer

  alias LlamaCppEx.{Context, Embedding, Model, Options}

  def start_link(%Model{} = model, opts \\ []) do
    GenServer.start_link(__MODULE__, {model, opts})
  end

  def embed(pid, text, opts \\ []) when is_pid(pid) and is_binary(text) do
    timeout = Options.timeout(opts, :blocking)
    GenServer.call(pid, {:embed, text, opts}, timeout)
  end

  def embed_batch(pid, texts, opts \\ []) when is_pid(pid) and is_list(texts) do
    timeout = Options.timeout(opts, :blocking)
    GenServer.call(pid, {:embed_batch, texts, opts}, timeout)
  end

  @impl true
  def init({%Model{} = model, load_opts}) do
    base_opts =
      Keyword.take(
        load_opts,
        [:n_ctx, :pooling_type, :max_batch_sequences] ++ Context.tuning_option_keys()
      )

    {:ok, %{model: model, base_opts: base_opts, ctx: nil, ctx_key: nil}}
  end

  @impl true
  def handle_call({:embed, text, opts}, _from, state) do
    case ensure_context(state, opts) do
      {:ok, ctx, state} ->
        case Embedding.embed(ctx, text, opts) do
          {:ok, _} = ok ->
            {:reply, ok, state}

          {:error, _} ->
            # Input may exceed cached context's n_ctx; fall back to one-shot.
            {:reply, Embedding.embed(state.model, text, opts), state}
        end

      {:error, reason} ->
        {:reply, {:error, reason}, state}
    end
  end

  def handle_call({:embed_batch, texts, opts}, _from, state) do
    pooling_type =
      Keyword.get(opts, :pooling_type, Keyword.get(state.base_opts, :pooling_type, :unspecified))

    if pooling_type == :none do
      {:reply, Embedding.embed_batch(state.model, texts, opts), state}
    else
      case ensure_context(state, opts) do
        {:ok, ctx, state} ->
          case Embedding.embed_batch(ctx, texts, opts) do
            {:ok, _} = ok ->
              {:reply, ok, state}

            {:error, _} ->
              # Input may exceed cached context's n_ctx; fall back to one-shot.
              {:reply, Embedding.embed_batch(state.model, texts, opts), state}
          end

        {:error, reason} ->
          {:reply, {:error, reason}, state}
      end
    end
  end

  defp ensure_context(state, call_opts) do
    merged = Keyword.merge(state.base_opts, call_opts)
    n_ctx = Keyword.get(merged, :n_ctx, 2048)
    pooling_type = Keyword.get(merged, :pooling_type, :unspecified)
    max_seqs = Keyword.get(merged, :max_batch_sequences, 64)
    key = {n_ctx, pooling_type, max_seqs}

    if state.ctx != nil and state.ctx_key == key do
      {:ok, state.ctx, state}
    else
      case Embedding.create_context(state.model, merged) do
        {:ok, ctx} ->
          {:ok, ctx, %{state | ctx: ctx, ctx_key: key}}

        {:error, reason} ->
          {:error, reason}
      end
    end
  end
end
