defmodule LlamaCppEx.Context do
  @moduledoc """
  Inference context with KV cache.

  ## Option ownership

  This module is the single source of truth for the options `create/2` accepts.
  Callers that forward user options into a context (`LlamaCppEx`,
  `LlamaCppEx.Server`, `LlamaCppEx.MTP`) must select them with
  `tuning_option_keys/0` rather than keeping their own copy of the list — three
  hand-maintained copies had already drifted, silently dropping `:n_threads`,
  `:n_threads_batch` and `:n_ubatch` on `LlamaCppEx.Server`.

  The keys are split by kind:

    * `tuning_option_keys/0` — performance knobs that are safe to forward from
      any caller. They never change what the context *is*.
    * `structural_option_keys/0` — options that decide the context's purpose or
      size (`:embeddings`, `:pooling_type`, `:ctx_type`, `:n_ctx`, ...). Each
      caller sets these explicitly; forwarding them blindly would let, say,
      `embeddings: true` turn a generation server into an embedding context.

  Callers pass their own values as `[n_ctx: computed] ++ forwarded_opts`, which
  wins because `Keyword.get/3` returns the first match.
  """

  @enforce_keys [:ref, :model]
  defstruct [:ref, :model, :ctx_other]

  @type t :: %__MODULE__{
          ref: reference(),
          model: LlamaCppEx.Model.t(),
          ctx_other: t() | nil
        }

  @tuning_option_keys [
    :n_threads,
    :n_threads_batch,
    :n_batch,
    :n_ubatch,
    :type_k,
    :type_v,
    :flash_attn,
    :offload_kqv,
    :op_offload,
    :rope_scaling_type,
    :rope_freq_base,
    :rope_freq_scale,
    :yarn_ext_factor,
    :yarn_attn_factor,
    :yarn_beta_fast,
    :yarn_beta_slow,
    :yarn_orig_ctx,
    :attention_type,
    :no_perf,
    :swa_full,
    :moe_cache_size,
    :moe_cache_cpu_share
  ]

  @structural_option_keys [
    :n_ctx,
    :n_seq_max,
    :kv_unified,
    :embeddings,
    :pooling_type,
    :ctx_type,
    :n_rs_seq,
    :ctx_other,
    :n_outputs_max,
    :n_outputs_max_per_seq
  ]

  @doc """
  Options that are safe for a caller to forward from user-supplied opts.

  See the "Option ownership" section in the module doc.
  """
  @spec tuning_option_keys() :: [atom()]
  def tuning_option_keys, do: @tuning_option_keys

  @doc """
  Options a caller must set explicitly rather than forward blindly.

  See the "Option ownership" section in the module doc.
  """
  @spec structural_option_keys() :: [atom()]
  def structural_option_keys, do: @structural_option_keys

  @doc """
  Creates a new inference context for the given model.

  ## Options

  ### Core

    * `:n_ctx` - Context size (max tokens). Defaults to `2048`.
    * `:n_batch` - Max tokens per decode batch. Defaults to `n_ctx`.
    * `:n_ubatch` - Max tokens per micro-batch. Defaults to `512`.
    * `:n_threads` - Number of threads for generation. Defaults to system CPU count.
    * `:n_threads_batch` - Number of threads for prompt processing. Defaults to `:n_threads`.
    * `:n_seq_max` - Max number of concurrent sequences. Defaults to `1`.
    * `:embeddings` - Enable embedding extraction. Defaults to `false`. With a
      pooling type other than `:none` the context computes pooled embeddings
      only, no logits: sampling on it raises `:invalid_index`, and `generate/4`
      returns an error.
    * `:pooling_type` - Pooling type for embeddings: `:unspecified`, `:none`, `:mean`,
      `:cls`, `:last`, `:rank`. Defaults to `:unspecified`.

  ### KV Cache Quantization

    * `:type_k` - Data type for K cache. Reduces memory at the cost of precision.
      Values: `:f16` (default), `:f32`, `:q8_0`, `:q4_0`, `:q4_1`, `:q5_0`, `:q5_1`, `:bf16`.
    * `:type_v` - Data type for V cache. Same values as `:type_k`. Defaults to `:f16`.

  ### Flash Attention & GPU Offload

    * `:flash_attn` - Flash Attention mode: `:auto` (default), `:enabled`, `:disabled`.
    * `:offload_kqv` - Offload KQV ops and KV cache to GPU. Defaults to `true`.
    * `:op_offload` - Offload host tensor operations to device. Defaults to `true`.

  ### RoPE Scaling (Context Extension)

    * `:rope_scaling_type` - RoPE scaling mode: `:unspecified` (default), `:none`,
      `:linear`, `:yarn`, `:longrope`.
    * `:rope_freq_base` - RoPE base frequency. `0.0` uses model default.
    * `:rope_freq_scale` - RoPE frequency scale. `0.0` uses model default.
    * `:yarn_ext_factor` - YaRN extrapolation mix factor. `-1.0` to disable.
    * `:yarn_attn_factor` - YaRN magnitude scaling. `-1.0` to disable.
    * `:yarn_beta_fast` - YaRN low correction dimension. `-1.0` to disable.
    * `:yarn_beta_slow` - YaRN high correction dimension. `-1.0` to disable.
    * `:yarn_orig_ctx` - YaRN original context length. `0` to disable.

  ### Misc

    * `:attention_type` - Attention type: `:unspecified` (default), `:causal`, `:non_causal`.
      Use `:non_causal` for embedding models.
    * `:no_perf` - Disable performance timing. Defaults to `true`.
    * `:swa_full` - Use full-size sliding window attention cache. Defaults to `true`.
    * `:kv_unified` - Share one KV buffer across all sequences instead of
      splitting `n_ctx` evenly between them. Required for cheap cross-sequence
      `memory_seq_cp` (prefix sharing); sequences then compete for the shared
      `n_ctx` budget. Defaults to `false` (llama.cpp default).

  ### Speculative decoding / MTP

    * `:ctx_type` - Context kind. `:default` (the main target context, default) or `:mtp`
      (a draft context that consumes MTP heads from the same model). Use `:mtp` together
      with a separate `:default` context to drive multi-token-prediction speculative
      decoding via `LlamaCppEx.MTP`.
    * `:n_rs_seq` - Number of recurrent-state snapshots per sequence to retain for
      partial rollback of speculative drafts. `0` (default) disables rollback.
      `LlamaCppEx.MTP.init/2` gives the target context one per draft position,
      as upstream's server does; the draft context gets `0` — the drafters
      handle their own rollback (MTP via cached hidden states, DFlash by
      re-injecting target features), not via recurrent-state snapshots.
    * `:ctx_other` - An existing `%Context{}` whose raw pointer is passed as
      `llama_context_params.ctx_other`. Optional; omitted or `nil` is
      `nullptr`. `gemma4-assistant` requires it at construction. `MTP.init/2`
      always sets it on the draft.
    * `:n_outputs_max` - Cap on total output logit rows allocated per forward
      pass (`0` uses llama.cpp's default). Sizing this tightly (e.g. `1` for
      single-sequence generation or `n_parallel` for a server) avoids allocating
      hundreds of megabytes of unused logits on large-vocabulary models.
    * `:n_outputs_max_per_seq` - Cap on output logit rows per sequence (`0` uses
      llama.cpp's default).
    * `:moe_cache_size` - MoE expert cache size in bytes (`0` disables / uses
      default).
    * `:moe_cache_cpu_share` - Fraction of the MoE expert cache kept on CPU
      (`0.0` default).

  """
  @spec create(LlamaCppEx.Model.t(), keyword()) :: {:ok, t()} | {:error, String.t()}
  def create(%LlamaCppEx.Model{ref: model_ref} = model, opts \\ []) do
    # Core
    n_threads = Keyword.get(opts, :n_threads, System.schedulers_online())
    n_ctx = Keyword.get(opts, :n_ctx, 2048)
    n_batch = Keyword.get(opts, :n_batch, n_ctx)
    n_ubatch = Keyword.get(opts, :n_ubatch, 512)
    n_threads_batch = Keyword.get(opts, :n_threads_batch, n_threads)
    embeddings = Keyword.get(opts, :embeddings, false)
    pooling_type = Keyword.get(opts, :pooling_type, :unspecified) |> pooling_type_to_int()
    n_seq_max = Keyword.get(opts, :n_seq_max, 1)

    # KV cache quantization
    type_k = Keyword.get(opts, :type_k, :f16) |> ggml_type_to_int()
    type_v = Keyword.get(opts, :type_v, :f16) |> ggml_type_to_int()

    # Flash attention & GPU offload
    flash_attn = Keyword.get(opts, :flash_attn, :auto) |> flash_attn_to_int()
    offload_kqv = Keyword.get(opts, :offload_kqv, true)
    op_offload = Keyword.get(opts, :op_offload, true)

    # RoPE scaling
    rope_scaling_type =
      Keyword.get(opts, :rope_scaling_type, :unspecified) |> rope_scaling_to_int()

    rope_freq_base = Keyword.get(opts, :rope_freq_base, 0.0) / 1
    rope_freq_scale = Keyword.get(opts, :rope_freq_scale, 0.0) / 1
    yarn_ext_factor = Keyword.get(opts, :yarn_ext_factor, -1.0) / 1
    yarn_attn_factor = Keyword.get(opts, :yarn_attn_factor, -1.0) / 1
    yarn_beta_fast = Keyword.get(opts, :yarn_beta_fast, -1.0) / 1
    yarn_beta_slow = Keyword.get(opts, :yarn_beta_slow, -1.0) / 1
    yarn_orig_ctx = Keyword.get(opts, :yarn_orig_ctx, 0)

    # Misc
    attention_type = Keyword.get(opts, :attention_type, :unspecified) |> attention_type_to_int()
    no_perf = Keyword.get(opts, :no_perf, true)
    swa_full = Keyword.get(opts, :swa_full, true)
    kv_unified = Keyword.get(opts, :kv_unified, false)

    # Speculative decoding / MTP
    ctx_type = Keyword.get(opts, :ctx_type, :default) |> ctx_type_to_int()
    n_rs_seq = Keyword.get(opts, :n_rs_seq, 0)
    ctx_other = Keyword.get(opts, :ctx_other)

    # Output buffer & MoE expert cache sizing
    n_outputs_max = Keyword.get(opts, :n_outputs_max, 0)
    n_outputs_max_per_seq = Keyword.get(opts, :n_outputs_max_per_seq, 0)
    moe_cache_size = Keyword.get(opts, :moe_cache_size, 0)
    moe_cache_cpu_share = Keyword.get(opts, :moe_cache_cpu_share, 0.0) / 1

    case ctx_other_for_nif(ctx_other) do
      {:error, _} = error ->
        error

      {:ok, ctx_other_ref, ctx_other_struct} ->
        case LlamaCppEx.NIF.context_create(
               model_ref,
               n_ctx,
               n_batch,
               n_ubatch,
               n_threads,
               n_threads_batch,
               embeddings,
               pooling_type,
               n_seq_max,
               type_k,
               type_v,
               flash_attn,
               offload_kqv,
               op_offload,
               rope_scaling_type,
               rope_freq_base,
               rope_freq_scale,
               yarn_ext_factor,
               yarn_attn_factor,
               yarn_beta_fast,
               yarn_beta_slow,
               yarn_orig_ctx,
               attention_type,
               no_perf,
               swa_full,
               kv_unified,
               ctx_type,
               n_rs_seq,
               ctx_other_ref,
               n_outputs_max,
               n_outputs_max_per_seq,
               moe_cache_size,
               moe_cache_cpu_share
             ) do
          {:ok, ref} ->
            {:ok, %__MODULE__{ref: ref, model: model, ctx_other: ctx_other_struct}}

          {:error, _} = error ->
            error
        end
    end
  end

  @doc "Returns the context size."
  @spec n_ctx(t()) :: integer()
  def n_ctx(%__MODULE__{ref: ref}), do: LlamaCppEx.NIF.context_n_ctx(ref)

  @doc "Returns the max number of sequences."
  @spec n_seq_max(t()) :: integer()
  def n_seq_max(%__MODULE__{ref: ref}), do: LlamaCppEx.NIF.context_n_seq_max(ref)

  @doc """
  Returns the number of recurrent-state snapshots per sequence available for
  partial rollback of speculative drafts.

  `0` means the context does not support partial rollback. MTP drafts are
  created with `n_rs_seq: 0`; rollback is via cached hidden states, not
  recurrent-state snapshots.
  """
  @spec n_rs_seq(t()) :: non_neg_integer()
  def n_rs_seq(%__MODULE__{ref: ref}), do: LlamaCppEx.NIF.context_n_rs_seq(ref)

  @doc "Clears the KV cache."
  @spec clear(t()) :: :ok
  def clear(%__MODULE__{ref: ref}), do: LlamaCppEx.NIF.memory_clear(ref)

  @doc """
  Decodes a list of tokens through the model.
  """
  @spec decode(t(), [integer()]) :: :ok | {:error, String.t()}
  def decode(%__MODULE__{ref: ref}, tokens) when is_list(tokens) do
    LlamaCppEx.NIF.decode(ref, tokens)
  end

  @doc """
  Saves a sequence's KV cache state and its token history to a file on disk.

  Useful for persisting long system prompts across restarts without re-prefilling.
  Returns `{:ok, bytes_written}` or `{:error, reason}`.
  """
  @spec save_seq_file(t(), Path.t(), non_neg_integer(), [integer()]) ::
          {:ok, non_neg_integer()} | {:error, String.t()}
  def save_seq_file(%__MODULE__{ref: ref}, path, seq_id, tokens)
      when is_binary(path) and is_integer(seq_id) and is_list(tokens) do
    LlamaCppEx.NIF.state_seq_save_file(ref, path, seq_id, tokens)
  end

  @doc """
  Loads a previously saved sequence KV cache state from disk into `dest_seq_id`.

  Returns `{:ok, tokens, bytes_read}` or `{:error, reason}`.
  """
  @spec load_seq_file(t(), Path.t(), non_neg_integer(), non_neg_integer()) ::
          {:ok, [integer()], non_neg_integer()} | {:error, String.t()}
  def load_seq_file(%__MODULE__{ref: ref}, path, dest_seq_id, max_tokens \\ 0)
      when is_binary(path) and is_integer(dest_seq_id) and is_integer(max_tokens) do
    LlamaCppEx.NIF.state_seq_load_file(ref, path, dest_seq_id, max_tokens)
  end

  @doc """
  Runs the generation loop: decodes prompt tokens and generates up to `max_tokens` new tokens.

  Returns the generated text (not including the prompt).

  ## Options

    * `:max_tokens` - Maximum tokens to generate. Defaults to `256`.

  """
  @spec generate(t(), LlamaCppEx.Sampler.t(), [integer()], keyword()) ::
          {:ok, String.t()} | {:error, String.t()}
  def generate(
        %__MODULE__{ref: ctx_ref},
        %LlamaCppEx.Sampler{ref: sampler_ref},
        tokens,
        opts \\ []
      ) do
    max_tokens = Keyword.get(opts, :max_tokens, 256)
    cancel = Keyword.get_lazy(opts, :cancel, fn -> LlamaCppEx.NIF.cancel_flag_new() end)
    LlamaCppEx.NIF.generate(ctx_ref, sampler_ref, tokens, max_tokens, cancel)
  end

  # --- Enum mappings ---

  defp pooling_type_to_int(:unspecified), do: -1
  defp pooling_type_to_int(:none), do: 0
  defp pooling_type_to_int(:mean), do: 1
  defp pooling_type_to_int(:cls), do: 2
  defp pooling_type_to_int(:last), do: 3
  defp pooling_type_to_int(:rank), do: 4
  defp pooling_type_to_int(n) when is_integer(n), do: n

  defp ggml_type_to_int(:f32), do: 0
  defp ggml_type_to_int(:f16), do: 1
  defp ggml_type_to_int(:q4_0), do: 2
  defp ggml_type_to_int(:q4_1), do: 3
  defp ggml_type_to_int(:q5_0), do: 6
  defp ggml_type_to_int(:q5_1), do: 7
  defp ggml_type_to_int(:q8_0), do: 8
  defp ggml_type_to_int(:bf16), do: 30
  defp ggml_type_to_int(n) when is_integer(n), do: n

  defp flash_attn_to_int(:auto), do: -1
  defp flash_attn_to_int(:disabled), do: 0
  defp flash_attn_to_int(:enabled), do: 1
  defp flash_attn_to_int(n) when is_integer(n), do: n

  defp rope_scaling_to_int(:unspecified), do: -1
  defp rope_scaling_to_int(:none), do: 0
  defp rope_scaling_to_int(:linear), do: 1
  defp rope_scaling_to_int(:yarn), do: 2
  defp rope_scaling_to_int(:longrope), do: 3
  defp rope_scaling_to_int(n) when is_integer(n), do: n

  defp attention_type_to_int(:unspecified), do: -1
  defp attention_type_to_int(:causal), do: 0
  defp attention_type_to_int(:non_causal), do: 1
  defp attention_type_to_int(n) when is_integer(n), do: n

  defp ctx_type_to_int(:default), do: 0
  defp ctx_type_to_int(:mtp), do: 1
  defp ctx_type_to_int(n) when is_integer(n), do: n

  defp ctx_other_for_nif(nil), do: {:ok, nil, nil}
  defp ctx_other_for_nif(%__MODULE__{} = ctx), do: {:ok, ctx.ref, ctx}

  defp ctx_other_for_nif(other),
    do: {:error, ":ctx_other must be a LlamaCppEx.Context, got: #{inspect(other)}"}
end
