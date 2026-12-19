defmodule LlamaCppEx.NIF do
  @moduledoc false
  @on_load :load_nif

  def load_nif do
    path = :filename.join(:code.priv_dir(:llama_cpp_ex), ~c"llama_cpp_ex_nif")
    :erlang.load_nif(path, 0)
  end

  # Converts an ErlangError raised by a NIF into an error tuple. The
  # NIF-not-loaded error is re-raised: it signals a build/packaging problem,
  # not bad input, and must not be flattened into a caller-visible string.
  @doc false
  def error_tuple(%ErlangError{original: :not_loaded} = e, _label, stacktrace),
    do: reraise(e, stacktrace)

  def error_tuple(%ErlangError{original: original}, label, _stacktrace),
    do: {:error, "#{label} failed: #{inspect(original)}"}

  # Backend
  def backend_init, do: :erlang.nif_error(:not_loaded)
  def backend_free, do: :erlang.nif_error(:not_loaded)

  # Logging
  def log_set_level(_min_level, _common_threshold), do: :erlang.nif_error(:not_loaded)

  # Devices
  def device_list, do: :erlang.nif_error(:not_loaded)

  # RPC. Present in every build; they return {:error, :rpc_unsupported} unless
  # the NIF was compiled with LLAMA_RPC=1.
  def rpc_supported, do: :erlang.nif_error(:not_loaded)
  def rpc_add_server(_endpoint), do: :erlang.nif_error(:not_loaded)

  def rpc_start_server(_endpoint, _cache_dir, _n_threads, _device_names),
    do: :erlang.nif_error(:not_loaded)

  # Model
  def model_load(
        _path,
        _n_gpu_layers,
        _load_mode,
        _main_gpu,
        _split_mode,
        _tensor_split,
        _vocab_only,
        _check_tensors,
        _load_mtp,
        _devices
      ),
      do: :erlang.nif_error(:not_loaded)

  def model_n_ctx_train(_model), do: :erlang.nif_error(:not_loaded)
  def model_n_embd(_model), do: :erlang.nif_error(:not_loaded)
  def model_n_embd_out(_model), do: :erlang.nif_error(:not_loaded)
  def model_n_embd_nextn(_model), do: :erlang.nif_error(:not_loaded)
  def model_n_layer_nextn(_model), do: :erlang.nif_error(:not_loaded)
  def model_desc(_model), do: :erlang.nif_error(:not_loaded)
  def model_size(_model), do: :erlang.nif_error(:not_loaded)
  def model_devices(_model), do: :erlang.nif_error(:not_loaded)
  def model_n_params(_model), do: :erlang.nif_error(:not_loaded)
  def model_chat_template(_model), do: :erlang.nif_error(:not_loaded)

  # Vocab
  def vocab_n_tokens(_model), do: :erlang.nif_error(:not_loaded)
  def vocab_bos(_model), do: :erlang.nif_error(:not_loaded)
  def vocab_eos(_model), do: :erlang.nif_error(:not_loaded)
  def vocab_is_eog(_model, _token), do: :erlang.nif_error(:not_loaded)

  # Tokenization
  def tokenize(_model, _text, _add_special, _parse_special), do: :erlang.nif_error(:not_loaded)
  def detokenize(_model, _tokens), do: :erlang.nif_error(:not_loaded)
  def token_to_piece(_model, _token), do: :erlang.nif_error(:not_loaded)

  # Context
  def context_create(
        _model,
        _n_ctx,
        _n_batch,
        _n_ubatch,
        _n_threads,
        _n_threads_batch,
        _embeddings,
        _pooling_type,
        _n_seq_max,
        _type_k,
        _type_v,
        _flash_attn,
        _offload_kqv,
        _op_offload,
        _rope_scaling_type,
        _rope_freq_base,
        _rope_freq_scale,
        _yarn_ext_factor,
        _yarn_attn_factor,
        _yarn_beta_fast,
        _yarn_beta_slow,
        _yarn_orig_ctx,
        _attention_type,
        _no_perf,
        _swa_full,
        _kv_unified,
        _ctx_type,
        _n_rs_seq,
        _ctx_other,
        _n_outputs_max,
        _n_outputs_max_per_seq,
        _moe_cache_size,
        _moe_cache_cpu_share
      ),
      do: :erlang.nif_error(:not_loaded)

  def context_n_ctx(_ctx), do: :erlang.nif_error(:not_loaded)
  def context_n_seq_max(_ctx), do: :erlang.nif_error(:not_loaded)
  def context_n_rs_seq(_ctx), do: :erlang.nif_error(:not_loaded)

  # Sampler
  def sampler_init(
        _model,
        _seed,
        _temp,
        _top_k,
        _top_p,
        _min_p,
        _penalty_repeat,
        _penalty_freq,
        _penalty_present,
        _grammar_str,
        _grammar_root,
        _grammar_lazy,
        _trigger_patterns,
        _trigger_tokens,
        _grammar_prefill
      ),
      do: :erlang.nif_error(:not_loaded)

  def grammar_validate(
        _model,
        _grammar_str,
        _grammar_root,
        _grammar_lazy,
        _trigger_patterns,
        _trigger_tokens,
        _grammar_prefill
      ),
      do: :erlang.nif_error(:not_loaded)

  def sampler_accept(_sampler, _token), do: :erlang.nif_error(:not_loaded)
  def sampler_reset(_sampler), do: :erlang.nif_error(:not_loaded)
  def sampler_clone(_sampler), do: :erlang.nif_error(:not_loaded)
  def sampler_sample(_sampler, _ctx), do: :erlang.nif_error(:not_loaded)

  # Decode
  def decode(_ctx, _tokens), do: :erlang.nif_error(:not_loaded)

  # Memory
  def memory_clear(_ctx), do: :erlang.nif_error(:not_loaded)
  def memory_seq_rm(_ctx, _seq_id, _p0, _p1), do: :erlang.nif_error(:not_loaded)
  def memory_seq_cp(_ctx, _seq_id_src, _seq_id_dst, _p0, _p1), do: :erlang.nif_error(:not_loaded)
  def memory_seq_keep(_ctx, _seq_id), do: :erlang.nif_error(:not_loaded)
  def memory_seq_pos_max(_ctx, _seq_id), do: :erlang.nif_error(:not_loaded)
  def context_can_seq_rm(_ctx), do: :erlang.nif_error(:not_loaded)

  # Sequence state save/restore (RAM prompt cache, partial checkpoints, disk cache)
  def state_seq_get_size(_ctx, _seq_id), do: :erlang.nif_error(:not_loaded)
  def state_seq_get_data(_ctx, _seq_id), do: :erlang.nif_error(:not_loaded)
  def state_seq_set_data(_ctx, _state_bin, _dest_seq_id), do: :erlang.nif_error(:not_loaded)
  def state_seq_get_size_ext(_ctx, _seq_id, _flags), do: :erlang.nif_error(:not_loaded)
  def state_seq_get_data_ext(_ctx, _seq_id, _flags), do: :erlang.nif_error(:not_loaded)

  def state_seq_set_data_ext(_ctx, _state_bin, _dest_seq_id, _flags),
    do: :erlang.nif_error(:not_loaded)

  def state_seq_save_file(_ctx, _path, _seq_id, _tokens), do: :erlang.nif_error(:not_loaded)

  def state_seq_load_file(_ctx, _path, _dest_seq_id, _max_tokens),
    do: :erlang.nif_error(:not_loaded)

  # Chat templates (jinja, via llama.cpp's common library). The request is JSON;
  # see chat_request_inputs in llama_nif.cpp.
  def chat_render(_model, _request_json), do: :erlang.nif_error(:not_loaded)
  def chat_session_new(_model, _request_json), do: :erlang.nif_error(:not_loaded)
  def chat_session_append(_session, _tokens), do: :erlang.nif_error(:not_loaded)
  def chat_session_parse(_session, _final), do: :erlang.nif_error(:not_loaded)
  def chat_session_push_and_parse(_session, _tokens), do: :erlang.nif_error(:not_loaded)

  # Cancellation (cooperative flag polled by the stateless generation loops)
  def cancel_flag_new, do: :erlang.nif_error(:not_loaded)
  def request_cancel(_flag), do: :erlang.nif_error(:not_loaded)

  # Streaming generation (sends messages to caller_pid tagged with ref)
  def generate_tokens(_ctx, _sampler, _prompt_tokens, _max_tokens, _caller_pid, _ref, _cancel),
    do: :erlang.nif_error(:not_loaded)

  # Speculative decoding (MTP / draft / n-gram / stacked)
  def speculative_init(_ctx_tgt, _ctx_dft, _n_draft, _type), do: :erlang.nif_error(:not_loaded)

  def speculative_init_ex(_ctx_tgt, _ctx_dft, _n_draft, _n_seq, _types),
    do: :erlang.nif_error(:not_loaded)

  def speculative_seq_begin(_spec, _seq_id, _prompt_tokens),
    do: :erlang.nif_error(:not_loaded)

  def speculative_stats(_spec), do: :erlang.nif_error(:not_loaded)
  def speculative_print_stats(_spec), do: :erlang.nif_error(:not_loaded)

  def generate_mtp_tokens(
        _spec,
        _sampler,
        _prompt_tokens,
        _max_tokens,
        _emit_stats_every,
        _caller_pid,
        _ref,
        _cancel
      ),
      do: :erlang.nif_error(:not_loaded)

  # High-level generation
  def generate(_ctx, _sampler, _prompt_tokens, _max_tokens, _cancel),
    do: :erlang.nif_error(:not_loaded)

  # Embeddings
  def embed_decode(_ctx, _tokens, _seq_id), do: :erlang.nif_error(:not_loaded)
  def embed_batch_decode(_ctx, _sequences), do: :erlang.nif_error(:not_loaded)
  def get_embeddings(_ctx, _seq_id, _normalize), do: :erlang.nif_error(:not_loaded)

  # Batched inference
  def prefill(_ctx, _tokens, _seq_id), do: :erlang.nif_error(:not_loaded)
  def decode_batch(_ctx, _sampler, _entries), do: :erlang.nif_error(:not_loaded)
  def decode_token(_ctx, _token_id, _pos, _seq_id), do: :erlang.nif_error(:not_loaded)

  # Continuous batching
  def batch_eval(_ctx, _entries), do: :erlang.nif_error(:not_loaded)

  def batch_eval_sample(_ctx, _entries, _samplers, _purgeable_seq_ids),
    do: :erlang.nif_error(:not_loaded)

  def batch_eval_sample_spec(_ctx, _spec, _entries, _spec_slots, _samplers, _purgeable_seq_ids),
    do: :erlang.nif_error(:not_loaded)

  def sampler_sample_at(_sampler, _ctx, _idx), do: :erlang.nif_error(:not_loaded)

  # JSON Schema to Grammar
  def json_schema_to_grammar_nif(_json_str), do: :erlang.nif_error(:not_loaded)

  # Decision models (/v1/systemone)
  def decision_model_type(_model), do: :erlang.nif_error(:not_loaded)
  def decision_init(_ctx), do: :erlang.nif_error(:not_loaded)
  def decision_decide(_decision, _request_json), do: :erlang.nif_error(:not_loaded)
end
