# llama_cpp_ex — project rules

Documented solutions live in `.claude/solutions/`; search there before
investigating a tokenizer, template, logging, NIF teardown, flaky test or
release problem.

## Prompts and tokenization

- Never tokenize a rendered chat prompt string with special parsing
  (`Tokenizer.encode(model, Chat.apply_template(...))`). Get prompt tokens from
  `LlamaCppEx.Chat.prepare/3`; it tokenizes template text with special tokens
  and request text literally. `apply_template/3` is for display only.
- New code that renders caller text through a template (chat, tools,
  decisions) must guard it with `caller_text_guard` before rendering and
  tokenize with `tokenize_pieces`. Jinja's input marking does not survive
  `| tojson`, and templates (Llama 3) render tool results and arguments that way.
- Chat request text uses `input_policy::literal`; decision inputs use
  `input_policy::strict` (user-defined tokens like `<think>` broken up too).
- Regression check for any chat path: a message spelling the model's own turn
  markup must cost exactly its literal tokens (`LlamaCppEx.TestChat`). Embed
  the markup between words; some templates trim content.
- Decision port: a request without special-token text must stay bit-identical
  to llama-server (`scripts/decision_compare.exs`); upstream
  `common_tokenize(vocab, prompt, false, true)` hunks are ported through
  `tokenize_prompt`, never verbatim.

## Logging

- llama.cpp's default callback prints every level; the NIF installs its own at
  load. Set `LlamaCppEx.set_log_level/1` (or `config :llama_cpp_ex,
  log_level:`) *before* `LlamaCppEx.init/0`, or backend-init lines escape.

## NIF and teardown

- Register every NIF with `LLAMA_NIF`, never `FINE_NIF`: the wrapper's
  in-flight guard is what lets the exit hook free resources safely (#116).
- A resource that owns backend buffers (`llama_model`, `llama_context`,
  `common_speculative`, anything allocating on a ggml device) joins the
  `live::` registry: `live::add` in constructors, a destructor that locks
  `live::mutex()`, removes itself and calls `release()`, and a release step in
  `free_live_resources_at_exit` in dependency order. Long loops and callbacks
  inside NIFs stop on `g_exiting`.
- Exit-path regressions show only in the VM's exit status. Run
  `test/vm_exit_test.exs` (`--include smoke`) after touching resource
  lifetimes, and never paper over an abort with `GGML_METAL_NO_RESIDENCY=1`.

## Releases and CI

- Any macOS runner image bump in `.github/workflows/precompile.yml` keeps
  `MACOSX_DEPLOYMENT_TARGET=14.0` and the `otool ... minos` assertion.
- Only move a release tag while the GitHub release is still a draft and
  nothing has reached Hex.
- `elixir_make` stays `~> 0.10.1` or newer: OTP 29.0.6 / 28.5.0.6 /
  27.3.4.17 cap httpc headers at 10 KB. `Invalid option {max_header_size,...}
  ignored` on older OTP patches is harmless.
- A CI annotation or notice coming from a dependency: check that dependency's
  latest release and changelog before working around it.
- CI runs `--include tools` against pinned Qwen3.5-0.8B-UD-Q4_K_XL; keep the
  `:tools` tests passing on the CPU backend.
- When the macOS runner image or SDK changes, compare the new NIF with the
  previous release (`otool -l` for `sdk`/`minos`, `strings` for feature
  selectors). llama.cpp gates features such as Metal residency sets on SDK
  macros, and they switch on silently (#116).
- After a release, smoke-test end to end from a fresh `/tmp` project that
  depends on the published version, using the models in `~/Downloads/models`.
  Run it without `GGML_METAL_NO_RESIDENCY` and check the exit status, not
  only the pass count.

## Tests

- Real models live in `~/Downloads/models`, by kind, and a release's tagged
  runs use them — `models/` in the repo holds CI's tiny pins only:
  - `chat/`: Qwen3.5-0.8B/2B/4B/9B, Qwen3.8-27B, Qwen4-35B-A3B (two shards),
    Llama-3.2-1B, Muse-Glimmer-1.5-30B, Inkling-2-Mini, gpt-oss-20b
  - `decision/`: tinylaya, tinyopenjev, d1-2B, d1-3B, d1-omni-600M,
    Decision-2.0-Kai-0.6B, vllm-decision2-Kai-0.6B, vllm-d3-edge,
    h2o-lightning-4b, Cloudflare clef-flash
  - `drafts/`: mtp-Qwen3.8-27B, mtp-Qwen4-35B-A3B, Inkling-2-Mini-DFlash2,
    dflash-Muse-Glimmer-1.5-30B
  - `embeddings/`: Qwen3-Embedding-0.6B-f16, embeddinggemma-2 (BF16, Q8_0)
- A test-side `:telemetry.attach` filters on an identity the test owns
  (`%{server: ^server}`, a ref) and detaches in `on_exit`. A linked server can
  outlive its test and emit after replying.

## RPC and performance

- After a llama.cpp bump, run the default `mix test` on an `LLAMA_RPC=1` build
  too (a DGX Spark has one): CI never builds RPC, and upstream's registration
  started aborting on a dead endpoint without any test noticing (#18626).
- Do not override an upstream default with a binding default that looks
  equivalent. `Model.load/2` leaves the load mode `auto` unless the caller
  sets a flag; a forced `mmap` cost ~15% decode on GB10.
- On a DGX Spark a decode figure is one sample: a load can land ~17% slow for
  its lifetime. Re-run in a fresh process before comparing.
