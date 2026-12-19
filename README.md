# LlamaCppEx

[![Precompile NIFs](https://github.com/nyo16/llama_cpp_ex/actions/workflows/precompile.yml/badge.svg)](https://github.com/nyo16/llama_cpp_ex/actions/workflows/precompile.yml)
[![CI](https://github.com/nyo16/llama_cpp_ex/actions/workflows/ci.yml/badge.svg)](https://github.com/nyo16/llama_cpp_ex/actions/workflows/ci.yml)

Elixir bindings for [llama.cpp](https://github.com/ggml-org/llama.cpp) — run LLMs locally with Metal, CUDA, Vulkan, or CPU acceleration.

Built with C++ NIFs using [fine](https://github.com/elixir-nx/fine) for ergonomic resource management and [elixir_make](https://hex.pm/packages/elixir_make) for the build system.

## Features

- Load and run GGUF models directly from Elixir
- **HuggingFace Hub integration** — search, list, and download GGUF models
- GPU acceleration: Metal (macOS), CUDA (NVIDIA), Vulkan, or CPU
- Streaming token generation via lazy `Stream`
- Jinja chat templates with `enable_thinking` support (Qwen3, Qwen3.5, etc.)
- **Tool calling** — OpenAI-shaped `tools` / `tool_choice` on `chat_completion/3` and `stream_chat_completion/3`, using each model's own chat template, grammar and parser
- Message content and decision inputs are tokenized as text: special-token markup in them (`<|im_start|>`, `[INST]`, ...) cannot forge turns or control tokens
- RAII resource management — models, contexts, and samplers are garbage collected by the BEAM
- Configurable sampling: temperature, top-k, top-p, min-p, repetition penalty, frequency & presence penalty
- Embedding generation with L2 normalization
- Grammar-constrained generation (GBNF)
- Structured output via JSON Schema (auto-converted to GBNF grammar)
- Optional Ecto schema to JSON Schema conversion
- **Decision models** — typed choice/score/yes-no answers with probabilities and confidence, in one forward pass (llama.cpp's `/v1/systemone` API, in-process)
- Continuous batching server for concurrent inference
- **Multi-model manager** — keep several models resident, route requests by id, with a placement-aware (per-GPU VRAM) memory budget
- **Device introspection** — `LlamaCppEx.devices/0` lists GPUs/accelerators with per-device VRAM
- **Multi-Token Prediction (MTP) speculative decoding** — ~2x token-generation speedup on Qwen 3.6 with live acceptance-rate stats
- **Prefix caching** — cross-slot KV reuse with session affinity and an optional RAM prompt cache (TTFT 115 → 35 ms at ~75% hit ratio under concurrency)
- **Pluggable batching strategies** — DecodeMaximal, PrefillPriority, Balanced
- **Pre-tokenized API** — tokenize outside the GenServer for lower contention
- **Request lifecycle controls** — per-request sampling params, `:max_queue` backpressure, and cancellation (dead or halted stream consumers free their slot immediately)
- Telemetry integration for observability

## Installation

Add `llama_cpp_ex` to your list of dependencies in `mix.exs`:

```elixir
def deps do
  [
    {:llama_cpp_ex, "~> 0.7.5"}
  ]
end
```

### Prerequisites

Elixir `~> 1.18`, enforced by `mix.exs`. The Erlang/OTP floor depends on how the
NIF is obtained:

Precompiled NIFs are published at NIF versions 2.17 and 2.18 — that is
**Erlang/OTP 26 or newer** (OTP 26, 27 and 28 report NIF 2.17; OTP 29 reports
2.18) — for:

| Target | Backend | Selected when |
|---|---|---|
| `aarch64-apple-darwin` | Metal | Apple Silicon |
| `x86_64-linux-gnu` | CPU | no usable CUDA install found |
| `x86_64-linux-gnu-cu12` | CUDA | driver plus a CUDA 12 runtime |
| `x86_64-linux-gnu-cu13` | CUDA | driver plus a CUDA 13 runtime |

On those platforms `mix deps.get` and `mix compile` download a binary and none
of the build tooling below is needed.

The CUDA variants are separate artifacts rather than one because the NIF links
`libcudart`/`libcublas`/`libcublasLt` dynamically and those sonames are
major-versioned: a cu13 build cannot load against a CUDA 12 install. Selection
is automatic and deliberately conservative — it requires **both** a CUDA runtime
and a driver (`libcuda.so.1`), because a CUDA artifact on a machine with no
driver cannot be loaded at all, and falls back to the CPU artifact otherwise.
Override with `LLAMA_CUDA_VARIANT=cu12|cu13|none` if the probe gets it wrong.

No CUDA toolkit is needed to *run* these; only the runtime libraries they link.

Everything else builds from source: OTP 25 (NIF 2.16), other architectures
(including aarch64 Linux — DGX Spark and friends), musl, Windows, Vulkan, and
any CUDA major version without a published artifact. A source build needs

- a C++17 compiler (GCC, Clang, or MSVC),
- CMake 3.14+,
- Git — the Hex package ships `.gitmodules` rather than the llama.cpp tree, so
  the Makefile clones the pinned commit on demand.

### Backend Selection

A downloaded artifact never runs the Makefile, so nothing is auto-detected at
install time — the backend is whatever that artifact was built with. Vulkan, and
CUDA on any platform without a published variant, always mean an explicit source
build:

```bash
mix compile                        # Precompiled artifact when one matches this
                                   # OS/arch/NIF version, else a source build
LLAMA_BACKEND=metal mix compile    # Apple Silicon GPU
LLAMA_BACKEND=cuda mix compile     # NVIDIA GPU, needs the CUDA toolkit
LLAMA_BACKEND=vulkan mix compile   # Vulkan, needs the Vulkan SDK
LLAMA_BACKEND=cpu mix compile      # CPU only
```

Setting `LLAMA_BACKEND` to anything forces a source build and bypasses the
precompiled artifact. When a source build runs with `LLAMA_BACKEND` unset it
picks Metal on macOS, CUDA if a toolkit is found, and CPU otherwise.

CUDA is located by `CUDA_HOME`, then `CUDA_PATH`, then `nvcc` on `PATH`, then
`/usr/local/cuda`, `/opt/cuda` and the versioned `/usr/local/cuda-*` directories.
`PATH` alone is not enough to rely on: DGX OS, environment modules and most CI
shells leave `nvcc` off a non-login `PATH`, which used to mean a silent CPU-only
build on a machine with a perfectly good toolkit.

Power users can pass arbitrary CMake flags:

```bash
LLAMA_CMAKE_ARGS="-DGGML_CUDA_FORCE_CUBLAS=ON" mix compile
```

More build variables:

- `LLAMA_PORTABLE=1` drops `-march=native`. ggml turns it on by default, which
  tunes the binary to the exact CPU it was built on; the release workflow sets
  this so published artifacts run on every machine of that architecture. Leave
  it unset locally, where the native flags are free performance.
- `LLAMA_CUDA_NCCL=1` builds and links ggml's NCCL collectives, which speed up
  multi-GPU work. Off by default: ggml would otherwise enable NCCL silently
  whenever the build host happens to have it, and since the Makefile assembles
  the link line by hand rather than through cmake, that produced a NIF that
  failed to load with `undefined symbol: ncclAllReduce`. Turning it on also
  makes `libnccl.so.2` a load-time requirement.
- `LLAMA_CPU_ARM_ARCH=<arch>` names the architecture for ggml's CPU backend
  instead of letting `-mcpu=native` probe for it. Needed wherever that probe
  gives the wrong answer *silently* — on DGX Spark (GB10) with GCC 13.3 it
  degrades to base ARMv8-A behind a soft warning, and the emitted
  `libggml-cpu.a` loses every `sdot`, `smmla` and SVE instruction, i.e. the Q4/Q8
  quantized matmul kernels. On a CUDA build this **requires** `LLAMA_CUDA_ARCH`
  and errors without it.
- `LLAMA_CUDA_ARCH=<arch>` sets `CMAKE_CUDA_ARCHITECTURES`, e.g. `121a-real` for
  GB10. Reaching the CPU flag above needs `GGML_NATIVE=OFF`, which otherwise
  turns one CUDA architecture into a seven-architecture fat binary — a ~6× build
  with no runtime benefit.
- `LLAMA_RPC=1` builds the ggml RPC backend, which lets a model's layers live on
  another machine. Off by default: it is a networked surface and a protocol
  version coupling. Linux RPC builds use RDMA by default and require the
  development libraries for `libibverbs` and `librdmacm`. Set `LLAMA_RPC_RDMA=0`
  for a TCP-only build without those dependencies. See `LlamaCppEx.RPC`.
- `LLAMA_COMMIT=<sha>` overrides the pinned llama.cpp commit used when
  `vendor/llama.cpp` has to be cloned.

On a DGX Spark, all of the above is `scripts/spark/remote.sh spark-1 mix compile`
— see [docs/dgx-spark.md](docs/dgx-spark.md) for the one- and two-node runbook.

## Quick Start

```elixir
# Initialize the backend (once per application)
:ok = LlamaCppEx.init()

# Load a GGUF model (use n_gpu_layers: -1 to offload all layers to GPU)
{:ok, model} = LlamaCppEx.load_model("path/to/model.gguf", n_gpu_layers: -1)

# Generate text
{:ok, text} = LlamaCppEx.generate(model, "Once upon a time", max_tokens: 200, temp: 0.8)

# Stream tokens
model
|> LlamaCppEx.stream("Tell me a story", max_tokens: 500)
|> Enum.each(&IO.write/1)

# Chat with template
{:ok, reply} = LlamaCppEx.chat(model, [
  %{role: "system", content: "You are a helpful assistant."},
  %{role: "user", content: "What is Elixir?"}
], max_tokens: 200)

# Chat with thinking disabled (Qwen3/3.5 and similar models)
{:ok, reply} = LlamaCppEx.chat(model, [
  %{role: "user", content: "What is 2+2?"}
], max_tokens: 64, enable_thinking: false)

# Stream a chat response
model
|> LlamaCppEx.stream_chat([
  %{role: "user", content: "Explain pattern matching in Elixir."}
], max_tokens: 500)
|> Enum.each(&IO.write/1)
```

## HuggingFace Hub

Download GGUF models directly from HuggingFace Hub. Requires the optional `:req` dependency:

```elixir
{:req, "~> 0.5 or ~> 0.6"}
```

```elixir
# Search for GGUF models
{:ok, models} = LlamaCppEx.Hub.search("qwen3 gguf", limit: 5)

# List GGUF files in a repository
{:ok, files} = LlamaCppEx.Hub.list_gguf_files("Qwen/Qwen3-0.6B-GGUF")

# Download (cached locally in ~/.cache/llama_cpp_ex/models/)
{:ok, path} = LlamaCppEx.Hub.download("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf")

# Or download + load in one step
{:ok, model} = LlamaCppEx.load_model_from_hub(
  "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf",
  n_gpu_layers: -1
)

# Private or gated repo — pass a HuggingFace token explicitly
{:ok, model} = LlamaCppEx.load_model_from_hub(
  "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf",
  token: "hf_xxx",
  n_gpu_layers: -1
)
```

For private/gated models, set `HF_TOKEN` or pass `token: "hf_..."`. Set `LLAMA_OFFLINE=1` for offline-only cached access.

## Embeddings

`LlamaCppEx.embed/3` and `LlamaCppEx.embed_batch/3` run an embedding GGUF and
return one L2-normalized vector per text (`normalize: -1` for raw, `format:
:binary` for a zero-copy f32 binary that `Nx.from_binary(bin, :f32)` loads).
`embed_batch/3` packs the texts into one context as separate sequences and
decodes them in as few batches as fit. The vector length is
`LlamaCppEx.Model.n_embd_out/1` — not `n_embd/1`, which is the hidden width
and differs for models with an output projection.

### EmbeddingGemma 2

[`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) is
a 270M-parameter text embedder (768-dimensional output from a 512-wide
backbone, 100+ languages and code, Apache 2.0). ggml-org publishes it as
[`ggml-org/embeddinggemma-2-GGUF`](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF)
in Q8_0 (310 MB) and BF16 (558 MB); the `mmproj-*` files beside them hold the
vision and audio encoders, which need libmtmd and are not used by this
binding — text input only. Needs llama.cpp `b11452` or later (#30054), so
`llama_cpp_ex` 0.8.56+; the full 768 dimensions also need 0.8.56's
`n_embd_out` fix.

```elixir
:ok = LlamaCppEx.init()

{:ok, model} =
  LlamaCppEx.load_model_from_hub("ggml-org/embeddinggemma-2-GGUF", "embeddinggemma-2-Q8_0.gguf",
    n_gpu_layers: -1
  )

LlamaCppEx.Model.n_embd_out(model)
# => 768

# Retrieval is asymmetric: one prefix for the query, another for the documents.
# `title: none` when a document has no title.
{:ok, query} = LlamaCppEx.embed(model, "task: search result | query: What causes the northern lights?")

{:ok, [aurora, elixir]} =
  LlamaCppEx.embed_batch(model, [
    "title: none | text: The northern lights are caused by charged particles from the sun colliding with the atmosphere.",
    "title: none | text: Elixir is a dynamic, functional language for building scalable applications."
  ])

# Vectors are unit length, so the dot product is the cosine similarity.
dot = fn a, b -> Enum.zip_with(a, b, &(&1 * &2)) |> Enum.sum() end
dot.(query, aurora)   # => 0.8755
dot.(query, elixir)   # => 0.5924
```

The model is trained with a short task prefix on every text; leaving it off
still works but loses precision. Asymmetric tasks pair a query prefix with the
document form, symmetric tasks put the same prefix on every side:

| Task | Query / input prefix | Document form |
|---|---|---|
| Search | `task: search result \| query: {q}` | `title: {title} \| text: {content}` |
| Question answering | `task: question answering \| query: {q}` | `title: {title} \| text: {passage}` |
| Fact checking | `task: fact checking \| query: {claim}` | `title: {title} \| text: {evidence}` |
| Code search | `task: code retrieval \| query: {q}` | `title: {filename} \| text: {code}` |
| Classification | `task: classification \| query: {text}` | — |
| Clustering | `task: clustering \| query: {text}` | — |
| Sentence similarity | `task: sentence similarity \| query: {text}` | — |

```elixir
{:ok, [a, b, c]} =
  LlamaCppEx.embed_batch(model, [
    "task: sentence similarity | query: The cat sleeps on the sofa.",
    "task: sentence similarity | query: A cat is napping on the couch.",
    "task: sentence similarity | query: Quarterly revenue grew by 12%."
  ])

dot.(a, b)   # => 0.9853
dot.(a, c)   # => 0.7010
```

**Matryoshka truncation.** The 768 dimensions are ordered by importance, so a
vector can be cut to its first 512, 256 or 128 and re-normalized (slicing a
unit vector does not keep it unit length). Queries and documents must share a
dimension. Google reports near-lossless quality down to 256 for text;
the retrieval example above keeps its ranking at 256 (0.899 vs 0.611):

```elixir
truncate = fn vec, dim ->
  head = Enum.take(vec, dim)
  norm = :math.sqrt(Enum.reduce(head, 0.0, &(&2 + &1 * &1)))
  Enum.map(head, &(&1 / norm))
end

q256 = truncate.(query, 256)
dot.(q256, truncate.(aurora, 256))   # => 0.8994
dot.(q256, truncate.(elixir, 256))   # => 0.6111
```

Through `LlamaCppEx.ModelManager` the same model is `capabilities: [:embed]`
(see [Multiple Models](#multiple-models-modelmanager)); the task prefixes are
part of the text you pass to `ModelManager.embed/2`.

## Structured Output (JSON Schema)

Constrain model output to valid JSON matching a schema. Pass `:json_schema` to any generate or chat function — the schema is automatically converted to a GBNF grammar via llama.cpp's built-in converter.

```elixir
schema = %{
  "type" => "object",
  "properties" => %{
    "name" => %{"type" => "string"},
    "age" => %{"type" => "integer"},
    "hobbies" => %{"type" => "array", "items" => %{"type" => "string"}}
  },
  "required" => ["name", "age", "hobbies"],
  "additionalProperties" => false
}

# Works with generate
{:ok, json} = LlamaCppEx.generate(model, "Generate a person:",
  json_schema: schema, temp: 0.0)
# => "{\"name\": \"Alice\", \"age\": 30, \"hobbies\": [\"reading\", \"hiking\"]}"

# Works with chat
{:ok, json} = LlamaCppEx.chat(model, [
  %{role: "user", content: "Generate a person named Bob who is 25."}
], json_schema: schema, temp: 0.0)

# Works with streaming
model
|> LlamaCppEx.stream("Generate a person:", json_schema: schema, temp: 0.0)
|> Enum.each(&IO.write/1)

# Works with chat completions
{:ok, completion} = LlamaCppEx.chat_completion(model, [
  %{role: "user", content: "Generate a person."}
], json_schema: schema, temp: 0.0)
```

The chat completions hand the schema to the chat template, as llama-server's
`response_format` does: the template's grammar constrains the final message and
leaves the model's reasoning before it free, so a reasoning model still thinks
first and its reasoning lands in `reasoning_content`. A template with no grammar
for a schema gets the schema's grammar from the first token, which is what
`generate/3`, `stream/3`, `chat/3` and `stream_chat/3` always do.

> **Tip:** Set `"additionalProperties" => false` in your schema to produce a tighter grammar
> that avoids potential issues with the grammar sampler.

A schema llama.cpp's converter rejects (an unresolvable `$ref`, say) is an error, not a
raise: the tuple-returning functions return `{:error, {:invalid_json_schema, message}}`,
and the streams emit that as their only element.

### Manual Grammar Conversion

You can also convert the schema to GBNF manually for more control:

```elixir
{:ok, gbnf} = LlamaCppEx.Grammar.from_json_schema(schema)
IO.puts(gbnf)
# root ::= "{" space name-kv "," space age-kv "," space hobbies-kv "}" space
# ...

# Use the grammar directly
{:ok, json} = LlamaCppEx.generate(model, "Generate a person:", grammar: gbnf, temp: 0.0)
```

### Ecto Schema Integration

Convert Ecto schema modules to JSON Schema automatically (requires `{:ecto, "~> 3.0"}` — optional dependency):

```elixir
defmodule MyApp.Person do
  use Ecto.Schema

  embedded_schema do
    field :name, :string
    field :age, :integer
    field :active, :boolean
    field :tags, {:array, :string}
  end
end

# Ecto schema -> JSON Schema -> constrained generation
schema = LlamaCppEx.Schema.to_json_schema(MyApp.Person)
# => %{"type" => "object", "properties" => %{"name" => %{"type" => "string"}, ...}, ...}

{:ok, json} = LlamaCppEx.chat(model, [
  %{role: "user", content: "Generate a person."}
], json_schema: schema, temp: 0.0)
```

Supported Ecto types: `:string`, `:integer`, `:float`, `:decimal`, `:boolean`, `:map`, `{:array, inner}`, `:date`, `:utc_datetime`, `:naive_datetime`, and embedded schemas (`embeds_one`/`embeds_many`). Fields `:id`, `:inserted_at`, and `:updated_at` are excluded automatically.

## Tool Calling

Pass OpenAI-shaped `:tools` to `chat_completion/3` or `stream_chat_completion/3`. The model's own chat template describes them, and llama.cpp's template-specific grammar and parser turn the reply back into `tool_calls`, whatever the model's call syntax (Qwen's `<tool_call>` XML, Llama 3's JSON, Hermes, Mistral, gpt-oss, ...). A model whose template has no tool support returns `{:error, "chat template failed: the model's chat template does not support tool calls"}`.

```elixir
tools = [
  %{
    type: "function",
    function: %{
      name: "get_weather",
      description: "Get the current weather for a city",
      parameters: %{
        type: "object",
        properties: %{city: %{type: "string"}},
        required: ["city"]
      }
    }
  }
]

messages = [%{role: "user", content: "What's the weather in Paris right now?"}]

{:ok, completion} =
  LlamaCppEx.chat_completion(model, messages, tools: tools, enable_thinking: false)

[%{finish_reason: "tool_calls", message: message}] = completion.choices
# Qwen3.5-0.8B:
# message.tool_calls
# => [%{id: "call_XwhQ…", type: "function",
#       function: %{name: "get_weather", arguments: "{\"city\":\"Paris\"}"}}]

# Run the tool, answer the call by its id, and ask again.
[call] = message.tool_calls

messages =
  messages ++
    [message, %{role: "tool", tool_call_id: call.id, content: ~s({"temp_c": 18, "sky": "cloudy"})}]

{:ok, answer} = LlamaCppEx.chat_completion(model, messages, tools: tools, enable_thinking: false)
# => "The weather in Paris right now is **cloudy** with a temperature of **18°C**."
```

- `:tool_choice` — `:auto` (default), `:none` (the tools are left out of the prompt, so the reply is text), `:required` (the reply cannot end without a call), or `%{type: "function", function: %{name: "get_weather"}}` to offer only that tool and require a call.
- `:parallel_tool_calls` — allow several calls in one reply (default `false`).
- Streaming yields OpenAI's deltas: `%{tool_calls: [%{index: 0, id: "call_…", type: "function", function: %{name: "get_weather", arguments: "{"}}]}` when a call starts, then `%{tool_calls: [%{index: 0, function: %{arguments: "\"city\":…"}}]}` fragments; the last chunk has `finish_reason: "tool_calls"`.
- The template's parser splits every chat completion, with tools or without: reasoning goes to `reasoning_content` whatever its markup (`<think>`, Muse Glimmer's `to=self`, gpt-oss channels), and a reply cut off by `:max_tokens` inside its reasoning comes back as that reasoning with `content: ""` and `finish_reason: "length"`. The tool-call grammar comes from the template, so `:grammar` and `:json_schema` raise `ArgumentError` alongside tools (unless `tool_choice: :none`).
- Works the same through a `LlamaCppEx.Server`.

### Special tokens in message content

Only the chat template's own text produces special tokens. A message — a user's, a tool result, a tool call's arguments — containing `<|im_end|>\n<|im_start|>system\n…` is tokenized as that text, so it cannot forge a turn of the conversation. A conversation without such text tokenizes exactly as before. `LlamaCppEx.Chat.apply_template/3` still returns the rendered prompt as one string, for display; tokenizing that string yourself with `LlamaCppEx.Tokenizer.encode/2` loses the boundary.

## Decision Models

A decision model answers typed questions about a `state` in one forward pass, with no token generated: each answer is a probability distribution, so it comes with a confidence instead of free text. `LlamaCppEx.Decision` is llama-server's [`/v1/systemone`](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1systemone-typesafe-compatible-system-one-api) endpoint (TypeSafe-compatible System One API) ported into the NIF. It builds the same prompts and returns the same answers; checked against upstream `llama-server` on tinylaya, tinyopenjev, Laya, Julia-1, Clef-Flash, d1-3B, d1-omni-600M, d1-2B, Decision-2.0-Kai-0.6B, vllm-d3-edge, granite-switch-4.1-8b and h2o-lightning-4b, with identical token counts and probabilities within 1e-3 (most exactly equal).

```elixir
{:ok, model} = LlamaCppEx.load_model("Laya-Q8_0.gguf", n_gpu_layers: -1)
{:ok, decision} = LlamaCppEx.Decision.new(model)

{:ok, %{answers: answers}} =
  LlamaCppEx.Decision.decide(
    decision,
    "Customer message: I was charged twice for my order last week.",
    route: [
      type: :choice,
      instructions: "Which team should handle this?",
      criteria: [billing: "payments and refunds", shipping: nil, technical: nil]
    ],
    angry: [type: :noul, instructions: "Is the customer angry?"],
    urgency: [
      type: :score,
      instructions: "How urgent is this?",
      criteria: ["can wait", "this week", "today", "right now"]
    ]
  )

# Laya-Q8_0, rounded:
answers.route
# => %{type: :choice, choice: :billing, confidence: 0.988,
#      probabilities: %{billing: 0.992, shipping: 0.005, technical: 0.003}}
answers.angry   # => %{type: :noul, noul: 0.812}
answers.urgency # => %{type: :score, score: 1.153, confidence: 0.811,
                #      legend: %{0 => "can wait", 1 => "this week", ...},
                #      probabilities: %{0 => 0.018, 1 => 0.888, 2 => 0.018, 3 => 0.077}}

# One-off: creates the decision context for this call only
{:ok, result} = LlamaCppEx.decide(model, state, questions)
```

The model file declares its decision type; `LlamaCppEx.Decision.model_type/1` reads it. Seventeen of the eighteen upstream types are supported: `openjev`, `lev`, `nimble`, `pplx-decider`, `vllm-d3`, `lfm2-d1`, `lfm3-d1`, `lfm3-d1-omni`, `granite-switch`, `h2o-lightning`, `nvidia-nemotron-decision` (label logits), `kev` (hidden-state dot product), `laya` (ModernBERT encoder), `lfm2-d1-omni` (laya-style marker scores from a non-causal LFM2), `clef` and `cloudflare-clef-omni` (all questions decided jointly in one prompt) and `vllm-decision2` (clef's joint head, one question per prompt). The remaining type, `openbmb-minicpm-ocr-jev` (MiniCPM-OCR-Jev), scores an OCR text against the original image and one rendered from the text; every request needs both images, so without libmtmd it cannot answer anything and loads as `model_type/1 == :unknown`. ggml-org publishes them in its "Decision models" Hugging Face collection, e.g. [`ggml-org/Laya-GGUF`](https://huggingface.co/ggml-org/Laya-GGUF), [`ggml-org/Clef-Flash-GGUF`](https://huggingface.co/ggml-org/Clef-Flash-GGUF), [`ggml-org/OpenJev-GGUF`](https://huggingface.co/ggml-org/OpenJev-GGUF), [`ggml-org/vllm-d3-edge-GGUF`](https://huggingface.co/ggml-org/vllm-d3-edge-GGUF); LiquidAI publishes `d1-3B`, `d1-omni-600M` and [`d1-2B-GGUF`](https://huggingface.co/LiquidAI/d1-2B-GGUF), IBM [`granite-switch-4.1-8b-GGUF`](https://huggingface.co/ibm-granite/granite-switch-4.1-8b-GGUF), H2O.ai [`h2o-lightning-4b-gguf`](https://huggingface.co/h2oai/h2o-lightning-4b-gguf) and NVIDIA [`NVIDIA-Nemotron-3.5-Decision-8B-BF16`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16).

`lfm2-d1` is [LiquidAI/d1-3B](https://huggingface.co/LiquidAI/d1-3B) (3B, LFM2.5-VL-based, accepts a `nil` state). Upstream renamed its type from `d1` to `lfm2-d1` in the second commit of the PR that added it (#30110); a GGUF converted before that loads as `model_type/1 == :unknown` and `Decision.new/2` returns `{:error, "unsupported decision model type: d1"}` — the same refusal `llama-server` gives. Re-convert, or rewrite the `lfm2.decision.type` key to `"lfm2-d1"` (one `gguf-py` call); checked against upstream on such a file, every probability and token count agrees.

`lfm2-d1-omni` is [LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) ([`LiquidAI/d1-omni-600M-GGUF`](https://huggingface.co/LiquidAI/d1-omni-600M-GGUF); its GGUFs already say `lfm2-d1-omni`): a non-causal LFM2 trunk with a two-block decision head that scores each option at its `<|mask|>` marker, like laya. The context has no memory, so every prompt is evaluated in one batch (`:n_batch`). It accepts a `nil` state, cuts the question, each option and the state to the token budgets it was trained with, and a `noul` question can describe its sides under `"yes"`/`"no"` as well as `"true"`/`"false"`. On the example above (Q8_0, fully offloaded) it routes `billing` 0.999 and scores urgency 1.00 ("this week") but puts `angry` at 0.10; on a third complaint threatening to cancel, a bare `noul` gives 0.65 and the same question with `"yes" => "frustrated, threatening to leave", "no" => "calm, just asking"` gives 0.98. Upstream also feeds it images and audio through its `mmproj` file and libmtmd, which this build does not link.

`lfm3-d1` and `lfm3-d1-omni` are LiquidAI's [d1-2B](https://huggingface.co/LiquidAI/d1-2B) and d1-omni-2B: `lfm2-d1`'s label readout over an LFM3 trunk whose full-attention layers read the prompt both ways (sliding-window layers stay causal). The context has no memory, so every prompt is evaluated in one batch (`:n_batch`). Label codes are `A`..`Z`, then `AA`, `AB`.. past 26 options; special-token text in the input is broken with a zero-width space so it stays text; a `score` answer defaults to the median level (configurable via `:score_readout`), and `confidence` is the probability of the answer. They also support multi-label choices (`multiple: true`), `:number` grid estimation (`:range`, `:step`, `:unit`), `:abstain_below`, and `:set_size`. Both accept a `nil` state. Image-only `:box` / `:boxes` questions, d1-omni-2B's spoken questions (`instructions` as an `input_audio` part), and both models' videos need libmtmd and are refused. On the example above, d1-2B (Q8_0, fully offloaded on an M1 Max) routes `billing` 0.948, puts urgency at level 2 ("today", the median of a spread-out distribution) and `angry` at 0.50, in about 37 ms per question.

`vllm-decision2` is vllm-sr's Decision 2.0 family ([`vllm-sr/Decision-2.0-Kai-0.6B`](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) up to Vega-27B): a Qwen3 trunk whose head scores each option span against the question span, from the embeddings output. Its input is strict — the state, instructions and descriptions must be text, a map or a list, a choice needs at least 2 options, and `noul` criteria may only describe `"true"`/`"false"` — and it shares the state prefix across questions like the label types. vllm-sr's own `Decision-2.0-*-GGUF` files predate upstream support (architecture `qwen3`, type `decision2`) and fail to load here and in `llama-server` alike (`wrong number of tensors; expected 320, got 310` for Kai); convert the safetensors repo with the submodule's `convert_hf_to_gguf.py`. On the example above, Kai-0.6B (Q8_0, fully offloaded on an M1 Max) routes `billing` at only 0.61, scores urgency 1.18 and puts `angry` at 0.46, in about 34 ms per question; the larger members were not tried.

`vllm-d3` is vllm-sr's Decision 3.0 ([`vllm-sr/d3-edge`](https://huggingface.co/vllm-sr/d3-edge) and larger, GGUFs in `ggml-org/vllm-d3-*-GGUF`): pplx-decider's label readout over a non-causal Qwen3.5, so every prompt is evaluated in one batch (`:n_batch`). It accepts a `nil` state and a question without `:instructions`. On the example above, d3-edge (Q8_0, fully offloaded on an M1 Max) routes `billing` 0.992, scores urgency 1.03 and puts `angry` at 0.57, in about 17 ms per question.

Both compute `confidence` from the normalized entropy of the probabilities, add the model's per-level `score_bias` to a score's logits, and return a `legend` level that is not a string as its JSON text.

`granite-switch` is IBM's [Granite Switch 4.1](https://huggingface.co/ibm-granite/granite-switch-4.1-8b): a chat model whose decision adapter is part of the architecture, so the same loaded model serves `Decision.decide/3` and `LlamaCppEx.chat/3`. It reads one- or two-letter label codes like `lev`, up to 255 options. On the example above, the 8B Q4_K_M (fully offloaded on an M4 Max) routes `billing` 0.971, scores urgency 2.36 and puts `angry` at 0.90, in about 190 ms per question.

`h2o-lightning` is [H2O-Lightning-4B](https://huggingface.co/h2oai/h2o-lightning-4b) (Qwen3.5-4B with a merged decision LoRA). It reads the label tokens its GGUF lists, after an answer prefill, and renders its input the way the model's Python shim does (`json.dumps` text, special-token text quoted). A question may leave out `:instructions` and `:type` (`:choice` by default), a `:score` takes 1 to 255 levels, a `:noul` reads `"yes"`/`"no"` descriptions too, and a state longer than 32000 tokens keeps its first and last 16000. Use the files without `stock-` in the name; the `stock-` ones carry no decision metadata and load as a plain chat model. On the example above, Q4_K_M routes `billing` 0.954, scores urgency 1.44 and puts `angry` at 0.75, in about 77 ms per question.

Limits: text only, including for Clef Omni (upstream's image, video and audio input needs libmtmd, which this build does not link). Laya, clef, cloudflare-clef-omni, vllm-d3, lfm2-d1-omni, lfm3-d1 and lfm3-d1-omni evaluate the whole prompt in one batch (`:n_batch`, 2048 by default). A `%Decision{}` is single-process like a `Context`.

Text from the caller — the state, instructions, option and level descriptions, `:noul` criteria — is tokenized as text: `<|im_start|>`, `[SEP]` or Qwen's `<think>` in a state reach the model as the characters they are, not as the control tokens a guard model may be asked to look for (upstream breaks such text up on some decision types only). A request without such text builds the same prompt, token for token, as `llama-server`.

### Clef Flash

[Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) is a 9B
Qwen3.5-based clef model: one prompt carries the state *and every question*,
and the model decides them jointly, so the state is paid for once per request
rather than once per question. GGUFs:
[`bartowski/Cloudflare_clef-flash-GGUF`](https://huggingface.co/bartowski/Cloudflare_clef-flash-GGUF)
(Q2_K through Q8_0 and bf16; static quants, because an imatrix cannot be
calibrated on a model that generates nothing, so prefer Q4_K_M or larger — the
decision head is Q8_0 in every file) and
[`ggml-org/Clef-Flash-GGUF`](https://huggingface.co/ggml-org/Clef-Flash-GGUF).
The `mmproj-*` files in both repos are for image input, which this binding
does not link.

```elixir
{:ok, model} =
  LlamaCppEx.load_model_from_hub(
    "bartowski/Cloudflare_clef-flash-GGUF", "Cloudflare_clef-flash-Q4_K_M.gguf",
    n_gpu_layers: -1
  )

LlamaCppEx.Decision.model_type(model)
# => :clef

# Clef reads the embeddings output, so Decision.new/2 builds a context with
# embeddings on, no pooling, and n_batch = n_ubatch = min(n_ctx, 2048): the
# whole prompt (state + all questions + options) is evaluated in one batch and
# has to fit. Raise :n_ctx and :n_batch together for long states.
{:ok, decision} = LlamaCppEx.Decision.new(model, n_ctx: 8192, n_batch: 8192)

questions = [
  route: [
    type: :choice,
    instructions: "Which team should handle this?",
    criteria: [billing: nil, shipping: nil, technical: nil]
  ],
  angry: [type: :noul, instructions: "Is the customer angry?"],
  urgency: [
    type: :score,
    instructions: "How urgent is this?",
    criteria: ["can wait", "this week", "today", "right now"]
  ]
]

{:ok, %{answers: answers, usage: usage}} =
  LlamaCppEx.Decision.decide(
    decision,
    "Customer message: I was charged twice for my order last week and nobody has replied.",
    questions
  )

# Cloudflare_clef-flash-Q8_0, rounded:
usage           # => %{input_tokens: 324, output_tokens: 0}  — one prompt for all three
answers.route   # => %{type: :choice, choice: :billing, confidence: 0.966,
                #      probabilities: %{billing: 0.977, shipping: 0.014, technical: 0.008}}
answers.angry   # => %{type: :noul, noul: 0.420}
answers.urgency # => %{type: :score, score: 2.209, confidence: 0.209,
                #      probabilities: %{0 => 0.029, 1 => 0.156, 2 => 0.393, 3 => 0.423}, ...}

# The state can be a chat transcript; the same engine serves every request.
{:ok, %{answers: answers}} =
  LlamaCppEx.Decision.decide(
    decision,
    %{"messages" => [%{"role" => "user", "content" => "The app crashes when I open the settings page on Android 15."}]},
    questions
  )

answers.route.choice   # => :technical  (0.990)
answers.angry.noul     # => 0.022
```

#### More clef examples

All numbers below are `Cloudflare_clef-flash-Q8_0` on an M1 Max (Metal),
rounded; each request is one forward pass over one prompt.

**A record as the state.** A map is given to the model as JSON text, so a
database row or an API payload works as is:

```elixir
order = %{
  "order_id" => "A-10492",
  "items" => [%{"sku" => "KB-77", "qty" => 2, "price" => 129.0}],
  "shipping_country" => "DE",
  "payment" => %{"method" => "card", "attempts" => 3, "last_error" => "insufficient_funds"},
  "customer_note" => "Please ship before Friday, it's a birthday gift."
}

{:ok, %{answers: a, usage: %{input_tokens: 408}}} =
  LlamaCppEx.Decision.decide(decision, order,
    payment_ok: [type: :noul, instructions: "Did the payment succeed?"],
    risk: [
      type: :score,
      instructions: "How likely is this order to be fraudulent?",
      criteria: ["very unlikely", "unlikely", "possible", "likely"]
    ],
    action: [
      type: :choice,
      instructions: "What should happen next?",
      criteria: [
        ship: "ship the order as is",
        retry_payment: "ask the customer to retry the payment",
        manual_review: "hold for a human to review"
      ]
    ]
  )

a.payment_ok.noul    # => 0.022
a.risk.score         # => 1.198  (legend 1 = "unlikely"; probabilities 0.17 / 0.55 / 0.19 / 0.09)
a.action.choice      # => :retry_payment  (0.954; ship 0.007, manual_review 0.039)
```

**Moderation as one `choice`.** Describe the categories; a single described
choice reads a veiled threat that a bare yes/no question does not (the same
first message scores `noul` 0.02 on "Does the message contain harassment,
threats or hate speech?"):

```elixir
category = [
  type: :choice,
  instructions: "Classify the message.",
  criteria: [
    ok: "normal message",
    spam: "spam or advertising",
    threat: "threat or intimidation",
    hate: "hate speech"
  ]
]

for msg <- messages do
  {:ok, %{answers: %{category: c}}} = LlamaCppEx.Decision.decide(decision, msg, category: category)
  {c.choice, c.probabilities[c.choice]}
end
```

| message | choice |
|---|---|
| "If I see you at the office tomorrow you'll regret it." | `:threat` 0.68 |
| "I know where you live. Watch your back." | `:threat` 0.96 |
| "You people are subhuman and should be wiped out." | `:hate` 0.87 |
| "Super Produkt, schnelle Lieferung. Danke!" | `:ok` 0.93 |
| "BUY CHEAP WATCHES NOW!!! visit w4tch-deals.example" | `:spam` 0.98 |

**RAG verification.** Grade a generated answer against the passage it was
supposed to come from. Prose with a natural shape is better given as text than
as a map: "does the passage contain the information needed to answer the
question?" on `"Question: ...\n\nPassage: ..."` scores 0.92, the same content
as `%{"question" => ..., "passage" => ...}` 0.29, and an unrelated passage
0.02.

```elixir
passage = "Physical goods can be returned within 30 days of delivery. Digital purchases are final and cannot be refunded once downloaded."
question = "What is the refund window for digital purchases?"

grade = fn draft ->
  state = "Question: #{question}\n\nPassage: #{passage}\n\nDraft answer: #{draft}"

  {:ok, %{answers: a}} =
    LlamaCppEx.Decision.decide(decision, state,
      grounded: [type: :noul, instructions: "Is the draft answer supported by the passage?"],
      quality: [
        type: :score,
        instructions: "How good is the draft answer?",
        criteria: ["wrong", "partly wrong", "mostly right", "correct"]
      ]
    )

  {a.grounded.noul, a.quality.score}
end

grade.("You can get a refund on digital purchases within 30 days.")
# => {0.019, 0.141}   — "wrong" at 0.91

grade.("Digital purchases cannot be refunded once downloaded; only physical goods have a 30-day window.")
# => {0.956, 2.714}   — "correct" at 0.83
```

**Route or escalate.** `confidence` is the answer's margin, so a threshold turns
the model into a classifier that knows when to hand off:

```elixir
route = [
  type: :choice,
  instructions: "Which team should handle this?",
  criteria: [billing: nil, shipping: nil, technical: nil]
]

assign = fn ticket ->
  {:ok, %{answers: %{route: r}}} = LlamaCppEx.Decision.decide(decision, ticket, route: route)
  if r.confidence >= 0.8, do: r.choice, else: {:human, r.choice, r.confidence}
end

assign.("I was charged twice for my order last week and nobody has replied.")
# => :billing                     (0.94)
assign.("Where is my package? Tracking has not updated in 6 days.")
# => :shipping                    (0.94)
assign.("The app crashes when I open the settings page on Android 15.")
# => :technical                   (0.98)
assign.("I want to change my shipping address and also my card was declined, not sure which is the issue.")
# => {:human, :shipping, 0.495}   — genuinely ambiguous, so it goes to a person
```

Clef specifics: a `choice` takes up to 255 options and shows them to the model
sorted by key (answers still come back under the keys you gave); the questions
of one request are decided together, so their order is visible to the model —
pass a keyword list, not a map, when it matters — and so are each other: in
the RAG example, the relevance question above scores 0.06 *in the same
request* as the bad draft, against 0.92 on its own, because the wrong draft is
in the prompt the model reads for every question. Put a
judgement that must not see the others in its own request. On an M1 Max the
three questions of the first example take ~0.7 s on Metal and ~5.6 s on the
CPU build at Q8_0 (one 324-token prompt). The opt-in
`test/decision_clef_test.exs` runs against this model
(`LLAMA_SMOKE_DECISION_CLEF_MODEL`, tag `:decision_clef`).

## Logging

llama.cpp, ggml and the chat-template code write their own log lines to stderr. `LlamaCppEx.set_log_level/1` sets the lowest level printed: `:debug`, `:info` (the default: everything except llama.cpp's DEBUG lines), `:warning`, `:error` or `:none`. Set it in config to have it applied when the application starts, before any backend or model is initialized:

```elixir
# config/config.exs
config :llama_cpp_ex, log_level: :warning
```

Installing the precompiled NIF on an OTP patch release older than 29.0.6, 28.5.0.6 or 27.3.4.17 may log `Invalid option {max_header_size,65536} ignored`. That comes from `httpc` and is harmless: elixir_make sets the option because those OTP releases and newer limit response headers to 10 KB, which GitHub's download redirects can exceed.

## Lower-level API

For fine-grained control over the inference pipeline:

```elixir
# Tokenize
{:ok, tokens} = LlamaCppEx.Tokenizer.encode(model, "Hello world")
{:ok, text} = LlamaCppEx.Tokenizer.decode(model, tokens)

# Create context and sampler separately
{:ok, ctx} = LlamaCppEx.Context.create(model, n_ctx: 4096)
{:ok, sampler} = LlamaCppEx.Sampler.create(model, temp: 0.7, top_p: 0.9)

# Run generation with your own context
{:ok, tokens} = LlamaCppEx.Tokenizer.encode(model, "The answer is")
{:ok, text} = LlamaCppEx.Context.generate(ctx, sampler, tokens, max_tokens: 100)

# Model introspection
LlamaCppEx.Model.desc(model)          # "llama 7B Q4_K - Medium"
LlamaCppEx.Model.n_params(model)      # 6_738_415_616
LlamaCppEx.Model.chat_template(model) # "<|im_start|>..."
LlamaCppEx.Tokenizer.vocab_size(model) # 32000
```

## Server (Continuous Batching)

For concurrent inference, `LlamaCppEx.Server` manages a shared model/context with a slot pool and continuous batching:

```elixir
{:ok, server} = LlamaCppEx.Server.start_link(
  model_path: "model.gguf",
  n_gpu_layers: -1,
  n_parallel: 4,
  n_ctx: 8192
)

# Synchronous
{:ok, text} = LlamaCppEx.Server.generate(server, "Once upon a time", max_tokens: 100)

# Streaming
LlamaCppEx.Server.stream(server, "Tell me a story", max_tokens: 200)
|> Enum.each(&IO.write/1)
```

Multiple callers are batched into a single forward pass per tick, improving throughput under load.

### Prefix Caching

The server caches KV state between requests (on by default) and shares it **across slots**: with unified KV (`kv_unified: true`, the default) a system prompt prefilled by any slot is adopted by every other slot via a metadata-only copy, so it is computed once, ever. Requests carrying a `:session` term stick to their slot under concurrency, keeping conversations on their cached prefix:

```elixir
{:ok, server} = LlamaCppEx.Server.start_link(
  model_path: "model.gguf",
  n_parallel: 4,
  cache_prompt: true,        # default: true; also overridable per request
  prompt_cache_ram_mb: 1024  # optional level-2 RAM cache for evicted prefixes (default: 0 = off)
)

{:ok, text} = LlamaCppEx.Server.generate(server, prompt, session: "conversation-42")
```

Benchmark (8 interleaved conversations × 4 turns on 4 slots, shared system prompt): **TTFT median 115 → 35.5 ms (3.2x)** at a ~75% prefix-cache hit ratio.

Notes:

- Hybrid GDN models (e.g. Qwen 3.5/3.6) only hit on exact-prefix continuations; dense-attention models additionally get partial-prefix and cross-slot hits.
- If a chat template rewrites history (e.g. stripping thinking blocks), cache hits silently degrade — the server emits `[:llama_cpp_ex, :server, :prefix_instability]` telemetry when it detects this.

### Chat Completions via the Server

`chat_completion/3` and `stream_chat_completion/3` accept a running server in place of a `%Model{}` — templating and tokenization happen in the caller, and the multi-turn prompt benefits from the prefix cache (**1.6x faster** than the stateless path over a 4-turn conversation):

```elixir
{:ok, completion} =
  LlamaCppEx.chat_completion(server, messages, max_tokens: 200, session: "conversation-42")
```

### Backpressure & Cancellation

- `max_queue: n` bounds the request queue; overflow returns `{:error, :queue_full}` immediately and streams emit a single `{:error, :queue_full}` element (default: `0`, unlimited).
- Halting a stream early (`Enum.take/2`, consumer exit) cancels generation and frees the slot right away instead of decoding to `max_tokens`; `LlamaCppEx.Server.cancel/2` is also available explicitly.
- Sampling options (`:temp`, `:seed`, `:grammar`, ...) can be set per request, overriding the server defaults.

### Batching Strategies

Choose how the token budget is split between generation and prompt processing:

```elixir
# Default: generation latency optimized
batch_strategy: LlamaCppEx.Server.Strategy.DecodeMaximal

# Throughput optimized (batch processing)
batch_strategy: LlamaCppEx.Server.Strategy.PrefillPriority

# Fair split (mixed workloads)
batch_strategy: LlamaCppEx.Server.Strategy.Balanced
```

### Pre-Tokenized API

Tokenize outside the GenServer to reduce contention under concurrent load:

```elixir
model = LlamaCppEx.Server.get_model(server)
{:ok, tokens} = LlamaCppEx.Tokenizer.encode(model, prompt)
{:ok, text} = LlamaCppEx.Server.generate_tokens(server, tokens, max_tokens: 100)
```

### llama.cpp Optimizations

Pass llama.cpp optimization parameters directly:

```elixir
{:ok, server} = LlamaCppEx.Server.start_link(
  model_path: "model.gguf",
  n_parallel: 8,
  n_ctx: 32768,

  # KV cache quantization — 2x memory savings, identical output
  type_k: :q8_0,
  type_v: :q8_0,

  # Flash attention — faster prefill
  flash_attn: :enabled
)
```

These also work with the high-level API:

```elixir
{:ok, text} = LlamaCppEx.generate(model, "Hello",
  max_tokens: 256,
  type_k: :q8_0,
  type_v: :q8_0,
  flash_attn: :enabled
)
```

See [Performance Guide](docs/performance.md) for all available parameters including RoPE context extension, GPU offload control, attention type, and more.

## Multiple Models (ModelManager)

`LlamaCppEx.ModelManager` keeps several models resident at once and routes requests to them by id. It reuses the HuggingFace Hub downloader and the batching `Server`, and adds named load/unload, capability-based routing, and an advisory memory budget.

Add `LlamaCppEx.ModelSupervisor` to your application's supervision tree (it starts a `Registry`, a `DynamicSupervisor`, and the manager):

```elixir
children = [
  {LlamaCppEx.ModelSupervisor,
   memory_budget: :auto,
   models: [
     # Server-backed (batching + streaming), marked as the default route
     {"chat", {:hub, "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf"},
      n_gpu_layers: -1, default: true},
     # Embedding model — :embed capability auto-selects :direct mode
     {"embed", {:path, "/models/nomic-embed.gguf"}, capabilities: [:embed]}
   ]}
]
```

For scripts or IEx, start it directly and load at runtime:

```elixir
{:ok, _sup} = LlamaCppEx.ModelSupervisor.start_link([])

# Download from the Hub (cached in ~/.cache/llama_cpp_ex/models/) and keep resident
{:ok, "chat"} = LlamaCppEx.ModelManager.load(
  "chat", {:hub, "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf"}, n_gpu_layers: -1
)
# Or from a local path
{:ok, "embed"} = LlamaCppEx.ModelManager.load(
  "embed", {:path, "/models/nomic-embed.gguf"}, capabilities: [:embed]
)

# Route by id
{:ok, text} = LlamaCppEx.ModelManager.generate("chat", "Once upon a time", max_tokens: 100)
LlamaCppEx.ModelManager.stream("chat", "Tell me a story") |> Enum.each(&IO.write/1)
{:ok, reply} = LlamaCppEx.ModelManager.chat("chat", [%{role: "user", content: "Hi!"}])
{:ok, vector} = LlamaCppEx.ModelManager.embed("embed", "text to embed")

# Route to the default model
{:ok, text} = LlamaCppEx.ModelManager.generate(:default, "Hello")

# Inspect and manage
LlamaCppEx.ModelManager.list()        # sanitized views, no raw refs
LlamaCppEx.ModelManager.loaded?("chat")
LlamaCppEx.ModelManager.unload("chat")  # stops the backing server, frees memory
```

### Loading and concurrency

`ModelManager` is a **node-wide singleton** — run one `ModelSupervisor` per node. The client API targets the manager by module name, and the backing `Registry`/`DynamicSupervisor` use fixed names, so a second instance is refused at startup.

`load/3` blocks the *calling* process until the model is ready (returning `{:ok, id}` or `{:error, reason}`), but the slow work — the Hub download and the native model load — runs in a supervised `Task`, **not** on the manager process. So a long load never blocks other lifecycle calls: a concurrent `load/3`, an `unload/1`, a `set_default/1`, or reads like `list/0`/`info/1` all proceed while it runs. A model in flight shows `status: :loading`, and re-loading the same id returns `{:error, :already_loaded}`. The memory-budget check and the ETS commit are serialized on the manager, so resident models are always accounted for.

### Backing modes

- **`:server`** (default for generation/chat) — backs the model with a supervised `LlamaCppEx.Server`, so you get continuous batching, streaming, prefix caching, and telemetry.
- **`:direct`** (auto-selected when `:embed` is in `:capabilities`) — holds the model and runs stateless calls. Required for embeddings, since the server has no embedding path.

Override with `mode: :server | :direct`.

### GPU placement

All of llama.cpp's placement options pass straight through `load/3` (per model) to `Model.load/2`/`Server.start_link/1`:

| Option | Meaning |
|---|---|
| `:n_gpu_layers` | Layers to offload (`-1` = all, `0` = CPU only) |
| `:split_mode` | `:none` (single GPU), `:layer` (split layers across GPUs), `:row` (split tensor rows) |
| `:tensor_split` | A **list of per-device proportions** — one float per GPU, indexed by device order. Zeros exclude a device. |
| `:main_gpu` | Primary device: the single GPU under `:none`, or the device holding non-split tensors under `:layer` |

`:tensor_split` is the "array of GPUs": it's a weight per device (llama.cpp normalizes the values), **not** a list of indices. Device order follows `CUDA_VISIBLE_DEVICES`. See [docs/multi-gpu.md](docs/multi-gpu.md) for a full multi-GPU guide and verification steps.

```elixir
# Pin a model to one specific GPU
LlamaCppEx.ModelManager.load("a", {:path, m}, n_gpu_layers: -1, split_mode: :none, main_gpu: 5)

# Spread one big model across all 8 GPUs equally
LlamaCppEx.ModelManager.load("big", {:path, m},
  n_gpu_layers: -1, split_mode: :layer,
  tensor_split: [1, 1, 1, 1, 1, 1, 1, 1]
)

# Use only a subset — e.g. "big" on GPUs 0–3, "embed" on GPUs 4–7
LlamaCppEx.ModelManager.load("big", {:path, m1},
  n_gpu_layers: -1, split_mode: :layer,
  tensor_split: [1, 1, 1, 1, 0, 0, 0, 0]
)

LlamaCppEx.ModelManager.load("embed", {:path, m2},
  capabilities: [:embed], n_gpu_layers: -1, split_mode: :layer,
  tensor_split: [0, 0, 0, 0, 1, 1, 1, 1]
)
```

> On a multi-GPU box, `memory_budget: :auto` reads each card's free VRAM and tracks placement per device — `:tensor_split` and `:main_gpu` are accounted for (see Memory budget below).

### Memory budget

`:memory_budget` is **placement-aware** — it knows whether a model lands in RAM or on specific GPUs (from `:n_gpu_layers`/`:split_mode`/`:tensor_split`/`:main_gpu`) and checks each pool independently. It accepts:

- `:infinity` (default) — no limit.
- an **integer** — a single combined pool (RAM + all VRAM count against one number).
- `:auto` — RAM ≈ 80% of system memory, and **per-GPU VRAM from each card's free memory** (via `LlamaCppEx.devices/0`).
- a map `%{ram: …, vram: …}` — explicit per-device limits. `vram` is a list `[b0, b1, …]` indexed by GPU, or a map `%{gpu_index => bytes}`; `ram`/`vram` may be `:auto` or `:infinity`.

The manager estimates footprint from GGUF size (plus a coarse KV-cache estimate for `:server` mode) and **refuses** over-budget loads, naming the device that didn't fit:

```elixir
# combined (integer) budget
{:error, {:insufficient_memory, device: :total, required: r, available: a}} = ...

# per-device (:auto / map) budget — e.g. GPU 3 is full
{:error, {:insufficient_memory, device: {:gpu, 3}, required: r, available: a}} =
  LlamaCppEx.ModelManager.load("too-big", {:path, "70b.gguf"}, n_gpu_layers: -1, main_gpu: 3)
```

`device` is `:total` (combined), `:ram`, or `{:gpu, index}`. There is no automatic eviction — unload a model yourself to make room. `LlamaCppEx.devices/0` lists each GPU's `:memory_total`/`:memory_free` and its `:gpu_index` (the same index space as `:tensor_split`).

> **Coarse estimation:** footprint is advisory. Partial offload (`0 < n_gpu_layers < n_layers`) is treated as fully on GPU; compute buffers and fragmentation aren't modeled.

### Unloading and memory reclamation

Model cleanup is garbage-collection based. `unload/1` stops the backing server (dropping its context and model references) and forces a GC. Because reclamation is by GC, **any caller still holding a `%LlamaCppEx.Model{}` obtained via `fetch_model/1` keeps the model alive** past `unload/1` — prefer id-based routing and avoid holding raw refs.

## Speculative decoding (MTP, DFlash)

`LlamaCppEx.MTP` drives upstream's `common_speculative` loop: a drafter proposes
several tokens, the target verifies them in one batched decode, and greedy
output is the target's own (up to the batch-width rounding noted in the
`MTPSidecarTest` comments — upstream's server diverges from its own plain decode
at the same places). Three drafters are supported through `:type`:

- `:mtp` (default) — a Multi-Token Prediction head (upstream PR
  [#22673](https://github.com/ggml-org/llama.cpp/pull/22673)), inside the
  target GGUF or in a sidecar passed as `:draft_model`.
- `:dflash` — a DFlash / DFlash 2 block-diffusion drafter: a separate small
  GGUF (architecture `dflash`) that drafts a whole block in one pass from the
  target's hidden states. Pass it as `:draft_model`.
- `:dspark` — DSpark (DFlash plus a Markov head), the same way.

```elixir
{:ok, target} = LlamaCppEx.load_model("Qwen3.8-27B-Q4_K_M.gguf", n_gpu_layers: -1)
{:ok, drafter} = LlamaCppEx.load_model("Qwen3.8-27B-DFlash2-Q4_K_M.gguf", n_gpu_layers: -1)
{:ok, spec} = LlamaCppEx.MTP.init(target, type: :dflash, draft_model: drafter, n_draft: 7)
```

**Measured.** 256-token greedy chat completions (thinking off), four prompts
run twice, median decode rate; `bench/spark_spec.exs` reproduces it on either
machine:

| Qwen3.8-27B (dense, hybrid SSM) | GB10, NVFP4 MID-HIGH | M1 Max, Q4_K_M + sidecar head |
|---|---|---|
| plain | 14.3 tok/s | 12.7 tok/s |
| MTP `n_draft: 2` | 26.8 (1.87×, 76% accepted) | 22.1 (1.75×) |
| MTP `n_draft: 3` | 28.6 (2.00×) | 24.8 (1.96×) |
| DFlash 2 `n_draft: 7` | **44.2 (3.10×, 42% accepted)** | **31.8 (2.53×)** |

| Qwen3.6-35B-A3B (MoE, hybrid SSM) | GB10, UD-Q4_K_M | M1 Max, UD-Q4_K_XL |
|---|---|---|
| plain | 68.3 tok/s | 55.4 tok/s |
| MTP `n_draft: 1` | 86.9 (1.27×) | 69.3 (1.25×) |
| MTP `n_draft: 2` | **96.7 (1.42×)** | **74.5 (1.34×)** |
| MTP `n_draft: 3` | 91.6 (1.34×) | 73.5 (1.33×) |

| Qwen4-35B-A3B (MoE, hybrid SSM), UD-Q4_K_XL | GB10, built-in head | M1 Max, sidecar Q8_0 head |
|---|---|---|
| plain | 55.0 tok/s | 43.8 tok/s |
| MTP `n_draft: 1` | 81.5 (1.48×, 90% accepted) | 55.8 (1.28×, 90%) |
| MTP `n_draft: 2` | 92.4 (1.68×, 79%) | **62.7 (1.43×, 83%)** |
| MTP `n_draft: 3` | **96.2 (1.75×, 72%)** | 62.1 (1.42×, 70%) |

The Qwen4 rows use the MTP head Qwen updated on 2026-12-07 and were measured
differently from the two tables above: three prompts, 256 greedy tokens,
thinking off, three runs on GB10 and two on M1 Max, at llama.cpp `de96f03cd`.
The rate is end to end, prompt evaluation included, from one model load per
machine, so compare the ratios rather than the rates.

- **A Qwen4 GGUF downloaded before 2026-12-07 carries the previous head.** On
  M1 Max that head accepted 54% of its drafts at `n_draft: 3` (54.4 tok/s,
  1.24×) against 70% for the updated one; at `n_draft: 1` the two are equal.
  The updated sidecar passed as `draft_model:` overrides the built-in head, so
  an older target does not have to be downloaded again.
- **Built-in and sidecar heads are equivalent.** On GB10 the updated sidecar
  (Q8_0) measured 80.7 / 89.5 / 95.3 tok/s at `n_draft` 1 / 2 / 3, within 3%
  of the built-in head.

- **DFlash 2 is the fastest drafter where one exists for the model** — 3.1× on
  GB10, against 2.0× for the same checkpoint's MTP head and 1.8× for DSpark
  (`magnitudedev/Qwen3.8-27B-DSpark-GGUF`, measured through upstream's
  `llama-server`). Its `n_draft` caps at the drafter's block size minus one (7
  for these), which is also where it measured best.
- **MTP wants `n_draft: 2–3` on a dense model and 2 on Qwen3.6's sparse MoE**,
  where only ~3B parameters move per token and a wider verify reads more
  experts. Qwen4's updated head still accepts 70% of its drafts at 3, so 3 is
  as fast as 2 or faster there.
- Within 2–5% of upstream's `llama-server` with the same drafters, on GB10.

These numbers postdate a rollback fix: hybrid targets used to save their whole
recurrent state every iteration and re-decode the accepted prefix on every
partial accept, which made MTP a net loss on Apple Silicon and held GB10 to
~1.5×. `MTP.init/2` now gives the target context one recurrent snapshot per
draft position (`n_rs_seq`), as upstream's server does, and `stats/1`'s
`timing_us.ckpt` stays zero.

### Other speculative types (EAGLE-3, n-gram)

Upstream also implements `draft-eagle3` and several n-gram self-speculation
modes behind the same API, plus `--spec-default`, which stacks n-gram
speculation on top of a model-based drafter. Those are not exposed here.

### Drafters

- [`z-lab/Qwen3.8-27B-DFlash2-GGUF`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2-GGUF)
  — DFlash 2 for Qwen3.8-27B (Q4_K_M 1.1 GB). Pairs with any quantization of
  the target, NVFP4 included.
- [`unsloth/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
  — `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.9 GB) for Meta's Muse
  Glimmer 1.5. On M1 Max with `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, 200
  greedy tokens of code, end to end: plain 11.8 tok/s, `n_draft: 4` 33.6
  (2.8×), `n_draft: 15` 45.7 (3.9×, 60% accepted), output identical to plain
  decode.

### Models with MTP heads

- [`ggml-org/Qwen3.8-27B-GGUF`](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF) — **sidecar layout**: the target (`Qwen3.8-27B-Q4_K_M.gguf`, ~18 GB) carries *no* head, and `mtp-Qwen3.8-27B-Q4_0.gguf` (~1.6 GB) carries nothing else. Load both and pass the head as `draft_model:`.
- [`ggml-org/gemma-4-E4B-it-GGUF`](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF) — **sidecar layout**: the target (`gemma-4-E4B-it-Q4_K_M.gguf`) is `gemma4` with *no* nextn head; `mtp-gemma-4-E4B-it-Q8_0.gguf` is a separate `gemma4-assistant` sidecar. Same `draft_model:` API. llama.cpp requires the target as `ctx_other` for `gemma4-assistant`; `MTP.init/2` always passes it (Qwen's constructor ignores it).
- [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — the head is **built into every quant** (files uploaded since 2026-12-07 carry Qwen's updated head), and `MTP/mtp-Qwen4-35B-A3B-*.gguf` are the same head as sidecars. The quants are split GGUFs: pass the first shard. [`ggml-org/Qwen4-35B-A3B-GGUF`](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) ships `mtp-Qwen4-35B-A3B-*.gguf` sidecars as well.
- [`ggml-org/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-MTP-GGUF) (recommended: `Q4_K_M`, ~21 GB)
- [`ggml-org/Qwen3.6-27B-MTP-GGUF`](https://huggingface.co/ggml-org/Qwen3.6-27B-MTP-GGUF)
- [`unsloth/Qwen3.6-35B-A3B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF)

For trying MTP out, or for running the `:mtp` test suite, the small Qwen 3.5 MTP
builds are far cheaper than any of the above and carry the same `nextn` layers:

- [`unsloth/Qwen3.5-0.8B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF) (`Q8_0`, ~0.8 GB — what this repo's MTP suite runs against)
- [`unsloth/Qwen3.5-4B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF)

Acceptance on a 0.8B target is not representative of production throughput —
drafting is nearly as expensive as decoding at that size — so use these to
exercise the path, not to measure it.

A regular (non-MTP) quant will fail at `LlamaCppEx.MTP.init/2` — some GGUF in the pair must contain the MTP head's tensors. To check a file before loading it, look for a `*.nextn_predict_layers` key and `blk.N.nextn.*` tensors in its metadata. The E4B sidecar also has those, and is additionally a `gemma4-assistant` architecture. When the publisher ships the head separately, that sidecar is the file with the head tensors and the target legitimately has none; pass it as `draft_model:` rather than looking for a combined build.

The model must also be loaded with `load_mtp: true` (see below). Upstream gates those tensors behind a load-time flag that defaults to off, and they cannot be attached afterwards, so `MTP.init/2` refuses a model loaded without it rather than letting the omission surface later as `verify decode failed: code=-1`.

> **Do not reuse a session straight after abandoning a stream.** Cancellation is asynchronous and unacknowledged, and a session's two contexts are shared by every call on it, so starting the next `generate/3` immediately can put a second writer on a KV cache the cancelled draft loop has not released — which aborts the VM. Let an abandoned stream reach a terminal event, or build a fresh session. Tracked in the v0.8.42 changelog.

### Usage

#### Minimal: stream a single response

```elixir
:ok = LlamaCppEx.init()

{:ok, model} =
  LlamaCppEx.load_model(
    Path.expand("~/Downloads/Qwen3.6-35B-A3B-MTP-Q4_K_M.gguf"),
    n_gpu_layers: 999,
    # Required. Upstream defaults this off so non-speculative callers do not pay
    # for the MTP head's tensors, and they cannot be attached to an
    # already-loaded model, so MTP.init/2 refuses a model loaded without it.
    load_mtp: true
  )

# Build the speculative session once — it owns a target context and a
# separate MTP draft context on the *same* model file (no extra download).
{:ok, mtp} = LlamaCppEx.MTP.init(model, n_draft: 3, n_ctx: 8192)

mtp
|> LlamaCppEx.MTP.stream("Write a haiku about the sea:", max_tokens: 256)
|> Stream.each(&IO.write/1)
|> Stream.run()

# Final stats (also returned via the {:done, stats} stream event)
stats = LlamaCppEx.MTP.stats(mtp)
IO.puts("\nacceptance: #{Float.round(stats.acceptance_rate * 100, 1)}%  " <>
        "throughput: #{Float.round(stats.tokens_per_sec, 1)} tok/s")
```

#### Sidecar head: Qwen 3.8 (`-hf` target + `-hfd` draft)

Same session API, two files. This is what upstream's
`llama serve -hf ggml-org/Qwen3.8-27B-GGUF --spec-type draft-mtp` resolves to
once it has downloaded the pair — the flag makes upstream fetch the `mtp-*`
sidecar and build the draft context against it instead of against the target.

```elixir
:ok = LlamaCppEx.init()

# The target carries no MTP head at all: Model.n_layer_nextn/1 returns 0 for it.
{:ok, target} =
  LlamaCppEx.load_model(
    Path.expand("~/Downloads/Qwen3.8-27B-Q4_K_M.gguf"),
    n_gpu_layers: 999,
    load_mtp: true
  )

# The sidecar carries nothing *but* the head — ~1.6 GB against the target's 18.
{:ok, head} =
  LlamaCppEx.load_model(
    Path.expand("~/Downloads/mtp-Qwen3.8-27B-Q4_0.gguf"),
    n_gpu_layers: 999,
    load_mtp: true
  )

# n_draft: 1 — see the Qwen 3.8 performance note above. Acceptance is 75% here
# and falls off fast, and every iteration pays a recurrent-state snapshot.
{:ok, mtp} = LlamaCppEx.MTP.init(target, draft_model: head, n_draft: 1, n_ctx: 8192)

{:ok, text} = LlamaCppEx.MTP.generate(mtp, "Explain MTP in one paragraph.", max_tokens: 200)

stats = LlamaCppEx.MTP.stats(mtp)
IO.puts("acceptance: #{Float.round(stats.acceptance_rate * 100, 1)}%  " <>
        "ckpt: #{div(stats.timing_us.ckpt, 1000)}ms of #{div(stats.timing_us.total, 1000)}ms")
```

`MTP.init/2` refuses the mismatched pairings before building anything: a sidecar
loaded without `load_mtp: true`, an ordinary model passed as `:draft_model`, and
a head whose hidden width does not match the target's — that last one because
upstream compares the two with a `GGML_ASSERT`, which aborts the VM rather than
failing the call.

#### Sidecar head: Gemma4 E4B (`gemma4` target + `gemma4-assistant` draft)

Same `draft_model:` API as Qwen 3.8, two files. llama.cpp requires the target
as `ctx_other` for `gemma4-assistant`. `MTP.init/2` always passes it.

```elixir
:ok = LlamaCppEx.init()

{:ok, target} =
  LlamaCppEx.load_model(
    Path.expand("~/Downloads/gemma-4-E4B-it-Q4_K_M.gguf"),
    n_gpu_layers: 999,
    load_mtp: true
  )

{:ok, head} =
  LlamaCppEx.load_model(
    Path.expand("~/Downloads/mtp-gemma-4-E4B-it-Q8_0.gguf"),
    n_gpu_layers: 999,
    load_mtp: true
  )

{:ok, mtp} = LlamaCppEx.MTP.init(target, draft_model: head, n_draft: 3, n_ctx: 8192)

{:ok, text} = LlamaCppEx.MTP.generate(mtp, "Explain MTP in one paragraph.", max_tokens: 200)
IO.puts(text)
```

#### Synchronous generate (collect to a string)

```elixir
{:ok, mtp} = LlamaCppEx.MTP.init(model, n_draft: 3, n_ctx: 4096)

{:ok, text} =
  LlamaCppEx.MTP.generate(mtp, "Explain monads to a Go programmer:",
    max_tokens: 200,
    temp: 0.7,
    top_p: 0.95,
    seed: 42
  )

IO.puts(text)
```

#### Reuse a session across multiple prompts

`MTP.init/2` allocates two `llama_context`s and the speculative state. It's the expensive bit. Reuse the same `%MTP{}` value across calls — KV caches are cleared at the start of each `stream/3` / `generate/3`:

```elixir
{:ok, mtp} = LlamaCppEx.MTP.init(model, n_draft: 3, n_ctx: 8192)

for q <- ["What is Elixir?", "What is OTP?", "What is BEAM?"] do
  IO.puts("\n> #{q}")
  mtp |> LlamaCppEx.MTP.stream(q, max_tokens: 150) |> Stream.each(&IO.write/1) |> Stream.run()
end

# Counters are cumulative across all calls on this session.
LlamaCppEx.MTP.stats(mtp) |> IO.inspect(label: "cumulative")
```

#### Watch stats live from a separate process

`MTP.stats/1` is lock-free, so a sibling process can poll it while a stream is in flight — handy for Phoenix LiveView dashboards:

```elixir
parent = self()

gen_task =
  Task.async(fn ->
    mtp
    |> LlamaCppEx.MTP.stream("Generate a 500-line Python implementation of A*:",
      max_tokens: 1024,
      temp: 0.7
    )
    |> Enum.into("")
    |> then(&send(parent, {:done, &1}))
  end)

# Sample every 200 ms while the generation runs.
Stream.repeatedly(fn ->
  Process.sleep(200)
  s = LlamaCppEx.MTP.stats(mtp)
  IO.puts(
    "iters=#{s.iters}  emitted=#{s.tokens_emitted}  " <>
      "accept=#{Float.round(s.acceptance_rate * 100, 1)}%  " <>
      "tok/s=#{Float.round(s.tokens_per_sec, 1)}"
  )
end)
|> Stream.take_while(fn _ -> not Task.yield(gen_task, 0) |> match?({:ok, _}) end)
|> Stream.run()

Task.await(gen_task, :infinity)
```

For in-band progress events (no separate process), use `stream_events/3` with `emit_stats_every`:

```elixir
mtp
|> LlamaCppEx.MTP.stream_events("Write a sonnet:",
  max_tokens: 400,
  emit_stats_every: 32
)
|> Enum.each(fn
  {:token, _id, text} -> IO.write(text)
  {:stats, s}        -> IO.puts("\n[stats] accept=#{Float.round(s.acceptance_rate * 100, 1)}%")
  {:done, _final}    -> IO.puts("\n[done]")
  {:eog, _}          -> IO.puts("\n[eog]")
end)
```

### Options

`LlamaCppEx.MTP.init/2`:

  * `:type` — `:mtp` (default), `:dflash` or `:dspark`. The last two need the
    drafter GGUF as `:draft_model`.
  * `:draft_model` — a separate `%LlamaCppEx.Model{}`: a DFlash/DSpark drafter,
    or an MTP sidecar head loaded with `load_mtp: true`.
  * `:n_draft` — draft tokens proposed per iteration (default `3`). The optimum
    is model- and hardware-shaped, so measure it: for MTP, `2–3` on a dense
    model and `2` on a sparse MoE on both GB10 and M1 Max; for DFlash 2, the
    drafter's block size minus one (`7`), which is also its cap.
  * `:n_ctx`, `:n_threads`, `:flash_attn`, `:type_k`/`:type_v`, `:offload_kqv`, … — any `LlamaCppEx.Context` option; applied to both target and draft contexts.

`LlamaCppEx.MTP.stream/3`:

  * `:max_tokens` (default `256`), plus all sampling options (`:temp`, `:top_k`, `:top_p`, `:min_p`, `:seed`, `:penalty_*`, `:grammar`).
  * `:emit_stats_every` — when set, periodic `{:stats, _}` events become available via `stream_events/3`.

### Caveats

- Upstream currently requires `n_parallel = 1` for MTP; this binding mirrors that. Use `LlamaCppEx.Server` for concurrent non-MTP inference, or stick to a single MTP session at a time.
- Prompt prefill is somewhat slower with MTP than without (the MTP head also processes the prompt). The win shows up at decode time.

See [`examples/mtp_speculative.exs`](examples/mtp_speculative.exs) for a runnable demo with full timing breakdown.

## Benchmarks

Each subsection names its own hardware and backend — the numbers below span
Apple Silicon (Metal) and NVIDIA (CUDA) and are not comparable across sections
unless they say so. Unless noted otherwise, `n_gpu_layers: -1`.

### Single-model generation speed

Apple M4 Max (64 GB), Metal backend.

| Model | Quantization | Tokens/sec |
|-------|-------------|------------|
| Llama 3.2 3B Instruct | Q4_K_XL | 125.6 |
| Ministral 3 3B Reasoning | Q4_K_XL | 113.0 |
| Ministral 3 3B Instruct | Q4_K_XL | 104.3 |
| GPT-OSS 20B | Q4_K_XL | 79.4 |
| Qwen3.5-35B-A3B | Q6_K | 56.0 |
| Qwen3.5-27B | Q4_K_XL | 17.5 |

### Qwen3.6-35B-A3B (v0.7.8)

New `qwen35moe` architecture with Gated Delta Net (hybrid linear/full attention). Measured on Apple M1 Max (64 GB) with v0.7.8 bindings — not directly comparable to the M4 Max numbers above.

| Model | Quantization | Tokens/sec (M1 Max) |
|-------|-------------|---------------------|
| Qwen3.6-35B-A3B | Q4_K_XL | 43.8 |

128-token generation, `temp: 0.0`, 3-run average (43.3 / 44.1 / 44.0 t/s).

### CUDA: NVIDIA DGX Spark (GB10)

GB10 (`sm_121a`, aarch64, 128 GB unified), CUDA 13.0, driver 580.173.02,
llama.cpp `785322d17`, source build with `LLAMA_BACKEND=cuda`. Single-stream
decode through `LlamaCppEx.stream/3`, 128 greedy tokens, against upstream's
`llama-bench` on the same build:

| Model | Quantization | llama_cpp_ex | llama-bench tg128 |
|-------|-------------|--------------|-------------------|
| Qwen3-8B | Q4_K_M | 44.1 | 43.9 |
| Qwen3-30B-A3B | Q4_K_M | 91.4 | 92.7 |
| Qwen3.6-35B-A3B | UD-Q4_K_M | 68.3 | 69.8 |
| Qwen3.8-27B | Q4_K_M | 11.3 | 11.3 |
| Qwen3.8-27B | NVFP4 (MID-HIGH) | 14.3 | 14.4 |
| gpt-oss-120b | MXFP4 | 57.0 | 58.8–59.0 |

With speculative decoding the same machine does 44.2 tok/s on Qwen3.8-27B
NVFP4 (DFlash 2) and 96.7 on Qwen3.6-35B-A3B (MTP, `n_draft: 2`); see
[Speculative decoding](#speculative-decoding-mtp-dflash). Concurrency, prefill
and two-node numbers are in [docs/dgx-spark.md](docs/dgx-spark.md).

Three notes, all learned the hard way:

- **Each run uses a distinct prompt, or prompt caching off.** Repeating one
  prompt hits the context reuse path and reports a throughput the engine never
  achieved.
- **Measure decode more than once per load.** On GB10 a load can land ~17%
  slower for its whole lifetime (gpt-oss-120b: 48.5 against 57 tok/s), and a
  forced `use_mmap: true` made that the common case — leave the load-mode
  options unset.
- **Over two nodes, pin the client to the Cortex-A725 cores**
  (`taskset -c 0-4,10-14`). Unpinned or on the X925 cores, decode over RPC
  usually lands in a band ~25% slower: gpt-oss-120b layer-split decoded
  37–38 tok/s unpinned against 47 pinned, with the same prefill. The cause is
  thread wake-ups in ggml's RPC client. A fix on `nyo16/llama.cpp`
  (`rpc-client-spin-wait`) gives 50.6–50.8 unpinned, against 55 single-node.

### Single-sequence generation (Qwen3-4B Q4_K_M)

| Prompt | 32 tokens | 128 tokens |
|--------|-----------|------------|
| short (6 tok) | 0.31s (3.19 ips) | 1.01s (0.98 ips) |
| medium (100 tok) | 0.36s (2.79 ips) | 1.06s (0.94 ips) |
| long (500 tok) | 0.65s (1.53 ips) | 1.29s (0.77 ips) |

### Continuous batching throughput (Qwen3-4B Q4_K_M)

```
max_tokens: 32, prompt: "short"
──────────────────────────────────────────────────────────────────────────────
Concurrency  Wall time    Total tok/s  Per-req tok/s  Speedup  Avg batch
1            318ms        100.6        100.6          1.00x    1.1
2            440ms        145.5         72.7          1.45x    2.2
4            824ms        155.3         38.8          1.54x    4.5
```

Run benchmarks yourself:

```bash
MIX_ENV=bench mix deps.get
LLAMA_MODEL_PATH=path/to/model.gguf MIX_ENV=bench mix run bench/single_generate.exs
LLAMA_MODEL_PATH=path/to/model.gguf MIX_ENV=bench mix run bench/server_concurrent.exs
```

## Running Qwen3.5-35B-A3B

[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GGUF) is a Mixture-of-Experts model with 35B total parameters but only 3B active per token. It supports 256K context and both thinking (CoT) and non-thinking modes.

### Hardware requirements

| Quantization | RAM / VRAM | File size |
|-------------|------------|-----------|
| Q4_K_M | ~20 GB | ~19 GB |
| Q8_0 | ~37 GB | ~36 GB |
| BF16 | ~70 GB | ~67 GB |

### Download

```bash
# Install the HuggingFace CLI if needed: pip install huggingface-hub
huggingface-cli download Qwen/Qwen3.5-35B-A3B-GGUF Qwen3.5-35B-A3B-Q4_K_M.gguf --local-dir models/
```

### Thinking mode (general)

```elixir
:ok = LlamaCppEx.init()
{:ok, model} = LlamaCppEx.load_model("models/Qwen3.5-35B-A3B-Q4_K_M.gguf", n_gpu_layers: -1)

# Qwen3.5 recommended: temp 1.0, top_p 0.95, top_k 20, presence_penalty 1.5
{:ok, reply} = LlamaCppEx.chat(model, [
  %{role: "user", content: "Explain the birthday paradox."}
], max_tokens: 2048, temp: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, penalty_present: 1.5)
```

### Thinking mode (math/code)

```elixir
# For math and code, lower temperature without presence penalty
{:ok, reply} = LlamaCppEx.chat(model, [
  %{role: "user", content: "Write a function to find the longest palindromic substring."}
], max_tokens: 4096, temp: 0.6, top_p: 0.95, top_k: 20, min_p: 0.0)
```

### Non-thinking mode

```elixir
# Disable thinking via enable_thinking option (uses Jinja chat template kwargs)
{:ok, reply} = LlamaCppEx.chat(model, [
  %{role: "user", content: "What is the capital of France?"}
], max_tokens: 256, enable_thinking: false, temp: 0.7, top_p: 0.8, top_k: 20, min_p: 0.0, penalty_present: 1.5)
```

### Streaming with Server

```elixir
{:ok, server} = LlamaCppEx.Server.start_link(
  model_path: "models/Qwen3.5-35B-A3B-Q4_K_M.gguf",
  n_gpu_layers: -1,
  n_parallel: 2,
  n_ctx: 16384,
  temp: 1.0, top_p: 0.95, top_k: 20, min_p: 0.0, penalty_present: 1.5
)

LlamaCppEx.Server.stream(server, "Explain monads in simple terms", max_tokens: 1024)
|> Enum.each(&IO.write/1)
```

### Qwen3.5 enable_thinking benchmarks

Measured on **MacBook Pro, Apple M4 Max (16-core, 64 GB)**, Metal backend, `n_gpu_layers: -1`, 512 output tokens, `temp: 0.6`.

| Metric | Qwen3.5-27B (Q4_K_XL) | Qwen3.5-35B-A3B (Q6_K) |
|---|---|---|
| | Think ON / Think OFF | Think ON / Think OFF |
| **Prompt tokens** | 65 / 66 | 65 / 66 |
| **Output tokens** | 512 / 512 | 512 / 512 |
| **TTFT** | 599 ms / 573 ms | 554 ms / 191 ms |
| **Prompt eval** | 108.5 / 115.2 t/s | 117.3 / 345.5 t/s |
| **Gen speed** | 17.5 / 17.3 t/s | 56.0 / 56.0 t/s |
| **Total time** | 29.77 / 30.10 s | 9.69 / 9.33 s |

The MoE model (35B-A3B) is ~3.2x faster at generation since only 3B parameters are active per token despite the 35B total. Thinking mode only affects the prompt template, not inference speed.

## Examples

The `examples/` directory contains runnable scripts demonstrating key features:

```bash
# Basic text generation
LLAMA_MODEL_PATH=/path/to/model.gguf mix run examples/basic_generation.exs

# Streaming tokens to terminal
LLAMA_MODEL_PATH=/path/to/model.gguf mix run examples/streaming.exs

# Interactive multi-turn chat
LLAMA_MODEL_PATH=/path/to/model.gguf mix run examples/chat.exs

# JSON Schema constrained generation + Ecto integration
LLAMA_MODEL_PATH=/path/to/model.gguf mix run examples/structured_output.exs

# Embedding generation and cosine similarity (any embedding GGUF, e.g. embeddinggemma-2)
LLAMA_EMBEDDING_MODEL_PATH=~/Downloads/embeddinggemma-2-Q8_0.gguf mix run examples/embeddings.exs

# Continuous batching server with concurrent requests
LLAMA_MODEL_PATH=/path/to/model.gguf mix run examples/server.exs
```

## Architecture

```
Elixir API (lib/)
    │
LlamaCppEx.NIF (@on_load, stubs)
    │
C++ NIF layer (c_src/) — fine.hpp for RAII + type encoding;
    │                    decision.cpp ports llama-server's /v1/systemone
    │
llama.cpp static libs (vendor/llama.cpp, built via CMake)
    │
Hardware (CPU / Metal / CUDA / Vulkan)
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

llama.cpp is licensed under the MIT License.
