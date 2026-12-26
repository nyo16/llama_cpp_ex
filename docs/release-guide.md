# Release Guide

How to upgrade the llama.cpp submodule and publish a new release.

## Prerequisites

- Elixir 1.18+, Erlang/OTP 26+ (OTP 26/27/28 report NIF 2.17, OTP 29 reports
  2.18 — those are the two artifact flavours the release builds)
- cmake and git
- A GGUF model file for testing (e.g. Qwen3.5-0.8B)
- An embedding model file for embedding tests (e.g. Qwen3-Embedding-0.6B)

## 1. Update the submodule

```bash
# Fetch latest upstream commits
git -C vendor/llama.cpp fetch origin

# Check what's new since the current pin
git -C vendor/llama.cpp log --oneline HEAD..origin/master

# Checkout the target commit
git -C vendor/llama.cpp checkout <commit-hash>
```

Then update the Makefile's `LLAMA_COMMIT` to the same SHA. It is what a Hex
source build clones when `vendor/llama.cpp` is absent, so leaving it behind means
source builds get the old llama.cpp while git checkouts get the new one:

```bash
git -C vendor/llama.cpp rev-parse HEAD
# paste into LLAMA_COMMIT in Makefile
```

## 2. Check API compatibility

Before building, verify the llama.cpp APIs used by the NIF haven't changed:

Re-derive the header list if you add an include -- a hand-kept list drifts, and
that is exactly how the `common/speculative.h` break below reached a build:

```bash
grep -hoE '^#include [<"](llama|ggml|chat|common|json|speculative|\.\./)[^">]*' \
  c_src/llama_cpp_ex/*.cpp c_src/llama_cpp_ex/*.h | sort -u
```

```bash
for h in include/llama.h src/llama-ext.h \
         ggml/include/ggml-backend.h ggml/include/ggml-rpc.h \
         common/common.h common/json.h \
         common/chat.h common/json-schema-to-grammar.h common/speculative.h; do
  echo "##### $h"
  git -C vendor/llama.cpp diff <old-commit>..<new-commit> -- "$h"
done
```

A signature change is the easy case -- it fails to compile with a clear message.
Watch for two harder ones:

- **A function removed outright.** The compiler's "did you mean" is actively
  misleading: when `common_speculative_need_embd` was deleted in `f785fc9ea`,
  both GCC and clang suggested the unrelated `common_speculative_n_max`, whose
  first parameter happens to be a different pointer type. Check the header diff
  for `-` lines before believing the suggestion.
- **A default value changed** with the signature intact. Nothing fails to
  compile. `llama_model_default_params()` moved `load_mode` from
  `LLAMA_LOAD_MODE_MMAP` to `LLAMA_LOAD_MODE_AUTO`; because the NIF always sets
  that field explicitly, behaviour did not change -- but a field we left at its
  default would have shifted silently. Diff
  `llama_model_default_params` / `llama_context_default_params` on every bump.
- **An output stops existing** with no header change at all. At `a0e6dc738`
  (#30445, #30255) a context with `embeddings: true` and a pooling type other
  than NONE skips the LM head and allocates no logits buffer, so sampling on
  it went from working to `GGML_ASSERT(logits != nullptr)`. The `llama.h`
  diff was one comment. Read `src/llama-context.cpp` and `src/llama-graph.cpp`
  commits for anything that changes what a decode outputs.

The NIF uses these key APIs (grep `llama_nif.cpp` for the full list):
- `llama_model_*`, `llama_context_*`, `llama_vocab_*` — model/context/vocab management
- `llama_tokenize`, `llama_detokenize`, `llama_token_to_piece` — tokenization
- `llama_batch_ext_*`, `llama_process` — inference, through `TokenBatch`
  (`llama_nif.h`); the MTP path also builds the `common_batch` that
  `common_speculative_process` takes
- `llama_sampler_*` — sampling chain
- `llama_memory_*` — KV cache / memory management
- `llama_get_embeddings_*`, `llama_pooling_type` — embeddings
- `llama_chat_apply_template` — legacy chat templates (called by
  `common_chat_templates_apply` for templates without jinja; the NIF no longer
  calls it directly)
- `common_chat_templates_init`, `common_chat_templates_apply` — Jinja chat
  templates; the NIF reads `common_chat_params` (prompt *parts* with their
  `is_input()` predicate, grammar, triggers, preserved tokens, stops, parser)
- `common_chat_parse`, `common_chat_msg_diff::compute_diffs`,
  `common_chat_msgs_parse_oaicompat`, `common_chat_tools_parse_oaicompat`,
  `common_chat_tool_choice_parse_oaicompat`, `common_chat_templates_get_caps`,
  `common_sampling_add_preserved_tokens` / `_add_grammar_triggers` — every
  chat completion's reply parsing, tool calls included (`chat_session_*` in
  `llama_nif.cpp`)
- `llama_sampler_init_grammar_lazy_patterns` — the lazy tool-call grammar
- `llama_vocab_get_attr`, `llama_vocab_get_text` — `input_tokenize.cpp`
  rebuilds the special-token partition `llama_tokenize` does internally
- `json_schema_to_grammar` — grammar generation
- `common_speculative_*` — speculative decoding and MTP draft models
- `ggml_backend_dev_*`, `ggml_backend_reg_*` — device enumeration for `:devices`
- `ggml_backend_rpc_add_server`, `ggml_backend_rpc_start_server` — RPC backend

If any signatures changed, update `c_src/llama_cpp_ex/llama_nif.cpp` and/or `llama_nif.h`.

### Caller text and the tokenizer

`c_src/llama_cpp_ex/input_tokenize.cpp` (ours) tokenizes a rendered prompt so
that only template text can produce special tokens. Its slow path re-implements
`llama_vocab::impl::tokenizer_st_partition` (`src/llama-vocab.cpp`) with one
change, and its fast path relies on "no guarded token text overlaps caller text
⇒ `llama_tokenize(joined, parse_special = true)` is safe". On a bump, diff
`tokenizer_st_partition` and `cache_special_tokens` (which attributes are cached,
how `LSTRIP`/`RSTRIP` strip, the length order) and the BOS/EOS/SEP rules of
`llama_vocab::impl::tokenize`, and port any change. `caller_text_guard` relies
on jinja's `tojson`, `trim`, `upper` and `lower` leaving ASCII digits, `@` and
`_` alone. The `:smoke` and `:tools` chat tests and the `:decision` tests pin
the behaviour.

One rule of `llama_vocab::impl::tokenize` cannot be ported through the public
API: the Metaspace prefix. The slow path tokenizes each raw fragment in its own
`llama_tokenize` call, and every call starts as the first fragment of a prompt.
With `tokenizer.ggml.metaspace.prepend_scheme = "first"` (BPE since #23343,
SPM since #31986) upstream gives only the first raw fragment a leading `▁`;
the slow path gives one to every fragment after a template special token. The
fast path is exact. No model used here carries the key; if one does, compare
`Chat.prepare/3` on a message that spells the model's turn markup against
the same prompt through `llama_tokenize`.

### Decision engine port

`c_src/llama_cpp_ex/decision.cpp` is a port of upstream code this build does not
compile: `tools/server/server-decision.{h,cpp}` (parsing, prompts, answers) and
the decision paths of `tools/server/server-context.cpp` (`send_decision`, the
"outputs of a decision are read from one batch" rules, the `/v1/systemone`
handler). It also mirrors the decision branch of `common_init_result` in
`common/common.cpp`, which decides the context shape, and uses
`llama_pool_span_type` from `src/llama-ext.h`, a staging header outside
`include/`. None of this is a public API, so a bump can change it with no
header break and the port keeps compiling against the old behaviour. Diff it:

```bash
git -C vendor/llama.cpp diff <old-commit>..<new-commit> -- \
  tools/server/server-decision.h tools/server/server-decision.cpp \
  src/llama-ext.h
git -C vendor/llama.cpp log --oneline <old-commit>..<new-commit> -- \
  tools/server/server-context.cpp common/common.cpp | grep -i -E 'decision|systemone'
```

Ported functions carry their upstream name in a trailing comment
(`// server_decision_context::format_answer`), so a hunk maps to one function.
Code marked `ours` is not a port and has no upstream counterpart: the caller
text guard (`rendered_prompt`, `protect_request`, `run_template`,
`tokenize_prompt`, `tokenize_caller`), which keeps special-token text in the
caller's input from becoming special tokens (#109). Upstream tokenizes a
rendered prompt with `common_tokenize(vocab, prompt, false, true)`; where a
hunk touches such a call, port it through `tokenize_prompt` instead, and where
upstream adds a field to the template input, decide in `protect_request`
whether it is the caller's text. Port every change except image input (libmtmd
is not linked), update the "Ported at" commit at the top of `decision.cpp`,
then check the result against upstream's own server with
`scripts/decision_compare.exs` (its header has the build and serve commands)
on tinylaya, tinyopenjev and any decision model on disk. Its "special text"
request differs from upstream by design and is printed, not checked. A new
decision *type* is a new branch in `init`, in `@types` in
`lib/llama_cpp_ex/decision.ex`, and in the two type lists beside it — and if
it both shares a prompt and reads embeddings, in the script's list of those
(it builds the non-sharing context itself, see below).

Run the comparison on the **Metal** build (NIF and reference server both). Two
CPU builds with identical cmake flags still differ by up to 9e-4 on
tinylaya's near-uniform random-weight outputs, which is inside the script's
1e-3 bar but enough to flip the argmax of its 12-option request and trip the
choice check; and at `c479922ac` the CPU-only `llama-server` aborts on Clef
Flash at startup (`GGML_ASSERT(*cur_backend_id != -1)` in
`resolve_fused_ops`, with or without `-fit off`, `-np 1`, `-dev none`), while
the NIF runs the same model fine. On Metal all three agree to 1.5e-6 or
exactly. Keep question *order* identical on both sides: clef decides jointly,
so `[route, angry]` and `[angry, route]` are different prompts — build the
server's JSON from the same keyword list, not from a map (which sorts).
Serve with `-np 1`: the server's default of four slots sizes its KV cache and
batches the questions of a request across slots differently from the NIF's one
context, and at `7aca0d2ea` that alone put Julia-1 (laya) 3.3e-3 and Granite
Switch 1.4e-3 off, both exact on single-question requests with `-np 1`.
The NIF's own prefix sharing is a second source, which the script keeps out
of the check. For the types that share a prompt, `Decision.new/2` decodes the
common prefix of a multi-question request once, as its own batch, and then
each question's tail as another; upstream with `-np 1` evaluates each prompt
whole. Metal picks kernels by batch size — the vector flash-attention kernel
below 20 tokens (`ggml_metal_op_flash_attn_ext_use_vec`) and `mul_mv_ext` for
2 to 8 rows of Q8_0/Q4_0-style weights — and those round differently from the
kernels a whole prompt gets. At `d4f1b18b3` on d1-3B the `basic` request
shares a 20-token prefix with tails of 17, 32 and 36 tokens: only the 17-token
question moves (`angry` 6.1e-4), the other two are bit-identical, and with
`flash_attn: :disabled` all three are. The `nil` state request shares 4
tokens, which hits `mul_mv_ext` for every weight, so all three move (largest
probability 4.2e-4); Kai's 6.4e-4 is a 19-token prefix. On CPU the effect is
larger (5.5e-3 in probability on d1-3B, against 3.5e-3 between CPU and
Metal). So the script checks the port on a decision whose context has one
sequence — which shares nothing and matches `-np 1` exactly on every request
of every model at `d4f1b18b3` — and prints the shared decision's distance from
the reference in a `sharing` column, unchecked. It also compares a score as a
fraction of its range (`levels - 1`): the score is an expected level, so on 4
levels a 4.2e-4 probability shift was a 1.3e-3 score shift.

### Upstream defects we work around

Three known llama.cpp defects have workarounds in this repo. A bump is the only
time anyone looks at them, so check each one here — if upstream has fixed it, the
workaround should come out rather than quietly accumulate.

Each was measured against `4801e3c567d5` (b10362) on NVIDIA DGX Spark (GB10,
aarch64, GCC 13.3, CUDA 13.0). Full reports, with reproductions and suggested
upstream fixes, are drafted in
`.claude/plans/dgx-spark-2node/upstream-issues.md` — not yet filed, so there are
no issue URLs to link. **When they are filed, put the URLs in this table.**

Re-checked at `e85caa81e` (b10582): all three still stand. Every re-check so far
has been a source diff, not a re-measurement. At `a94d563ed801` the three files
involved (`ggml/src/ggml-cpu/CMakeLists.txt`, `ggml_backend_cuda_comm_init`,
`ggml_backend_rpc_start_server`) were untouched. At `e85caa81e` the CUDA and RPC
ones are still untouched — #26502 moved the tensor-split meta backend and was
reverted in `f20395dae` — while `ggml-cpu/CMakeLists.txt` did change: OpenMP
target variables, KleidiAI SME2 GEMV sources, and IntelLLVM fast-math gating,
none of it near the `-mcpu=native` probe. A source diff is enough to say a defect
is *still there*; it is not enough to say it is *gone*, so if a diff ever touches
the probe itself, run the command in the last column.

Re-checked at `465e49b9c` (b10830), again as a source diff: still all three.
`ggml_backend_rpc_start_server` and `ggml_backend_cuda_comm_init` are
untouched — the RPC diff is #26500 (do not serialise buffers that belong to
another server) and #27960 (`ggml_op_alloc_size_may_expand`), and the RPC
buffer's `set_tensor_2d`/`get_tensor_2d` hooks are still `NULL`. The
`ggml-cpu/CMakeLists.txt` diff adds `iqp.cpp` and gates the SpacemiT IME
kernel sources; the `-mcpu=native` probe is untouched.

Re-checked at `b6b003d2c` (b10944), covering the gap from `465e49b9c` in one
source diff: still all three. `ggml-rpc.cpp` was not touched at all — the RPC
buffer's `set_tensor_2d`/`get_tensor_2d` hooks are still `NULL` — and the
`ggml-cuda.cu` diff is #28079 (`GGML_FA_QUANTS`), #28604 (HIP `prop.integrated`
revert) and #26454 (gfx90c), none of them near `ggml_backend_cuda_comm_init`.
The `ggml-cpu/CMakeLists.txt` diff is #28091 (PCH and unity build, with GCC PCH
gated to x86) and #28667 (s390x `repack.cpp`); the `-mcpu=native` probe is
untouched.

Re-checked at `e117148a4` (b11424+1), covering the gap from `c85b92c69` in one
source diff: still all three. `ggml-cpu/CMakeLists.txt` was not touched. The
`ggml-rpc.cpp` diff only adds the new `alloc_buffer_n`/`get_alloc_size_n`
buffer-type slots (#23671), both `NULL`; `ggml_backend_rpc_start_server` and
the `NULL` `set_tensor_2d`/`get_tensor_2d` hooks are unchanged. The
`ggml-cuda.cu` diff is MMVQ/MMVF/fusion work plus the same `alloc_buffer_n`
slots, none of it near `ggml_backend_cuda_comm_init`.

Re-checked at `c479922ac` (b11458), covering the gap from `e117148a4`: #1 and
#3 still stand — `ggml-cpu/CMakeLists.txt` is untouched and
`ggml_backend_rpc_start_server` still returns `void` with the same signature.
**#2 has moved.** #26610 (RPC `-sm tensor`) implements exactly what the "Still
needed?" column names: the RPC buffer's `set_tensor_2d`/`get_tensor_2d` hooks
(and their `_async` backend variants) are no longer `NULL`, and the RPC backend
now exposes `ggml_backend_comm_init` with `RPC_CMD_COMM_INIT` /
`RPC_CMD_COMM_ALLREDUCE` /
`RPC_CMD_COMM_FREE`, so an all-CUDA-plus-RPC set no longer has to fall back to
the generic butterfly over 1-D copies. `ggml_backend_cuda_comm_init` itself is
untouched. The workaround is documentation only (`:layer` across hosts), so
there is nothing to delete; the tp=2 verdict in [DGX Spark](dgx-spark.md) is
now a claim about an older build and has to be re-measured with
`mix run bench/spark_tensor_split.exs remote` on Spark hardware before it is
changed. This bump was done on an M1 Max, so that measurement is still owed.
`RPC_PROTO_MAJOR_VERSION` went 7 → 8 with it: a worker and a client must come
from the same build.

Re-checked at `88dcc460d` (b11479+4), covering the gap from `c479922ac`: #1,
#2 and #3 are as above — none of the three files changed in the 25 commits.
This range also **fixes a fourth defect found at the previous pin**: the Metal
`MUL_MAT+ADD` fusion picked the residual as "the ADD operand that is not a
MUL_MAT", which is both operands when the residual is itself a mat-mul — the
clef head's `options = proj_option_context @ ctx + proj_option_lexical @ lex`
— so the fused kernel added a never-written buffer and Clef Flash routed
`billing` 0.28 where the CPU gave 0.977. Found by `test/decision_clef_test.exs`
(loaded with `n_gpu_layers: -1` for exactly this reason), bisected with
`GGML_METAL_FUSION_DISABLE=1` then one fusion-table row at a time, fixed
upstream in #30100 (`7e8324f5f`, with a `mm2+mm` mode in `test-backend-ops`
that fails 27 of 28 cases without it). Nothing to remove here: the workaround
was a README note, now gone.

Re-checked at `23b0202a1` (b11552), covering the 69 commits from `88dcc460d`
in one source diff: #1, #2 and #3 are as above. `ggml-rpc.cpp` and
`ggml-rpc.h` were not touched (`RPC_PROTO_MAJOR_VERSION` stays 8). The
`ggml-cpu/CMakeLists.txt` diff is #30297, which maps the s390x z17
cross-compile target to `-march=arch15`; the `-mcpu=native` probe is
untouched. The `ggml-cuda.cu` diff is GDN cache fusion and `supports_op`
changes, none of it near `ggml_backend_cuda_comm_init`.

Re-checked at `cbe28bb3c` (b11577), covering the 25 commits from `23b0202a1`:
#1, #2 and #3 are as above. `ggml-cpu/CMakeLists.txt` and `ggml-cuda.cu` were
not touched. The `ggml-rpc` diff is #29544 only — `GGML_RPC_DEBUG` becomes a
0–3 verbosity level (`1` still means "on") and logging moves into
`ggml-rpc/log.h`; `ggml_backend_rpc_start_server` keeps its `void` signature,
and `RPC_PROTO_MAJOR_VERSION` stays 8. #30014 sets ggml's default symbol
visibility to hidden, but only under `BUILD_SHARED_LIBS`; the NIF links the
static archives, so nothing it calls disappears.

Re-checked at `a0e6dc738` (b11630+9), covering the 62 commits from
`cbe28bb3c`: #1, #2 and #3 are as above. The `ggml-cpu/CMakeLists.txt` diff
is #29219, which moves KleidiAI from v1.24.0 to v1.31.0; the `-mcpu=native`
probe is untouched. The `ggml-rpc` diff is #30481 (transfer logging) only:
`ggml_backend_rpc_start_server` keeps its `void` signature and
`RPC_PROTO_MAJOR_VERSION` stays 8. The `ggml-cuda.cu` diff is #30327
(`GGML_CUDA_GRAPH_DEBUG`, env vars read once) and #30441 (warnings), none of
it near `ggml_backend_cuda_comm_init`.

Re-checked at `7aca0d2ea` (b11913), covering the 274 commits from
`a0e6dc738`: #1, #2 and #3 are as above. The `ggml-cpu/CMakeLists.txt` diff
moves KleidiAI to v1.32.0; the `-mcpu=native` probe is untouched. The
`ggml-rpc` diff is a bounds check in `rdma_recv` (#30399) and
`RPC_PROTO_PATCH_VERSION` 0 → 1 for the new `GGML_OP_TOP_K_MASK` (#30640);
`ggml_backend_rpc_start_server` keeps its `void` signature. The op is inserted
before `GGML_OP_UNARY`, so every later op renumbers, while the handshake only
compares major and minor: a worker from v0.8.59 accepts a client from this
build and misreads its graphs. The `ggml-cuda.cu` diff is graph chunking
(#30804), fusions and pool work, none of it near `ggml_backend_cuda_comm_init`.

Re-checked at `d4f1b18b3` (b11957+2), covering the 46 commits from
`7aca0d2ea`: #1, #2 and #3 are as above. `ggml-cpu/CMakeLists.txt` and
`ggml/include` were not touched, so no op renumbers this time. The `ggml-rpc`
diff is #31204 only (`recv_msg` also catches `std::length_error`);
`ggml_backend_rpc_start_server` keeps its `void` signature and the protocol
version is unchanged. The `ggml-cuda.cu` diff is a contiguity guard on the
softcap fusion and on `GGML_OP_SCALE` support, none of it near
`ggml_backend_cuda_comm_init`.

Re-checked at `418f905a4` (b11986+16), covering the 43 commits from
`d4f1b18b3`: #1, #2 and #3 are as above. `ggml-cpu/CMakeLists.txt` was not
touched. The `ggml-rpc` diff is #30881 only: three new buffer slots
(`set_tensor_n`, `get_tensor_n`, `cpy_tensor_n`), all `NULL` on RPC, so the
batched copies fall back to one transfer per tensor;
`ggml_backend_rpc_start_server` keeps its `void` signature and the protocol
version is unchanged. `ggml.h` appends `GGML_TYPE_F8_E4M3 = 43` (#27512) and
adds no op, so op ids are unchanged; a v0.8.61 worker refuses a tensor of the
new type (`type >= GGML_TYPE_COUNT` in `deserialize_tensor`) and handles
everything else. The `ggml-cuda.cu` diff is the MMQ MoE gate/up/GLU fusion
(#31188), RDNA4_M (#31373) and the batched copy hooks (#30881), none of it near
`ggml_backend_cuda_comm_init`.

Re-checked at `785322d17` (b12032+1), covering the 31 commits from
`418f905a4`: #1, #2 and #3 are as above. `ggml-cpu/CMakeLists.txt`,
`ggml-rpc`, `ggml-rpc.h`, `ggml.h` and `ggml-cuda.cu` were not touched, so the
RPC protocol and op ids are unchanged (#31424 removes `fs_path_to_utf8` from
`tools/rpc`, not from the backend).

Re-checked at `a691b2345` (b12205), covering the 172 commits from
`785322d17`: #1 and #3 are as above — `ggml-cpu/CMakeLists.txt` was not
touched and `ggml_backend_rpc_start_server` keeps its `void` signature. #2
stands: #28967 adds `ggml_backend_comm_init_rank` (NCCL in the CUDA backend)
and the RPC server's pairwise communicator uses it when the worker's backend
has it, but `ggml_backend_cuda_comm_init` still returns `nullptr` on a
non-CUDA member. Measured with upstream's `llama-bench` built from the
submodule (gpt-oss-120b, `-fa 1 -p 512 -n 64 -r 3`, client on the A725
cores): `-sm layer` pp512 1737, tg64 50.4; `-sm tensor` pp512 850, tg64 15.2,
against 1135 / 8.9 at `785322d17`. Better, still 30% of a layer split.

Through the binding, `:tensor` with an RPC device in the set segfaults the VM
at this commit: the RPC client's `serialize_graph` walks the meta backend's
graph with the recursive `add_tensor`, which overflows a dirty CPU
scheduler's default 320 KB stack (40 kilowords) on Qwen3-8B. `llama-bench`
runs it on an 8 MB main thread and does not notice. `+sssdcpu 256` (2 MB) is
enough; `bench/spark_tensor_split.exs remote` needs
`ELIXIR_ERL_OPTIONS="+sssdcpu 256"`. A layer split is unaffected. Re-check
on a bump by running that bench without the flag.

The RPC protocol stays 8.0.1 and `GGML_OP_COUNT` 102, yet two graph changes
ride on existing ops: `ggml_flash_attn_ext_rows` (#29510) is
`GGML_OP_FLASH_ATTN_EXT` with K/V row indices in `src[5]`, used when the KV
cache is unified, flash attention is on and the device passes the op probe
(`LLAMA_KV_ROWS_DISABLE` turns it off), and RoPE gains a `truncate`
op param (#30206). The RPC client's `supports_op` refuses only
`truncate=false` RoPE, so a worker from v0.8.67 or older is offered
`kv_rows` attention it does not know to read. Run worker and client from the
same release.

Re-checked at `9daa0aa22` (b12361+7), covering the 163 commits from
`a691b2345`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt` was not touched. The `ggml-cuda.cu` diff is MMQ,
FP8 (#28413), graph and pool work, none of it near
`ggml_backend_cuda_comm_init`. `ggml_backend_rpc_start_server` was only
reformatted and still returns `void`. The RPC client's recursive
`serialize_graph`/`add_tensor` is unchanged, so the `+sssdcpu 256` note
above still applies (not re-measured: no Spark for this bump).

The RPC protocol goes 8.0.1 → **10.0.0**: #29413 (`cf92c1323`, load times)
takes it to 9, and #29801 (`29dbbad2b`,
ggml prune) removes `GGML_OP_ADD1`, `GGML_OP_DIAG_MASK_INF` and
`GGML_OP_DIAG_MASK_ZERO` (`GGML_OP_COUNT` 102 → 99, every later op
renumbers) and takes it to 10. The handshake refuses a major mismatch, so a
v0.8.68 worker and a v0.8.69 client report `{:error, :unreachable}` rather
than misread each other. The `HELLO` request and response layouts are
unchanged, so `rpc_probe_hello` only needed its `static_assert` moved to 10.
#30415 (`6122b566b`) makes `rpc_dispatcher::start` return false instead of
`GGML_ABORT` on a bad endpoint, a failed connect or a failed HELLO, so
`ggml_backend_rpc_add_server` returns `nullptr` again. The NIF's probe stays:
upstream's connect has no timeout, and a registered endpoint is answered from
`reg_map` without being contacted, so only the probe notices a peer that went
away after registration.

Of the `nyo16/llama.cpp` branches, `draft-ctx-other-devices` is upstream as
#31635 (`e853ec9a8`, the same change), `rpc-add-server-no-abort` is
superseded by #30415 (a different patch with the same effect), and
`rpc-client-spin-wait` (still not upstream: the dispatcher only spins while a
communicator holds it) conflicts with #29413 and needs a rebase, as does
`cuda-mmq-src1-reuse`, which conflicts with #31296 and #31047.

Re-checked at `9581154a2` (b12447+16), covering the 95 commits from
`9daa0aa22`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt`, `ggml/include`, `ggml-rpc` and `ggml-rpc.h` were
not touched, so the RPC protocol stays 10.0.0, `GGML_OP_COUNT` 99, and a
v0.8.69 worker and a v0.8.71 client still talk. The `ggml-cuda.cu` diff is
#32385 (MUL_MAT_ID on AMD) and #31617 (warp primitives), none of it near
`ggml_backend_cuda_comm_init`. Not re-measured: no Spark for this bump.

The same range deprecates the `llama_batch` API (#32306): `llama_batch_init`,
`llama_batch_get_one`, `llama_batch_free`, `llama_decode` and `llama_encode`.
The deprecated calls still work — `llama_decode` copies the batch into a
`llama_batch_ext` per call (`llama_batch_compat`) — but the NIF moved to
`llama_batch_ext` and `llama_process` rather than build with the warnings.
A `llama_batch_ext` from `llama_batch_ext_init(ctx)` holds at most `n_batch`
entries and checks token and seq ids as they are added, so its error codes
(-1 full, -2 token, -3 seq id) are now where the NIF learns about bad batch
contents.

Re-checked at `225a5345b` (b12627), covering the 164 commits from
`9581154a2`, as a source diff: #1, #2 and #3 are as above. The
`ggml-cpu/CMakeLists.txt` diff is #32265 (KleidiAI on OHOS); the
`-mcpu=native` probe is untouched. `ggml-rpc.cpp` was not touched and
`ggml_backend_rpc_start_server` still returns `void`. The `ggml-cuda.cu` diff
is MMQ, fusion, BF16 and precision-gating work; its one hunk near the
communicators renames the GB10 compute-capability constant in
`ggml_backend_cuda_comm_init_rank` (#30672), and `ggml_backend_cuda_comm_init`
still returns `nullptr` on a non-CUDA member. Not re-measured: no Spark for
this bump.

The RPC protocol goes 10.0.0 → **10.0.1**: #27258 appends `GGML_OP_SLEEP`
just before `GGML_OP_COUNT` (99 → 100), so no existing op renumbers. The
handshake compares major and minor only, so a v0.8.71 worker accepts a
v0.8.72 client; `ggml_sleep` is only built by tests and the Vulkan debug
path, so no model graph carries the new op.

The decision port gains lfm3-d1 packing (#32553): up to 16 questions after
one state in one prompt, each question's tokens in its own decision group
(`llama_batch_ext_set_decision_group`) and its answer read at its own
position (`label_pos`). #32578 makes a server without an audio encoder
refuse a spoken question for every type, which is this build.

Re-checked at `e8906e6b0` (b12627+97), covering the 97 commits from
`225a5345b`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt` was not touched. The `ggml-rpc.cpp` diff is
#32651 (typed request helpers, one validation step on the server) and
#32896 (one context for request tensors on the server): the `rpc_cmd`
enum, `rpc_tensor`, `rpc_msg_hello_req/rsp` and the client's recursive
`add_tensor` are unchanged, the RPC buffer's 2-D hooks stay implemented and
`ggml_backend_rpc_start_server` still returns `void`. The `ggml-cuda.cu`
diff is the RMS_NORM + MUL + MROPE fusion (#32500), nowhere near
`ggml_backend_cuda_comm_init`. Not re-measured: no Spark for this bump.

The RPC protocol goes 10.0.1 → **10.0.2**: #32126 appends
`GGML_OP_SIGMOID_BACK` before `GGML_OP_COUNT` (100 → 101), so no op
renumbers. Two graph changes ride on existing ops, as `kv_rows` did at
`a691b2345`: the gated delta net replay (#31669, extra sources and op param
1) and the flash-attention indexed bias (#32740, op param 5). A v0.8.72
worker accepts a v0.8.73 client and does not know either; run both from the
same release.

No decision code changed (`server-decision.{h,cpp}` untouched, no
decision/systemone commit in `server-context.cpp` or `common/common.cpp`),
so the port stays "Ported at" `225a5345b`.

Re-checked at `436d7e81c` (b12627+163), covering the 66 commits from
`e8906e6b0`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt` and `ggml/include/ggml.h` were not touched, so the
RPC protocol stays 10.0.2. The `ggml-rpc.cpp` diff only fills the new
`fast_async_host_input` device cap (`false`); `ggml_backend_rpc_start_server`
still returns `void`. The `ggml-cuda.cu` diff moves the fusion code into its
own file (#33087); `ggml_backend_cuda_comm_init` still returns `nullptr` on a
non-CUDA member. Not re-measured: no Spark for this bump. No decision code
changed, so the port stays "Ported at" `225a5345b`.

`common_chat_tool_choice_parse_oaicompat` takes the JSON value and the tools
(#31564). Upstream's named choice keeps every tool in the prompt and only the
generated parsers and qwen3-coder narrow the grammar to it, so
`LlamaCppEx.Chat` still filters the tools itself before the request reaches
the NIF.

The `:dflash` tag runs on Inkling-2-Mini (ggml-org Q8_0) with
`incoai/Inkling-2-Mini-DFlash2`, converted at this commit. The converter
needs the target's `config.json`, tokenizer files and one tensor,
`model.llm.embed_norm.weight`; a stub target directory with those and a
one-entry `model.safetensors.index.json` is enough, so the 19.5 GB checkpoint
does not have to be downloaded (fetch the tensor with an HTTP range request
from the safetensors header's offsets).

Re-checked at `8d0323c85` (b12865+6), covering the 81 commits from
`436d7e81c`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt`, `ggml-rpc` and `ggml-rpc.h` were not touched, so
`ggml_backend_rpc_start_server` still returns `void` and the RPC protocol
stays 10.0.2 with `GGML_OP_COUNT` 101. The `ggml-cuda.cu` diff is the FP8 /
NVFP4 quant scales (#28898), CUDA 13 MMQ hints (#33064) and a cached device
type (#33142); `ggml_backend_cuda_comm_init` is untouched. Not re-measured:
no Spark for this bump. No decision code changed, so the port stays "Ported
at" `225a5345b`.

#28898 rides on existing ops, as `kv_rows` did: `ggml_mul_mat_ext` and
`ggml_mul_mat_id_ext` are `MUL_MAT` / `MUL_MAT_ID` with a weight scale and
an activation scale in `src[2]` / `src[3]`, which FP8 and NVFP4 models now
load from the GGUF. A v0.8.74 worker reads neither, so run worker and
client from the same release. `GGML_BACKEND_SPLIT_AXIS_NONE` becomes a
public split axis (#32983) without changing its value.

At `59b716523`, RPC moves to protocol 11.0.0: `SUPPORTS_OP` (#32532)
lets the client query a worker's capabilities. A 10.x worker is incompatible.
The server start function still returns `void`.

Re-checked at `de96f03cd`, covering the 60 commits from `8e821c729`, as a
source diff: #1, #2 and #3 are as above. `ggml-cpu/CMakeLists.txt` and
`ggml/include` were not touched, so the RPC protocol stays 11.0.0 with
`GGML_OP_COUNT` 101. The `ggml-rpc.cpp` diff is #34054 only (the client drops
its cached graph uids when it frees a buffer, as the server already did);
`ggml_backend_rpc_start_server` still returns `void`. The `ggml-cuda.cu` diff
is the `GGML_CUDA_REGISTER_HOST` default (#33612: on for Windows CUDA, still
off elsewhere) and a stricter `CUMSUM` `supports_op` (#33576), neither near
`ggml_backend_cuda_comm_init`. Not re-measured: no Spark for this bump. No
decision code changed (`server-decision.{h,cpp}` untouched; the
`server-context.cpp` commit is #33777, slot prompt clearing), so the port
stays "Ported at" `59b716523`.

`llama_detokenize` returns `INT32_MIN` when the required size does not fit
`int32_t` (#33802). The signature is unchanged and `-INT32_MIN` is not a
size, so the `detokenize` NIF checks for it before sizing its buffer.
`tokenizer_st_partition`, `cache_special_tokens` and the BOS/EOS/SEP rules
are untouched, so `input_tokenize.cpp` needs nothing. #33933 makes the
server find media markers by searching the rendered prompt instead of
reading `is_media()` parts; `common/chat.{h,cpp}` are unchanged and the NIF
still refuses `media_marker` parts, so text-only chat is unaffected.

Re-checked at `65c49a2e2` (b13209+12), covering the 126 commits from
`de96f03cd`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt` and `ggml-rpc.h` were not touched, so the RPC
protocol stays 11.0.0 with `GGML_OP_COUNT` 101. The `ggml-rpc.cpp` diff is
#34302 only (custom ops with client pointers are rejected by the server and
by client `supports_op`); `ggml_backend_rpc_start_server` still returns
`void`. The `ggml-cuda.cu` diff is F32 few-row MMVF (#34348) and the
`internal_async` stream context for in-graph MoE caching (#33963), neither
near `ggml_backend_cuda_comm_init`. Not re-measured: no Spark for this bump.

`llama.h` adds `llama_model_n_layer_swa`; `llama_model_default_params` and
`llama_context_default_params` are untouched. `src/llama-vocab.cpp` adds the
`flint` (#33222) and `bilge` (#34408) pre-tokenizers and `cohere-transcribe-2.0`
(#34034); `tokenizer_st_partition`, `cache_special_tokens` and the
BOS/EOS/SEP rules are untouched, so `input_tokenize.cpp` needs nothing.
#34407 keeps LFM2 logits in embeddings mode and skips the LM head in
`build_logits` when dense embedding output layers are present (verified on
`embeddinggemma-2`). The decision port is updated to `65c49a2e2` for
`COMMON_DECISION_TYPE_NEMOTRON_DECISION` (`nvidia-nemotron-decision`,
#33620), routing caller text through `caller_text_guard` and
`tokenize_pieces` (`input_policy::strict`) per prompt part.

Re-checked at `bca9a7498` (b13415+9), covering the 203 commits from
`65c49a2e2`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt` adds `GGML_AVX512_VBMI` in the MSVC branch (#34492);
the `-mcpu=native` probe is untouched. The `ggml-cuda.cu` diff covers BF16
activations/fusions, MMQ/MMVF improvements, and header cleanup, none of it near
`ggml_backend_cuda_comm_init`. `ggml_backend_rpc_start_server` keeps its `void`
signature. Not re-measured: no Spark for this bump.

RPC moves from protocol 11.0.0 to **12.0.0**: #34414 splits `SUPPORTS_OP` into
`RPC_CMD_SUPPORTS_OP_BATCH` and a dedicated single-op `RPC_CMD_SUPPORTS_OP`,
and #34669 erases server cached graphs when a buffer is freed. The `HELLO`
command (`14`) and `rpc_msg_hello_req`/`rsp` layouts are unchanged, so
`rpc_probe_hello` only needed its `static_assert` updated to 12. An 11.x worker
is incompatible.

`llama_model_default_params` and `llama_context_default_params` are untouched.
`src/llama-vocab.cpp` only refactors `llm_tokenizer_bpe::get_pre`;
`tokenizer_st_partition`, `cache_special_tokens`, and the BOS/EOS/SEP rules are
untouched, so `input_tokenize.cpp` needs nothing. The decision port is updated
to `bca9a7498` for `llama_n_spans_max` (#34514) and `lfm3-d1` / `lfm3-d1-omni`
typed answers (`multiple: true` choices, `:number` grids with calibration
tables) and request options (`score_readout`, `abstain_below`, `set_size`,
#33987, #34908), with caller text in `:unit` and multi-label keys/descriptions
guarded as input spans and verified against upstream `llama-server` on
`tinylaya`, `tinyopenjev`, and `d1-2B`.

Re-checked at `075e6c75d` (b13517), covering the 93 commits from
`bca9a7498`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt` only gains the SpacemiT
`RISCV_BINUTILS_NEED_SPACEMIT_PREFIX` define (#31677); the `-mcpu=native`
probe is untouched. The `ggml-cuda.cu` diff is TQ1_0/TQ2_0 in `supports_op`
(#31512), nowhere near `ggml_backend_cuda_comm_init`. `ggml-rpc` and
`ggml-rpc.h` were not touched and `ggml.h` only changes its Windows export
macro, so the RPC protocol stays 12.0.0 with `GGML_OP_COUNT` 101. Not
re-measured: no Spark for this bump.

`llama.h` adds `llama_model_n_embd_nextn` (#34462): the NextN/MTP row width,
split from `n_embd_out` because qwen4exp and deepseek4 read an `hc * n_embd`
residual. `common_speculative`'s draft-mtp assert now compares it, so
`MTP.init/2` does too (`Model.n_embd_nextn/1`). `llama_model_default_params`
and `llama_context_default_params` are untouched. `src/llama-vocab.cpp`
replaces `std::regex` in the BPE pre-tokenizer (#35021), adds UGM byte
fallback (#34983) and Aion's RSTRIP markers; `tokenizer_st_partition`,
`cache_special_tokens` and the BOS/EOS/SEP rules are untouched, so
`input_tokenize.cpp` needs nothing. No decision code changed
(`server-decision.{h,cpp}` untouched; the `server-context.cpp` commits are
#33562, #32358 and #34318), so the port stays "Ported at" `bca9a7498`.

Re-checked at `9835ebd03` (b13721), covering the 204 commits from
`075e6c75d`, as a source diff: #1, #2 and #3 are as above.
`ggml-cpu/CMakeLists.txt`, `ggml/include/ggml.h`, `ggml-rpc.h` and
`ggml-rpc.cpp` were not touched, so the `-mcpu=native` probe is unchanged and
the RPC protocol stays 12.0.0 with `GGML_OP_COUNT` 101 (the only `ggml-rpc`
change is its `CMakeLists.txt` linking `network` on Haiku, #33168);
`ggml_backend_rpc_start_server` still returns `void`. The `ggml-cuda.cu` diff
is MMQ re-quantization on load, MMVQ launch simplification, cuBLAS/MMQ
selection on sm_80 and graph-optimize work, none of it near
`ggml_backend_cuda_comm_init`. Not re-measured: no Spark for this bump.

`llama.h` adds `llama_context_params::kv_offload_dir` (#34174), a directory
for the mapped K/V file of the sparse attention layers;
`llama_model_default_params` and `llama_context_default_params` are otherwise
untouched and the new field defaults to `nullptr`, which the NIF inherits.
`src/llama-ext.h` adds `llama_batch_ext_add_embd_tensor` and
`llama_model_n_layer_offload` (both for mtmd, which this build does not link)
and `LLAMA_MAX_POOL_SPANS`. `src/llama-vocab.cpp` only changes
`llama_vocab_get_bpe_pre` (#35163, #35303, #35304);
`tokenizer_st_partition`, `cache_special_tokens` and the BOS/EOS/SEP rules are
untouched, so `input_tokenize.cpp` needs nothing.

`common/chat.h` replaces the `common_chat_params_init_fn` function pointer
with a `common_chat_dialect` class per template and drops
`common_chat_try_specialized_template` (#35332); the NIF calls neither, only
`common_chat_templates_init`/`_apply`/`common_chat_parse`, so it is unaffected.
`common_chat_templates_inputs` gains `prompt_hints` (default true, #33394),
which appends a tool hint to the last user message — but only for a named or
`allowed_tools` choice, and `LlamaCppEx.Chat` sends `"auto"`, `"none"` or
`"required"` after filtering the tools itself, so `common_chat_tool_choice`
reaches the template with an empty `allowed` list and no hint is injected.
`common_batch` gains an `embd_source` indirection (#35055, #35273) used by
mtmd; the MTP path's plain `add_embd` entries are unchanged.

`ggml-metal` dropped its MetalKit dependency (#34287), so the `Makefile` links
`-framework Metal` alone on a Metal build.

No decision code changed except vllm-d3 video input
(`can_use_videos`, #35240), which is libmtmd-only, so the port stays
"Ported at" `bca9a7498`.

Muse Glimmer 1.5's template escapes `<|` in every piece of caller text it
renders, so `TestChat.assert_content_cannot_forge_turns` does not hold for it
(the escaped markup costs 14 more tokens than its literal spelling) while no
special token is forged. Upstream forces `<|start|>` and `<|message|>` to
`USER_DEFINED` for every vocabulary (the gpt-oss hack in
`llama_vocab::impl::load`), so `input_policy::literal` lets them match in
caller text; checked on `unsloth/Muse-Glimmer-1.5-30B-GGUF` that user,
system, reasoning, tool-argument and tool-result text adds no token id
`>= 200000` to the prompt.

| # | Upstream defect | Our workaround | Still needed? |
|---|---|---|---|
| 1 | `GGML_NATIVE=ON` makes ggml's `-mcpu=native` probe resolve to **base ARMv8-A** on Cortex-X925/A725 with GCC 13.3 — silently, with a soft CMake warning and exit 0. Costs every `sdot`/`smmla`/SVE kernel. | `LLAMA_CPU_ARM_ARCH` + `LLAMA_CUDA_ARCH` in the `Makefile`, which must be set together. See [DGX Spark](dgx-spark.md) and [Cross-Platform Builds](cross-platform-builds.md). | `scripts/spark/verify-build-flags.sh` on an aarch64 host. If a default build (no `LLAMA_CPU_ARM_ARCH`) now reports non-zero `sdot`/`smmla`, upstream fixed the probe. |
| 2 | `-sm tensor` with a non-CUDA device in the set **runs and is correct but ~2.7× slower on decode**: `ggml_backend_cuda_comm_init` returns `nullptr` on any non-CUDA member, so the generic meta-backend butterfly runs instead, and the RPC backend's `NULL` 2-D tensor hooks degrade it to a loop of 1-D transfers. | Documented, not coded around: `Model.load/2` maps `:tensor` to its upstream value and the docs say to use `:layer` across hosts. See the tp=2 verdict in [DGX Spark](dgx-spark.md). | `mix run bench/spark_tensor_split.exs remote`. If `:tensor` comes within range of `:layer`, upstream implemented the 2-D hooks or the all-reduce — update the verdict section. |
| 3 | `ggml_backend_rpc_start_server` returns `void`, never returns on success, and prints failures to stderr, so an **embedded** caller cannot tell "listening" from "port in use". | `rpc_start_server` in `llama_nif.cpp` pre-`bind()`s the endpoint for a real `errno`, then polls `connect()` until something accepts. A TOCTOU window and one wasted connection per start. | Check whether the signature gained a return value or a listening callback. If so, delete `rpc_preflight_bind` and `rpc_wait_until_listening` and drop the poll. |

Not a defect and not going away: `RPC_STATUS_ASSERT` is `GGML_ABORT`
(`ggml-rpc.cpp:30`), so a peer failure terminates the client process — the BEAM
included. That is upstream's deliberate design. `LlamaCppEx.RPC` documents it;
see also the `:row` split mode, which throws on CUDA at this version and which we
deliberately do not work around.

## 3. Build and test

```bash
# Setting LLAMA_BACKEND forces a source build, so no version bump is needed to
# stop the precompiler downloading the old binary. The build stamp is keyed on
# the llama.cpp commit, so the bump from step 1 already forces a rebuild.
LLAMA_BACKEND=cpu mix compile

# Run the suite. The default run needs no model; each opt-in tag names the env
# var for the model it loads (see test/test_helper.exs).
mix test

# The local model library is ~/Downloads/models, by kind: chat/, decision/,
# drafts/ (MTP and DFlash sidecars) and embeddings/. `models/` in the repo
# holds CI's tiny pins only.
M=~/Downloads/models

LLAMA_SMOKE_GEN_MODEL=$M/chat/Qwen3.5-2B-UD-Q4_K_XL.gguf \
LLAMA_SMOKE_EMB_MODEL=$M/embeddings/Qwen3-Embedding-0.6B-f16.gguf \
LLAMA_SMOKE_TOOLS_MODEL=$M/chat/Qwen3.5-0.8B-UD-Q4_K_XL.gguf \
  mix test --include smoke --include embeddings --include slow --include tools

# Two suites are model-fit sensitive; neither is a regression when it fails on
# a model CI does not pin (both verified identical at the previous pin):
#   * PerfAndCachingTest's two zero-draft n-gram tests assert
#     drafts_accepted > 0. They need a continuation that repeats n-grams.
#     Qwen3.5-2B and Llama-3.2-1B answer "1, 2, 3, ... 12" — every token new,
#     so nothing is ever drafted, while the outputs still match greedy decode.
#   * TestChat's forging *controls* ("special parsing would have been cheaper",
#     "the forged text holds no special token") do not hold for every template:
#     Muse Glimmer 1.5 escapes `<|`, and gpt-oss-20b's harmony rendering spells
#     no special-token text at all. The guard assertion itself passes.

# A second embedding model worth running: embeddinggemma-2 has n_embd_out
# (768) != n_embd (512) and defaults to mean pooling, which together caught
# two bugs in v0.8.56 that Qwen3-Embedding (last pooling, equal widths) cannot.
LLAMA_SMOKE_EMB_MODEL=$M/embeddings/embeddinggemma-2-Q8_0.gguf \
  mix test --include embeddings

# The decision tags: the tiny laya/openjev pair that CI uses, and the real
# Clef Flash (9B) behind its own tag because no tiny clef exists.
LLAMA_SMOKE_DECISION_LAYA_MODEL=$M/decision/tinylaya-for-testing-Q8_0.gguf \
LLAMA_SMOKE_DECISION_OPENJEV_MODEL=$M/decision/tinyopenjev-for-testing-Q8_0.gguf \
  mix test --include decision

LLAMA_SMOKE_DECISION_CLEF_MODEL=$M/decision/Cloudflare_clef-flash-Q8_0.gguf \
  mix test --include decision_clef

# DFlash speculative decoding: Inkling-2-Mini with its converted drafter, and
# Muse Glimmer 1.5 with dflash-Muse-Glimmer-1.5-30B.
LLAMA_SMOKE_DFLASH_MODEL=$M/chat/Inkling-2-Mini-Q8_0.gguf \
LLAMA_SMOKE_DFLASH_DRAFT_MODEL=$M/drafts/Inkling-2-Mini-DFlash2-BF16.gguf \
  mix test --include dflash

# lfm2-d1, lfm2-d1-omni, lfm3-d1, vllm-decision2 and vllm-d3 have no tag:
# check them with scripts/decision_compare.exs (below) on d1-3B,
# d1-omni-600M, d1-2B, Decision-2.0-Kai-0.6B and vllm-d3-edge. The d1-3B
# quants published before upstream's rename say "d1" and are refused by both
# sides; LiquidAI/d1-omni-600M-GGUF already says "lfm2-d1-omni",
# LiquidAI/d1-2B-GGUF says "lfm3-d1" and ggml-org/vllm-d3-edge-GGUF says
# "vllm-d3". vllm-sr's own
# Decision-2.0-*-GGUF files predate upstream support (arch qwen3, type
# "decision2") and load on neither side; convert vllm-sr/Decision-2.0-Kai-0.6B
# with the submodule's convert_hf_to_gguf.py (it needs transformers >= 5 for
# that tokenizer_config.json). granite-switch and h2o-lightning have no tag
# either: ibm-granite/granite-switch-4.1-8b-GGUF (converted at b11798, after
# upstream added the type) and h2oai/h2o-lightning-4b-gguf (the files without
# "stock-" in the name; the stock- ones carry no decision metadata).
# openbmb-minicpm-ocr-jev is not supported (two images per request), so there
# is nothing to compare.

LLAMA_SMOKE_MTP_MODEL=$M/chat/Qwen3.8-27B-Q4_K_M.gguf \
LLAMA_SMOKE_MTP_DRAFT_MODEL=$M/drafts/mtp-Qwen3.8-27B-Q4_0.gguf \
  mix test --include mtp_sidecar

# The Qwen pair is required: MTPSidecarTest has no skip and calls path!/1.
# Add the E4B pair to also run MTPE4BSidecarTest. Unset E4B vars skip that
# module, so the Qwen-only command above stays green (the library has no E4B
# pair; the Qwen4-35B-A3B shards and mtp-Qwen4-35B-A3B-Q8_0 are a second one).
LLAMA_SMOKE_MTP_MODEL=$M/chat/Qwen3.8-27B-Q4_K_M.gguf \
LLAMA_SMOKE_MTP_DRAFT_MODEL=$M/drafts/mtp-Qwen3.8-27B-Q4_0.gguf \
LLAMA_SMOKE_MTP_E4B_MODEL=~/Downloads/models/chat/gemma-4-E4B-it-Q4_K_M.gguf \
LLAMA_SMOKE_MTP_E4B_DRAFT_MODEL=~/Downloads/models/drafts/mtp-gemma-4-E4B-it-Q8_0.gguf \
  mix test --include mtp_sidecar

# :rpc_live needs an RPC build AND a reachable worker, and must run with no
# model tag beside it — see test/test_helper.exs for why combining them aborts.
# The worker can be local: another BEAM running LlamaCppEx.RPC.Server, or
# `LLAMA_RPC=1 make rpc-server` and upstream's ggml-rpc-server binary.
LLAMA_RPC=1 LLAMA_BACKEND=metal MIX_ENV=test mix run --no-halt -e \
  'LlamaCppEx.RPC.Server.start_link(endpoint: "127.0.0.1:50052")' &
LLAMA_RPC=1 LLAMA_RPC_ENDPOINT=127.0.0.1:50052 \
  mix test --include rpc_live

# Verify formatting and types
mix format --check-formatted
mix dialyzer
```

Then check that a Hex **source** build still works, which is the path every
`LLAMA_BACKEND` user and every unlisted target takes. It exercises the Makefile's
llama.cpp clone, so it catches a `LLAMA_COMMIT` that drifted from the submodule:

```bash
mix hex.build
d=$(mktemp -d) && tar xf llama_cpp_ex-*.tar -C "$d" && tar xzf "$d"/contents.tar.gz -C "$d"
(cd "$d" && mix deps.get && LLAMA_BACKEND=cpu mix compile)
git -C "$d"/vendor/llama.cpp rev-parse HEAD   # must equal the submodule SHA
```

## 4. Update version and changelog

1. **`mix.exs`**: bump `@version` on `LlamaCppEx.MixProject` (e.g. `"0.8.42"` → `"0.8.43"`)
2. **`CHANGELOG.md`**: add a new `## vX.Y.Z` section at the top with:
   - The submodule commit range and count
   - Notable changes categorized by subsystem (follow existing format)

To list commits for the changelog:

```bash
git -C vendor/llama.cpp log --oneline <old-commit>..<new-commit>
```

## 5. Commit

```bash
git add vendor/llama.cpp mix.exs CHANGELOG.md
git commit -m "Bump llama.cpp to <short-hash>, release vX.Y.Z"
```

## 6. Tag and push

```bash
git tag vX.Y.Z
git push origin master
git push origin vX.Y.Z
```

The tag push triggers the **precompile workflow**
(`.github/workflows/precompile.yml`), which does everything including the Hex
publish. The jobs run in this order:

1. **`prepare_release`** creates the GitHub Release as a *draft*, so nothing is
   visible while assets are still arriving.
2. **`precompile`** (4 legs: macOS/Metal and Linux/CPU × OTP 27 and OTP 29)
   builds each NIF with `LLAMA_PORTABLE=1` and uploads its `.tar.gz` into the
   draft. Only the tarballs are uploaded — the `.sha256` sidecars stay on the
   runner so the next job hashes the bytes it actually downloads.
3. **`checksum`** verifies every artifact `mix.exs` declares is present, flips the
   release out of draft, runs `mix elixir_make.checksum --all`, verifies the
   resulting `checksum.exs` has an entry for each of them, and commits it to
   `master`.
4. **`publish`** runs in the `hex` GitHub environment, the only place
   `HEX_API_KEY` lives. The environment accepts `v*` tags only and has a
   required reviewer, so the job **waits for approval** (Actions → the run →
   *Review deployments*). Approve once the release and `checksum.exs` look
   right. It checks out the **tag** (not `master`), takes only `checksum.exs`
   from `master`, verifies every published artifact against those checksums,
   compiles once, and runs `mix hex.publish --yes`.

The only manual step after the tag push is that approval. Watch the run; if a
leg fails, the release stays a draft and nothing reaches Hex.

If you ever need to publish manually — a workflow outage, say — reproduce what
`publish` does rather than publishing from `master`:

```bash
git checkout vX.Y.Z
git fetch origin master
git checkout origin/master -- checksum.exs
mix hex.publish
```

## Troubleshooting

### Compilation errors after upgrade

- **Missing function**: check if the API was renamed or removed in `include/llama.h`
- **Struct field changes**: check `llama_model_params`, `llama_context_params`, `common_batch`
- **Common library changes**: `common/chat.h` is the most volatile dependency — check `common_chat_templates_inputs` and `common_chat_msg`

### Build downloads precompiled binary instead of compiling from source

Set `LLAMA_BACKEND` (to `cpu` if you do not care which). Any value flips
`make_force_build` in `mix.exs` and skips the download entirely. Bumping
`@version` also works, but only because no artifact exists for the new version
yet.

### CI precompile fails

Check `.github/workflows/precompile.yml`. Common issues:

- New llama.cpp dependencies not available in CI runners
- CMake flag changes requiring updates to the `Makefile`
- **The tag is not strict semver.** Every job re-derives the version from
  `GITHUB_REF` and refuses anything that is not `X.Y.Z[-pre][+build]`, because
  that value is interpolated into a `sed` script. `vX.Y.Z-rc1` is fine,
  `v1.2` and `vlatest` are not.
- **A matrix leg failed.** The release then stays a draft and nothing is
  published to Hex. Fix the leg and re-run the workflow; `prepare_release`
  reuses the existing draft and the uploads use `--clobber`.
- **`checksum.exs` came back incomplete.** `mix elixir_make.checksum` prints an
  error but still exits 0 when an artifact download fails, so the workflow
  re-checks the file against the artifact list derived from `mix.exs` and fails
  the release itself. Re-running is usually enough.
