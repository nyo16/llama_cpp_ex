defmodule LlamaCppEx.GrammarCache do
  @moduledoc """
  Bounded ETS cache for JSON Schema → GBNF grammar conversions.

  Started automatically by `LlamaCppEx.Application`. Lookups are lock-free ETS
  reads keyed directly by the schema map, avoiding repeated JSON encoding and
  C++ schema-to-GBNF conversion on structured-output workloads that reuse the
  same schemas across requests.

  Compiled llama.cpp grammar state machines are additionally cached per
  `LlamaCppEx.Model` in C++ (LRU, cloned on hit via `llama_sampler_clone`), so
  repeated `Sampler.create/2` calls with the same grammar skip GBNF parsing
  without pinning unloaded models in memory.
  """

  use GenServer

  @table :llama_cpp_ex_grammar_cache
  @max_entries 256

  def start_link(opts \\ []) do
    GenServer.start_link(__MODULE__, opts, name: __MODULE__)
  end

  @doc """
  Looks up a cached GBNF string for `schema`, or computes and caches it via `fun`.
  Only `{:ok, gbnf}` results are cached; errors are returned uncached.
  """
  @spec fetch_or_compute(map(), (-> {:ok, String.t()} | {:error, term()})) ::
          {:ok, String.t()} | {:error, term()}
  def fetch_or_compute(schema, fun) when is_map(schema) and is_function(fun, 0) do
    case lookup(schema) do
      {:ok, gbnf} ->
        {:ok, gbnf}

      :miss ->
        case fun.() do
          {:ok, gbnf} = ok ->
            put(schema, gbnf)
            ok

          error ->
            error
        end
    end
  end

  @doc "Clears all cached JSON Schema → GBNF entries."
  @spec clear() :: :ok
  def clear do
    if :ets.whereis(@table) != :undefined do
      :ets.delete_all_objects(@table)
    end

    :ok
  end

  @doc "Returns the number of cached schema entries."
  @spec size() :: non_neg_integer()
  def size do
    case :ets.whereis(@table) do
      :undefined -> 0
      tid -> :ets.info(tid, :size)
    end
  end

  defp lookup(schema) do
    case :ets.whereis(@table) do
      :undefined ->
        :miss

      tid ->
        case :ets.lookup(tid, schema) do
          [{^schema, gbnf}] -> {:ok, gbnf}
          [] -> :miss
        end
    end
  end

  defp put(schema, gbnf) do
    case :ets.whereis(@table) do
      :undefined ->
        :ok

      tid ->
        if :ets.info(tid, :size) >= @max_entries do
          :ets.delete_all_objects(tid)
        end

        :ets.insert(tid, {schema, gbnf})
        :ok
    end
  end

  @impl true
  def init(_opts) do
    :ets.new(@table, [
      :named_table,
      :public,
      :set,
      read_concurrency: true,
      write_concurrency: true
    ])

    {:ok, %{}}
  end
end
