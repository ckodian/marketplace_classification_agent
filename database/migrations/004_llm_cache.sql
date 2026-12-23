-- Response cache for LLM calls.
--
-- One row per distinct request: the key is a hash of provider, model,
-- system prompt, user prompt, output schema and sampling settings. Any
-- change to a prompt, the schema or the model produces a new key, so a
-- prompt experiment always calls the model, while rerunning unchanged
-- work (an evaluation, a replayed event) costs nothing.
--
-- Only successful, validated replies are stored. Failures are never cached.

CREATE TABLE llm_cache (
    cache_key                   text PRIMARY KEY,          -- sha256 hex of the request
    provider                    text NOT NULL,
    model                       text NOT NULL,
    output_schema               text NOT NULL,             -- Pydantic model name, for reading the table
    response                    text NOT NULL,             -- the raw JSON reply that passed validation
    input_tokens                int  NOT NULL DEFAULT 0,
    output_tokens               int  NOT NULL DEFAULT 0,
    cache_read_input_tokens     int  NOT NULL DEFAULT 0,
    cache_creation_input_tokens int  NOT NULL DEFAULT 0,
    latency_ms                  int  NOT NULL DEFAULT 0,  -- of the original call
    stop_reason                 text,
    hit_count                   int  NOT NULL DEFAULT 0,
    created_at                  timestamptz NOT NULL DEFAULT now(),
    last_hit_at                 timestamptz
);

CREATE INDEX llm_cache_model_idx   ON llm_cache (provider, model);
CREATE INDEX llm_cache_created_idx ON llm_cache (created_at);
