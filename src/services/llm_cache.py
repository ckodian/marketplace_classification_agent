"""Response cache for LLM calls, stored in Postgres (table llm_cache).

CachedLLM wraps any LLMClient and has the same interface, so the agents
and pipeline don't know it's there. make_llm() adds it when
LLM_CACHE_MODE is not "off".

Modes (LLM_CACHE_MODE):
  use      return a stored reply when there is one; otherwise call and store
  refresh  always call, and overwrite the stored reply (e.g. to measure
           run-to-run variation, or after re-pulling an Ollama model)
  off      no cache at all

What makes a cache key: provider, model, system prompt, user prompt, the
output model's JSON schema, the output-token cap and, for Ollama only, the
temperature (Anthropic ignores it). Anything else that changes the reply
without changing those, such as re-pulling an Ollama tag like
"gemma4:latest", needs mode "refresh" or a model name that changes.

The cache uses its own short database sessions, separate from the request's,
so a stored reply survives even if the rest of the pipeline later fails.
"""

import hashlib
import json
import logging
import time
from typing import Literal, TypeVar

from pydantic import BaseModel, ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.config import settings
from src.services.llm import LLMCall, LLMClient

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
CacheMode = Literal["use", "refresh", "off"]

# Bump when the key recipe changes, to orphan old entries.
KEY_VERSION = 1

GET_SQL = text("""
    SELECT response, input_tokens, output_tokens, cache_read_input_tokens,
           cache_creation_input_tokens, stop_reason
      FROM llm_cache
     WHERE cache_key = :key
""")

HIT_SQL = text("""
    UPDATE llm_cache SET hit_count = hit_count + 1, last_hit_at = now()
     WHERE cache_key = :key
""")

PUT_SQL = text("""
    INSERT INTO llm_cache
        (cache_key, provider, model, output_schema, response,
         input_tokens, output_tokens, cache_read_input_tokens,
         cache_creation_input_tokens, latency_ms, stop_reason)
    VALUES
        (:key, :provider, :model, :output_schema, :response,
         :input_tokens, :output_tokens, :cache_read_input_tokens,
         :cache_creation_input_tokens, :latency_ms, :stop_reason)
    ON CONFLICT (cache_key) DO UPDATE SET
        response = EXCLUDED.response,
        input_tokens = EXCLUDED.input_tokens,
        output_tokens = EXCLUDED.output_tokens,
        cache_read_input_tokens = EXCLUDED.cache_read_input_tokens,
        cache_creation_input_tokens = EXCLUDED.cache_creation_input_tokens,
        latency_ms = EXCLUDED.latency_ms,
        stop_reason = EXCLUDED.stop_reason,
        created_at = now()
""")


def cache_key(
    provider: str, model: str, system: str, user: str,
    output: type[BaseModel], temperature: float,
) -> str:
    basis = {
        "v": KEY_VERSION,
        "provider": provider,
        "model": model,
        "system": system,
        "user": user,
        "schema": output.model_json_schema(),
        "max_tokens": settings.llm_max_output_tokens,
        # Anthropic has no sampling parameters, so temperature doesn't change its reply.
        "temperature": temperature if provider == "ollama" else None,
    }
    blob = json.dumps(basis, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachedLLM:
    """An LLMClient that answers from llm_cache when it can."""

    def __init__(
        self,
        inner: LLMClient,
        session_factory: async_sessionmaker[AsyncSession],
        mode: CacheMode = "use",
    ):
        self.inner = inner
        self.provider = inner.provider
        self.model = inner.model
        self.mode = mode
        self.last_call: LLMCall | None = None
        self._sessions = session_factory

    async def aclose(self) -> None:
        await self.inner.aclose()

    async def __aenter__(self) -> "CachedLLM":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def complete_json(
        self, system: str, user: str, output: type[T], temperature: float = 0.0
    ) -> T:
        if self.mode == "off":
            result = await self.inner.complete_json(system, user, output, temperature)
            self.last_call = self.inner.last_call
            return result

        key = cache_key(self.provider, self.model, system, user, output, temperature)

        if self.mode == "use":
            hit = await self._get(key, output)
            if hit is not None:
                return hit

        # Miss (or refresh): call the model. Errors propagate and nothing is stored.
        result = await self.inner.complete_json(system, user, output, temperature)
        self.last_call = self.inner.last_call
        await self._put(key, output, result)
        return result

    async def _get(self, key: str, output: type[T]) -> T | None:
        started = time.perf_counter()
        try:
            async with self._sessions() as s:
                row = (await s.execute(GET_SQL, {"key": key})).first()
                if row is None:
                    return None
                try:
                    parsed = output.model_validate_json(row.response)
                except ValidationError:
                    # The model's validators changed since this was stored. Treat as a miss;
                    # the fresh reply will overwrite it.
                    logger.info("llm_cache: stored %s no longer validates; calling again",
                                output.__name__)
                    return None
                await s.execute(HIT_SQL, {"key": key})
                await s.commit()
        except Exception:
            # The cache must never break classification: log and fall through to a real call.
            logger.warning("llm_cache lookup failed; calling the model", exc_info=True)
            return None

        self.last_call = LLMCall(
            provider=self.provider, model=self.model,
            input_tokens=row.input_tokens, output_tokens=row.output_tokens,
            cache_read_input_tokens=row.cache_read_input_tokens,
            cache_creation_input_tokens=row.cache_creation_input_tokens,
            latency_ms=int((time.perf_counter() - started) * 1000),
            stop_reason=row.stop_reason,
            cached=True,
        )
        logger.info("llm_cache hit: %s via %s/%s", output.__name__, self.provider, self.model)
        return parsed

    async def _put(self, key: str, output: type[BaseModel], result: BaseModel) -> None:
        call = self.last_call
        try:
            async with self._sessions() as s:
                await s.execute(PUT_SQL, {
                    "key": key,
                    "provider": self.provider,
                    "model": self.model,
                    "output_schema": output.__name__,
                    "response": result.model_dump_json(),
                    "input_tokens": call.input_tokens if call else 0,
                    "output_tokens": call.output_tokens if call else 0,
                    "cache_read_input_tokens": call.cache_read_input_tokens if call else 0,
                    "cache_creation_input_tokens": call.cache_creation_input_tokens if call else 0,
                    "latency_ms": call.latency_ms if call else 0,
                    "stop_reason": call.stop_reason if call else None,
                })
                await s.commit()
        except Exception:
            logger.warning("llm_cache store failed; continuing without caching", exc_info=True)
