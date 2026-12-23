"""Structured-output LLM clients.

The agents depend on one method: complete_json(system, user, OutputModel).
The output model's JSON schema is sent to the provider as the required
response format, and the reply is validated against the same model.

Providers:
  OllamaChat     local models through Ollama's /api/chat `format`
  AnthropicChat  Claude through the Messages API `output_config.format`

make_llm(role) picks the provider and model for the classifier or the
critic from settings, so the agents and the pipeline never name a provider,
and wraps it in the response cache (src/services/llm_cache.py) unless
LLM_CACHE_MODE=off.

Each client records its most recent call in `last_call` (model, tokens,
latency, stop reason), for the trace and for cost reporting. Clients are
created per request and the pipeline calls them one at a time, so this is
safe; don't share one client between concurrent pipelines.
"""

import logging
import time
from typing import Literal, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from src.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
Role = Literal["classifier", "critic"]


class LLMError(Exception):
    def __init__(self, message: str, raw: str | None = None):
        super().__init__(message)
        self.raw = raw  # the model's raw reply, kept for the trace


class LLMCall(BaseModel):
    """What one completed call cost. Tokens are 0 when the provider doesn't report them."""
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    latency_ms: int
    stop_reason: str | None = None
    # True when the reply came from llm_cache: the tokens are what the
    # original call used, and this call cost nothing.
    cached: bool = False


class LLMClient(Protocol):
    provider: str
    model: str
    last_call: LLMCall | None

    async def complete_json(
        self, system: str, user: str, output: type[T], temperature: float = 0.0
    ) -> T: ...

    async def aclose(self) -> None: ...


def _parse(output: type[T], raw: str) -> T:
    try:
        return output.model_validate_json(raw)
    except ValidationError as e:
        raise LLMError(f"{output.__name__} failed validation: {e.errors()[:3]}", raw=raw) from e


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

class OllamaChat:
    provider = "ollama"

    def __init__(self, model: str | None = None, client: httpx.AsyncClient | None = None):
        self.model = model or settings.ollama_text_model
        self.last_call: LLMCall | None = None
        self._client = client or httpx.AsyncClient(
            base_url=settings.ollama_base_url.rstrip("/"),
            # Fail fast if Ollama isn't running; allow slow generation.
            timeout=httpx.Timeout(connect=5.0, read=settings.timeout_llm_ollama_seconds,
                                  write=30.0, pool=5.0),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "OllamaChat":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def complete_json(
        self, system: str, user: str, output: type[T], temperature: float = 0.0
    ) -> T:
        started = time.perf_counter()
        try:
            res = await self._client.post("/api/chat", json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "format": output.model_json_schema(),
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": settings.llm_max_output_tokens,
                    "repeat_penalty": 1.1,
                },
            })
            res.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise LLMError(f"Ollama {e.response.status_code}: {e.response.text[:300]}") from e
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama request failed: {e!r}") from e

        body = res.json()
        self.last_call = LLMCall(
            provider=self.provider, model=self.model,
            input_tokens=body.get("prompt_eval_count", 0),
            output_tokens=body.get("eval_count", 0),
            latency_ms=int((time.perf_counter() - started) * 1000),
            stop_reason=body.get("done_reason"),
        )
        raw = body.get("message", {}).get("content", "")
        if self.last_call.stop_reason == "length":
            raise LLMError(f"{output.__name__} cut off at {settings.llm_max_output_tokens} "
                           f"output tokens", raw=raw)
        return _parse(output, raw)


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------

class AnthropicChat:
    """Claude through the Messages API with JSON outputs.

    Notes:
    - The schema is passed through anthropic.transform_schema(), which moves
      constraints the API doesn't enforce (min/max, lengths) into field
      descriptions. The reply is still validated against the Pydantic model
      here, so those constraints are checked on our side.
    - `temperature` is accepted for interface compatibility but not sent:
      the current Messages API has no sampling parameters. For repeatable
      results, rely on the response cache rather than temperature.
    """

    provider = "anthropic"

    def __init__(self, model: str, client=None):
        import anthropic  # imported here so Ollama-only setups don't need the package

        if client is None:
            key = settings.anthropic_api_key
            if key is None or not key.get_secret_value():
                raise LLMError("ANTHROPIC_API_KEY is not set; add it to .env")
            client = anthropic.AsyncAnthropic(
                api_key=key.get_secret_value(),
                max_retries=settings.anthropic_max_retries,
                timeout=float(settings.timeout_llm_request_seconds),
            )
        self._anthropic = anthropic
        self._client = client
        self.model = model
        self.last_call: LLMCall | None = None
        self._schemas: dict[type, dict] = {}

    async def aclose(self) -> None:
        await self._client.close()

    async def __aenter__(self) -> "AnthropicChat":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    def _schema(self, output: type[BaseModel]) -> dict:
        if output not in self._schemas:
            self._schemas[output] = self._anthropic.transform_schema(output)
        return self._schemas[output]

    async def complete_json(
        self, system: str, user: str, output: type[T], temperature: float = 0.0
    ) -> T:
        a = self._anthropic
        started = time.perf_counter()
        try:
            msg = await self._client.messages.create(
                model=self.model,
                max_tokens=settings.llm_max_output_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"format": {"type": "json_schema", "schema": self._schema(output)}},
                # Caches the prompt prefix when it's long enough to qualify;
                # check cache_read_input_tokens in last_call to see if it does.
                cache_control={"type": "ephemeral"},
            )
        except a.APIStatusError as e:
            raise LLMError(f"Anthropic {e.status_code}: {str(e.message)[:300]}") from e
        except a.APIConnectionError as e:  # includes timeouts
            raise LLMError(f"Anthropic request failed: {e!r}") from e

        u = msg.usage
        self.last_call = LLMCall(
            provider=self.provider, model=self.model,
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_input_tokens=u.cache_read_input_tokens or 0,
            cache_creation_input_tokens=u.cache_creation_input_tokens or 0,
            latency_ms=int((time.perf_counter() - started) * 1000),
            stop_reason=msg.stop_reason,
        )
        raw = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")

        if msg.stop_reason == "max_tokens":
            raise LLMError(f"{output.__name__} cut off at {settings.llm_max_output_tokens} "
                           f"output tokens", raw=raw)
        if msg.stop_reason == "refusal":
            raise LLMError(f"{output.__name__}: the model declined to answer", raw=raw)
        return _parse(output, raw)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_llm(role: Role) -> LLMClient:
    """The client for one agent, as configured in settings.

    classifier: CLASSIFIER_PROVIDER, CLASSIFIER_MODEL
    critic:     CRITIC_PROVIDER, CRITIC_MODEL
    An empty model uses that provider's default for the role.
    """
    provider = settings.classifier_provider if role == "classifier" else settings.critic_provider
    model = settings.classifier_model if role == "classifier" else settings.critic_model

    if provider == "anthropic":
        default = (settings.anthropic_classifier_model if role == "classifier"
                   else settings.anthropic_critic_model)
        client: LLMClient = AnthropicChat(model or default)
    elif provider == "ollama":
        default = settings.ollama_text_model if role == "classifier" else settings.ollama_critic_model
        client = OllamaChat(model or default)
    else:
        raise ValueError(f"unknown provider {provider!r} for {role}")

    if settings.llm_cache_mode != "off":
        # Imported here: llm_cache imports this module.
        from src.database import async_session_factory
        from src.services.llm_cache import CachedLLM
        client = CachedLLM(client, async_session_factory, mode=settings.llm_cache_mode)

    logger.info("%s uses %s / %s (cache: %s)", role, client.provider, client.model,
                settings.llm_cache_mode)
    return client
