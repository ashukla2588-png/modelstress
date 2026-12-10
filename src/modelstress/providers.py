"""Interchangeable image question-answering providers."""

import base64
import json
import os
import re
import shlex
import ssl
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import perf_counter, time
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

import certifi

OPENROUTER = "https://openrouter.ai/api/v1"
FREE_ROUTER = "openrouter/free"
DEFAULT_MAX_OUTPUT_TOKENS = 512
OLLAMA = "http://127.0.0.1:11434/api/chat"


class ProviderError(RuntimeError):
    """A provider could not complete the request."""


class RateLimitError(ProviderError):
    def __init__(self, retry_after=None, *, quota_exhausted=False, source=None):
        reason = "free request quota exhausted" if quota_exhausted else "rate limited"
        if source in ("upstream_provider_shared_pool", "openrouter_free_tier_per_minute"):
            reason += f" ({source})"
        super().__init__(f"HTTP 429: {reason}.")
        self.retry_after = retry_after
        self.quota_exhausted = quota_exhausted


def rate_limit_error(headers, body):
    delays = []
    retry_after = headers.get("Retry-After", "").strip()
    if retry_after.isascii() and retry_after.isdecimal() and len(retry_after) <= 12:
        delays.append(int(retry_after))
    elif retry_after:
        try:
            delays.append(parsedate_to_datetime(retry_after).timestamp() - time())
        except (TypeError, ValueError, OverflowError):
            pass
    reset = headers.get("X-RateLimit-Reset", "").strip()
    if reset.isascii() and reset.isdecimal() and len(reset) in (10, 13):
        delays.append(int(reset) / (1000 if len(reset) == 13 else 1) - time())

    error = body.get("error") if isinstance(body, dict) else None
    error = error if isinstance(error, dict) else {}
    metadata = error.get("metadata")
    source = metadata.get("limit_source", "") if isinstance(metadata, dict) else ""
    message = str(error.get("message", "")).casefold()
    quota = "per_day" in str(source).casefold() or bool(re.search(
        r"daily|per[ -]day|(?:quota|day).{0,25}(?:exhausted|exceeded)|free-models-per-day", message,
    ))
    return RateLimitError(max(0, *delays) if delays else None, quota_exhausted=quota, source=source)


@dataclass(frozen=True)
class ModelResponse:
    provider: str
    requested_model: str
    model: str
    answer: str
    response_time_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: float
    finish_reason: str | None = None
    reasoning_tokens: int | None = None


class VisionProvider(Protocol):
    def answer(self, image: Path, question: str) -> ModelResponse: ...


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_json(url, *, payload=None, api_key=None):
    headers = {"Accept": "application/json"}
    body = None
    if payload is not None:
        body = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        context = ssl.create_default_context()
        context.load_verify_locations(certifi.where())
        handlers = [NoRedirect(), HTTPSHandler(context=context)]
        if url == OLLAMA:
            handlers.append(ProxyHandler({}))
        opener = build_opener(*handlers)
        with opener.open(Request(url, body, headers), timeout=90) as response:
            result = json.load(response)
    except HTTPError as error:
        status = error.code
        with error:
            if status == 429:
                try:
                    detail = json.loads(error.read(16_384))
                except (ValueError, OSError):
                    detail = {}
                raise rate_limit_error(error.headers or {}, detail) from None
        raise ProviderError(f"Provider returned HTTP {status}.") from None
    except (URLError, TimeoutError, OSError, ValueError):
        raise ProviderError("Could not read a JSON response from the provider.") from None
    if not isinstance(result, dict) or result.get("error"):
        raise ProviderError("Provider returned an error or an invalid JSON response.")
    return result


def default_dotenv() -> Path:
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").is_file():
        return checkout / ".env"
    return Path.cwd() / ".env"


def valid_key(value: str) -> bool:
    return bool(value) and value.isascii() and value.isprintable() and not any(
        char.isspace() for char in value
    )


def load_openrouter_key(path: Path | None = None) -> str:
    """Read the checkout's dotenv file, with a process environment fallback."""
    path = default_dotenv() if path is None else path.resolve()
    try:
        contents = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        problem = "file does not exist"
    except (OSError, UnicodeError):
        raise ProviderError(f"Could not read the OpenRouter .env file at {path}.") from None
    else:
        problem = "file is empty" if not contents.strip() else "entry is missing or empty"
        for line in contents.splitlines():
            name, separator, value = line.strip().partition("=")
            if not separator or name.split() not in (
                ["OPENROUTER_API_KEY"], ["export", "OPENROUTER_API_KEY"],
            ):
                continue
            try:
                parts = shlex.split(value, comments=True)
            except ValueError:
                parts = []
                problem = "entry has invalid quoting"
            if len(parts) == 1 and valid_key(parts[0]):
                return parts[0]
            if parts:
                problem = "entry has an invalid value"

    inherited = os.environ.get("OPENROUTER_API_KEY", "")
    if valid_key(inherited):
        return inherited
    raise ProviderError(f"Set OPENROUTER_API_KEY in your local .env file ({path}; {problem}).")


def is_free_vision(entry):
    try:
        model = entry["id"]
        architecture = entry["architecture"]
        pricing = entry["pricing"]
        return (
            model.endswith(":free")
            and {"text", "image"}.issubset(architecture["input_modalities"])
            and "text" in architecture["output_modalities"]
            and {"prompt", "completion"}.issubset(pricing)
            and all(Decimal(str(price)) == 0 for price in pricing.values())
        )
    except (KeyError, TypeError, AttributeError, InvalidOperation):
        return False


def free_vision_models() -> list[str]:
    catalog = request_json(f"{OPENROUTER}/models").get("data")
    if not isinstance(catalog, list):
        raise ProviderError("OpenRouter returned an invalid model catalog.")
    return [FREE_ROUTER, *sorted({entry["id"] for entry in catalog if is_free_vision(entry)})]


def image_payload(path):
    data = path.read_bytes()
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    else:
        raise ValueError("Select a PNG or JPEG image.")
    return mime, base64.b64encode(data).decode("ascii")


def answer_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ProviderError("The provider returned no text answer.")
    return value.strip()


def completion_answer(message):
    if message.get("refusal"):
        return "ABSTAIN"
    value = message["content"]
    if value is None or isinstance(value, str) and not value.strip():
        return ""
    return answer_text(value)


class OpenRouterProvider:
    def __init__(self, model: str = FREE_ROUTER, *, dotenv: Path | None = None,
                 max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS):
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError("Maximum output tokens must be a positive integer.")
        self.max_output_tokens = max_output_tokens
        self.model = model
        self.dotenv = dotenv
        self._validated_model = None

    def answer(self, image: Path, question: str) -> ModelResponse:
        if self.model != FREE_ROUTER and self.model != self._validated_model:
            if not self.model.endswith(":free") or self.model not in free_vision_models():
                raise ProviderError("Select openrouter/free or a model from the free vision list.")
            self._validated_model = self.model
        api_key = load_openrouter_key(self.dotenv)
        mime, encoded = image_payload(image)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": question},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
            ]}],
            "stream": False,
            "max_tokens": self.max_output_tokens,
            "provider": {
                "allow_fallbacks": False,
                "max_price": {"prompt": 0, "completion": 0, "request": 0, "image": 0},
            },
        }
        start = perf_counter()
        response = request_json(f"{OPENROUTER}/chat/completions", payload=payload, api_key=api_key)
        elapsed = perf_counter() - start
        try:
            choice = response["choices"][0]
            if choice.get("error"):
                raise ProviderError("OpenRouter could not complete inference.")
            answer = completion_answer(choice["message"])
            usage = response.get("usage") or {}
            model = answer_text(response.get("model"))
            if self.model != FREE_ROUTER and model != self.model:
                raise ProviderError("OpenRouter reported a different model than the pinned model.")
            cost = float(usage.get("cost") or 0)
            details = usage.get("completion_tokens_details")
            reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise ProviderError("OpenRouter returned an invalid completion.") from None
        return ModelResponse(
            "openrouter", self.model, model.replace(api_key, "[redacted]"),
            answer.replace(api_key, "[redacted]"), elapsed, usage.get("prompt_tokens"),
            usage.get("completion_tokens"), usage.get("total_tokens"), cost,
            choice.get("finish_reason"), reasoning_tokens,
        )


class OllamaProvider:
    def __init__(self, model: str):
        if model.lower().endswith((":cloud", "-cloud")):
            raise ProviderError("Choose a locally installed Ollama vision model.")
        self.model = model

    def answer(self, image: Path, question: str) -> ModelResponse:
        _, encoded = image_payload(image)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": question, "images": [encoded]}],
            "stream": False,
        }
        start = perf_counter()
        response = request_json(OLLAMA, payload=payload)
        elapsed = perf_counter() - start
        try:
            answer = completion_answer(response["message"])
        except (KeyError, TypeError, AttributeError):
            raise ProviderError("Ollama returned an invalid completion.") from None
        prompt = response.get("prompt_eval_count")
        completion = response.get("eval_count")
        total = prompt + completion if isinstance(prompt, int) and isinstance(completion, int) else None
        return ModelResponse("ollama", self.model, response.get("model") or self.model,
                             answer, elapsed, prompt, completion, total, 0.0)


class MockProvider:
    def __init__(self, answer: str = "Mock answer", *, model: str = "mock-vision"):
        self.response = ModelResponse("mock", model, model, answer, 0.0, 0, 0, 0, 0.0)

    def answer(self, image: Path, question: str) -> ModelResponse:
        return self.response
