"""EleutherAI lm-evaluation-harness LM provider backed by the Idemcore chat API."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

from .receipts import ReceiptEntry, ReceiptLedger, extract_receipt

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.idemcore.net/v1"
DEFAULT_MODEL = "qwen3-30b-a3b-fp8"
SUPPORTED_MODELS: tuple[str, ...] = (
    "qwen3-30b-a3b-fp8",
    "qwen3-coder-30b-a3b-fp8",
    "qwen3-vl-30b-a3b-fp8",
)
IDEMCORE_ENV_KEY = "IDEMCORE_API_KEY"
IDEMCORE_ENV_BASE_URL = "IDEMCORE_BASE_URL"
DETERMINISTIC_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_GEN_TOKS = 256
DEFAULT_MAX_RETRIES = 3
PACKAGE_VERSION = "0.1.2"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

# Generation parameters that are either set by this provider or not forwarded.
_LOGLIKELIHOOD_MESSAGE = (
    "Idemcore exposes text generation through /v1/chat/completions and does not return "
    "token log-probabilities, so {method}() is not supported by idemcore-lm-eval. "
    "Use generation tasks, which call generate_until()."
)


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-lm-eval."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key or base URL is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore API returns an error or an unusable response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off", ""}:
        return False
    return default


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise IdemcoreConfigError(f"{name} must be a whole number.")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise IdemcoreConfigError(f"{name} must be a whole number, got {value!r}.") from exc


def _as_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise IdemcoreConfigError(f"{name} must be a number, got {value!r}.") from exc


def normalise_until(until: Any) -> list[str]:
    """Normalise a lm-eval `until` value (str, list/tuple of str, or None) to a list of strings."""
    if until is None:
        return []
    if isinstance(until, str):
        return [until] if until else []
    if isinstance(until, (list, tuple)):
        return [str(item) for item in until if item is not None and str(item) != ""]
    return [str(until)]


def truncate_at_stop(text: str, stops: Sequence[str]) -> str:
    """Cut `text` at the earliest occurrence of any stop sequence."""
    cut = len(text)
    for stop in stops:
        if not stop:
            continue
        index = text.find(stop)
        if index != -1 and index < cut:
            cut = index
    return text[:cut]


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type", "text") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def _normalise_messages(messages: Sequence[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, Mapping):
            role = str(message.get("role") or "user")
            result.append({"role": role, "content": _content_to_text(message.get("content"))})
        elif isinstance(message, str):
            result.append({"role": "user", "content": message})
    return result


def context_to_messages(context: Any) -> list[dict[str, Any]] | None:
    """Return chat messages when `context` is a chat history, else None for plain text.

    With `--apply_chat_template`, lm-eval chat API models receive the chat history as a
    JSON-encoded list of `{"role", "content"}` messages (a `JsonChatStr`, whose `prompt`
    attribute holds the JSON). Plain strings are treated as user text.
    """
    prompt = getattr(context, "prompt", None)
    if isinstance(prompt, str):
        context = prompt
    if isinstance(context, (list, tuple)):
        return _normalise_messages(context)
    if isinstance(context, str):
        stripped = context.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except ValueError:
                return None
            if isinstance(parsed, list) and all(
                isinstance(item, Mapping) and "role" in item for item in parsed
            ):
                return _normalise_messages(parsed)
        return None
    return None


def _error_message(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        text = response.text.strip()
        return text[:500] if text else response.reason_phrase or "request failed"
    if isinstance(data, Mapping):
        err = data.get("error")
        if isinstance(err, Mapping):
            return str(err.get("message") or err)
        if isinstance(err, str):
            return err
        if isinstance(data.get("message"), str):
            return data["message"]
    return response.reason_phrase or "request failed"


@register_model("idemcore")
class IdemcoreLM(LM):
    """lm-eval LM provider for Idemcore hosted models with signed verifiable receipts.

    Every request is sent to `/v1/chat/completions` with `temperature=0.0` (greedy
    decoding), whatever temperature is passed at construction or in `gen_kwargs`.
    `generate_until` is supported; `loglikelihood` and `loglikelihood_rolling` raise
    `NotImplementedError`.
    """

    def __init__(
        self,
        model: str | None = None,
        pretrained: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_gen_toks: int | str = DEFAULT_MAX_GEN_TOKS,
        system_prompt: str | None = None,
        receipt_log_path: str | os.PathLike[str] | None = None,
        timeout: float | str = DEFAULT_TIMEOUT,
        max_retries: int | str = DEFAULT_MAX_RETRIES,
        truncate_at_stop: bool | str = True,
        strict_models: bool | str = False,
        temperature: float | str | None = None,
        http_client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.model = str(model or pretrained or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self.strict_models = _as_bool(strict_models, default=False)
        if self.strict_models and self.model not in SUPPORTED_MODELS:
            raise IdemcoreConfigError(
                f"Unsupported model {self.model!r}. Supported models: {', '.join(SUPPORTED_MODELS)}."
            )
        if self.model not in SUPPORTED_MODELS:
            logger.warning(
                "Model %r is not one of the documented Idemcore hosted models: %s",
                self.model,
                ", ".join(SUPPORTED_MODELS),
            )
        self._api_key = api_key
        self._base_url = base_url
        self._max_gen_toks = _as_int(max_gen_toks, "max_gen_toks")
        if self._max_gen_toks <= 0:
            raise IdemcoreConfigError("max_gen_toks must be a positive whole number.")
        self.system_prompt = system_prompt if system_prompt else None
        self.receipt_log_path = (
            Path(os.fspath(receipt_log_path)).expanduser() if receipt_log_path else None
        )
        self.timeout = _as_float(timeout, "timeout")
        self.max_retries = max(0, _as_int(max_retries, "max_retries"))
        self.truncate_at_stop = _as_bool(truncate_at_stop, default=True)
        if temperature is not None:
            try:
                requested = float(temperature)
            except (TypeError, ValueError):
                requested = None
            if requested is not None and requested != DETERMINISTIC_TEMPERATURE:
                logger.info(
                    "Ignoring temperature=%s; idemcore-lm-eval always sends 0.0.", temperature
                )
        self._extra_kwargs = dict(kwargs)
        self._client = http_client
        self._owns_client = http_client is None
        self._client_lock = threading.Lock()
        self._log_lock = threading.Lock()
        self._ledger = ReceiptLedger()
        self._request_counter = 0

    # ------------------------------------------------------------------ config
    def _resolve_api_key(self) -> str:
        key = self._api_key or os.environ.get(IDEMCORE_ENV_KEY)
        if not key:
            raise IdemcoreConfigError(
                "An Idemcore API key is required. Pass api_key=... or set IDEMCORE_API_KEY."
            )
        return key

    def _resolve_base_url(self) -> str:
        base = self._base_url or os.environ.get(IDEMCORE_ENV_BASE_URL) or DEFAULT_BASE_URL
        if not isinstance(base, str) or not base.strip():
            raise IdemcoreConfigError("base_url must be a non-empty URL.")
        return base.strip().rstrip("/")

    @property
    def endpoint(self) -> str:
        base = self._resolve_base_url()
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    @property
    def max_gen_toks(self) -> int:
        return self._max_gen_toks

    @property
    def temperature(self) -> float:
        return DETERMINISTIC_TEMPERATURE

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._resolve_api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"idemcore-lm-eval/{PACKAGE_VERSION}",
        }

    def get_client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(timeout=self.timeout)
                self._owns_client = True
            return self._client

    def close(self) -> None:
        """Close the HTTP client created by this provider."""
        with self._client_lock:
            if self._client is not None and self._owns_client:
                self._client.close()
                self._client = None

    # ---------------------------------------------------------------- receipts
    @property
    def ledger(self) -> ReceiptLedger:
        return self._ledger

    @property
    def last_receipt(self) -> dict[str, Any] | None:
        return self._ledger.last_receipt

    @property
    def last_receipt_entry(self) -> ReceiptEntry | None:
        return self._ledger.last_receipt_entry

    @property
    def receipts(self) -> list[dict[str, Any]]:
        return self._ledger.receipts

    @property
    def receipt_entries(self) -> list[ReceiptEntry]:
        return self._ledger.receipt_entries

    def clear_receipts(self) -> None:
        """Remove all receipts recorded by this provider."""
        self._ledger.clear_receipts()

    def _next_request_index(self) -> int:
        with self._log_lock:
            index = self._request_counter
            self._request_counter += 1
            return index

    def _record(
        self,
        data: Mapping[str, Any],
        headers: Mapping[str, str] | None,
        request_index: int,
    ) -> None:
        receipt, digest = extract_receipt(data, headers)
        response_id = str(data["id"]) if data.get("id") is not None else None
        model = str(data.get("model") or self.model)
        if receipt is not None:
            entry = self._ledger.record(
                receipt, receipt_sha256=digest, response_id=response_id, model=model
            )
            digest = entry.receipt_sha256
        if self.receipt_log_path is not None:
            line = {
                "request_index": request_index,
                "response_id": response_id,
                "model": model,
                "receipt": receipt,
                "receipt_sha256": digest if receipt is not None else None,
            }
            self._append_log(line)

    def _append_log(self, line: Mapping[str, Any]) -> None:
        assert self.receipt_log_path is not None
        text = json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n"
        with self._log_lock:
            path = self.receipt_log_path
            if path.parent and not path.parent.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()

    # ----------------------------------------------------------------- request
    def build_messages(self, context: Any) -> list[dict[str, Any]]:
        """Turn a lm-eval context into chat messages, adding `system_prompt` when set."""
        chat = context_to_messages(context)
        if chat is None:
            chat = [{"role": "user", "content": "" if context is None else str(context)}]
        if self.system_prompt and not any(m.get("role") == "system" for m in chat):
            chat = [{"role": "system", "content": self.system_prompt}, *chat]
        return chat

    def build_payload(self, context: Any, gen_kwargs: Mapping[str, Any] | None) -> dict[str, Any]:
        """Build the JSON body for /chat/completions with temperature=0.0."""
        gen = dict(gen_kwargs) if isinstance(gen_kwargs, Mapping) else {}
        max_tokens = gen.get("max_gen_toks", gen.get("max_tokens"))
        if max_tokens is None or max_tokens == "":
            max_tokens = self._max_gen_toks
        max_tokens = _as_int(max_tokens, "max_gen_toks")
        if max_tokens <= 0:
            max_tokens = self._max_gen_toks
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self.build_messages(context),
            "max_tokens": max_tokens,
            "stream": False,
        }
        stops = normalise_until(gen.get("until"))
        if stops:
            payload["stop"] = stops
        seed = gen.get("seed")
        if seed is not None and seed != "":
            payload["seed"] = _as_int(seed, "seed")
        # Greedy decoding is enforced regardless of constructor or gen_kwargs temperature.
        payload["temperature"] = DETERMINISTIC_TEMPERATURE
        return payload

    def _post(self, payload: Mapping[str, Any]) -> httpx.Response:
        headers = self._headers()
        client = self.get_client()
        attempt = 0
        while True:
            try:
                response = client.post(self.endpoint, json=dict(payload), headers=headers)
            except httpx.HTTPError as exc:
                if attempt >= self.max_retries:
                    raise IdemcoreAPIError(
                        f"Idemcore API request failed: {type(exc).__name__}: {exc}"
                    ) from exc
            else:
                if response.status_code < 400 or response.status_code not in _RETRY_STATUS:
                    return response
                if attempt >= self.max_retries:
                    return response
            attempt += 1
            time.sleep(min(2.0 ** (attempt - 1), 8.0))

    def _decode(self, response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            raise IdemcoreAPIError(
                f"Idemcore API error ({response.status_code}): {_error_message(response)}",
                status_code=response.status_code,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(
                "Idemcore API response was not valid JSON.", status_code=response.status_code
            ) from exc
        if not isinstance(data, dict):
            raise IdemcoreAPIError(
                "Idemcore API response JSON was not an object.", status_code=response.status_code
            )
        if isinstance(data.get("error"), (dict, str)):
            raise IdemcoreAPIError(
                f"Idemcore API error ({response.status_code}): {_error_message(response)}",
                status_code=response.status_code,
            )
        return data

    @staticmethod
    def _extract_text(data: Mapping[str, Any]) -> str:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise IdemcoreAPIError("Idemcore API response did not contain any choices.")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise IdemcoreAPIError("Idemcore API response choice was not an object.")
        message = choice.get("message")
        if isinstance(message, Mapping):
            text = _content_to_text(message.get("content"))
            if not text and isinstance(message.get("reasoning_content"), str):
                text = ""
            return text
        if isinstance(choice.get("text"), str):
            return choice["text"]
        return ""

    def generate_one(self, context: Any, gen_kwargs: Mapping[str, Any] | None = None) -> str:
        """Generate a continuation for one context and record any signed receipt."""
        gen = dict(gen_kwargs) if isinstance(gen_kwargs, Mapping) else {}
        payload = self.build_payload(context, gen)
        request_index = self._next_request_index()
        response = self._post(payload)
        data = self._decode(response)
        text = self._extract_text(data)
        self._record(data, response.headers, request_index)
        if self.truncate_at_stop:
            text = truncate_at_stop(text, normalise_until(gen.get("until")))
        return text

    # --------------------------------------------------------------- lm-eval API
    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        """Generate continuations for `generate_until` requests, preserving request order."""
        results: list[str] = []
        iterator: Any = requests
        if not disable_tqdm and requests:
            try:
                from tqdm import tqdm

                iterator = tqdm(requests, desc="Requesting Idemcore API", disable=disable_tqdm)
            except ImportError:  # pragma: no cover - tqdm ships with lm-eval
                iterator = requests
        for request in iterator:
            args = tuple(request.args) if hasattr(request, "args") else tuple(request)
            context = args[0] if args else ""
            gen_kwargs = args[1] if len(args) > 1 and isinstance(args[1], Mapping) else {}
            results.append(self.generate_one(context, gen_kwargs))
            if hasattr(request, "args"):
                self.cache_hook.add_partial("generate_until", request.args, results[-1])
        return results

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        raise NotImplementedError(_LOGLIKELIHOOD_MESSAGE.format(method="loglikelihood"))

    def loglikelihood_rolling(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[float]:
        raise NotImplementedError(_LOGLIKELIHOOD_MESSAGE.format(method="loglikelihood_rolling"))

    @property
    def tokenizer_name(self) -> str:
        return f"idemcore-{self.model}"

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """Serialise a chat history as JSON so generate_until can send it as chat messages."""
        return json.dumps(list(chat_history), ensure_ascii=False)

    def chat_template(self, chat_template: bool | str = False) -> str | None:
        return ""

    def get_model_info(self) -> dict[str, Any]:
        return {"idemcore_model": self.model, "idemcore_temperature": DETERMINISTIC_TEMPERATURE}


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MAX_GEN_TOKS",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreLM",
    "context_to_messages",
    "normalise_until",
    "truncate_at_stop",
]
