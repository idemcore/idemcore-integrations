"""Idemcore chat client that logs calls and signed receipts to Weights & Biases."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ._wandb import FallbackWandbClient
from .receipts import (
    ReceiptEntry,
    ReceiptLedger,
    ReceiptVerificationResult,
    compute_receipt_sha256,
    extract_receipt,
)
from .recording import (
    DEFAULT_TABLE_KEY,
    WandbRecordResult,
    record_receipt_in_wandb,
    sanitize_metadata,
)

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
DEFAULT_MAX_RETRIES = 2
PACKAGE_VERSION = "0.1.1"

_RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_RESERVED_BODY_KEYS = frozenset({"temperature", "model", "messages", "stream"})


class IdemcoreError(RuntimeError):
    """Base error raised by idemcore-wandb."""


class IdemcoreConfigError(IdemcoreError):
    """Raised when configuration such as the API key, model, or temperature is invalid."""


class IdemcoreAPIError(IdemcoreError):
    """Raised when the Idemcore API returns an error or an unusable response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class IdemcoreReceiptError(IdemcoreError):
    """Raised in strict mode when a receipt is missing, malformed, or fails verification."""

    def __init__(self, message: str, verification: ReceiptVerificationResult | None = None) -> None:
        super().__init__(message)
        self.verification = verification


@dataclass
class WandbChatResult:
    """Result of a chat completion logged to Weights & Biases."""

    content: str
    model: str
    response_id: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None
    receipt: dict[str, Any] | None
    receipt_sha256: str | None
    verification: ReceiptVerificationResult
    raw: dict[str, Any] = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)
    metric_value: float | None = None
    artifact_path: str | None = None

    @property
    def receipt_verified(self) -> bool:
        """True when the receipt passed offline Ed25519 verification."""
        return bool(self.verification.valid)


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


def _normalize_messages(
    messages: str | Mapping[str, Any] | Sequence[Any],
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system_prompt:
        out.append({"role": "system", "content": system_prompt})
    if isinstance(messages, str):
        out.append({"role": "user", "content": messages})
        return out
    if isinstance(messages, Mapping):
        out.append(
            {
                "role": str(messages.get("role") or "user"),
                "content": _content_to_text(messages.get("content")),
            }
        )
        return out
    for message in messages:
        if isinstance(message, str):
            out.append({"role": "user", "content": message})
        elif isinstance(message, Mapping):
            out.append(
                {
                    "role": str(message.get("role") or "user"),
                    "content": _content_to_text(message.get("content")),
                }
            )
        else:
            raise IdemcoreConfigError(f"Unsupported message entry: {type(message).__name__}")
    if not out:
        raise IdemcoreConfigError("At least one message is required.")
    return out


class IdemcoreWandbClient:
    """Sync and async Idemcore chat client with Weights & Biases logging and receipt verification."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        base_url: str | None = None,
        wandb_client: Any = None,
        run: Any = None,
        public_key: Any = None,
        verify_receipts: bool = True,
        strict_receipts: bool = False,
        record_summary: bool = True,
        record_config: bool = True,
        record_metric: bool = True,
        record_table: bool = True,
        table_key: str = DEFAULT_TABLE_KEY,
        log_receipt_artifacts: bool = False,
        receipt_log_path: str | Path | None = None,
        ledger: ReceiptLedger | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        http_client: httpx.Client | None = None,
        async_http_client: httpx.AsyncClient | None = None,
        system_prompt: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get(IDEMCORE_ENV_KEY, "")
        if not resolved_key or not resolved_key.strip():
            raise IdemcoreConfigError(
                f"Idemcore API key is required. Pass api_key=... or set {IDEMCORE_ENV_KEY}."
            )
        self._api_key = resolved_key.strip()

        if model not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS)
            raise IdemcoreConfigError(
                f"Unsupported model {model!r}. Supported models: {supported}."
            )
        self.model = model

        resolved_base = (
            base_url
            if base_url is not None
            else os.environ.get(IDEMCORE_ENV_BASE_URL, DEFAULT_BASE_URL)
        )
        self.base_url = resolved_base.rstrip("/")
        self.endpoint = f"{self.base_url}/chat/completions"

        if run is not None:
            self.wandb_target: Any = run
        elif wandb_client is not None:
            self.wandb_target = wandb_client
        else:
            self.wandb_target = FallbackWandbClient()

        self.public_key = public_key
        self.verify_receipts = bool(verify_receipts)
        self.strict_receipts = bool(strict_receipts)
        self.record_summary = bool(record_summary)
        self.record_config = bool(record_config)
        self.record_metric = bool(record_metric)
        self.record_table = bool(record_table)
        self.table_key = table_key
        self.log_receipt_artifacts = bool(log_receipt_artifacts)
        self.receipt_log_path = Path(receipt_log_path) if receipt_log_path is not None else None
        self._ledger = ledger if ledger is not None else ReceiptLedger()
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.system_prompt = system_prompt
        self._default_metadata: dict[str, Any] = dict(metadata) if metadata else {}

        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._async_http_client = async_http_client
        self._owns_async_http_client = async_http_client is None

        self._step_lock = threading.Lock()
        self._step_counter = 0
        self._log_lock = threading.Lock()
        self._table_rows: list[list[Any]] = []
        self._table_lock = threading.Lock()

        if self.record_config:
            self._write_initial_config()

    def _write_initial_config(self) -> None:
        cfg = sanitize_metadata(
            {
                "idemcore.model": self.model,
                "idemcore.base_url": self.base_url,
                "idemcore.temperature": DETERMINISTIC_TEMPERATURE,
                **self._default_metadata,
            },
            drop_signature=True,
        )
        if not isinstance(cfg, dict):
            return
        if isinstance(self.wandb_target, dict):
            existing = self.wandb_target.setdefault("config", {})
            if isinstance(existing, dict):
                existing.update(cfg)
            return
        try:
            run_obj = getattr(self.wandb_target, "run", None) or self.wandb_target
            target_cfg = getattr(run_obj, "config", None) or getattr(
                self.wandb_target, "config", None
            )
            if target_cfg is None:
                return
            try:
                target_cfg.update(cfg, allow_val_change=True)
            except TypeError:
                target_cfg.update(cfg)
        except Exception:  # noqa: BLE001, S110 - tracking must not break client setup
            pass

    # ------------------------------------------------------------- lifecycle
    def get_sync_client(self) -> httpx.Client:
        if self._http_client is None:
            self._http_client = httpx.Client(timeout=self.timeout)
            self._owns_http_client = True
        return self._http_client

    def get_async_client(self) -> httpx.AsyncClient:
        if self._async_http_client is None:
            self._async_http_client = httpx.AsyncClient(timeout=self.timeout)
            self._owns_async_http_client = True
        return self._async_http_client

    def close(self) -> None:
        """Close the owned synchronous HTTP client."""
        if self._http_client is not None and self._owns_http_client:
            self._http_client.close()
            self._http_client = None

    async def aclose(self) -> None:
        """Close the owned asynchronous HTTP client."""
        if self._async_http_client is not None and self._owns_async_http_client:
            await self._async_http_client.aclose()
            self._async_http_client = None

    def __enter__(self) -> IdemcoreWandbClient:  # noqa: PYI034
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> IdemcoreWandbClient:  # noqa: PYI034
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # -------------------------------------------------------------- ledger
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
        self._ledger.clear_receipts()

    # ------------------------------------------------------------- request
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"idemcore-wandb/{PACKAGE_VERSION}",
        }

    def _next_step(self) -> int:
        with self._step_lock:
            self._step_counter += 1
            return self._step_counter

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return float(min(0.25 * (2**attempt), 2.0))

    def build_payload(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a deterministic chat completion payload with temperature=0.0 enforced."""
        chosen_model = model if model is not None else self.model
        if chosen_model not in SUPPORTED_MODELS:
            supported = ", ".join(SUPPORTED_MODELS)
            raise IdemcoreConfigError(
                f"Unsupported model {chosen_model!r}. Supported models: {supported}."
            )

        if temperature is not None and float(temperature) != DETERMINISTIC_TEMPERATURE:
            raise IdemcoreConfigError(
                "Idemcore requires deterministic decoding with temperature=0.0."
            )

        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": _normalize_messages(messages, self.system_prompt),
            "temperature": DETERMINISTIC_TEMPERATURE,
            "stream": False,
        }
        if stop is not None:
            payload["stop"] = list(stop) if not isinstance(stop, str) else stop
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if extra_body:
            for key, value in extra_body.items():
                if key in _RESERVED_BODY_KEYS:
                    if key == "temperature" and float(value) != DETERMINISTIC_TEMPERATURE:
                        raise IdemcoreConfigError(
                            "Idemcore requires deterministic decoding with temperature=0.0."
                        )
                    continue
                payload[key] = value
        return payload

    def _parse(
        self, response: httpx.Response
    ) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
        if response.status_code >= 400:
            detail = response.text[:400].strip()
            raise IdemcoreAPIError(
                f"Idemcore API error ({response.status_code}): {detail}",
                status_code=response.status_code,
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise IdemcoreAPIError(f"Idemcore API returned invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise IdemcoreAPIError("Idemcore API returned a non-object JSON payload.")
        receipt, digest = extract_receipt(data, dict(response.headers))
        return data, receipt, digest

    def _append_receipt_log(
        self,
        receipt: Mapping[str, Any],
        *,
        digest: str | None,
        response_id: str | None,
        model: str | None,
    ) -> None:
        if self.receipt_log_path is None:
            return
        record = {
            "receipt": dict(receipt),
            "receipt_sha256": digest or compute_receipt_sha256(receipt),
            "response_id": response_id,
            "model": model,
        }
        line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with self._log_lock:
            self.receipt_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.receipt_log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def _finish(
        self,
        data: dict[str, Any],
        receipt: dict[str, Any] | None,
        digest: str | None,
        *,
        step: int,
        requested_model: str,
        call_metadata: Mapping[str, Any] | None,
    ) -> WandbChatResult:
        choices = data.get("choices") or []
        first_choice = choices[0] if isinstance(choices, list) and choices else {}
        message = first_choice.get("message") if isinstance(first_choice, Mapping) else {}
        content = _content_to_text(message.get("content") if isinstance(message, Mapping) else None)
        finish_reason = (
            first_choice.get("finish_reason") if isinstance(first_choice, Mapping) else None
        )
        response_id = data.get("id") if isinstance(data.get("id"), str) else None
        model = str(data.get("model") or requested_model)
        usage = dict(data["usage"]) if isinstance(data.get("usage"), Mapping) else None

        if receipt is not None:
            entry = self._ledger.record(
                receipt,
                receipt_sha256=digest,
                response_id=response_id,
                model=model,
            )
            digest = entry.receipt_sha256
            self._append_receipt_log(receipt, digest=digest, response_id=response_id, model=model)

        merged_meta: dict[str, Any] = dict(self._default_metadata)
        if call_metadata:
            merged_meta.update(call_metadata)

        with self._table_lock:
            rec: WandbRecordResult = record_receipt_in_wandb(
                self.wandb_target,
                receipt,
                receipt_sha256=digest,
                public_key=self.public_key,
                verify=self.verify_receipts,
                step=step,
                model=model,
                response_id=response_id,
                record_summary=self.record_summary,
                record_config=self.record_config,
                record_metric=self.record_metric,
                record_table=self.record_table,
                table_key=self.table_key,
                table_rows=self._table_rows if self.record_table else None,
                log_artifact=self.log_receipt_artifacts,
                extra_metadata=merged_meta or None,
            )

        if self.strict_receipts and not rec.verification.valid:
            raise IdemcoreReceiptError(
                f"Idemcore receipt verification failed: {rec.verification.reason}",
                verification=rec.verification,
            )

        return WandbChatResult(
            content=content,
            model=model,
            response_id=response_id,
            finish_reason=finish_reason,
            usage=usage,
            receipt=receipt,
            receipt_sha256=digest,
            verification=rec.verification,
            raw=data,
            metadata=rec.metadata,
            metric_value=rec.metric_value,
            artifact_path=rec.artifact_path,
        )

    # -------------------------------------------------------------- chat
    def chat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        step: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> WandbChatResult:
        """Send a synchronous chat completion request and record it in W&B."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers()
        client = self.get_sync_client()
        call_step = step if step is not None else self._next_step()

        attempt = 0
        while True:
            try:
                response = client.post(self.endpoint, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    time.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise IdemcoreAPIError(f"Idemcore API request failed: {exc}") from exc
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                time.sleep(self._retry_delay(attempt))
                attempt += 1
                continue
            break

        data, receipt, digest = self._parse(response)
        return self._finish(
            data,
            receipt,
            digest,
            step=call_step,
            requested_model=payload["model"],
            call_metadata=metadata,
        )

    async def achat(
        self,
        messages: str | Mapping[str, Any] | Sequence[Any],
        *,
        model: str | None = None,
        stop: str | Sequence[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        extra_body: Mapping[str, Any] | None = None,
        step: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> WandbChatResult:
        """Send an asynchronous chat completion request and record it in W&B."""
        payload = self.build_payload(
            messages,
            model=model,
            stop=stop,
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )
        headers = self._headers()
        client = self.get_async_client()
        call_step = step if step is not None else self._next_step()

        attempt = 0
        while True:
            try:
                response = await client.post(self.endpoint, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                if attempt < self.max_retries:
                    await asyncio.sleep(self._retry_delay(attempt))
                    attempt += 1
                    continue
                raise IdemcoreAPIError(f"Idemcore API request failed: {exc}") from exc
            if response.status_code in _RETRY_STATUS and attempt < self.max_retries:
                await asyncio.sleep(self._retry_delay(attempt))
                attempt += 1
                continue
            break

        data, receipt, digest = self._parse(response)
        return self._finish(
            data,
            receipt,
            digest,
            step=call_step,
            requested_model=payload["model"],
            call_metadata=metadata,
        )


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "DETERMINISTIC_TEMPERATURE",
    "IDEMCORE_ENV_BASE_URL",
    "IDEMCORE_ENV_KEY",
    "SUPPORTED_MODELS",
    "IdemcoreAPIError",
    "IdemcoreConfigError",
    "IdemcoreError",
    "IdemcoreReceiptError",
    "IdemcoreWandbClient",
    "WandbChatResult",
]
