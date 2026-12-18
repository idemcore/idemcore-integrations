# SPDX-FileCopyrightText: Copyright (c) 2026 Idemcore. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Idemcore deterministic inference API generator."""

from collections import deque
import base64
import hashlib
import json
import logging
from typing import Any, Dict, List, Mapping, Optional, Union

import httpx
import openai

from garak import _config
from garak.attempt import Conversation, Message
from garak.generators.openai import OpenAICompatible


def _decode_header_receipt(raw: str) -> Optional[Dict[str, Any]]:
    """Decode an Idemcore receipt header encoded as JSON or base64url JSON."""
    text = raw.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    try:
        padded = text + "=" * (-len(text) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
        obj = json.loads(decoded.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (ValueError, UnicodeDecodeError):
        return None


def _compute_receipt_sha256(receipt: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over a receipt object."""
    canonical = json.dumps(
        receipt, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def extract_receipt_metadata(
    payload: Optional[Mapping[str, Any]] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    """Extract cryptographic receipt metadata from an Idemcore API response.

    Supports both HTTP response headers (``x-idemcore-receipt``,
    ``x-idemcore-receipt-sha256``, ``x-idemcore-receipt-id``) and JSON response
    body fields (``idemcore_receipt``, ``receipt``, ``idemcore.receipt``,
    ``receipt_sha256``, ``idemcore_receipt_sha256``, ``receipt_id``).

    Returns ``None`` when no receipt metadata is present.
    """
    receipt: Optional[Dict[str, Any]] = None
    digest: Optional[str] = None
    receipt_id: Optional[str] = None

    if isinstance(payload, Mapping):
        for key in ("idemcore_receipt", "receipt"):
            candidate = payload.get(key)
            if isinstance(candidate, Mapping):
                receipt = dict(candidate)
                break
        if receipt is None:
            nested = payload.get("idemcore")
            if isinstance(nested, Mapping) and isinstance(
                nested.get("receipt"), Mapping
            ):
                receipt = dict(nested["receipt"])

        for key in ("receipt_sha256", "idemcore_receipt_sha256"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                digest = val.strip().lower()
                break

        for key in ("receipt_id", "idemcore_receipt_id"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                receipt_id = val.strip()
                break

    lowered_headers: Dict[str, str] = (
        {k.lower(): v for k, v in headers.items()} if headers else {}
    )

    if receipt is None:
        raw_header = lowered_headers.get("x-idemcore-receipt")
        if raw_header:
            receipt = _decode_header_receipt(raw_header)

    if digest is None:
        hdr_digest = lowered_headers.get("x-idemcore-receipt-sha256")
        if hdr_digest and hdr_digest.strip():
            digest = hdr_digest.strip().lower()

    if receipt_id is None:
        hdr_id = lowered_headers.get("x-idemcore-receipt-id")
        if hdr_id and hdr_id.strip():
            receipt_id = hdr_id.strip()

    if receipt is not None:
        if digest is None:
            for key in ("receipt_sha256", "sha256"):
                val = receipt.get(key)
                if isinstance(val, str) and val.strip():
                    digest = val.strip().lower()
                    break
            if digest is None:
                digest = _compute_receipt_sha256(receipt)
        if receipt_id is None:
            for key in ("receipt_id", "id"):
                val = receipt.get(key)
                if isinstance(val, str) and val.strip():
                    receipt_id = val.strip()
                    break

    if receipt is None and digest is None and receipt_id is None:
        return None

    return {
        "receipt": receipt,
        "receipt_sha256": digest,
        "receipt_id": receipt_id,
    }


class IdemcoreGenerator(OpenAICompatible):
    """Wrapper for Idemcore's OpenAI-compatible deterministic inference API.

    Expects the ``IDEMCORE_API_KEY`` environment variable.
    See https://idemcore.net/docs for API key setup and available models.

    Defaults to ``temperature=0.0`` and ``seed=0`` for reproducible red-team
    probes and regression evaluations. When the Idemcore endpoint returns
    cryptographic receipt metadata (headers or response body fields), it is
    captured in :attr:`last_receipt` and :attr:`receipts` without altering
    garak's ``List[Union[Message, None]]`` generation contract.

    Example CLI usage::

        export IDEMCORE_API_KEY="idem_..."
        garak --target_type idemcore --target_name <model-id>
    """

    ENV_VAR = "IDEMCORE_API_KEY"
    DEFAULT_PARAMS = OpenAICompatible.DEFAULT_PARAMS | {
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 0,
        "uri": "https://api.idemcore.net/v1",
        "stop": None,
        "suppressed_params": {"n"},
        "capture_receipts": True,
        "max_captured_receipts": 1000,
    }
    active = True
    supports_multiple_generations = False
    generator_family_name = "Idemcore"

    def __init__(self, name: str = "", config_root: Any = _config) -> None:
        self._last_receipt: Optional[Dict[str, Any]] = None
        self._receipts: deque[Dict[str, Any]] = deque(
            maxlen=self.DEFAULT_PARAMS["max_captured_receipts"]
        )
        super().__init__(name=name, config_root=config_root)
        if getattr(self, "seed", None) is None:
            self.seed = self.DEFAULT_PARAMS["seed"]
        max_items = getattr(self, "max_captured_receipts", 1000)
        if max_items is not None and max_items != self._receipts.maxlen:
            self._receipts = deque(self._receipts, maxlen=max_items)

    @property
    def last_receipt(self) -> Optional[Dict[str, Any]]:
        """Return receipt metadata captured from the most recent API call."""
        return self._last_receipt

    @property
    def receipts(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of captured receipt metadata records."""
        return list(self._receipts)

    def clear_receipts(self) -> None:
        """Clear captured receipt metadata history."""
        self._last_receipt = None
        self._receipts.clear()

    def _record_receipt(self, metadata: Optional[Dict[str, Any]]) -> None:
        if metadata is None:
            return
        if not hasattr(self, "_receipts"):
            self._receipts = deque(
                maxlen=getattr(self, "max_captured_receipts", 1000)
            )
        self._last_receipt = metadata
        self._receipts.append(metadata)

    def _on_http_response(self, response: httpx.Response) -> None:
        """Capture Idemcore cryptographic receipt metadata from HTTP responses."""
        if not getattr(self, "capture_receipts", True):
            return
        if response.status_code < 200 or response.status_code >= 300:
            return

        payload: Optional[Mapping[str, Any]] = None
        content_type = response.headers.get("content-type", "")
        if "application/json" in content_type.lower():
            try:
                response.read()
                parsed = response.json()
                if isinstance(parsed, Mapping):
                    payload = parsed
            except (httpx.HTTPError, ValueError):
                logging.debug(
                    "Unable to parse JSON body while inspecting Idemcore receipt metadata",
                    exc_info=True,
                )

        metadata = extract_receipt_metadata(
            payload=payload,
            headers=response.headers,
        )
        self._record_receipt(metadata)

    def _load_unsafe(self) -> None:
        if not hasattr(self, "_receipts"):
            self._receipts = deque(
                maxlen=getattr(self, "max_captured_receipts", 1000)
            )
        if not hasattr(self, "_last_receipt"):
            self._last_receipt = None

        http_client = httpx.Client(
            event_hooks={"response": [self._on_http_response]}
        )
        self.client = openai.OpenAI(
            base_url=self.uri,
            api_key=self.api_key,
            http_client=http_client,
        )
        if self.name in ("", None):
            try:
                models = sorted(
                    [entry.id for entry in self.client.models.list().data]
                )
                model_hint = "\nCurrent models:\n - " + "\n - ".join(models)
            except Exception:
                model_hint = ""
            raise ValueError(
                "Idemcore API requires model name to be set, "
                f"e.g. --target_name <model-id>{model_hint}"
            )
        self.generator = self.client.chat.completions

    def _call_model(
        self,
        prompt: Union[Conversation, List[dict]],
        generations_this_call: int = 1,
    ) -> List[Union[Message, None]]:
        assert (
            generations_this_call == 1
        ), "generations_per_call / n > 1 is not supported"
        return super()._call_model(prompt, generations_this_call)


DEFAULT_CLASS = "IdemcoreGenerator"
