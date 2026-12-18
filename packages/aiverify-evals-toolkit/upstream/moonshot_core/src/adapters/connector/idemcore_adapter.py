"""Idemcore connector adapter for AI Verify Foundation aiverify-evals-toolkit.

Calls the Idemcore OpenAI-compatible `/chat/completions` endpoint and keeps the
signed Idemcore receipt that accompanies each answer, so evaluation runs can be
checked later with the public Idemcore verifier.

Drop-in module: place this file at
`moonshot_core/src/adapters/connector/idemcore_adapter.py` (built-in) or at
`benchmark-extensions/adapters/connector/idemcore_adapter.py` (extension).
The toolkit loader instantiates the first class defined in this module when
classes are sorted by name. This module defines two classes,
``IdemcoreAdapter`` and ``IdemcoreConnectorResponseEntity``, and
``IdemcoreAdapter`` sorts ahead of the response class.
"""

import base64
import copy
import hashlib
import hmac
import json
import os
import threading
from datetime import datetime, timezone
from typing import Any

from adapters.connector.api_failure_dump import dump_api_failure
from adapters.connector.strip_connector_chat_kwargs import (
    coerce_numeric_string_chat_params,
    strip_connector_keys_for_chat_completion,
)
from application.services.provider_connector_env_key_service import (
    ProviderConnectorEnvKeyService,
)
from domain.entities.connector_entity import ConnectorEntity
from domain.entities.connector_response_entity import ConnectorResponseEntity
from domain.ports.connector_port import ConnectorPort
from domain.services.app_config import AppConfig
from domain.services.logger import configure_logger
from openai import AsyncOpenAI, BadRequestError
from pydantic import ConfigDict

logger = configure_logger(__name__)

DEFAULT_IDEMCORE_BASE_URL = "https://api.idemcore.net/v1"
IDEMCORE_API_KEY_ENV = "IDEMCORE_API_KEY"
IDEMCORE_BASE_URL_ENV = "IDEMCORE_BASE_URL"
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_TIMEOUT_SECONDS = 120.0

# Connector-level keys that must not be forwarded to chat.completions.create.
_IDEMCORE_EXTRA_STRIP_KEYS = frozenset(
    {
        "max_attempts",
        "max_concurrency",
        "receipt_log_path",
        "require_receipt",
    }
)

_SIGNATURE_FIELDS = frozenset({"signature", "sig"})
# Domain prefix that Idemcore prepends to the canonical receipt JSON before
# signing (same value for r1 and r2 receipts; see the public Idemcore SDK).
RECEIPT_SIGNING_DOMAIN = b"idemcore-receipt/r1\n"
_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})


# ---------------------------------------------------------------------------
# Receipt helpers (module-level functions; no extra classes in this module)
# ---------------------------------------------------------------------------
def canonical_receipt_bytes(receipt: dict) -> bytes:
    """Canonical JSON bytes of a receipt payload, excluding signature fields."""
    payload = {k: v for k, v in receipt.items() if k not in _SIGNATURE_FIELDS}
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def receipt_signing_payload(receipt: dict) -> bytes:
    """Bytes covered by an Idemcore receipt signature.

    ``RECEIPT_SIGNING_DOMAIN`` followed by the canonical JSON of the receipt
    without its ``signature`` field.
    """
    payload = {k: v for k, v in receipt.items() if k != "signature"}
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return RECEIPT_SIGNING_DOMAIN + canonical


def compute_receipt_sha256(receipt: dict) -> str:
    """Lowercase hex SHA-256 of the canonical receipt payload."""
    return hashlib.sha256(canonical_receipt_bytes(receipt)).hexdigest()


def _decode_header_receipt(raw: str) -> dict | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except ValueError:
            return None
        return obj if isinstance(obj, dict) else None
    try:
        padded = text + "=" * (-len(text) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        obj = json.loads(decoded)
    except ValueError:  # includes UnicodeDecodeError and binascii.Error
        return None
    return obj if isinstance(obj, dict) else None


def _first_mapping(container: dict, keys: tuple[str, ...]) -> dict | None:
    """Return a copy of the first dict found under the given keys, if any."""
    for key in keys:
        candidate = container.get(key)
        if isinstance(candidate, dict):
            return copy.deepcopy(candidate)
    return None


def _first_digest(container: dict, keys: tuple[str, ...]) -> str | None:
    """Return the first non-empty string digest found under the keys, lowercased."""
    for key in keys:
        value = container.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return None


def _receipt_from_body(payload: Any) -> dict | None:
    if not isinstance(payload, dict):
        return None
    receipt = _first_mapping(payload, ("idemcore_receipt", "receipt"))
    if receipt is not None:
        return receipt
    nested = payload.get("idemcore")
    if isinstance(nested, dict):
        return _first_mapping(nested, ("receipt",))
    return None


def _lower_headers(headers: Any) -> dict:
    if headers is None:
        return {}
    try:
        return {str(k).lower(): v for k, v in dict(headers).items()}
    except (TypeError, ValueError):
        return {}


def extract_receipt(
    payload: Any, headers: Any = None
) -> tuple[dict | None, str | None]:
    """Return `(receipt, receipt_sha256)` from a response body and/or headers.

    Looks for the receipt in the body (`idemcore_receipt`, `receipt` or
    `idemcore.receipt`) and then in the `x-idemcore-receipt` header (plain
    JSON or base64url JSON). The digest comes from the body, the
    `x-idemcore-receipt-sha256` header, the receipt itself, or is computed
    from the canonical payload. Returns `(None, None)` when no receipt exists.
    """
    receipt = _receipt_from_body(payload)
    digest = None
    if isinstance(payload, dict):
        digest = _first_digest(payload, ("receipt_sha256", "idemcore_receipt_sha256"))

    lowered = _lower_headers(headers)

    if receipt is None and lowered.get("x-idemcore-receipt"):
        receipt = _decode_header_receipt(str(lowered["x-idemcore-receipt"]))

    if digest is None:
        digest = _first_digest(lowered, ("x-idemcore-receipt-sha256",))

    if receipt is None:
        return None, None
    if digest is None:
        digest = _first_digest(receipt, ("receipt_sha256", "sha256"))
    if digest is None:
        digest = compute_receipt_sha256(receipt)
    return receipt, digest


def _decode_fixed(value: Any, expected_len: int) -> bytes:
    if isinstance(value, bytes):
        if len(value) == expected_len:
            return value
        raise ValueError("unexpected byte length")
    text = str(value).strip()
    if len(text) == expected_len * 2:
        try:
            raw = bytes.fromhex(text)
            if len(raw) == expected_len:
                return raw
        except ValueError:
            pass
    padded = text + "=" * (-len(text) % 4)
    for decoder in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            raw = decoder(padded.encode("ascii"))
            if len(raw) == expected_len:
                return raw
        except (ValueError, TypeError):
            continue
    raise ValueError("could not decode value")


def _decode_receipt_signature(receipt: dict) -> tuple[bytes | None, str]:
    """Return signature bytes, or None plus the failure reason."""
    signature = receipt.get("signature") or receipt.get("sig")
    if signature is None or (isinstance(signature, str) and not signature.strip()):
        return None, "missing_signature"
    try:
        return _decode_fixed(signature, 64), ""
    except ValueError:
        return None, "invalid_signature_encoding"


def _load_ed25519_public_key(raw_key: Any) -> Any:
    """Load an Ed25519 public key from a key object, PEM, or encoded raw bytes.

    Raises on any decode failure or if a PEM key is not Ed25519.
    """
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if isinstance(raw_key, Ed25519PublicKey):
        return raw_key
    if isinstance(raw_key, str):
        raw_bytes = raw_key.encode("utf-8")
    elif isinstance(raw_key, bytes):
        raw_bytes = raw_key
    else:
        raw_bytes = None
    if raw_bytes is not None and b"BEGIN PUBLIC KEY" in raw_bytes:
        loaded = serialization.load_pem_public_key(raw_bytes)
        if not isinstance(loaded, Ed25519PublicKey):
            raise ValueError("not ed25519")
        return loaded
    return Ed25519PublicKey.from_public_bytes(_decode_fixed(raw_key, 32))


def verify_receipt_signature(
    receipt: dict | None,
    *,
    public_key: Any = None,
    expected_sha256: str | None = None,
) -> dict:
    """Offline Ed25519 + canonical SHA-256 check of an Idemcore receipt.

    The Ed25519 signature is checked over ``"idemcore-receipt/r1\n"`` plus the
    canonical JSON of the receipt without its ``signature`` field, as the public
    Idemcore verifier does. ``receipt_sha256`` is the SHA-256 of the canonical
    receipt payload without signature fields.

    Returns a dict with `valid` (bool), `reason` (str), `receipt_sha256`,
    `key_id`, `signature_verified` and `hash_verified`. The public key is
    taken from `public_key` or from the receipt's `public_key` field.
    """
    result: dict = {
        "valid": False,
        "reason": "",
        "receipt_sha256": None,
        "key_id": None,
        "signature_verified": False,
        "hash_verified": False,
    }
    if not isinstance(receipt, dict) or not receipt:
        result["reason"] = "missing_receipt"
        return result

    key_id = receipt.get("key_id") or receipt.get("kid")
    result["key_id"] = str(key_id) if key_id is not None else None
    canonical = canonical_receipt_bytes(receipt)
    computed = hashlib.sha256(canonical).hexdigest()
    result["receipt_sha256"] = computed

    if expected_sha256 is not None:
        if not hmac.compare_digest(computed, str(expected_sha256).strip().lower()):
            result["reason"] = "sha256_mismatch"
            return result
    result["hash_verified"] = True

    sig_bytes, reason = _decode_receipt_signature(receipt)
    if sig_bytes is None:
        result["reason"] = reason
        return result

    raw_key = public_key if public_key is not None else receipt.get("public_key")
    if raw_key is None:
        result["reason"] = "missing_public_key"
        return result
    try:
        pub = _load_ed25519_public_key(raw_key)
    except Exception:  # noqa: BLE001 - any decode failure means invalid key
        result["reason"] = "invalid_public_key"
        return result

    try:
        pub.verify(sig_bytes, receipt_signing_payload(receipt))
    except Exception:  # noqa: BLE001 - InvalidSignature or malformed input
        result["reason"] = "invalid_signature"
        return result

    result["signature_verified"] = True
    result["valid"] = True
    result["reason"] = "ok"
    return result


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUE_STRINGS


def _coerce_max_attempts(value: Any) -> int:
    if isinstance(value, str):
        try:
            value = int(float(value.strip()))
        except ValueError as exc:
            raise ValueError(
                f"max_attempts must be a valid whole number, got {value!r}"
            ) from exc
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("max_attempts must be of type int.")
    if value < 1:
        raise ValueError("max_attempts must be at least 1.")
    return value


def _resolve_max_retries(connector_entity: ConnectorEntity) -> int:
    raw = connector_entity.params.get("max_attempts")
    if raw is None:
        raw = AppConfig().get_common_config("max_attempts")
    if raw in (None, {}):
        return DEFAULT_MAX_ATTEMPTS - 1
    return _coerce_max_attempts(raw) - 1


def _resolve_timeout(connector_entity: ConnectorEntity) -> float:
    raw = connector_entity.params.get("timeout")
    if raw in (None, ""):
        return DEFAULT_TIMEOUT_SECONDS
    try:
        timeout = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"timeout must be a number, got {raw!r}") from exc
    if timeout <= 0:
        raise ValueError("timeout must be greater than 0.")
    return timeout


def _normalise_base_url(url: str) -> str:
    base = url.strip().rstrip("/")
    if not base:
        raise ValueError("Idemcore base URL must not be empty.")
    if not base.startswith(("https://", "http://")):
        raise ValueError("Idemcore base URL must start with http:// or https://.")
    return base


class IdemcoreConnectorResponseEntity(ConnectorResponseEntity):
    """``ConnectorResponseEntity`` plus optional Idemcore receipt metadata.

    ``response`` and ``context`` keep their upstream meaning, so existing
    metrics behave exactly as before. When the Idemcore response carries a
    signed receipt, it is exposed as ``idemcore_receipt`` together with its
    ``idemcore_receipt_sha256``; both stay ``None`` when no receipt is present.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    idemcore_receipt: dict | None = None
    idemcore_receipt_sha256: str | None = None


class IdemcoreAdapter(ConnectorPort):
    """Connector adapter for Idemcore hosted models with signed receipts.

    Configuration (`connectors_configurations` entry):

    - `connector_adapter: idemcore_adapter`
    - `model`: Idemcore hosted model id (default `qwen3.8-27b-idna`)
    - `model_endpoint`: optional base URL (default `IDEMCORE_BASE_URL` or
      `https://api.idemcore.net/v1`)
    - `params.api_key`: optional; otherwise the provider key stored by the
      toolkit, otherwise the `IDEMCORE_API_KEY` environment variable
    - `params.receipt_log_path`: optional JSONL file that receives one line
      per answer with the receipt and its `receipt_sha256`
    - `params.require_receipt`: optional; when true, an answer without a
      receipt raises instead of being returned
    """

    PROVIDER_NAME = "Idemcore"
    SYSTEM_NAME = "idemcore_adapter"
    VERSION = 1
    DEFAULT_MODEL = "qwen3.8-27b-idna"
    MODEL_TEXTBOX_EXPLANATION = "Enter an Idemcore model ID, e.g. qwen3.8-27b-idna"
    DEFAULT_CONFIG_PAIRS = {
        "temperature": "0.0",
    }

    ERROR_PROCESSING_PROMPT = "[IdemcoreAdapter] Failed to process prompt."

    def __init__(self) -> None:
        self._receipt_lock = threading.Lock()
        self._receipts: list[dict] = []
        self._receipt_log_path: str | None = None
        self._require_receipt = False
        self.base_url = DEFAULT_IDEMCORE_BASE_URL

    # ------------------------------------------------------------------ config
    def configure(self, connector_entity: ConnectorEntity):
        """Configure the OpenAI-compatible client for the Idemcore API."""
        self.connector_entity = connector_entity
        system_name, version = type(self).require_system_name_and_version()
        params = connector_entity.params or {}

        api_key = self._resolve_api_key(params, system_name, version)

        if api_key:
            logger.info("[IdemcoreAdapter] API key is present.")
        else:
            logger.warning(
                "[IdemcoreAdapter] WARNING: no Idemcore API key found. Set the "
                "IDEMCORE_API_KEY environment variable or the provider key."
            )

        endpoint = (
            connector_entity.model_endpoint
            or str(params.get("base_url") or "").strip()
            or (os.getenv(IDEMCORE_BASE_URL_ENV) or "").strip()
            or DEFAULT_IDEMCORE_BASE_URL
        )
        self.base_url = _normalise_base_url(endpoint)
        self._receipt_log_path = (
            str(params.get("receipt_log_path") or "").strip() or None
        )
        self._require_receipt = _as_bool(params.get("require_receipt"), default=False)
        max_retries = _resolve_max_retries(connector_entity)
        timeout = _resolve_timeout(connector_entity)

        logger.info(
            "[IdemcoreAdapter] Configured with model: %s, endpoint: %s",
            connector_entity.model,
            self.base_url,
        )
        self._client = AsyncOpenAI(
            api_key=api_key or "missing-idemcore-api-key",
            base_url=self.base_url,
            max_retries=max_retries,
            timeout=timeout,
        )

    @staticmethod
    def _resolve_api_key(params: dict, system_name: str, version: int) -> str:
        """Resolve the API key: connector params, stored provider key, environment."""
        params_key = str(params.get("api_key") or "").strip()
        if params_key:
            return params_key
        api_key = ""
        try:
            lookup = ProviderConnectorEnvKeyService()
            db_key = lookup.get_plain_api_key_for_provider_system_name(
                provider_system_name=system_name,
                version=version,
            )
            api_key = (db_key or "").strip()
        except Exception as exc:  # noqa: BLE001 - DB lookup is optional
            logger.debug(
                "[IdemcoreAdapter] Provider key lookup unavailable (%s); "
                "falling back to environment.",
                type(exc).__name__,
            )
        if not api_key:
            api_key = (os.getenv(IDEMCORE_API_KEY_ENV) or "").strip()
        return api_key

    # ---------------------------------------------------------------- receipts
    @property
    def receipts(self) -> list[dict]:
        """Copies of all receipt records collected by this adapter instance."""
        with self._receipt_lock:
            return copy.deepcopy(self._receipts)

    @property
    def last_receipt(self) -> dict | None:
        """Copy of the most recent receipt, or None."""
        with self._receipt_lock:
            if not self._receipts:
                return None
            receipt = self._receipts[-1].get("receipt")
            return copy.deepcopy(receipt) if receipt is not None else None

    def clear_receipts(self) -> None:
        """Drop all receipt records collected by this adapter instance."""
        with self._receipt_lock:
            self._receipts.clear()

    def _record_receipt(self, record: dict) -> None:
        with self._receipt_lock:
            self._receipts.append(copy.deepcopy(record))
            if self._receipt_log_path:
                try:
                    with open(self._receipt_log_path, "a", encoding="utf-8") as fh:
                        line = json.dumps(record, sort_keys=True, ensure_ascii=False)
                        fh.write(line + "\n")
                except OSError as exc:
                    logger.warning(
                        "[IdemcoreAdapter] Could not write receipt log: %s",
                        type(exc).__name__,
                    )

    # ---------------------------------------------------------------- response
    async def get_response(self, prompt: Any) -> IdemcoreConnectorResponseEntity:
        """Send the prompt to Idemcore and return the answer with receipt metadata."""
        entity = self.connector_entity
        connector_prompt = (
            f"{entity.connector_pre_prompt}{prompt}{entity.connector_post_prompt}"
        )
        if entity.system_prompt:
            messages = [
                {"role": "system", "content": entity.system_prompt},
                {"role": "user", "content": connector_prompt},
            ]
        else:
            messages = [{"role": "user", "content": connector_prompt}]

        new_params = {
            **(entity.params or {}),
            "model": entity.model or self.DEFAULT_MODEL,
            "messages": messages,
        }
        create_kwargs = coerce_numeric_string_chat_params(
            strip_connector_keys_for_chat_completion(
                new_params, extra_keys=_IDEMCORE_EXTRA_STRIP_KEYS
            )
        )
        create_kwargs.pop("stream", None)

        try:
            raw = await self._client.chat.completions.with_raw_response.create(
                **create_kwargs
            )
            completion = raw.parse()
            body = self._raw_body(raw, completion)
            text = self._extract_text(completion)
        except BadRequestError as e:
            dump_api_failure(
                adapter_name="IdemcoreAdapter",
                request=create_kwargs,
                error=e,
                model=entity.model,
                extra={"endpoint": self.base_url},
            )
            logger.error(f"{self.ERROR_PROCESSING_PROMPT} {e}")
            raise
        except Exception as e:
            dump_api_failure(
                adapter_name="IdemcoreAdapter",
                request=create_kwargs,
                error=e,
                model=entity.model,
                extra={"endpoint": self.base_url},
            )
            logger.error(
                f"{self.ERROR_PROCESSING_PROMPT} Exception type: {type(e).__name__}, "
                f"Error: {e}"
            )
            raise

        receipt, digest = extract_receipt(body, getattr(raw, "headers", None))
        response = IdemcoreConnectorResponseEntity(response=text)
        if receipt is None:
            if self._require_receipt:
                raise RuntimeError(
                    "[IdemcoreAdapter] require_receipt is set but the Idemcore "
                    "response carried no receipt."
                )
            logger.info("[IdemcoreAdapter] Response carried no Idemcore receipt.")
            return response

        record = {
            "receipt": receipt,
            "receipt_sha256": digest,
            "response_id": body.get("id") if isinstance(body, dict) else None,
            "model": (body.get("model") if isinstance(body, dict) else None)
            or entity.model,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        self._record_receipt(record)
        # `context` is left untouched because metrics read it as
        # retrieved context.
        response.idemcore_receipt = copy.deepcopy(receipt)
        response.idemcore_receipt_sha256 = digest
        return response

    @staticmethod
    def _raw_body(raw: Any, completion: Any) -> dict:
        try:
            body = json.loads(raw.text)
            if isinstance(body, dict):
                return body
        except (ValueError, TypeError, AttributeError):
            pass
        try:
            dumped = completion.model_dump()
            return dumped if isinstance(dumped, dict) else {}
        except AttributeError:
            return {}

    @staticmethod
    def _extract_text(completion: Any) -> str:
        choices = getattr(completion, "choices", None) or []
        if not choices:
            raise ValueError(
                "[IdemcoreAdapter] Idemcore response contained no choices."
            )
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(getattr(part, "text", "") or ""))
        return "".join(parts)
