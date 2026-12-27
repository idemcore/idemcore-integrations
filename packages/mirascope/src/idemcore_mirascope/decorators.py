"""Mirascope-style call decorators for Idemcore inference with signed receipts."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from typing import Any

from .client import (
    AsyncIdemcoreMirascopeClient,
    IdemcoreCallResponse,
    IdemcoreConfigError,
    IdemcoreMirascopeClient,
)
from .structured import schema_instruction

_CLIENT_KEYS = (
    "api_key",
    "base_url",
    "transport",
    "strict_receipts",
    "receipt_log_path",
    "ledger",
    "attach_redacted_receipt",
    "public_key",
    "timeout",
    "max_retries",
    "verify_receipts",
)
_REQUEST_KEYS = frozenset({"stop", "max_tokens", "temperature", "extra_body"})


def _docstring_system(fn: Callable[..., Any]) -> str | None:
    doc = inspect.getdoc(fn)
    return doc.strip() if doc and doc.strip() else None


def _prepare(
    prompt: Any,
    *,
    system: str | None,
    response_model: Any,
    json_schema_prompt: bool,
) -> tuple[Any, str | None]:
    """Return (messages, system_prompt), adding the schema instruction when requested."""
    system_prompt = system
    instruction = schema_instruction(response_model) if json_schema_prompt else None
    if instruction:
        system_prompt = f"{system_prompt}\n\n{instruction}" if system_prompt else instruction
    return prompt, system_prompt


def _split_call_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(kwargs) - _REQUEST_KEYS)
    if unknown:
        raise IdemcoreConfigError(f"Unsupported call arguments: {unknown}.")
    return kwargs


def _pop_request_overrides(
    signature: inspect.Signature, kwargs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split per-call request options (temperature, max_tokens, ...) from prompt arguments."""
    accepts_var_kw = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()
    )
    fn_kwargs = dict(kwargs)
    overrides: dict[str, Any] = {}
    for key in list(fn_kwargs):
        if key in _REQUEST_KEYS and (accepts_var_kw is False) and key not in signature.parameters:
            overrides[key] = fn_kwargs.pop(key)
    return overrides, fn_kwargs


class _DecoratorBase:
    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        model: str | None,
        response_model: Any,
        system: str | None,
        client: Any,
        client_kwargs: dict[str, Any],
        json_schema_prompt: bool,
        call_kwargs: dict[str, Any],
    ) -> None:
        functools.update_wrapper(self, fn)
        self.fn = fn
        self.model = model
        self.response_model = response_model
        self.system = system if system is not None else _docstring_system(fn)
        self._client = client
        self._client_kwargs = client_kwargs
        self.json_schema_prompt = json_schema_prompt
        self.call_kwargs = call_kwargs
        self.signature = inspect.signature(fn)

    def _request_kwargs(self, overrides: dict[str, Any]) -> dict[str, Any]:
        merged = dict(self.call_kwargs)
        merged.update(_split_call_kwargs(overrides))
        if self.model is not None:
            merged.setdefault("model", self.model)
        return merged

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.fn.__name__}, model={self.model!r})"


class IdemcoreCall(_DecoratorBase):
    """Wrapper returned by @idemcore_call."""

    def _resolve_client(self, client: Any) -> IdemcoreMirascopeClient:
        chosen = client if client is not None else self._client
        if chosen is None:
            chosen = IdemcoreMirascopeClient(
                model=self.model or "qwen3-30b-a3b-fp8", **self._client_kwargs
            )
            self._client = chosen
        if not isinstance(chosen, IdemcoreMirascopeClient):
            raise IdemcoreConfigError(
                "@idemcore_call needs an IdemcoreMirascopeClient; use @async_idemcore_call "
                "with an AsyncIdemcoreMirascopeClient."
            )
        return chosen

    @property
    def client(self) -> IdemcoreMirascopeClient:
        return self._resolve_client(None)

    def prompt(self, *args: Any, **kwargs: Any) -> Any:
        """Return the prompt produced by the wrapped function."""
        return self.fn(*args, **kwargs)

    def __call__(self, *args: Any, client: Any = None, **kwargs: Any) -> IdemcoreCallResponse[Any]:
        request_overrides, fn_kwargs = _pop_request_overrides(self.signature, kwargs)
        prompt = self.fn(*args, **fn_kwargs)
        messages, system_prompt = _prepare(
            prompt,
            system=self.system,
            response_model=self.response_model,
            json_schema_prompt=self.json_schema_prompt,
        )
        return self._resolve_client(client).call(
            messages,
            response_model=self.response_model,
            system_prompt=system_prompt,
            **self._request_kwargs(request_overrides),
        )


class AsyncIdemcoreCall(_DecoratorBase):
    """Wrapper returned by @async_idemcore_call."""

    def __init__(self, *args: Any, async_transport: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._async_transport = async_transport

    def _resolve_client(self, client: Any) -> AsyncIdemcoreMirascopeClient:
        chosen = client if client is not None else self._client
        if chosen is None:
            extra = dict(self._client_kwargs)
            if self._async_transport is not None:
                extra["async_transport"] = self._async_transport
            chosen = AsyncIdemcoreMirascopeClient(model=self.model or "qwen3-30b-a3b-fp8", **extra)
            self._client = chosen
        if not isinstance(chosen, AsyncIdemcoreMirascopeClient):
            raise IdemcoreConfigError("@async_idemcore_call needs an AsyncIdemcoreMirascopeClient.")
        return chosen

    @property
    def client(self) -> AsyncIdemcoreMirascopeClient:
        return self._resolve_client(None)

    async def prompt(self, *args: Any, **kwargs: Any) -> Any:
        """Return the prompt produced by the wrapped function."""
        value = self.fn(*args, **kwargs)
        if inspect.isawaitable(value):
            value = await value
        return value

    async def __call__(
        self, *args: Any, client: Any = None, **kwargs: Any
    ) -> IdemcoreCallResponse[Any]:
        request_overrides, fn_kwargs = _pop_request_overrides(self.signature, kwargs)
        prompt = self.fn(*args, **fn_kwargs)
        if inspect.isawaitable(prompt):
            prompt = await prompt
        messages, system_prompt = _prepare(
            prompt,
            system=self.system,
            response_model=self.response_model,
            json_schema_prompt=self.json_schema_prompt,
        )
        return await self._resolve_client(client).call(
            messages,
            response_model=self.response_model,
            system_prompt=system_prompt,
            **self._request_kwargs(request_overrides),
        )


def _decorator_options(
    model: str | None,
    response_model: Any,
    system: str | None,
    client: Any,
    json_schema_prompt: bool,
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    client_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in _CLIENT_KEYS}
    call_kwargs = _split_call_kwargs(kwargs)
    if response_model is not None and not (isinstance(response_model, (type, Mapping))):
        raise IdemcoreConfigError("response_model must be a class, a JSON schema dict, or None.")
    _ = (model, system, client, json_schema_prompt)
    return client_kwargs, call_kwargs


def idemcore_call(
    fn: Callable[..., Any] | None = None,
    *,
    model: str | None = None,
    response_model: Any = None,
    system: str | None = None,
    client: IdemcoreMirascopeClient | None = None,
    json_schema_prompt: bool = True,
    **kwargs: Any,
) -> Any:
    """Decorate a prompt function as a synchronous Idemcore call.

    The wrapped function returns a prompt string, a list of chat message dicts,
    or a Messages-style object. Its docstring is used as the system prompt
    unless system= is given. The decorated function returns IdemcoreCallResponse.
    """

    def decorate(func: Callable[..., Any]) -> IdemcoreCall:
        if inspect.iscoroutinefunction(func):
            raise IdemcoreConfigError("Use @async_idemcore_call for async prompt functions.")
        client_kwargs, call_kwargs = _decorator_options(
            model, response_model, system, client, json_schema_prompt, dict(kwargs)
        )
        return IdemcoreCall(
            func,
            model=model,
            response_model=response_model,
            system=system,
            client=client,
            client_kwargs=client_kwargs,
            json_schema_prompt=json_schema_prompt,
            call_kwargs=call_kwargs,
        )

    if fn is not None:
        return decorate(fn)
    return decorate


def async_idemcore_call(
    fn: Callable[..., Any] | None = None,
    *,
    model: str | None = None,
    response_model: Any = None,
    system: str | None = None,
    client: AsyncIdemcoreMirascopeClient | None = None,
    json_schema_prompt: bool = True,
    **kwargs: Any,
) -> Any:
    """Decorate a prompt function (sync or async) as an asynchronous Idemcore call."""

    def decorate(func: Callable[..., Any]) -> AsyncIdemcoreCall:
        async_transport = kwargs.pop("async_transport", None)
        client_kwargs, call_kwargs = _decorator_options(
            model, response_model, system, client, json_schema_prompt, dict(kwargs)
        )
        return AsyncIdemcoreCall(
            func,
            model=model,
            response_model=response_model,
            system=system,
            client=client,
            client_kwargs=client_kwargs,
            json_schema_prompt=json_schema_prompt,
            call_kwargs=call_kwargs,
            async_transport=async_transport,
        )

    if fn is not None:
        return decorate(fn)
    return decorate


__all__ = [
    "AsyncIdemcoreCall",
    "IdemcoreCall",
    "async_idemcore_call",
    "idemcore_call",
]
