"""Trust the test signing key in the integration tests.

test_receipt_trust.py always runs with the bundled production keys.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from idemcore_opentelemetry import _receipt_l1

from .receipt_support import TEST_JWK


@pytest.fixture(autouse=True)
def _trust_test_key(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if request.module.__name__.rsplit(".", 1)[-1] != "test_receipt_trust":
        monkeypatch.setattr(_receipt_l1, "DEFAULT_TRUSTED_KEYS", [TEST_JWK])
    yield
