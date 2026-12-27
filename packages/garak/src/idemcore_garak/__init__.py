# SPDX-FileCopyrightText: Copyright (c) 2026 Idemcore. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Idemcore generator integration for NVIDIA garak."""

from __future__ import annotations

from idemcore_garak.receipts import extract_receipt_metadata

__all__ = ["extract_receipt_metadata", "IdemcoreGenerator", "DEFAULT_CLASS"]


def __getattr__(name: str):
    if name in ("IdemcoreGenerator", "DEFAULT_CLASS"):
        from garak.generators import idemcore as _idemcore_mod

        return getattr(_idemcore_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
