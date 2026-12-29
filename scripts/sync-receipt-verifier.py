#!/usr/bin/env python3
"""Copy the shared receipt verifier and its tests into every integration package.

Usage:
  python3 scripts/sync-receipt-verifier.py          # write the copies
  python3 scripts/sync-receipt-verifier.py --check  # fail on any drift
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED = ROOT / "shared" / "receipt-verifier"


def read(name: str) -> str:
    return (SHARED / name).read_text(encoding="utf-8")


def expected() -> dict[Path, str]:
    fixture = read("production-receipt.json").strip()
    fixture2 = read("production-image-receipt.json").strip()
    out: dict[Path, str] = {}
    for line in read("targets.txt").split():
        target = ROOT / line
        if not target.is_file():
            sys.exit(f"missing target: {line}")
        pkg = ROOT / "packages" / Path(line).parts[1]
        if target.suffix == ".py":
            mod = f"{target.parent.name}.{target.stem}"
            field = "valid" if "-> ReceiptVerificationResult" in target.read_text(encoding="utf-8") else "ok"
            out[target.parent / "_receipt_l1.py"] = read("receipt_l1.py")
            out[pkg / "tests" / "test_receipt_trust.py"] = (
                read("test_receipt_trust.py.tmpl")
                .replace("__MOD__", mod).replace("__FIELD__", field).replace("__FIXTURE2__", fixture2).replace("__FIXTURE__", fixture)
            )
        else:
            out[target.parent / "receipt-l1.ts"] = read("receipt-l1.ts")
            out[pkg / "tests" / "receipt-trust.test.ts"] = (
                read("receipt-trust.test.ts.tmpl")
                .replace("__MOD__", f"../src/{target.stem}.js").replace("__FIXTURE2__", fixture2).replace("__FIXTURE__", fixture)
            )
    return out


def main() -> int:
    check = "--check" in sys.argv[1:]
    files = expected()
    drift = [p for p, text in files.items() if not p.is_file() or p.read_text(encoding="utf-8") != text]
    stray = [
        p for pattern in ("*/src/*/_receipt_l1.py", "*/src/receipt-l1.ts")
        for p in (ROOT / "packages").glob(pattern) if p not in files
    ]
    for p in stray:
        print(f"untracked copy: {p.relative_to(ROOT)}", file=sys.stderr)
    if check:
        for p in drift:
            print(f"drift: {p.relative_to(ROOT)}", file=sys.stderr)
        if drift or stray:
            return 1
        print(f"Receipt verifier check passed: {len(files)} generated files match.")
        return 0
    for p in drift:
        p.write_text(files[p], encoding="utf-8")
    print(f"Wrote {len(drift)} of {len(files)} generated files.")
    return 1 if stray else 0


if __name__ == "__main__":
    sys.exit(main())
