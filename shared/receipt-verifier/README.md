# Shared receipt verifier

One source per language for the offline receipt verification bundled in the integration packages.

- `receipt_l1.py` and `receipt-l1.ts` implement the L1 rules of the Idemcore SDKs 0.5.2: formats `r1`, `r2` and `r6-draft`, the `idemcore-receipt/r1` signing domain, canonical JSON, and the bundled production public key.
- `targets.txt` lists the package modules that use them.
- `production-receipt.json` is a public production receipt from [idemcore-verifier](https://github.com/idemcore/idemcore-verifier/blob/main/tests/fixtures/vlm_image_receipt_0.json), used by the tests.
- `production-image-receipt.json` is a second public production image receipt from [idemcore-python](https://github.com/idemcore/idemcore-python/blob/main/tests/fixtures/vlm_image_receipt.json).

After editing a file here, run `python3 scripts/sync-receipt-verifier.py`. `python3 scripts/sync-receipt-verifier.py --check` fails when a copy differs.
