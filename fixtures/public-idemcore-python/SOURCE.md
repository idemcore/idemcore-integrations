# Public test vectors

These files were copied unchanged from the public
[idemcore-python](https://github.com/idemcore/idemcore-python) repository
(`tests/vectors.json`, `tests/fixtures/vectors_r1.json`, and
`tests/fixtures/vectors_r2.json` on branch `main`).

They are official SDK test vectors. The signing key is ephemeral and was
discarded after generation; it is not the production signing key. Receipts
in `vectors.json` and `vectors_r1.json` use the published r1 field names.
`vectors_r2.json` is an r2 receipt (the format returned by SDK 0.3).

Do not treat these files as production evidence. Do not submit them to a
public store or a public repository as if they were live receipts.
