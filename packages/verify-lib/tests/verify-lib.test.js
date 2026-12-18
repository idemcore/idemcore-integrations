import assert from "node:assert/strict";
import { test } from "node:test";
import { importKeySet } from "@idemcore/sdk";
import {
  checkAuditBundle,
  checkReceipt,
  checkTokenLog,
  eventHash,
  inspectDocument,
  inspectText,
  merkleRoot,
  parseReceiptLink,
  receiptsFrom,
} from "../src/index.js";
import { vectors, vectorsR1, vectorsR2 } from "./fixtures.js";

test("r2 receipt from the public SDK vectors verifies (L1 + L2)", async () => {
  const keys = await importKeySet(vectorsR2.public_jwk, "vectors_r2");
  const result = await checkReceipt(vectorsR2.receipt, { keys, logText: vectorsR1.log });
  assert.equal(result.ok, true);
  assert.equal(result.receipt_version, "r2");
  assert.equal(result.levels.L1.ok, true);
  assert.equal(result.levels.L2.ok, true);
  assert.equal(result.model, vectorsR2.receipt.model_id);
  assert.equal(result.key_id, vectorsR2.receipt.key_id);
  assert.ok(result.issued_at);
});

test("public r1 receipts: valid, tampered, and unknown key", async () => {
  const keys = await importKeySet(vectors.keys, "vectors");
  const full = await checkReceipt(vectors.receipts.full, { keys, logText: vectors.log_text });
  assert.equal(full.ok, true);
  const tampered = await checkReceipt(vectors.receipts.tampered, { keys });
  assert.equal(tampered.ok, false);
  assert.ok(tampered.errors.some((e) => /signature/i.test(e)));
  const foreign = await checkReceipt(vectors.receipts.foreign_key, { keys });
  assert.equal(foreign.ok, false);
  assert.ok(foreign.errors.some((e) => /key_id/i.test(e)));
});

test("public token log: matches the receipt chain_digest, altered log fails", async () => {
  const chainDigest = vectors.receipts.full.chain_digest;
  const good = await checkTokenLog(vectors.log_text, { chainDigest });
  assert.equal(good.ok, true);
  assert.equal(good.checked, "chain_digest");
  assert.ok(good.positions > 0);
  const structure = await checkTokenLog(vectors.bad_log_text);
  assert.equal(structure.ok, true);
  assert.equal(structure.checked, "structure");
  const bad = await checkTokenLog(vectors.bad_log_text, { chainDigest });
  assert.equal(bad.ok, false);
  assert.ok(bad.errors.includes("chain_digest does not match the log"));
  const keys = await importKeySet(vectors.keys, "vectors");
  assert.equal((await checkReceipt(vectors.receipts.full, { keys, logText: vectors.bad_log_text })).ok, false);
});

test("format v2 token log points to the open verifier", async () => {
  const text = "FORMAT idemcore-log/v2\n0 1 " + "a".repeat(64) + "\n";
  const r = await checkTokenLog(text);
  assert.equal(r.ok, false);
  assert.equal(r.format, "v2");
  assert.match(r.errors[0], /idemcore-verify 0\.4\.0/);
  const items = await inspectText(text);
  assert.equal(items[0].kind, "log");
  assert.equal(items[0].ok, false);
});

test("public audit bundle: event chain and signed daily root pass", async () => {
  const keys = await importKeySet(vectors.keys, "vectors");
  const result = await checkAuditBundle(vectors.audit, keys);
  assert.equal(result.ok, true);
  assert.equal(result.events, 3);
  assert.equal(result.roots, 1);
  assert.deepEqual(result.errors, []);
});

test("public r1 event hash and merkle root match the published values", async () => {
  assert.equal(await eventHash(vectorsR1.event), vectorsR1.event.event_hash);
  assert.equal(await merkleRoot(vectorsR1.merkle.hashes), vectorsR1.merkle.root);
});

test("inspectDocument walks receipts and the audit section of the official pack", async () => {
  const keys = await importKeySet(vectors.keys, "vectors");
  const items = await inspectDocument(vectors, { keys, logText: vectors.log_text });
  const receipts = items.filter((i) => i.kind === "receipt");
  const audits = items.filter((i) => i.kind === "audit");
  assert.ok(receipts.length >= 4);
  assert.equal(audits.length, 1);
  assert.equal(audits[0].ok, true);
  const byName = Object.fromEntries(receipts.map((r) => [r.details.receipt_id + ":" + r.ok, r]));
  assert.ok(receipts.some((r) => r.ok));
  assert.ok(receipts.some((r) => !r.ok));
});

test("inspectText recognises a lone token log", async () => {
  const items = await inspectText(vectors.log_text);
  assert.equal(items.length, 1);
  assert.equal(items[0].kind, "log");
  assert.equal(items[0].ok, true);
});

test("parseReceiptLink accepts SDK receipt ids and API paths", () => {
  const id = "rcpt_0123456789abcdef01234567";
  const a = parseReceiptLink(id);
  assert.equal(a.ok, true);
  assert.equal(a.url, `https://api.idemcore.net/v1/receipts/${id}`);
  const b = parseReceiptLink(`https://api.idemcore.net/v1/receipts/${id}/log`);
  assert.equal(b.ok, true);
  assert.equal(b.includeLog, true);
  assert.equal(b.receiptId, id);
  const c = parseReceiptLink("https://example.com/v1/receipts/" + id);
  assert.equal(c.ok, false);
});

test("receiptsFrom unwraps vectors_r2.json", () => {
  const list = receiptsFrom(vectorsR2);
  assert.equal(list.length, 1);
  assert.equal(list[0].receipt.receipt_version, "r2");
});

test("parseReceiptLink recognises public share ids and URLs", () => {
  const id = "rshare_" + "ab".repeat(16);
  const bare = parseReceiptLink(id);
  assert.equal(bare.ok, true);
  assert.equal(bare.kind, "public-share");
  assert.equal(bare.needsKey, false);
  assert.equal(bare.url, `https://api.idemcore.net/v1/public/receipts/${id}`);

  const api = parseReceiptLink(`https://api.idemcore.net/v1/public/receipts/${id}`);
  assert.equal(api.ok, true);
  assert.equal(api.shareId, id);
  assert.equal(api.needsKey, false);

  const pretty = parseReceiptLink(`https://idemcore.net/r/${id}`);
  assert.equal(pretty.ok, true);
  assert.equal(pretty.url, `https://api.idemcore.net/v1/public/receipts/${id}`);

  const query = parseReceiptLink(`https://idemcore.net/verify?share=${id}`);
  assert.equal(query.ok, true);
  assert.equal(query.shareId, id);

  const privateId = parseReceiptLink("https://api.idemcore.net/v1/receipts/rcpt_0123456789abcdef01234567");
  assert.equal(privateId.needsKey, true);
});
