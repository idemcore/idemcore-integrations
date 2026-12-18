/**
 * Offline checks for an audit export (event chain and signed daily roots).
 *
 * The published Python/JS SDKs do not expose this; the algorithm matches the
 * public @idemcore/mcp 0.1.0 module `dist/audit.js` (Apache-2.0). Receipts
 * inside a bundle are checked separately with verifyReceipt.
 */
import { b64uDecode, canonicalBytes } from "@idemcore/sdk";
import { concat, hex, sha256, unhex, utf8 } from "./bytes.js";

const EVENT_FIELDS = [
  "tenant_id",
  "seq",
  "ts",
  "event_type",
  "receipt_id",
  "actor",
  "payload",
  "prev_hash",
];
const GENESIS = "0".repeat(64);
const ROOT_DOMAIN = utf8("idemcore-audit-root/r1\n");

export async function eventHash(ev) {
  const body = {};
  for (const k of EVENT_FIELDS) body[k] = ev[k] === undefined ? null : ev[k];
  return hex(await sha256(concat(utf8("idemcore/audit/r1\0"), canonicalBytes(body))));
}

export async function verifyEventChain(events) {
  const errors = [];
  let prev = GENESIS;
  let seq = null;
  for (const ev of events) {
    if (seq !== null && ev.seq !== seq + 1) errors.push(`seq gap at ${ev.seq}`);
    if (ev.prev_hash !== prev) errors.push(`prev_hash mismatch at seq ${ev.seq}`);
    if ((await eventHash(ev)) !== ev.event_hash) errors.push(`event_hash mismatch at seq ${ev.seq}`);
    prev = ev.event_hash;
    seq = ev.seq;
  }
  return errors;
}

async function merkleTreeHash(items) {
  if (items.length === 1) return sha256(concat(new Uint8Array([0]), items[0]));
  let k = 1;
  while (k * 2 < items.length) k *= 2;
  return sha256(
    concat(new Uint8Array([1]), await merkleTreeHash(items.slice(0, k)), await merkleTreeHash(items.slice(k))),
  );
}

export async function merkleRoot(hashesHex) {
  if (!hashesHex.length) return hex(await sha256(new Uint8Array(0)));
  return hex(await merkleTreeHash(hashesHex.map(unhex)));
}

export async function verifyRoot(root, events, keys) {
  const errors = [];
  const pk = keys.find((k) => k.keyId === root.key_id);
  const { signature, ...body } = root;
  if (!pk) errors.push(`unknown root key_id ${String(root.key_id)}`);
  else {
    let ok = false;
    try {
      ok = await pk.verify(b64uDecode(String(signature)), concat(ROOT_DOMAIN, canonicalBytes(body)));
    } catch {
      ok = false;
    }
    if (!ok) errors.push("root signature does not verify");
  }
  if ((await merkleRoot(events.map((e) => e.event_hash))) !== root.merkle_root) {
    errors.push("merkle_root mismatch");
  }
  return errors;
}

export async function checkAuditBundle(data, keys) {
  const events = Array.isArray(data?.events) ? data.events : [];
  const roots = Array.isArray(data?.roots) ? data.roots : [];
  const errors = [];
  const byTenant = new Map();
  for (const ev of events) {
    const t = String(ev.tenant_id);
    if (!byTenant.has(t)) byTenant.set(t, []);
    byTenant.get(t).push(ev);
  }
  for (const [t, evs] of byTenant) {
    evs.sort((a, b) => a.seq - b.seq);
    for (const err of await verifyEventChain(evs)) errors.push(`tenant ${t}: ${err}`);
  }
  for (const root of roots) {
    const evs = events.filter(
      (e) => e.tenant_id === root.tenant_id && e.seq >= Number(root.first_seq) && e.seq <= Number(root.last_seq),
    );
    for (const err of await verifyRoot(root, evs, keys)) errors.push(`root ${String(root.day)}: ${err}`);
  }
  return {
    ok: errors.length === 0 && (events.length > 0 || roots.length > 0),
    events: events.length,
    roots: roots.length,
    errors,
  };
}
