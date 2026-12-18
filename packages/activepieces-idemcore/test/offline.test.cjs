const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const { idemcore } = require('../dist/src/index.js');
const v = JSON.parse(fs.readFileSync(path.join(__dirname, '../../../fixtures/public-idemcore-python/vectors_r2.json'), 'utf8'));
const verify = idemcore.getAction('verify_receipt');

test('piece metadata', () => {
  const m = idemcore.metadata();
  assert.equal(m.displayName, 'Idemcore');
  assert.deepEqual(Object.keys(m.actions).sort(), ['create_chat_completion', 'custom_api_call', 'get_public_share', 'verify_receipt']);
});
test('verifies a genuine r2 receipt with its key', async () => {
  const r = await verify.run({ propsValue: { receipt: v.receipt, keys: v.public_jwk } });
  assert.equal(r.verdict, 'VERIFIED', JSON.stringify(r.errors));
});
test('rejects a tampered receipt', async () => {
  const t = JSON.parse(JSON.stringify(v.receipt)); t.model_id = 'tampered';
  const r = await verify.run({ propsValue: { receipt: t, keys: v.public_jwk } });
  assert.equal(r.verdict, 'FAILED');
});
