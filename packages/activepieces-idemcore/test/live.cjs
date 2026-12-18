// Live smoke test: node test/live.cjs (reads the key from IDEMCORE_API_KEY; never prints it)
const { idemcore } = require('../dist/src/index.js');
const a = (n) => idemcore._actions[n] ?? idemcore.getAction(n);
(async () => {
  const key = process.env.IDEMCORE_API_KEY;
  const auth = { type: 'SECRET_TEXT', secret_text: key };
  const v = await idemcore.auth.validate({ auth: key });
  console.log('auth.validate', v.valid);
  const models = await idemcore.getAction('create_chat_completion').props.model.options({ auth });
  console.log('models', models.options.map((o) => o.value).join(','));
  const model = process.env.MODEL || models.options[0].value;
  const chat = await a('create_chat_completion').run({ auth, propsValue: { model, prompt: 'Reply with the single word: ok', maxTokens: 8, privacy: 'hash_only' } });
  console.log('chat', JSON.stringify({ text: chat.text, receipt_id: chat.receipt_id, model: chat.model, finish: chat.finish_reason }));
  const ver = await a('verify_receipt').run({ propsValue: { receipt: chat.receipt, outputText: chat.text, salt: chat.salt } });
  console.log('verify', ver.verdict, ver.errors);
  const tampered = JSON.parse(JSON.stringify(chat.receipt)); tampered.model_id = 'x';
  const bad = await a('verify_receipt').run({ propsValue: { receipt: tampered } });
  console.log('tampered', bad.verdict);
})().catch((e) => { console.error('ERR', e.message, e.response?.status ?? ''); process.exit(1); });
