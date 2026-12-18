async function loadSdk() {
  return import("@idemcore/sdk");
}

async function perform(z, bundle, deps = {}) {
  const verify = deps.verifyReceipt || (await loadSdk()).verifyReceipt;
  let receipt = bundle.inputData.receipt;
  if (typeof receipt === "string") receipt = JSON.parse(receipt);
  if (receipt && receipt.receipt) receipt = receipt.receipt;
  const verification = await verify(receipt, { logText: bundle.inputData.logText });
  return {
    ok: verification.ok,
    receipt_id: receipt.receipt_id,
    model: receipt.model_id,
    key_id: receipt.key_id,
    issued_at: receipt.issued_at,
    errors: verification.errors || [],
  };
}

module.exports = {
  key: "verify_receipt",
  noun: "Receipt",
  display: {
    label: "Verify Receipt",
    description: "Check a signed receipt offline (no API key, no model)",
  },
  operation: {
    cleanInputData: false,
    inputFields: [
      { key: "receipt", required: true, type: "text", helpText: "Signed receipt JSON" },
      { key: "logText", required: false, type: "text", helpText: "Optional public token log" },
    ],
    perform,
    sample: { ok: true, receipt_id: "rcpt_0123456789abcdef01234567" },
  },
};
