import { evaluateInput } from "./evaluate.js";

const sourceEl = document.getElementById("source");
const keysEl = document.getElementById("keys");
const resultEl = document.getElementById("result");
const button = document.getElementById("check");

button.addEventListener("click", async () => {
  button.disabled = true;
  try {
    const report = await evaluateInput(sourceEl.value, {
      keysText: keysEl.value,
      fetchImpl: globalThis.fetch.bind(globalThis),
    });
    render(report);
  } catch (e) {
    render({ ok: false, error: String(e?.message || e) });
  } finally {
    button.disabled = false;
  }
});

function render(report) {
  resultEl.hidden = false;
  resultEl.className = report.ok ? "ok" : "bad";
  if (report.error && !report.headline) {
    resultEl.innerHTML = `<div class="status">Invalid</div><p class="errors"></p>`;
    resultEl.querySelector(".errors").textContent = report.error;
    return;
  }
  const h = report.headline || {};
  const status = report.ok ? "Valid" : "Invalid";
  resultEl.innerHTML = `
    <div class="status">${status}</div>
    <dl>
      <dt>Model</dt><dd></dd>
      <dt>Signer key</dt><dd></dd>
      <dt>Timestamp</dt><dd></dd>
      <dt>Receipt</dt><dd></dd>
    </dl>
    <p class="errors"></p>
  `;
  const dds = resultEl.querySelectorAll("dd");
  dds[0].textContent = h.model || "—";
  dds[1].textContent = h.key_id || "—";
  dds[2].textContent = h.issued_at || "—";
  dds[3].textContent = h.receipt_id || "—";
  const errs = (h.errors && h.errors.length ? h.errors.join("\n") : "") || report.error || "";
  resultEl.querySelector(".errors").textContent = errs;
}
