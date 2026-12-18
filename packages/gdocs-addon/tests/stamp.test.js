const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync, existsSync } = require("node:fs");
const { join } = require("node:path");
const { stamp, publicShareUrl } = require("../src/stamp.js");

const root = join(__dirname, "..");
const code = readFileSync(join(root, "Code.gs"), "utf8");
const manifest = JSON.parse(readFileSync(join(root, "appsscript.json"), "utf8"));

test("stamp builds the badge text and a public share verify link", () => {
  const shareId = "rshare_" + "ab".repeat(16);
  const s = stamp({
    receiptId: "rcpt_0123456789abcdef01234567",
    shareId,
    model: "demo-model",
    issuedAt: "2026-11-13T00:00:00.000Z",
  });
  assert.match(s.text, /AI content with verifiable receipt/);
  assert.equal(s.verifyUrl, `https://idemcore.net/r/${shareId}`);
  assert.match(s.text, /rcpt_0123456789abcdef01234567/);
});

test("without a share id, the stamp tells the reader to use the open verifier", () => {
  const s = stamp({ receiptId: "rcpt_0123456789abcdef01234567" });
  assert.equal(s.verifyUrl, null);
  assert.match(s.text, /open verifier/);
});

test("publicShareUrl rejects a receipt id used as a share token", () => {
  assert.equal(publicShareUrl("rcpt_0123456789abcdef01234567"), null);
});

test("Apps Script sources use CardService and store the API key in user properties", () => {
  assert.match(code, /function onHomepage/);
  assert.match(code, /CardService\.newCardBuilder/);
  assert.match(code, /PropertiesService\.getUserProperties/);
  assert.match(code, /UrlFetchApp\.fetch/);
  assert.match(code, /AI content with verifiable receipt/);
  assert.doesNotMatch(code, /HtmlService/);
  assert.doesNotMatch(code, /showSidebar/);
  assert.doesNotMatch(code, /createAddonMenu/);
  assert.equal(existsSync(join(root, "Sidebar.html")), false);
  // Never hardcode a live key. Prefixes (idc_live_, ick_) are mentioned only as hints.
  assert.doesNotMatch(code, /ick_[A-Za-z0-9]{8,}/);
  // Outbound calls are built from the api.idemcore.net base only.
  const urls = [...code.matchAll(/https:\/\/[^\s'"`]+/g)].map((m) => m[0]);
  for (const url of urls) {
    assert.match(
      url,
      /^https:\/\/((api|console)\.)?idemcore\.net(\/|$)/,
      `unexpected URL in Code.gs: ${url}`,
    );
  }
});

test("manifest is a Docs Workspace add-on with a PNG logo and API allowlist", () => {
  assert.equal(manifest.addOns.common.name, "Idemcore Receipt Stamp");
  assert.equal(manifest.addOns.common.logoUrl, "https://idemcore.net/icon-512.png");
  assert.match(manifest.addOns.common.logoUrl, /\.png$/);
  assert.equal(manifest.addOns.docs.homepageTrigger.runFunction, "onHomepage");
  assert.deepEqual(manifest.urlFetchWhitelist, ["https://api.idemcore.net/"]);
  assert.ok(
    manifest.oauthScopes.includes("https://www.googleapis.com/auth/script.external_request"),
  );
  assert.ok(
    manifest.oauthScopes.includes("https://www.googleapis.com/auth/documents.currentonly"),
  );
  assert.ok(!manifest.oauthScopes.includes("https://www.googleapis.com/auth/script.container.ui"));
  assert.ok(manifest.addOns.common.openLinkUrlPrefixes.includes("https://api.idemcore.net/"));
  assert.ok(manifest.addOns.common.openLinkUrlPrefixes.includes("https://idemcore.net/"));
});

test("clasp example keeps the placeholder and the local config is not committed", () => {
  const clasp = JSON.parse(readFileSync(join(root, ".clasp.json.example"), "utf8"));
  assert.equal(clasp.scriptId, "YOUR_APPS_SCRIPT_ID");
  assert.equal(existsSync(join(root, ".clasp.json")), false);
});
