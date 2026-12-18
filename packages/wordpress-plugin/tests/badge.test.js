const assert = require("node:assert/strict");
const { test } = require("node:test");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { spawnSync } = require("node:child_process");

const root = join(__dirname, "..");
const plugin = readFileSync(join(root, "idemcore-receipt-stamp.php"), "utf8");
const share = "rshare_" + "ab".repeat(16);

test("plugin registers a shortcode and a block", () => {
  assert.match(plugin, /add_shortcode\(\s*'idemcore_receipt'/);
  assert.match(plugin, /register_block_type/);
  const block = JSON.parse(readFileSync(join(root, "blocks/receipt-badge/block.json"), "utf8"));
  assert.equal(block.name, "idemcore/receipt-badge");
  assert.equal(block.textdomain, "idemcore-receipt-stamp");
});

test("plugin header has license, versions, and text domain", () => {
  assert.match(plugin, /License:\s+GPL-2\.0-or-later/);
  assert.match(plugin, /Version:\s+0\.1\.0/);
  assert.match(plugin, /Requires at least:\s+6\.4/);
  assert.doesNotMatch(plugin, /Tested up to:/);
  assert.match(plugin, /Text Domain:\s+idemcore-receipt-stamp/);
  const readme = readFileSync(join(root, "readme.txt"), "utf8");
  assert.match(readme, /Stable tag:\s+0\.1\.0/);
  assert.match(readme, /Tested up to:\s+7\.1/);
});

test("badge HTML includes the title, receipt id, and public share link", () => {
  const php = spawnSync(
    "php",
    [
      join(root, "tests/render-badge.php"),
      JSON.stringify({
        id: "rcpt_0123456789abcdef01234567",
        share,
        model: "demo",
        issued: "2026-11-13T00:00:00.000Z",
      }),
    ],
    { encoding: "utf8" },
  );
  assert.equal(php.status, 0, php.stderr || php.stdout);
  const html = php.stdout;
  assert.match(html, /AI content with verifiable receipt/);
  assert.match(html, /rcpt_0123456789abcdef01234567/);
  assert.match(html, /https:\/\/api\.idemcore\.net\/v1\/public\/receipts\/rshare_abab/);
  assert.match(html, /Verify receipt/);
  assert.match(html, /data-receipt-id="rcpt_0123456789abcdef01234567"/);
});
