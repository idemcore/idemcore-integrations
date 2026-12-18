#!/usr/bin/env node
/**
 * Bundle the popup for Manifest V3 and optionally zip it. Local only — this
 * script does not submit to the Chrome Web Store.
 */
import { execSync } from "node:child_process";
import { cpSync, mkdirSync, rmSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const out = join(root, "dist");
const zipName = "idemcore-receipt-check-0.1.0.zip";

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

await esbuild.build({
  entryPoints: [join(root, "src/popup.js")],
  bundle: true,
  format: "esm",
  platform: "browser",
  target: ["chrome111"],
  outfile: join(out, "popup.js"),
  legalComments: "none",
});

cpSync(join(root, "src/popup.html"), join(out, "popup.html"));
cpSync(join(root, "manifest.json"), join(out, "manifest.json"));
cpSync(join(root, "icons"), join(out, "icons"), { recursive: true });

console.log("Built unpacked extension at", out);

if (process.argv.includes("--zip")) {
  const zipPath = join(root, zipName);
  if (existsSync(zipPath)) rmSync(zipPath);
  execSync(`python3 "${join(root, "scripts/zip.py")}" "${out}" "${zipPath}"`);
  console.log("Wrote", zipPath);
}
