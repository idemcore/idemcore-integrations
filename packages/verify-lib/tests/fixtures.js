import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..", "fixtures", "public-idemcore-python");

export const FIXTURES = root;

export function loadJson(name) {
  return JSON.parse(readFileSync(join(root, name), "utf8"));
}

export const vectors = loadJson("vectors.json");
export const vectorsR1 = loadJson("vectors_r1.json");
export const vectorsR2 = loadJson("vectors_r2.json");
