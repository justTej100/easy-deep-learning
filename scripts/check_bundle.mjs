/**
 * Fails when visitors would have to download noticeably more than before.
 *
 *   npm run build && node scripts/check_bundle.mjs
 *
 * Sizes are gzipped kilobytes. If a feature is worth its weight, raise the limit.
 */
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";

const LIMITS = {
  "landing page HTML": 95,
  "landing page scripts": 240,
  "largest network page": 25,
  "all scripts": 375,
  "all styles": 14,
};

const kb = (file) => gzipSync(readFileSync(file)).length / 1024;
const all = readdirSync(".next/static", { recursive: true }).map((f) => join(".next/static", String(f)));
const sum = (files) => files.reduce((total, f) => total + kb(f), 0);

const page = ".next/server/app/index.html";
const html = readFileSync(page, "utf8");
const scripts = [...new Set([...html.matchAll(/<script[^>]+src="\/_next\/(static\/[^"?]+\.js)/g)].map((m) => join(".next", m[1])))];
if (!scripts.length) throw new Error("Found no scripts in the landing page. Did the build layout change?");

const networks = readdirSync(".next/server/app/networks").filter((f) => f.endsWith(".html")).map((f) => join(".next/server/app/networks", f));

const sizes = {
  "landing page HTML": kb(page),
  "landing page scripts": sum(scripts),
  "largest network page": Math.max(...networks.map(kb)),
  "all scripts": sum(all.filter((f) => f.endsWith(".js"))),
  "all styles": sum(all.filter((f) => f.endsWith(".css"))),
};

let failed = false;
for (const [name, limit] of Object.entries(LIMITS)) {
  const over = sizes[name] > limit;
  failed ||= over;
  console.log(`${over ? "FAIL" : "ok  "}  ${name.padEnd(22)} ${sizes[name].toFixed(0).padStart(5)} KB of ${limit}`);
}
process.exit(failed ? 1 : 0);
