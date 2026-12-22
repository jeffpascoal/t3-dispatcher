#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Floor-guard: reads a diff and flags lowered quality bars. Read-only (git diff); no LLM and no network.
// Flags only ADDED lines in code, IaC, or CI files (non-constraint documentation is excluded):
//   test-skipped    disabled or pending test markers in test files
//   test-removed    more test declarations removed than added in the same file
//   suppression     scanner, linter, or CI bypass directives in code, IaC, CI, or verify-*
//   floor-lowered   CONSTRAINTS.md threshold relaxed (>= lower, <= higher), invalidated, duplicated, or removed
// Usage: node floor-guard.mjs [--diff <file> | --range BASE..HEAD | --staged] [--json]   Exit 0 ok, 1 findings, 2 usage.

import { readFileSync, realpathSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const rx = (parts, flags = "") => new RegExp(parts.join(""), flags);
const IS_DOC = (f) => /\.(md|mdx|txt|rst|adoc)$/i.test(f) && !/(^|\/)CONSTRAINTS\.md$/.test(f);
const IS_TEST = (f) => /(\.test\.|\.spec\.|_test\.|(^|\/)tests?\/|(^|\/)test_[^/]*\.py$|(^|\/)conftest\.py$|(^|\/)__tests__\/)/.test(f);
const IS_CI_OR_VERIFY = (f) => /(^|\/)(\.github\/workflows|\.gitlab-ci)/.test(f) || /\.gitlab-ci\.ya?ml$/.test(f) || /(^|\/)scripts\/verify-[^/]+$/.test(f);
const SKIPPED = [
  rx(["\\b(?:it|test|describe)\\.", "skip\\b"]),
  rx(["\\bx", "(?:it|describe|test)\\("]),
  rx(["@pytest\\.mark\\.", "skip"]),
  rx(["\\bunittest\\.", "skip"]),
  rx(["\\bt\\.", "Skip\\("]),
  rx(["@Ign", "ore\\b"]),
  rx(["\\bpytest\\.", "skip\\s*\\("]),
  rx(["@pytest\\.mark\\.", "xfail\\b"]),
  rx(["\\bpytest\\.", "xfail\\s*\\("]),
  rx(["\\bself\\.", "skipTest\\s*\\("]),
  rx(["\\b(?:it|test)\\.", "todo\\s*\\("]),
  rx(["\\b(?:t|ctx|context)\\.", "(?:sk", "ip|to", "do)\\s*\\("]),
  rx(["\\b(?:it|test|describe)\\.", "only\\s*\\("]),
  rx(["\\b(?:sk", "ip|to", "do)\\s*:(?!\\s*(?:false\\b|undefined\\b|null\\b|0\\b|''|\"\"))"]),
  rx(["add_marker\\s*\\(\\s*pytest\\.mark\\.", "(?:sk", "ip|xf", "ail)\\b"]),
];
const DECLARATION = /^\s*(?:(?:it|test)\(|(?:async\s+)?def test_|func Test|@Test\b)/;
const SUPPRESSION = [
  rx(["checkov", ":skip"]),
  rx(["tfsec", ":ignore"]),
  rx(["\\bno", "sec\\b"]),
  rx(["\\bno", "semgrep\\b"]),
  rx(["eslint", "-disable"]),
  rx(["@ts", "-ignore"]),
  rx(["@ts", "-nocheck"]),
  rx(["#\\s*no", "qa\\b"]),
  rx(["\\bNO", "LINT\\b"]),
  rx(["#\\s*type", ":\\s*ignore"]),
  rx(["#\\s*pylint", ":\\s*disable"]),
  rx(["continue-on", "-error\\s*:(?!\\s*false\\b)"]),
  rx(["#\\s*pyright", ":\\s*ignore\\b"]),
  rx(["#\\s*ruff", ":\\s*noqa\\b"]),
  rx(["\\bbiome", "-ignore\\b"]),
  rx(["\\bistanbul", "\\s+ignore\\b"]),
  rx(["\\bc8", "\\s+ignore\\b"]),
  rx(["#\\s*pragma", ":\\s*no\\s+cover\\b"]),
  rx(["\\bbandit", ":skip\\b"]),
  rx(["gitleaks", ":allow\\b"]),
];
const SUPPRESSION_CI = [
  rx(["\\|\\|\\s*", "true\\b"]),
  rx(["\\|\\|\\s*", ":\\s*(?:$|#)"]),
  rx([";\\s*", "true\\s*(?:$|#)"]),
  rx(["\\bset", "\\s+\\+e\\b"]),
  rx(["\\|\\|\\s*(?:\\(\\s*)?exit\\s+['\"]?0['\"]?\\b"]),
  rx([";\\s*exit\\s+['\"]?0['\"]?\\b"]),
  rx(["\\|\\|\\s*(?:/usr)?/bin/", "true\\b"]),
  rx(["\\|\\|\\s*ec", "ho\\b"]),
];
const THRESHOLD_CELLS = /^\|([^|]+)\|([^|]+)(?:\||$)/;
const THRESHOLD_OP = /^(>=|<=|>|<|=)\s*(\S.*)$/;
const DECIMAL_NUMBER = /^\d+(?:\.\d+)?$/;
const MAX_DIFF_BUFFER = 64 * 1024 * 1024;
const IS_CONSTRAINTS = (f) => typeof f === "string" && /(^|\/)CONSTRAINTS\.md$/.test(f);

function parseThreshold(line) {
  const m = THRESHOLD_CELLS.exec(line);
  if (!m) return null;
  const name = m[1].trim().toLowerCase();
  const cell2 = m[2].trim();
  const opM = THRESHOLD_OP.exec(cell2);
  if (!opM) return null;
  const op = opM[1];
  const rawValue = opM[2].trim();
  const n = DECIMAL_NUMBER.test(rawValue) ? Number(rawValue) : NaN;
  return { name, op, n, valid: Number.isFinite(n) };
}

export function hasLoosenedThreshold(prev, next) {
  if (!next || !Number.isFinite(prev?.n) || !Number.isFinite(next?.n)) return true;
  const isLowerBound = (op) => op === ">" || op === ">=";
  const isUpperBound = (op) => op === "<" || op === "<=";
  if (isLowerBound(prev.op) && isLowerBound(next.op)) {
    if (prev.op === ">" && next.op === ">=") return next.n <= prev.n;
    return next.n < prev.n;
  }
  if (isUpperBound(prev.op) && isUpperBound(next.op)) {
    if (prev.op === "<" && next.op === "<=") return next.n >= prev.n;
    return next.n > prev.n;
  }
  if (prev.op === "=" && next.op === "=") return next.n !== prev.n;
  return true;
}

function unescapeDiffPath(raw, prefix = null) {
  let s = raw.replace(/\t.*$/, "");
  if (s.length >= 2 && s.startsWith('"') && s.endsWith('"')) {
    const inner = s.slice(1, -1);
    const bytes = [];
    for (let i = 0; i < inner.length; i++) {
      const ch = inner[i];
      if (ch === "\\" && i + 1 < inner.length) {
        const next = inner[++i];
        if (/[0-3]/.test(next) && i + 2 < inner.length && /[0-7]/.test(inner[i + 1]) && /[0-7]/.test(inner[i + 2])) {
          bytes.push(Number.parseInt(inner.slice(i, i + 3), 8));
          i += 2;
        } else if (next === "\\") bytes.push(0x5c);
        else if (next === '"') bytes.push(0x22);
        else if (next === "t") bytes.push(0x09);
        else if (next === "n") bytes.push(0x0a);
        else if (next === "r") bytes.push(0x0d);
        else if (next === "a") bytes.push(0x07);
        else if (next === "b") bytes.push(0x08);
        else if (next === "f") bytes.push(0x0c);
        else if (next === "v") bytes.push(0x0b);
        else bytes.push(...Buffer.from(next, "utf8"));
      } else {
        bytes.push(...Buffer.from(ch, "utf8"));
      }
    }
    s = Buffer.from(bytes).toString("utf8");
  }
  if (prefix && s.startsWith(prefix)) s = s.slice(prefix.length);
  return s;
}

function findTableDuplicates(fileText) {
  const seen = new Set();
  const dupes = [];
  const lines = (fileText ?? "").split("\n");
  for (let i = 0; i < lines.length; i++) {
    const p = parseThreshold(lines[i]);
    if (!p) continue;
    if (seen.has(p.name)) dupes.push({ name: p.name, line: i + 1 });
    else seen.add(p.name);
  }
  return dupes;
}

function extractHeadRef(range) {
  if (range.includes("...")) return range.slice(range.lastIndexOf("...") + 3) || "HEAD";
  if (range.includes("..")) return range.slice(range.lastIndexOf("..") + 2) || "HEAD";
  return "HEAD";
}

export function analyzeDiff(text) {
  const findings = [];
  let file = null;
  let newLine = 0;
  const decl = new Map(); // test file -> { removed, added }
  const thresholds = { removed: [], added: [], context: [] };
  let prev = "";
  let fromFile = null;
  let expectingTo = false;
  let inHunk = false;
  let renameFrom = null;
  let renameTo = null;
  const flushRename = () => {
    if (renameFrom && renameTo) {
      if (IS_CONSTRAINTS(renameFrom) && !IS_CONSTRAINTS(renameTo)) {
        findings.push({ file: renameFrom, kind: "floor-lowered", snippet: `CONSTRAINTS.md renamed to ${renameTo}` });
      }
      if (IS_TEST(renameFrom) && !IS_TEST(renameTo)) {
        findings.push({ file: renameFrom, kind: "test-removed", snippet: `test file renamed outside tests: ${renameTo}` });
      }
    }
    renameFrom = null;
    renameTo = null;
  };
  for (const line of (text ?? "").split("\n")) {
    const isHeader = /^(diff |index |deleted file|new file|old mode|new mode|similarity|dissimilarity|rename |copy )/.test(prev);
    prev = line;
    if (line.startsWith("diff ")) {
      flushRename();
      fromFile = null;
      file = null;
      expectingTo = false;
      inHunk = false;
      newLine = 0;
      continue;
    }
    if (isHeader) {
      const mRenFrom = line.match(/^rename from (.+)$/);
      if (mRenFrom) { renameFrom = unescapeDiffPath(mRenFrom[1]); continue; }
      const mRenTo = line.match(/^rename to (.+)$/);
      if (mRenTo) { renameTo = unescapeDiffPath(mRenTo[1]); continue; }
    }
    const mFrom = isHeader && line.match(/^--- (.+)$/);
    if (mFrom) {
      const p = unescapeDiffPath(mFrom[1], "a/");
      fromFile = p === "/dev/null" ? null : p;
      expectingTo = true;
      inHunk = false;
      continue;
    }
    const mTo = expectingTo && line.match(/^\+\+\+ (.+)$/);
    // Deleted file (+++ /dev/null): removed lines count against the source path.
    if (mTo) {
      const p = unescapeDiffPath(mTo[1], "b/");
      file = p === "/dev/null" ? fromFile : p;
      expectingTo = false;
      inHunk = false;
      continue;
    }
    const mHunk = line.match(/^@@ -\d+(?:,\d+)? \+(\d+)/);
    if (mHunk) { newLine = +mHunk[1]; expectingTo = false; inHunk = true; continue; }
    if (!file || !inHunk || line.startsWith("---") || line.startsWith("index ")) continue;
    const content = line.slice(1);
    if (line.startsWith("+")) {
      if (IS_CONSTRAINTS(file)) {
        const p = parseThreshold(content);
        if (p) {
          thresholds.added.push({ ...p, file, line: newLine, snippet: content.trim() });
          if (!p.valid) findings.push({ file, line: newLine, kind: "floor-lowered", snippet: `invalid threshold: ${content.trim()}` });
        }
      } else if (!IS_DOC(file)) {
        if (IS_TEST(file)) {
          if (SKIPPED.some((r) => r.test(content))) findings.push({ file, line: newLine, kind: "test-skipped", snippet: content.trim() });
          if (DECLARATION.test(content)) {
            const d = decl.get(file) ?? { removed: 0, added: 0 };
            d.added++;
            decl.set(file, d);
          }
        }
        const rules = IS_CI_OR_VERIFY(file) ? [...SUPPRESSION, ...SUPPRESSION_CI] : SUPPRESSION;
        if (rules.some((r) => r.test(content))) findings.push({ file, line: newLine, kind: "suppression", snippet: content.trim() });
      }
      newLine++;
    } else if (line.startsWith("-")) {
      if (IS_CONSTRAINTS(file) || IS_CONSTRAINTS(fromFile)) {
        const thresholdFile = IS_CONSTRAINTS(file) ? file : fromFile;
        const p = parseThreshold(content);
        if (p) thresholds.removed.push({ ...p, file: thresholdFile, snippet: content.trim() });
      } else if (!IS_DOC(file) && IS_TEST(file) && DECLARATION.test(content)) {
        const d = decl.get(file) ?? { removed: 0, added: 0 };
        d.removed++;
        decl.set(file, d);
      }
    } else if (line.startsWith(" ")) {
      if (IS_CONSTRAINTS(file)) {
        const p = parseThreshold(content);
        if (p) thresholds.context.push({ ...p, file, snippet: content.trim() });
      }
      newLine++;
    }
  }
  flushRename();
  for (const [f, d] of decl) {
    if (d.removed > d.added) {
      findings.push({ file: f, kind: "test-removed", snippet: `${d.removed} declaration(s) removed, ${d.added} added` });
    }
  }
  const removedByKey = new Set(thresholds.removed.map((r) => `${r.file}\0${r.name}`));
  const contextByKey = new Set(thresholds.context.map((c) => `${c.file}\0${c.name}`));
  const addedSeen = new Set();
  for (const a of thresholds.added) {
    const key = `${a.file}\0${a.name}`;
    if (addedSeen.has(key)) {
      findings.push({ file: a.file, line: a.line, kind: "floor-lowered", snippet: `duplicate metric: ${a.name}` });
    } else if (contextByKey.has(key) && !removedByKey.has(key)) {
      findings.push({ file: a.file, line: a.line, kind: "floor-lowered", snippet: `duplicate metric with existing row: ${a.name}` });
    }
    addedSeen.add(key);
  }
  for (const r of thresholds.removed) {
    const matches = thresholds.added.filter((x) => x.file === r.file && x.name === r.name);
    if (matches.length === 0) {
      findings.push({ file: r.file, kind: "floor-lowered", snippet: `row removed: ${r.snippet}` });
      continue;
    }
    for (const a of matches) {
      if (!a.valid) continue;
      if (hasLoosenedThreshold(r, a)) {
        findings.push({ file: r.file, line: a.line, kind: "floor-lowered", snippet: `${r.snippet}  ->  ${a.snippet}` });
      }
    }
  }
  return { ok: findings.length === 0, findings };
}

function main(argv) {
  const opts = { diff: null, range: null, staged: false, json: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--diff") {
      const val = argv[++i];
      if (!val || /[\0\r\n]/.test(val)) { console.error("floor-guard: invalid value for --diff"); return 2; }
      opts.diff = val;
    } else if (arg === "--range") {
      const val = argv[++i];
      if (!val || val.startsWith("-") || /[\0\r\n]/.test(val)) { console.error("floor-guard: invalid value for --range"); return 2; }
      opts.range = val;
    } else if (arg === "--staged") {
      opts.staged = true;
    } else if (arg === "--json") {
      opts.json = true;
    } else {
      console.error(`floor-guard: unknown option: ${arg}`);
      return 2;
    }
  }
  const modes = [opts.diff !== null, opts.range !== null, opts.staged].filter(Boolean).length;
  if (modes !== 1) {
    console.error("usage: floor-guard.mjs [--diff <file> | --range BASE..HEAD | --staged] [--json]");
    return 2;
  }
  let text;
  let result;
  try {
    if (opts.diff) text = readFileSync(opts.diff, "utf8");
    else if (opts.range) text = execFileSync("git", ["-c", "core.quotePath=false", "diff", "--no-renames", "--text", opts.range, "--"], { encoding: "utf8", maxBuffer: MAX_DIFF_BUFFER });
    else text = execFileSync("git", ["-c", "core.quotePath=false", "diff", "--no-renames", "--text", "--staged"], { encoding: "utf8", maxBuffer: MAX_DIFF_BUFFER });
    result = analyzeDiff(text);
    if (!opts.diff) {
      const nameArgs = opts.range
        ? ["-c", "core.quotePath=false", "diff", "--no-renames", "--diff-filter=d", "--name-only", "-z", opts.range, "--"]
        : ["-c", "core.quotePath=false", "diff", "--no-renames", "--diff-filter=d", "--name-only", "-z", "--staged"];
      const files = execFileSync("git", nameArgs, { encoding: "utf8", maxBuffer: MAX_DIFF_BUFFER })
        .split("\0")
        .filter((n) => n && IS_CONSTRAINTS(n));
      const headRef = opts.staged ? "" : extractHeadRef(opts.range);
      const alreadyReported = new Set();
      for (const x of result.findings) {
        const mDup = x.kind === "floor-lowered" && /^duplicate metric(?: with existing row)?: (.+)$/.exec(x.snippet);
        if (mDup) alreadyReported.add(`${x.file}\0${mDup[1]}`);
      }
      for (const f of files) {
        const content = execFileSync("git", ["show", `${headRef}:${f}`], { encoding: "utf8", maxBuffer: MAX_DIFF_BUFFER });
        for (const dup of findTableDuplicates(content)) {
          const key = `${f}\0${dup.name}`;
          if (alreadyReported.has(key)) continue;
          alreadyReported.add(key);
          result.findings.push({ file: f, line: dup.line, kind: "floor-lowered", snippet: `duplicate metric in ${f}: ${dup.name}` });
        }
      }
      result.ok = result.findings.length === 0;
    }
  } catch (err) {
    const msg = String(err?.stderr || err?.message || err).trim().split("\n")[0] || "failed to read diff";
    console.error(`floor-guard: error: ${msg}`);
    return 2;
  }
  if (opts.json) {
    console.log(JSON.stringify(result, null, 2));
  } else {
    console.log(result.ok ? "floor-guard: OK (no thresholds lowered)" : `floor-guard: ${result.findings.length} finding(s)`);
    result.findings.forEach((x) => console.log(`  ${x.kind.padEnd(15)} ${x.file}${x.line ? ":" + x.line : ""}  ${x.snippet}`));
  }
  return result.ok ? 0 : 1;
}

// Compare realpath on both sides so symlink invocation matches import.meta.url.
const calledDirectly = () => {
  try { return realpathSync(process.argv[1] ?? "") === realpathSync(fileURLToPath(import.meta.url)); } catch { return false; }
};
if (calledDirectly()) process.exit(main(process.argv.slice(2)));
