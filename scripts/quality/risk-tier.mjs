#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Deterministic path-based risk classifier (LOW, MEDIUM, HIGH).
// Node ESM stdlib, zero external dependencies. Fails closed on invalid input, truncation, or git errors.
// Usage: node risk-tier.mjs [--range <BASE..HEAD> | --staged | --files <p1> [p2...]] [--json]
// Exit: 0 classification complete; 2 invalid usage or error (emits tier: "HIGH" with --json).

import { realpathSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const TIER_ORDER = { LOW: 0, MEDIUM: 1, HIGH: 2 };
const MAX_DIFF_BUFFER = 64 * 1024 * 1024;

function globToRegex(glob, { caseInsensitive = false, matchSubdir = false } = {}) {
  let re = "^";
  for (let i = 0; i < glob.length; i++) {
    const c = glob[i];
    if (c === "*") {
      if (glob[i + 1] === "*") {
        if (glob[i + 2] === "/") {
          re += "(?:.*/)?";
          i += 2;
        } else {
          re += ".*";
          i += 1;
        }
      } else {
        re += "[^/]*";
      }
    } else if (c === "?") {
      re += "[^/]";
    } else if (c === "/" && glob[i + 1] === "*" && glob[i + 2] === "*" && i + 2 === glob.length - 1) {
      re += "/.*";
      i += 2;
    } else {
      re += c.replace(/[.+^${}()|[\]\\]/g, "\\$&");
    }
  }
  if (matchSubdir && !glob.endsWith("/**")) re += "(?:/.*)?";
  re += "$";
  return new RegExp(re, caseInsensitive ? "i" : "");
}

function createRule({ id, tier, globs, reason, caseInsensitive = false, matchSubdir = false }) {
  return {
    id,
    tier,
    globs: Object.freeze([...globs]),
    reason,
    regexes: globs.map((g) => globToRegex(g, { caseInsensitive, matchSubdir })),
  };
}

export const DEFAULT_RULES = Object.freeze([
  createRule({
    id: "ci-and-automation",
    tier: "HIGH",
    globs: [
      ".github/workflows/**",
      ".github/actions/**",
      ".github/dependabot.yml",
      ".github/dependabot.yaml",
      ".gitlab-ci.yml",
      ".gitlab-ci.yaml",
      "workflows/**/*.json",
      "Makefile",
      "**/Makefile",
      "makefile",
      "**/makefile",
      "GNUmakefile",
      "**/GNUmakefile",
      "renovate.json",
      ".github/renovate.json",
    ],
    reason: "runs with automation credentials; change alters the pipeline itself",
  }),
  createRule({
    id: "judge-and-quality",
    tier: "HIGH",
    globs: [
      "CONSTRAINTS.md",
      "**/CONSTRAINTS.md",
      "scripts/verify-*",
      "**/scripts/verify-*",
      "scripts/quality/**",
      "**/scripts/quality/**",
      "floor-guard*",
      "**/floor-guard*",
      "risk-tier*",
      "**/risk-tier*",
      ".gitattributes",
      "**/.gitattributes",
      ".gitleaksignore",
      "**/.gitleaksignore",
      ".gitleaks.toml",
      "**/.gitleaks.toml",
      "**/gitleaks.toml",
      "**/gitleaks-ignore*",
      ".gitleaks/**",
      "**/.gitleaks/**",
      "conftest.py",
      "**/conftest.py",
      ".pre-commit-config.yaml",
      ".pre-commit-config.yml",
    ],
    reason: "alters deterministic judge, constraints, or repository verifier",
  }),
  createRule({
    id: "governance-and-agents",
    tier: "HIGH",
    globs: [
      "policies/**",
      "architecture/ADR-*.md",
      "AGENTS.md",
      "**/AGENTS.md",
      "CLAUDE.md",
      "**/CLAUDE.md",
      "CODEOWNERS",
      ".github/CODEOWNERS",
      "skills/**",
      "**/skills/**",
      "hooks/**",
      "**/hooks/**",
      "git-hooks/**",
      "**/git-hooks/**",
      ".husky/**",
      "**/.husky/**",
      "lefthook.yml",
      "lefthook.yaml",
      ".lefthook.yml",
      "rules/**",
      "**/rules/**",
      "deploy/**",
      "**/deploy/**",
      "systemd/**",
      "**/systemd/**",
      "**/*.service",
      "**/*.service.example",
      "**/*.timer",
      ".claude/settings.json",
      "**/.claude/settings.json",
      ".claude/settings*.json",
      "**/.claude/settings*.json",
      ".npmrc",
      "**/.npmrc",
      ".gitmodules",
    ],
    reason: "alters agent rules, policies, skills, hooks, gates, or deployment units",
  }),
  createRule({
    id: "contracts",
    tier: "HIGH",
    globs: ["schemas/**", "**/*.schema.json"],
    reason: "may break contract or schema consumers",
  }),
  createRule({
    id: "dependencies-and-tooling",
    tier: "HIGH",
    globs: [
      "package.json",
      "**/package.json",
      "package-lock.json",
      "pnpm-lock.yaml",
      "yarn.lock",
      "pyproject.toml",
      "requirements*.lock",
      "requirements*.txt",
      "uv.lock",
      "poetry.lock",
      "Cargo.lock",
      "go.mod",
      "go.sum",
      "pyrightconfig.json",
      "tsconfig*.json",
      "eslint.config.*",
      ".eslintrc*",
      "pytest.ini",
      "ruff.toml",
      ".ruff.toml",
    ],
    reason: "alters dependencies, lockfiles, or lint/type/test configuration",
  }),
  createRule({
    id: "infrastructure-and-migrations",
    tier: "HIGH",
    globs: [
      "**/*.tf",
      "**/*.tfvars",
      "terraform/**",
      "**/k8s/**",
      "**/helm/**",
      "**/charts/**",
      "**/Dockerfile",
      "**/Dockerfile.*",
      "**/docker-compose*.yml",
      "**/docker-compose*.yaml",
      "**/migrations/**",
      "**/*.sql",
    ],
    reason: "alters infrastructure, containers, or database migrations",
  }),
  createRule({
    id: "secrets-and-auth",
    tier: "HIGH",
    globs: [
      "**/*secret*",
      "**/*credential*",
      "**/*auth*",
      "**/*policy*",
      "**/*idempotenc*",
      "**/*guard*",
      "**/.env*",
    ],
    reason: "touches secrets, credentials, authentication, policy, or guard boundaries",
    caseInsensitive: true,
    matchSubdir: true,
  }),
  createRule({
    id: "code-and-tests",
    tier: "MEDIUM",
    globs: [
      "src/**",
      "scripts/**",
      "tests/**",
      "plugins/**",
      "bin/**",
      "**/*.py",
      "**/*.js",
      "**/*.mjs",
      "**/*.cjs",
      "**/*.ts",
      "**/*.tsx",
      "**/*.sh",
      "**/*.go",
      "**/*.rs",
    ],
    reason: "application or test behavior covered by verification",
  }),
  createRule({
    id: "docs",
    tier: "LOW",
    globs: [
      "**/*.md",
      "**/*.mdx",
      "**/*.txt",
      "docs/**",
      "CHANGELOG*",
      "README*",
      "LICENSE*",
      "ATTRIBUTIONS*",
      "FEATURE-MAP.md",
    ],
    reason: "documentation with no runtime execution effect",
  }),
]);

function validatePath(raw) {
  if (typeof raw !== "string") return { ok: false, reason: "path is not a string" };
  if (/[\0\r\n]/.test(raw)) return { ok: false, reason: "path contains control character (NUL/CR/LF)" };
  let p = raw.replaceAll("\\", "/");
  if (p.length === 0 || p.trim().length === 0) return { ok: false, reason: "empty path" };
  if (p.startsWith("/")) return { ok: false, reason: `absolute path rejected: ${raw}` };
  while (p.startsWith("./")) p = p.slice(2);
  const segs = p.split("/");
  if (segs.some((s) => s === "..")) return { ok: false, reason: `parent traversal segment rejected: ${raw}` };
  const clean = segs.filter((s) => s !== "" && s !== ".");
  if (clean.length === 0) return { ok: false, reason: "empty path after normalization" };
  return { ok: true, path: clean.join("/") };
}

export function normalizePath(raw) {
  const r = validatePath(raw);
  return r.ok ? r.path : null;
}

function classifyOne(path) {
  for (const rule of DEFAULT_RULES) {
    if (rule.regexes.some((re) => re.test(path))) {
      return { path, tier: rule.tier, rule: rule.id, reason: rule.reason };
    }
  }
  return { path, tier: "MEDIUM", rule: "unmatched", reason: "path outside known rules; defaults to MEDIUM" };
}

const failClosed = (reason) => ({ ok: false, tier: "HIGH", reasons: [reason], files: [] });

export function classifyPaths(paths, { truncated = false } = {}) {
  if (truncated === true) return failClosed("file list is truncated or incomplete");
  if (!Array.isArray(paths)) return failClosed("paths input is not an array");
  if (paths.length === 0) return { ok: true, tier: "LOW", reasons: [], files: [] };

  const files = [];
  let maxTier = "LOW";
  for (const raw of paths) {
    const v = validatePath(raw);
    if (!v.ok) return failClosed(v.reason);
    const item = classifyOne(v.path);
    files.push(item);
    if (TIER_ORDER[item.tier] > TIER_ORDER[maxTier]) maxTier = item.tier;
  }

  const reasons = maxTier === "LOW"
    ? []
    : files.filter((f) => f.tier === maxTier).map((f) => `${f.rule}: ${f.path}`);
  return { ok: true, tier: maxTier, reasons, files };
}

function parseArgs(argv) {
  const out = { mode: null, range: null, files: [], json: false, error: null };
  const setMode = (m) => {
    if (out.mode !== null) {
      out.error = "specify only one of --range, --staged, or --files";
      return false;
    }
    out.mode = m;
    return true;
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--json") {
      out.json = true;
    } else if (arg === "--staged") {
      if (!setMode("staged")) return { ...out, json: argv.includes("--json") };
    } else if (arg === "--range") {
      if (!setMode("range")) return { ...out, json: argv.includes("--json") };
      const val = argv[++i];
      if (!val || val.startsWith("-") || /[\0\r\n]/.test(val)) {
        return { ...out, json: argv.includes("--json"), error: "invalid argument for --range" };
      }
      out.range = val;
    } else if (arg === "--files") {
      if (!setMode("files")) return { ...out, json: argv.includes("--json") };
      let literal = false;
      while (i + 1 < argv.length) {
        const next = argv[i + 1];
        if (!literal && next === "--") { literal = true; i++; continue; }
        if (!literal && next.startsWith("--")) break;
        out.files.push(next);
        i++;
      }
    } else {
      return { ...out, json: argv.includes("--json"), error: `unknown option: ${arg}` };
    }
  }

  if (!out.mode) out.error = "usage: risk-tier.mjs [--range <BASE..HEAD> | --staged | --files <p1> [p2...]] [--json]";
  if (out.mode === "files" && out.files.length === 0) out.error = "--files requires at least one path";
  return out;
}

function listGitDiff(args) {
  const out = execFileSync("git", ["-c", "core.quotePath=false", "diff", "--no-renames", "--name-only", "-z", ...args], {
    encoding: "utf8",
    maxBuffer: MAX_DIFF_BUFFER,
    stdio: ["ignore", "pipe", "pipe"],
  });
  const raw = out.endsWith("\0") ? out.slice(0, -1) : out;
  return raw === "" ? [] : raw.split("\0");
}

function printResult(result, json) {
  if (json) {
    console.log(JSON.stringify(result, null, 2));
    return;
  }
  const line = `risk-tier: ${result.tier}${result.ok ? "" : " (fail-closed)"}`;
  if (result.ok) {
    console.log(line);
    for (const r of result.reasons) console.log(`  ${r}`);
  } else {
    console.error(line);
    for (const r of result.reasons) console.error(`  ${r}`);
  }
}

function main(argv) {
  const opts = parseArgs(argv);
  if (opts.error) {
    printResult(failClosed(opts.error), opts.json);
    return 2;
  }

  let paths;
  try {
    if (opts.mode === "range") paths = listGitDiff([opts.range, "--"]);
    else if (opts.mode === "staged") paths = listGitDiff(["--staged"]);
    else paths = opts.files;
  } catch (err) {
    const msg = String(err?.stderr || err?.message || err).trim().split("\n")[0] || "failed to run git diff";
    printResult(failClosed(`git error: ${msg}`), opts.json);
    return 2;
  }

  const result = classifyPaths(paths);
  printResult(result, opts.json);
  return result.ok ? 0 : 2;
}

const calledDirectly = () => {
  try { return realpathSync(process.argv[1] ?? "") === realpathSync(fileURLToPath(import.meta.url)); } catch { return false; }
};
if (calledDirectly()) process.exit(main(process.argv.slice(2)));
