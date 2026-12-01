#!/usr/bin/env node
// Reproducible Stage A Qualification Runner for KC-GYM-01 (CPU-only, Node stdlib).
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const repoRoot = path.resolve(import.meta.dirname, "../../../../../..");
const gymPath = path.join(repoRoot, "research/kernel_compactification/gym/gym.mjs");
const pinnedSmokePath = path.join(repoRoot, "research/kernel_compactification/gym/smoke.json");
const runRoot = path.resolve(import.meta.dirname, "..");
const splitsDir = path.join(runRoot, "splits");
const receiptsDir = path.join(runRoot, "receipts");
const predDir = path.join(runRoot, "predictions");
const scoreDir = path.join(runRoot, "scores");

for (const d of [splitsDir, receiptsDir, predDir, scoreDir]) {
  mkdirSync(d, { recursive: true });
}

function sha256File(fp) {
  return createHash("sha256").update(readFileSync(fp)).digest("hex");
}

function sha256LF(fp) {
  const txt = readFileSync(fp, "utf8").replace(/\r\n/g, "\n");
  return createHash("sha256").update(Buffer.from(txt, "utf8")).digest("hex");
}

function runNode(label, args) {
  const t0 = process.hrtime.bigint();
  execFileSync(process.execPath, args, { cwd: repoRoot, stdio: "pipe" });
  const wallMs = Number(process.hrtime.bigint() - t0) / 1e6;
  return { step: label, wall_ms: Number(wallMs.toFixed(2)) };
}

const timings = [];
const smokeOut = path.join(receiptsDir, "smoke-receipt.json");
timings.push(runNode("smoke", [gymPath, "smoke", smokeOut]));

const splitFiles = {};
for (const split of ["train", "dev", "test", "challenge"]) {
  const out = path.join(splitsDir, `kc-${split}.jsonl`);
  timings.push(runNode(`generate-${split}`, [gymPath, "generate", split, out]));
  splitFiles[split] = out;
}

const sftOut = path.join(splitsDir, "kc-train-sft.jsonl");
timings.push(runNode("export-train", [gymPath, "export-train", sftOut]));

// Reference oracle sanity check (explicitly NOT a learned score) + null baseline check
const oracleScores = {};
const nullScores = {};
for (const split of ["train", "dev", "test", "challenge"]) {
  const oraclePred = path.join(predDir, `oracle-ref-${split}.jsonl`);
  const oracleScore = path.join(scoreDir, `oracle-ref-${split}.score.json`);
  timings.push(runNode(`oracle-solve-${split}`, [gymPath, "solve", splitFiles[split], oraclePred]));
  timings.push(runNode(`oracle-score-${split}`, [gymPath, "score", splitFiles[split], oraclePred, oracleScore]));
  const osj = JSON.parse(readFileSync(oracleScore, "utf8"));
  oracleScores[split] = { total: osj.total, correct: osj.correct, accuracy: osj.accuracy, missing: osj.missing };

  // Null prediction baseline
  const tasks = readFileSync(splitFiles[split], "utf8").trim().split(/\r?\n/).map(JSON.parse);
  const nullPred = path.join(predDir, `null-baseline-${split}.jsonl`);
  const nullScore = path.join(scoreDir, `null-baseline-${split}.score.json`);
  writeFileSync(nullPred, tasks.map(t => JSON.stringify({ id: t.id, answer: null })).join("\n") + "\n");
  timings.push(runNode(`null-score-${split}`, [gymPath, "score", splitFiles[split], nullPred, nullScore]));
  const nsj = JSON.parse(readFileSync(nullScore, "utf8"));
  nullScores[split] = { total: nsj.total, correct: nsj.correct, accuracy: nsj.accuracy, missing: nsj.missing };
}

const smokeData = JSON.parse(readFileSync(smokeOut, "utf8"));
const pinnedSmokeLFHash = sha256LF(pinnedSmokePath);
const runSmokeHash = sha256File(smokeOut);

if (smokeData.reference_passed !== 1944 || smokeData.corruptions_rejected !== 1944 || smokeData.null_rejected !== 1944) {
  throw new Error(`Stage A qualification assertion failed: ${JSON.stringify(smokeData)}`);
}

const fileHashes = {};
for (const [label, fp] of [
  ["smoke-receipt.json", smokeOut],
  ["kc-train.jsonl", splitFiles.train],
  ["kc-dev.jsonl", splitFiles.dev],
  ["kc-test.jsonl", splitFiles.test],
  ["kc-challenge.jsonl", splitFiles.challenge],
  ["kc-train-sft.jsonl", sftOut],
]) {
  const content = readFileSync(fp, "utf8");
  const lines = content.split(/\r?\n/).filter(Boolean).length;
  fileHashes[label] = {
    sha256: sha256File(fp),
    bytes: statSync(fp).size,
    lines,
  };
}

const receipt = {
  schema: "kc-gym-01-stage-a-receipt-v1",
  timestamp_utc: new Date().toISOString(),
  pinned_commit: "5c6ebaf639f116d5516d01811e720c8044588e7f",
  environment: {
    node_version: process.version,
    platform: os.platform(),
    arch: os.arch(),
    cpu_model: os.cpus()[0]?.model ?? "unknown",
    logical_cpus: os.cpus().length,
    total_ram_gb: Number((os.totalmem() / 1024 ** 3).toFixed(2)),
    gpu_used: false,
  },
  smoke_verification: {
    total: smokeData.total,
    reference_passed: smokeData.reference_passed,
    corruptions_rejected: smokeData.corruptions_rejected,
    null_rejected: smokeData.null_rejected,
    exact_public_problem_duplicates: smokeData.exact_public_problem_duplicates,
    pinned_smoke_lf_sha256: pinnedSmokeLFHash,
    run_smoke_sha256: runSmokeHash,
    byte_for_byte_lf_match: pinnedSmokeLFHash === runSmokeHash,
  },
  frozen_split_hashes: fileHashes,
  reference_oracle_sanity_baseline: oracleScores,
  null_baseline: nullScores,
  step_timings_ms: timings,
};

const outPath = path.join(receiptsDir, "stage_a_receipt.json");
writeFileSync(outPath, JSON.stringify(receipt, null, 2) + "\n");
console.log(JSON.stringify(receipt, null, 2));
