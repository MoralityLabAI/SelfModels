#!/usr/bin/env node
// Deterministically build the frozen 72-task matched dev pilot (8 per family, balanced difficulties: 3/3/2).
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

const runRoot = path.resolve(import.meta.dirname, "..");
const devPath = path.join(runRoot, "splits/kc-dev.jsonl");
const outPath = path.join(runRoot, "splits/kc-dev-pilot-72.jsonl");
const manifestPath = path.join(runRoot, "receipts/dev_pilot_72_manifest.json");

const tasks = readFileSync(devPath, "utf8").trim().split(/\r?\n/).map(JSON.parse);
const families = ["cone", "equivalence", "synthesis", "rank", "orbit", "invariant", "entry", "halt", "gate"];
const perDifficultyQuota = { 0: 3, 1: 3, 2: 2 };

const selected = [];
const byFamily = {};
for (const f of families) {
  const fTasks = [];
  for (const d of [0, 1, 2]) {
    const bucket = tasks.filter(t => t.family === f && t.difficulty === d);
    const chosen = bucket.slice(0, perDifficultyQuota[d]);
    if (chosen.length !== perDifficultyQuota[d]) {
      throw new Error(`Insufficient tasks for ${f} d=${d}`);
    }
    fTasks.push(...chosen);
  }
  byFamily[f] = fTasks.map(t => t.id);
  selected.push(...fTasks);
}

if (selected.length !== 72) throw new Error(`Expected 72 pilot tasks, got ${selected.length}`);

const jsonl = selected.map(t => JSON.stringify(t)).join("\n") + "\n";
writeFileSync(outPath, jsonl);

const sha256 = createHash("sha256").update(readFileSync(outPath)).digest("hex");
const manifest = {
  schema: "kc-gym-01-dev-pilot-72-v1",
  source_split: "kc-dev.jsonl",
  total_tasks: selected.length,
  per_family: 8,
  difficulty_balance_per_family: perDifficultyQuota,
  sha256,
  bytes: Buffer.byteLength(jsonl, "utf8"),
  task_ids: selected.map(t => t.id),
  by_family: byFamily,
};

writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + "\n");
console.log(JSON.stringify({ total_tasks: manifest.total_tasks, sha256: manifest.sha256 }, null, 2));
