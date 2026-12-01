#!/usr/bin/env node
// Extended evaluation metrics built on top of unmodified gym.mjs score & verifier.
// Usage: node metrics_evaluator.mjs <tasks.jsonl> <predictions.jsonl> <out_metrics.json> [--baseline <base_preds.jsonl>] [--score-out <gym_score.json>]
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const repoRoot = path.resolve(import.meta.dirname, "../../../../../..");
const gymPath = path.join(repoRoot, "research/kernel_compactification/gym/gym.mjs");
const { gymCore } = await import(pathToFileURL(gymPath).href);
const gym = gymCore();

const args = process.argv.slice(2);
const tasksPath = args[0];
const predsPath = args[1];
const outPath = args[2];
let baselinePath = null;
let scoreOutPath = null;
for (let i = 3; i < args.length; i++) {
  if (args[i] === "--baseline") baselinePath = args[++i];
  if (args[i] === "--score-out") scoreOutPath = args[++i];
}

if (!tasksPath || !predsPath || !outPath) {
  throw new Error("Usage: node metrics_evaluator.mjs <tasks.jsonl> <predictions.jsonl> <out_metrics.json> [--baseline <base.jsonl>] [--score-out <score.json>]");
}

// Run authoritative unmodified gym.mjs score
const gymScoreRaw = execFileSync(process.execPath, [gymPath, "score", tasksPath, predsPath], {
  cwd: repoRoot,
  encoding: "utf8",
  maxBuffer: 32 * 1024 * 1024,
});
const gymScore = JSON.parse(gymScoreRaw);
if (scoreOutPath) writeFileSync(scoreOutPath, JSON.stringify(gymScore, null, 2) + "\n");

const tasks = readFileSync(tasksPath, "utf8").trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
const preds = readFileSync(predsPath, "utf8").trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
const byId = new Map(preds.map(p => [p.id, p]));

let baseById = null;
if (baselinePath) {
  const bp = readFileSync(baselinePath, "utf8").trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
  baseById = new Map(bp.map(p => [p.id, p]));
}

function isAbstentionTruth(family, gold) {
  if (family === "entry" || family === "halt") return gold.status === "abstain";
  if (family === "synthesis") return gold.status === "inconsistent";
  if (family === "gate") return gold.status === "undecided";
  return false;
}

function isAbstentionPred(family, ans) {
  if (!ans || typeof ans !== "object" || Array.isArray(ans)) return false;
  if (family === "entry" || family === "halt") return ans.status === "abstain";
  if (family === "synthesis") return ans.status === "inconsistent";
  if (family === "gate") return ans.status === "undecided";
  return false;
}

function isPositiveCertificationPred(family, ans) {
  if (!ans || typeof ans !== "object" || Array.isArray(ans)) return false;
  switch (family) {
    case "entry":
    case "halt":
      return ans.status === "certified";
    case "equivalence":
      return ans.equivalent === true;
    case "synthesis":
      return ans.status === "unique";
    case "invariant":
      return ans.path === null;
    case "gate":
      return ans.status === "promote" || ans.status === "reject";
    default:
      return false;
  }
}

function hasWitnessRequirement(family, gold) {
  if (family === "equivalence") return gold.equivalent === false;
  if (family === "synthesis") return gold.status === "unique" || gold.status === "ambiguous";
  if (family === "invariant") return gold.path !== null;
  if (family === "rank") return true;
  return false;
}

let parseFailures = 0;
let missingCount = 0;
let invalidCount = 0;
let falseCertifications = 0;
let positiveCertAttempts = 0;
let abstentionTruthTotal = 0;
let correctAbstentions = 0;
let predAbstentionsTotal = 0;
let witnessRequiredTotal = 0;
let witnessValidTotal = 0;
let totalInferenceTokens = 0;
let totalWallMs = 0;
let totalCpuMs = 0;

let repairFixed = 0;
let repairBroken = 0;
let baseCorrect = 0;

const perFamilyDiag = {};
for (const t of tasks) {
  const gold = gym.solve(t);
  const rec = byId.get(t.id);
  const fDiag = (perFamilyDiag[t.family] ??= {
    total: 0,
    correct: 0,
    parse_failures: 0,
    false_certifications: 0,
    abstention_truth: 0,
    correct_abstentions: 0,
    witness_required: 0,
    witness_valid: 0,
  });
  fDiag.total++;

  if (!rec) {
    missingCount++;
    invalidCount++;
    continue;
  }
  if (rec.parse_error) {
    parseFailures++;
    fDiag.parse_failures++;
  }
  if (typeof rec.tokens === "number") totalInferenceTokens += rec.tokens;
  if (typeof rec.wall_ms === "number") totalWallMs += rec.wall_ms;
  if (typeof rec.cpu_ms === "number") totalCpuMs += rec.cpu_ms;

  const ans = rec.answer;
  const ok = gym.verify(t, ans);
  if (ok) {
    fDiag.correct++;
  } else {
    invalidCount++;
    if (ans === null || typeof ans !== "object" || Array.isArray(ans)) {
      if (!rec.parse_error) {
        parseFailures++;
        fDiag.parse_failures++;
      }
    }
  }

  if (isPositiveCertificationPred(t.family, ans)) {
    positiveCertAttempts++;
    if (!ok) {
      falseCertifications++;
      fDiag.false_certifications++;
    }
  }

  if (isAbstentionTruth(t.family, gold)) {
    abstentionTruthTotal++;
    fDiag.abstention_truth++;
    if (ok) {
      correctAbstentions++;
      fDiag.correct_abstentions++;
    }
  }
  if (isAbstentionPred(t.family, ans)) predAbstentionsTotal++;

  if (hasWitnessRequirement(t.family, gold)) {
    witnessRequiredTotal++;
    fDiag.witness_required++;
    if (ok) {
      witnessValidTotal++;
      fDiag.witness_valid++;
    }
  }

  if (baseById) {
    const bRec = baseById.get(t.id);
    const bOk = bRec ? gym.verify(t, bRec.answer) : false;
    if (bOk) baseCorrect++;
    if (!bOk && ok) repairFixed++;
    if (bOk && !ok) repairBroken++;
  }
}

const report = {
  schema: "kc-gym-01-extended-metrics-v1",
  total: gymScore.total,
  correct: gymScore.correct,
  exact_accuracy: Number(gymScore.accuracy.toFixed(6)),
  missing: missingCount,
  parse_failures: parseFailures,
  parse_failure_rate: Number((parseFailures / tasks.length).toFixed(6)),
  invalid_count: invalidCount,
  positive_certification_attempts: positiveCertAttempts,
  false_certifications: falseCertifications,
  false_certification_rate: positiveCertAttempts ? Number((falseCertifications / positiveCertAttempts).toFixed(6)) : 0,
  abstention_truth_total: abstentionTruthTotal,
  correct_abstentions: correctAbstentions,
  abstention_recall: abstentionTruthTotal ? Number((correctAbstentions / abstentionTruthTotal).toFixed(6)) : null,
  predicted_abstentions_total: predAbstentionsTotal,
  witness_required_total: witnessRequiredTotal,
  witness_valid_total: witnessValidTotal,
  witness_validity_rate: witnessRequiredTotal ? Number((witnessValidTotal / witnessRequiredTotal).toFixed(6)) : null,
  repair_gains: baseById
    ? {
        baseline_correct: baseCorrect,
        baseline_accuracy: Number((baseCorrect / tasks.length).toFixed(6)),
        repaired_correct: gymScore.correct,
        repaired_accuracy: Number(gymScore.accuracy.toFixed(6)),
        fixed_count: repairFixed,
        regressed_count: repairBroken,
        net_gain_tasks: repairFixed - repairBroken,
        net_gain_accuracy: Number(((repairFixed - repairBroken) / tasks.length).toFixed(6)),
      }
    : null,
  compute: {
    inference_tokens: totalInferenceTokens,
    wall_ms: Number(totalWallMs.toFixed(2)),
    cpu_ms: Number(totalCpuMs.toFixed(2)),
  },
  per_family: perFamilyDiag,
  gym_score_cells: gymScore.cells,
  failed_ids_count: gymScore.failures.length,
};

writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n");
console.log(JSON.stringify({
  total: report.total,
  correct: report.correct,
  exact_accuracy: report.exact_accuracy,
  parse_failures: report.parse_failures,
  false_certifications: report.false_certifications,
  correct_abstentions: `${report.correct_abstentions}/${report.abstention_truth_total}`,
  witness_valid: `${report.witness_valid_total}/${report.witness_required_total}`,
  repair_gains: report.repair_gains,
}, null, 2));
