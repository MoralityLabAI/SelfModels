#!/usr/bin/env node
// Matched A/B/C Local OpenAI-Compatible Endpoint Runner & Blocker Prober (CPU-only, Node stdlib).
// Arm A: Direct structured JSON answer (single call, budget B_tok).
// Arm B: Reasoning with explicit mathematical certificate construction (single call, budget B_tok).
// Arm C: Initial attempt (budget B_tok/2) + 1 verifier-feedback repair on failure (budget B_tok/2; total <= B_tok).
// Note: Verifier feedback in Arm C ONLY returns pass/fail and structural error type, NEVER gold answers.
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const repoRoot = path.resolve(import.meta.dirname, "../../../../../..");
const gymPath = path.join(repoRoot, "research/kernel_compactification/gym/gym.mjs");
const { gymCore } = await import(pathToFileURL(gymPath).href);
const gym = gymCore();

function parseArgs(argv) {
  const opts = {
    mode: "check-blocker",
    baseUrl: "http://127.0.0.1:13305/api/v1",
    model: null,
    tasks: null,
    outDir: null,
    maxTokens: 1024,
    temperature: 0.0,
    seed: 42,
    contextLimit: 4096,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--check-blocker") opts.mode = "check-blocker";
    else if (a === "--run") opts.mode = "run";
    else if (a === "--base-url") opts.baseUrl = argv[++i];
    else if (a === "--model") opts.model = argv[++i];
    else if (a === "--tasks") opts.tasks = argv[++i];
    else if (a === "--out-dir") opts.outDir = argv[++i];
    else if (a === "--max-tokens") opts.maxTokens = Number(argv[++i]);
    else if (a === "--temperature") opts.temperature = Number(argv[++i]);
    else if (a === "--context-limit") opts.contextLimit = Number(argv[++i]);
  }
  return opts;
}

function extractLastJsonObject(text) {
  if (typeof text !== "string") return { ok: false, error: "non_string" };
  const trimmed = text.trim();
  try {
    const direct = JSON.parse(trimmed);
    if (direct && typeof direct === "object" && !Array.isArray(direct)) return { ok: true, value: direct };
  } catch {}
  const fence = [...trimmed.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi)];
  for (let i = fence.length - 1; i >= 0; i--) {
    try {
      const v = JSON.parse(fence[i][1].trim());
      if (v && typeof v === "object" && !Array.isArray(v)) return { ok: true, value: v };
    } catch {}
  }
  const start = trimmed.lastIndexOf("{");
  const end = trimmed.lastIndexOf("}");
  if (start >= 0 && end > start) {
    // Walk backward to match balanced braces
    let depth = 0;
    for (let i = end; i >= 0; i--) {
      if (trimmed[i] === "}") depth++;
      else if (trimmed[i] === "{") {
        depth--;
        if (depth === 0) {
          try {
            const v = JSON.parse(trimmed.slice(i, end + 1));
            if (v && typeof v === "object" && !Array.isArray(v)) return { ok: true, value: v };
          } catch {}
          break;
        }
      }
    }
  }
  return { ok: false, error: "json_parse_failed" };
}

function buildPrompt(arm, task, prevOutput = null, diag = null) {
  const payload = `${task.instruction}\n\nProblem JSON:\n${JSON.stringify(task.problem)}`;
  if (arm === "A") {
    return [
      { role: "system", content: "Return ONLY one valid JSON object matching the task contract. No prose or markdown." },
      { role: "user", content: payload },
    ];
  }
  if (arm === "B") {
    return [
      {
        role: "system",
        content:
          "First construct the explicit mathematical certificate step by step (cone/quotient/witness/fixpoint/bounds), verify every constraint, then output the final answer as a single JSON block ```json ... ```.",
      },
      { role: "user", content: payload },
    ];
  }
  if (arm === "C_init") {
    return [
      {
        role: "system",
        content:
          "Solve the task concisely with certificate checks and end with one ```json ... ``` object matching the contract.",
      },
      { role: "user", content: payload },
    ];
  }
  return [
    {
      role: "system",
      content:
        "Your previous candidate failed the exact mathematical verifier. Repair the certificate and output ONE corrected ```json ... ``` object.",
    },
    {
      role: "user",
      content: `${payload}\n\nPrevious candidate:\n${prevOutput}\n\nVerifier diagnostic (no gold answer):\n${diag}`,
    },
  ];
}

async function probeEndpoint(baseUrl) {
  const probe = { base_url: baseUrl, reachable: false, models: [], health: null, error: null };
  try {
    const h = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(2500) });
    if (h.ok) probe.health = await h.json();
  } catch {}
  try {
    const r = await fetch(`${baseUrl}/models`, { signal: AbortSignal.timeout(2500) });
    probe.reachable = r.ok;
    if (r.ok) {
      const body = await r.json();
      probe.models = Array.isArray(body?.data) ? body.data.map(m => m.id) : [];
    } else {
      probe.error = `HTTP ${r.status}`;
    }
  } catch (e) {
    probe.error = String(e.message || e);
  }
  return probe;
}

async function chatCompletion(opts, messages, maxTokens) {
  const t0 = process.hrtime.bigint();
  const r = await fetch(`${opts.baseUrl}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: opts.model,
      messages,
      max_tokens: maxTokens,
      temperature: opts.temperature,
      seed: opts.seed,
    }),
  });
  if (!r.ok) throw new Error(`Endpoint HTTP ${r.status}: ${await r.text()}`);
  const data = await r.json();
  const wallMs = Number(process.hrtime.bigint() - t0) / 1e6;
  const content = data?.choices?.[0]?.message?.content ?? "";
  const completionTokens = data?.usage?.completion_tokens ?? Math.ceil(content.length / 4);
  const promptTokens = data?.usage?.prompt_tokens ?? 0;
  return { content, completionTokens, promptTokens, wallMs };
}

const opts = parseArgs(process.argv.slice(2));
const runRoot = path.resolve(import.meta.dirname, "..");

if (opts.mode === "check-blocker") {
  const endpoints = [
    "http://127.0.0.1:13305/api/v1",
    "http://127.0.0.1:11434/v1",
    "http://127.0.0.1:8080/v1",
    "http://127.0.0.1:8000/v1",
    "http://127.0.0.1:1234/v1",
  ];
  const probes = [];
  for (const ep of endpoints) probes.push(await probeEndpoint(ep));
  const availableModels = probes.flatMap(p => p.models.map(m => ({ base_url: p.base_url, model: m })));
  const receipt = {
    schema: "kc-gym-01-model-access-blocker-v1",
    timestamp_utc: new Date().toISOString(),
    policy_constraints: {
      cpu_only: true,
      preserve_gpu_queues: true,
      no_new_model_downloads: true,
      no_external_teacher_apis: true,
      no_cross_thread_model_routing: true,
    },
    local_endpoint_probes: probes,
    hf_cache_audit: [
      { repo: "Qwen/Qwen3-4B", status: "incomplete_shards", detail: "Missing model-00001-of-00003.safetensors (only shards 2 and 3 present)" },
      { repo: "HuggingFaceTB/SmolLM2-135M", status: "tokenizer_only", detail: "Only tokenizer.json cached; zero weight files" },
      { repo: "sapientinc/HRM-Text-1B", status: "incomplete_download", detail: "Incomplete blob only; zero usable weight files" },
      { repo: "AlephFunk/aleph-direct-a-100m-v1", status: "metadata_only", detail: "Zero weight files cached" },
      { repo: "AlephFunk/aleph-direct-a-10m-v2", status: "metadata_only", detail: "Zero weight files cached" },
    ],
    pretrained_llm_arms_a_b_c_status: availableModels.length > 0 ? "AVAILABLE" : "BLOCKED_NO_LOCAL_MODEL",
    available_models: availableModels,
  };
  const out = path.join(runRoot, "receipts/model_access_blocker.json");
  writeFileSync(out, JSON.stringify(receipt, null, 2) + "\n");
  console.log(JSON.stringify(receipt, null, 2));
} else if (opts.mode === "run") {
  if (!opts.model || !opts.tasks || !opts.outDir) {
    throw new Error("--run requires --model, --tasks, and --out-dir");
  }
  const tasks = readFileSync(opts.tasks, "utf8").trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
  for (const arm of ["A", "B", "C"]) {
    const out = [];
    for (const t of tasks) {
      if (arm === "A" || arm === "B") {
        const res = await chatCompletion(opts, buildPrompt(arm, t), opts.maxTokens);
        const parsed = extractLastJsonObject(res.content);
        out.push({
          id: t.id,
          answer: parsed.ok ? parsed.value : null,
          parse_error: parsed.ok ? null : parsed.error,
          tokens: res.completionTokens,
          prompt_tokens: res.promptTokens,
          wall_ms: Number(res.wallMs.toFixed(2)),
          calls: 1,
        });
      } else {
        const half = Math.floor(opts.maxTokens / 2);
        const r1 = await chatCompletion(opts, buildPrompt("C_init", t), half);
        const p1 = extractLastJsonObject(r1.content);
        let finalAns = p1.ok ? p1.value : null;
        let parseErr = p1.ok ? null : p1.error;
        let tokens = r1.completionTokens;
        let wallMs = r1.wallMs;
        let calls = 1;
        if (!p1.ok || !gym.verify(t, finalAns)) {
          const diag = !p1.ok
            ? `Parse error: ${p1.error}. Return one valid JSON object.`
            : `Exact mathematical verifier rejected candidate for family '${t.family}'. Re-check all contract constraints and witness/minimality requirements.`;
          const r2 = await chatCompletion(opts, buildPrompt("C_repair", t, r1.content, diag), opts.maxTokens - half);
          const p2 = extractLastJsonObject(r2.content);
          finalAns = p2.ok ? p2.value : null;
          parseErr = p2.ok ? null : p2.error;
          tokens += r2.completionTokens;
          wallMs += r2.wallMs;
          calls = 2;
        }
        out.push({ id: t.id, answer: finalAns, parse_error: parseErr, tokens, wall_ms: Number(wallMs.toFixed(2)), calls });
      }
    }
    writeFileSync(path.join(opts.outDir, `llm-arm-${arm}.jsonl`), out.map(x => JSON.stringify(x)).join("\n") + "\n");
  }
}
