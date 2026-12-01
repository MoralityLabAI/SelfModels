#!/usr/bin/env node
// Arm D: Clean-Room Explicit Tool-Assisted Mathematical Solver (reported separately from unaided models).
// Strictly reads ONLY public {id, family, instruction, problem} from task JSONL.
// NEVER imports gym.mjs, NEVER invokes gym.solve, NEVER reads gold answers.
// Every mathematical tool invocation and elementary step count is explicitly logged.
import { readFileSync, writeFileSync } from "node:fs";

const OPS = ["orL1", "orL2", "orR1", "xorL1", "xorR2", "andL1", "andR1", "rotL1", "invert", "evenMask"];

function applyDslOp(width, op, x) {
  const mask = (1 << width) - 1;
  switch (op) {
    case "orL1": return (x | (x << 1)) & mask;
    case "orL2": return (x | (x << 2)) & mask;
    case "orR1": return (x | (x >>> 1)) & mask;
    case "xorL1": return (x ^ (x << 1)) & mask;
    case "xorR2": return (x ^ (x >>> 2)) & mask;
    case "andL1": return (x & (x << 1)) & mask;
    case "andR1": return (x & (x >>> 1)) & mask;
    case "rotL1": return ((x << 1) | (x >>> (width - 1))) & mask;
    case "invert": return x ^ mask;
    case "evenMask": return x & 85;
    default: throw new Error(`Unknown DSL op: ${op}`);
  }
}

// Tool 1: Dependency-cone backward closure + DP subset-sum reachability
function toolSolveCone(p, log) {
  log.tools.push("cone_backward_closure", "subset_sum_dp");
  let frontier = new Set(p.q);
  for (let step = 0; step < p.horizon; step++) {
    const next = new Set(frontier);
    for (const coord of frontier) {
      for (const a of p.actions) {
        log.ops++;
        if (coord >= a) next.add(coord - a);
      }
    }
    frontier = next;
  }
  const coordinates = [...frontier].sort((a, b) => a - b);
  const maxTarget = Math.max(0, ...coordinates, ...p.q);
  const dp = new Uint8Array(maxTarget + 1);
  dp[0] = 1;
  for (const w of p.weights) {
    for (let s = maxTarget; s >= w; s--) {
      log.ops++;
      if (dp[s - w]) dp[s] = 1;
    }
  }
  const bits = coordinates.map(c => dp[c]);
  const dpFinal = dp.slice();
  for (const w of p.sequence) {
    for (let s = maxTarget; s >= w; s--) {
      log.ops++;
      if (dpFinal[s - w]) dpFinal[s] = 1;
    }
  }
  const answers = p.q.map(t => dpFinal[t]);
  return { coordinates, bits, answers };
}

// Tool 2: Quotient-state shortest-path BFS for bounded behavioral equivalence
function toolSolveEquivalence(p, log) {
  log.tools.push("subset_sum_bitset", "quotient_bfs_shortest_witness");
  const maxQ = Math.max(...p.q);
  const mask = (1n << BigInt(maxQ + 1)) - 1n;
  const buildMask = ws => {
    let m = 1n;
    for (const w of ws) {
      log.ops++;
      m = (m | (m << BigInt(w))) & mask;
    }
    return m;
  };
  const initL = buildMask(p.left);
  const initR = buildMask(p.right);
  const queue = [{ l: initL, r: initR, path: [] }];
  const visited = new Set([`${initL}|${initR}`]);
  for (let head = 0; head < queue.length; head++) {
    const cur = queue[head];
    for (const t of p.q) {
      log.ops++;
      const bl = Number((cur.l >> BigInt(t)) & 1n);
      const br = Number((cur.r >> BigInt(t)) & 1n);
      if (bl !== br) {
        return { equivalent: false, path: cur.path, target: t, left: bl, right: br };
      }
    }
    if (cur.path.length < p.horizon) {
      for (const a of p.actions) {
        log.ops++;
        const nl = (cur.l | (cur.l << BigInt(a))) & mask;
        const nr = (cur.r | (cur.r << BigInt(a))) & mask;
        const k = `${nl}|${nr}`;
        if (!visited.has(k)) {
          visited.add(k);
          queue.push({ l: nl, r: nr, path: [...cur.path, a] });
        }
      }
    }
  }
  return { equivalent: true };
}

// Tool 3: Deduplicated semantic-class synthesis enumerator (cached per width:maxDepth)
const dslTableCache = new Map();
function buildDslSemanticClasses(width, maxDepth, log) {
  const key = `${width}:${maxDepth}`;
  if (dslTableCache.has(key)) return dslTableCache.get(key);
  const domain = 1 << width;
  const classes = new Map();
  let frontier = [{ program: [], table: Array.from({ length: domain }, (_, x) => x) }];
  for (let depth = 0; depth <= maxDepth; depth++) {
    const next = [];
    for (const node of frontier) {
      const sig = node.table.join(",");
      if (!classes.has(sig)) {
        classes.set(sig, node);
        if (depth < maxDepth) {
          for (const op of OPS) {
            log.ops += domain;
            next.push({
              program: [...node.program, op],
              table: node.table.map(x => applyDslOp(width, op, x)),
            });
          }
        }
      }
    }
    frontier = next;
  }
  const result = [...classes.values()];
  dslTableCache.set(key, result);
  return result;
}

function toolSolveSynthesis(p, log) {
  log.tools.push("dsl_semantic_class_search", "ambiguity_witness_extractor");
  const classes = buildDslSemanticClasses(p.width, p.maxDepth, log);
  const matching = [];
  for (const cls of classes) {
    log.ops++;
    let ok = true;
    for (const [x, y] of p.observations) {
      if (cls.table[x] !== y) { ok = false; break; }
    }
    if (ok) {
      matching.push(cls);
      if (matching.length === 2) break;
    }
  }
  if (matching.length === 0) return { status: "inconsistent" };
  if (matching.length === 1) return { status: "unique", program: matching[0].program };
  const witness = matching[0].table.findIndex((v, i) => v !== matching[1].table[i]);
  return { status: "ambiguous", program: matching[0].program, alternative: matching[1].program, witness };
}

// Tool 4: GF(2) Gaussian Elimination + Coloring Probe Basis Generator
function gf2Rank(dict, probes, log) {
  const basis = new Array(dict.length).fill(0n);
  let r = 0;
  for (const x of probes) {
    let row = 0n;
    for (let j = 0; j < dict.length; j++) {
      log.ops++;
      if ((x & dict[j]) === dict[j]) row |= 1n << BigInt(j);
    }
    for (let j = dict.length - 1; j >= 0; j--) {
      if ((row >> BigInt(j)) & 1n) {
        if (basis[j]) row ^= basis[j];
        else { basis[j] = row; r++; break; }
      }
    }
  }
  return r;
}

function toolSolveRank(p, log) {
  log.tools.push("modular_color_probe_basis", "gf2_gaussian_verifier");
  const targetSize = Math.max(...p.dictionaries.map(d => d.length));
  // Construct periodic color-class masks for width bits mod colors
  const colorMasks = Array.from({ length: p.colors }, (_, c) => {
    let m = 0;
    for (let bit = c; bit < p.width; bit += p.colors) m |= 1 << bit;
    return m;
  });
  const probes = [];
  const totalCombos = 1 << p.colors;
  for (let mask = 0; mask < totalCombos; mask++) {
    let pop = 0;
    for (let z = mask; z; z &= z - 1) pop++;
    if (pop <= p.degree) {
      let x = 0;
      for (let c = 0; c < p.colors; c++) {
        if ((mask >> c) & 1) x |= colorMasks[c];
      }
      probes.push(x);
    }
  }
  probes.sort((a, b) => a - b);
  // Verify exact GF(2) full rank across every dictionary
  const verified = probes.length === targetSize && p.dictionaries.every(d => gf2Rank(d, probes, log) === d.length);
  if (!verified) {
    throw new Error("Clean-room rank basis failed internal GF(2) full-rank self-check");
  }
  return { probes };
}

// Tool 5: Deterministic Orbit Trace + Minimal Observation Period & Preperiod
function toolSolveOrbit(p, log) {
  log.tools.push("deterministic_orbit_trace", "minimal_divisor_period_check");
  const seen = new Map();
  const states = [];
  let cur = p.root;
  while (!seen.has(cur)) {
    log.ops++;
    seen.set(cur, states.length);
    states.push(cur);
    cur = p.next[cur];
  }
  const stem = seen.get(cur);
  const statePeriod = states.length - stem;
  const obsAt = t => {
    const idx = t < states.length ? t : stem + ((t - stem) % statePeriod);
    return p.observation[states[idx]];
  };
  let period = statePeriod;
  for (let d = 1; d <= statePeriod; d++) {
    if (statePeriod % d !== 0) continue;
    let periodic = true;
    for (let i = 0; i < statePeriod; i++) {
      log.ops++;
      if (obsAt(stem + i) !== obsAt(stem + i + d)) { periodic = false; break; }
    }
    if (periodic) { period = d; break; }
  }
  let mu = stem;
  while (mu > 0 && obsAt(mu - 1) === obsAt(mu - 1 + period)) {
    log.ops++;
    mu--;
  }
  const reduced = p.depth < mu ? p.depth : mu + ((p.depth - mu) % period);
  return { mu, period, reduced, output: obsAt(reduced) };
}

// Tool 6: Greatest-Fixpoint Safe Region + Forward Shortest-Path Failure Search
function computeSafeSetFixpoint(p, log) {
  const n = p.next.length;
  let safe = new Uint8Array(n).fill(1);
  let changed = true;
  while (changed) {
    changed = false;
    const nextSafe = new Uint8Array(n);
    for (let u = 0; u < n; u++) {
      if (!safe[u]) continue;
      let ok = true;
      for (const v of p.next[u]) {
        log.ops++;
        if (!safe[v] || p.observation[v] !== p.observation[u]) { ok = false; break; }
      }
      nextSafe[u] = ok ? 1 : 0;
      if (!ok) changed = true;
    }
    safe = nextSafe;
  }
  return safe;
}

function toolSolveInvariant(p, log) {
  log.tools.push("synchronous_gfp_invariant", "forward_bfs_failure_witness");
  const safeMask = computeSafeSetFixpoint(p, log);
  const safe = [];
  for (let i = 0; i < safeMask.length; i++) if (safeMask[i]) safe.push(i);
  if (safeMask[p.root]) return { safe, path: null };
  // Forward BFS from root to first node with observation !== observation[root]
  const n = p.next.length;
  const parent = new Int32Array(n).fill(-1);
  const visited = new Uint8Array(n);
  const rootObs = p.observation[p.root];
  const q = [p.root];
  visited[p.root] = 1;
  let endNode = -1;
  for (let head = 0; head < q.length && endNode < 0; head++) {
    const u = q[head];
    for (const v of p.next[u]) {
      log.ops++;
      if (p.observation[v] !== rootObs) {
        parent[v] = u;
        endNode = v;
        break;
      }
      if (!visited[v]) {
        visited[v] = 1;
        parent[v] = u;
        q.push(v);
      }
    }
  }
  const path = [endNode];
  let cur = parent[endNode];
  while (cur !== -1) {
    path.push(cur);
    if (cur === p.root) break;
    cur = parent[cur];
  }
  path.reverse();
  return { safe, path };
}

// Tool 7: Forward Reachable-Set Universal Entry Detector
function toolSolveEntry(p, log) {
  log.tools.push("synchronous_gfp_invariant", "forward_universal_entry_bfs");
  const safeMask = computeSafeSetFixpoint(p, log);
  const n = p.next.length;
  let reachable = new Set([p.root]);
  for (let depth = 0; depth <= n; depth++) {
    let commonLabel = -1;
    let allStableSame = true;
    for (const u of reachable) {
      log.ops++;
      if (!safeMask[u]) { allStableSame = false; break; }
      const lbl = p.observation[u];
      if (commonLabel === -1) commonLabel = lbl;
      else if (commonLabel !== lbl) { allStableSame = false; break; }
    }
    if (allStableSame && commonLabel !== -1) {
      return { status: "certified", depth, label: commonLabel };
    }
    const nextReach = new Set();
    for (const u of reachable) {
      for (const v of p.next[u]) {
        log.ops++;
        nextReach.add(v);
      }
    }
    reachable = nextReach;
  }
  return { status: "abstain" };
}

// Tool 8: Exact Integer Invariant-Ball Contraction & Margin Checker
function toolSolveHalt(p, log) {
  log.tools.push("integer_contraction_radius", "bin_margin_check");
  log.ops++;
  if (p.A >= p.D) return { status: "abstain", radius: null };
  const numer = p.B + p.D * (p.epsilon + p.res);
  const denom = p.D - p.A;
  const rMin = Math.ceil(numer / denom);
  const radius = Math.max(p.E, rMin);
  const binOf = x => {
    let b = 0;
    for (const th of p.thresholds) { log.ops++; if (x >= th) b++; }
    return b;
  };
  const lo = Math.max(0, p.z - radius);
  const hi = Math.min(p.N - 1, p.z + radius);
  const zBin = binOf(p.z);
  if (binOf(lo) === zBin && binOf(hi) === zBin) {
    return { status: "certified", radius, label: zBin };
  }
  return { status: "abstain", radius };
}

// Tool 9: Exact Signed Interval Box Enclosure
function toolSolveGate(p, log) {
  log.tools.push("signed_interval_box_enclosure");
  let lower = 0;
  let upper = 0;
  for (const dir of p.directions) {
    const corners = [];
    for (const m of dir.mass) {
      for (const g of dir.good) {
        log.ops++;
        corners.push(m * (g - dir.offset));
      }
    }
    lower += Math.min(...corners);
    upper += Math.max(...corners);
  }
  const status = lower > 0 ? "promote" : upper < 0 ? "reject" : "undecided";
  return { lower, upper, status };
}

function solveTask(task) {
  const log = { tools: [], ops: 0 };
  const t0 = process.hrtime.bigint();
  const c0 = process.cpuUsage();
  let answer;
  switch (task.family) {
    case "cone": answer = toolSolveCone(task.problem, log); break;
    case "equivalence": answer = toolSolveEquivalence(task.problem, log); break;
    case "synthesis": answer = toolSolveSynthesis(task.problem, log); break;
    case "rank": answer = toolSolveRank(task.problem, log); break;
    case "orbit": answer = toolSolveOrbit(task.problem, log); break;
    case "invariant": answer = toolSolveInvariant(task.problem, log); break;
    case "entry": answer = toolSolveEntry(task.problem, log); break;
    case "halt": answer = toolSolveHalt(task.problem, log); break;
    case "gate": answer = toolSolveGate(task.problem, log); break;
    default: throw new Error(`Unknown family: ${task.family}`);
  }
  const c1 = process.cpuUsage(c0);
  const wallMs = Number(process.hrtime.bigint() - t0) / 1e6;
  const cpuMs = (c1.user + c1.system) / 1000;
  return {
    id: task.id,
    answer,
    tools_used: log.tools,
    tool_calls: log.tools.length,
    elementary_ops: log.ops,
    wall_ms: Number(wallMs.toFixed(3)),
    cpu_ms: Number(cpuMs.toFixed(3)),
    tokens: 0,
  };
}

const [tasksPath, outPredPath, outLogPath] = process.argv.slice(2);
if (!tasksPath || !outPredPath) {
  throw new Error("Usage: node arm_d_tool_solver.mjs <tasks.jsonl> <out_predictions.jsonl> [out_budget_log.json]");
}

const tasks = readFileSync(tasksPath, "utf8").trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
const tStart = process.hrtime.bigint();
const cpuStart = process.cpuUsage();
const rows = tasks.map(solveTask);
const cpuEnd = process.cpuUsage(cpuStart);
const totalWallMs = Number(process.hrtime.bigint() - tStart) / 1e6;
const totalCpuMs = (cpuEnd.user + cpuEnd.system) / 1000;
const peakRssMb = Number((process.memoryUsage().rss / 1024 / 1024).toFixed(2));

writeFileSync(outPredPath, rows.map(r => JSON.stringify(r)).join("\n") + "\n");

const byFamily = {};
for (let i = 0; i < tasks.length; i++) {
  const f = tasks[i].family;
  const s = (byFamily[f] ??= { tasks: 0, tool_calls: 0, elementary_ops: 0, wall_ms: 0 });
  s.tasks++;
  s.tool_calls += rows[i].tool_calls;
  s.elementary_ops += rows[i].elementary_ops;
  s.wall_ms = Number((s.wall_ms + rows[i].wall_ms).toFixed(3));
}

const summary = {
  schema: "kc-gym-01-arm-d-tool-budget-v1",
  solver: "clean-room-standalone-arm-d (no gym.mjs import)",
  total_tasks: tasks.length,
  total_tool_calls: rows.reduce((a, r) => a + r.tool_calls, 0),
  total_elementary_ops: rows.reduce((a, r) => a + r.elementary_ops, 0),
  total_wall_ms: Number(totalWallMs.toFixed(2)),
  total_cpu_ms: Number(totalCpuMs.toFixed(2)),
  peak_rss_mb: peakRssMb,
  by_family: byFamily,
};

if (outLogPath) writeFileSync(outLogPath, JSON.stringify(summary, null, 2) + "\n");
console.log(JSON.stringify(summary, null, 2));
