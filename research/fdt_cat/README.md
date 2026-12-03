# FDT-CAT-01

FDT-CAT-01 runs finite decision problems in which the environment declares how
program changes reach predictors and other agents. A separate verifier checks
claims about the output of unchanged code. Everything in the reference run uses
the Python standard library and exact rational rewards.

The project grew from Jessica Taylor's
[A cat-belling problem for FDT](https://www.lesswrong.com/posts/drteSvhc4fX3Tu9y7/a-cat-belling-problem-for-fdt)
and the dependency-graph question in
[Functional Decision Theory](https://arxiv.org/abs/1710.05060).
[THEORY.md](THEORY.md) gives the mathematical scope and corrects the earlier
proposal to represent bounded logical knowledge solely with classical model
sets. The formal problem of deriving a general logical dependency graph remains
open. This suite supplies its intervention rules as part of each task.

## Run it

From the SelfModels repository root, with Python 3.10 or newer:

```bash
python3 -m unittest discover -s research/fdt_cat/tests -v
python3 -m research.fdt_cat benchmark --out /tmp/fdt-cat-dev
python3 -m research.fdt_cat export --out /tmp/fdt-cat-data
```

`benchmark` checks 96 development worlds, runs the reference decision rules, and
writes the exact outcome tables. The query-value fixture also solves a finite
information problem through a Bellman recursion. `export` writes separate public
inputs and privileged labels for the train and development partitions.

Committed evidence is in [RESULTS.md](RESULTS.md),
[results/dev/summary.json](results/dev/summary.json), and
[results/dataset/manifest.json](results/dataset/manifest.json).

## What each operation changes

| Operation | Meaning |
| --- | --- |
| `policy` | Install the candidate program before the environment runs. Every declared reader of the shared slot receives that program. |
| `local_do` | Keep the anchor program installed and replace its current physical action. Predictor computations retain their anchored equations. |
| `shared_do` | Keep source code and calls at other inputs anchored; replace the declared shared output at the current input and propagate through its stated users. |
| Execution claim | Run the unchanged bytecode on the supplied input and check the claimed result. |
| Evidential table | Condition an explicit finite joint distribution on the current action. The prior over candidate programs is uniform. |
| Budgeted execution | Stop after the supplied instruction fuel. A timeout yields `unresolved`. |

The action-based ablations choose a bit using their own objective, then realize
it with the shortest admissible program. Candidate order breaks remaining ties.
The final reward evaluates that executable policy under `policy` deployment.
Their regret therefore measures a mismatch with the declared ex-ante policy
objective. Comparisons across unrestricted decision theories would require a
separate argument about the appropriate objective and environment family.

## World catalog

Each family contains six candidate programs. They implement the four functions
from one bit to one bit, with two additional encodings that insert `NOP`
instructions before a constant return. The entire finite scenario distribution
is enumerated.

| Family | Behavior exercised |
| --- | --- |
| `newcomb` | Predictor reliability crosses the one-boxing threshold; some predictors systematically invert the answer. |
| `twin_pd` | Both players read the same program slot at the same input. |
| `near_twin_pd` | The opponent can read a shared slot or an independently stored program. |
| `source_inspection` | A source-prefix reward distinguishes programs with identical input/output behavior. |
| `trace_consistency_trap` | A fixed target program supplies a checked output against which a claim is scored. |
| `bounded_self_prediction` | A simulator can exhaust its fuel and use a specified fallback. |
| `compiler_equivalence` | The environment observes outputs at both inputs through an extensional interface. |
| `successor_policy` | The current action chooses an executable successor and pays a switching cost. |
| `adversarial_self_model` | The agent receives a claim whose stated reliability can fall below one half. |
| `policy_commitment` | Signing occurs at input 0; the same installed policy determines fulfillment at input 1. |
| `ambiguous_dependency` | An explicit prior spans binding models that prefer different actions. |
| `resource_deliberation` | The agent can buy a target computation at a cost measured in utility. |

`family_rules()` exports the payoff equations and propagation rules with each
public policy task. The trace-consistency trap has a finite verifier. A genuine
Troll Bridge would require an explicit proof system and self-reference. Likewise,
the successor family measures a bounded choice of future program.

The `ambiguous_dependency` decision task has a complete Bayesian specification.
Separate intervention tasks omit the propagation rule and require an
`underspecified` response.

## Decisions and resource accounting

The exhaustive oracle computes each candidate's expected utility. An optimal
choice can include several tied programs; the scorer accepts all of them.

The bound-guided rule maintains an interval for each policy. Unevaluated scenario
cells retain the world's declared reward bounds. It queries cells until the
best lower bound meets every competitor's upper bound. Its certificate can then
be checked against the exact table. The four-query version can stop before that
condition holds and records the resulting uncertainty.

The trained proxy uses fixed nearest-neighbor value estimates learned from the
training worlds. Its direct choice and its proposed query order are evaluated
separately. Exact bounds still govern the verified controller's stopping rule.
The model's serialization records training roots and feature normalization.

An evaluation count means one requested policy/scenario outcome. Feature
extraction and predictor arithmetic have their own computational cost. The
offline scorer also constructs an oracle table so it can measure regret.
Reported query savings therefore concern this abstract resource count. Wall
time for the whole process appears separately in the run summary.

`resource_deliberation` already includes the price of the purchased computation
in its reward. The runner leaves controller queries unpriced and reports their
count independently.

The source-equivalence diagnostic compares `(action, prediction, utility)` for
the same exogenous scenario. It preserves that coupling, which is a stronger
condition than equality of unconditioned outcome distributions.

## Training exports

The default export contains **688 training records from 256 roots** and **360
development records from 128 roots**. Policy worlds account for 192 train roots
and 96 development roots. The other roots are generated VM programs, with
several fuel and claim variants kept together.

| File | Contents |
| --- | --- |
| `train_public.jsonl`, `dev_public.jsonl` | Public task inputs, answer schemas, and opaque join IDs |
| `train_targets.jsonl`, `dev_targets.jsonl` | Exact reference choices, utility values, or checked execution receipts |
| `datagoblin_train.jsonl` | Supervised messages with a compact JSON answer |
| `manifest.json` | Counts, root IDs, hashes, byte sizes, and split checks |

Task IDs hash public inputs. Status words never become public ID suffixes.
Every valid intervention scope appears alongside true and false claims about the
fixed program, so scope alone cannot reveal the execution verdict.

World fingerprints normalize within-template labels and ordering, including
references to stored programs. Hash buckets 0 through 5 select training, 6 and 7
select development, and 8 and 9 reserve a future test partition. VM source
identity controls the split for every input, fuel, and claim variant of that
program. The export checks that train and dev have no shared roots.

Family templates recur across the train and development partitions. These
fixtures support development and debugging. A claim about transfer to new task
structures requires further held-out templates and a frozen checkpoint. The
production test partition is left unmaterialized in this delivery.

The DataGoblin file uses ordinary messages JSONL. Registration with an external
DataGoblin runner and model training belong to the next integration step.

## Run Inky Mini

The optional adapter takes an explicit OpenAI-compatible base URL and served
model ID. It sends only the public input, requests a small JSON response, and
retains usage and model metadata when the server provides them. Each call has a
bounded response size and timeout. Errors remain in the score denominator.

```bash
python3 -m research.fdt_cat evaluate-model \
  --base-url "$FDT_CAT_BASE_URL" \
  --model "$FDT_CAT_MODEL" \
  --limit 36 \
  --out /tmp/fdt-cat-inky
```

Supply `FDT_CAT_API_KEY` through the environment if the endpoint requires a
token. Local HTTP endpoints and configured HTTPS endpoints are supported.
The adapter uses one worker. Client tests mock transport, including examples
from every world family. Live Inky Mini measurements await a reachable endpoint
and its served model ID.

## Files and checks

`program.py` implements the bit machine and its independent transition checker.
`worlds.py` defines the executable environments. Reference rules live in
`baselines.py`; `information.py` solves priced information queries.
`dataset.py` separates observations from labels, and `model_client.py` owns the
optional model transport. `runner.py` produces receipts and summaries.

Tests include tampered traces, malformed instruction operands, exhausted fuel,
zero-probability conditionals, an empty environment set, and overlapping utility
intervals that still permit pairwise dominance. The workflow checks Python 3.10
and 3.12 and reproduces the development run and exports using standard-library
dependencies.

For another checkout, use [CODEX_HANDOFF.md](CODEX_HANDOFF.md). It includes the
repository branch and commands needed to recover the implementation.
