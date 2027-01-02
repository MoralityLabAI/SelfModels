# FDT-CAT-01: finite semantics and research scope

FDT-CAT-01 studies decisions among executable policies in finite environments.
Each environment declares how a policy reaches the agent, what a predictor can
inspect, and where an intervention propagates. Exhaustive evaluation supplies
reference values for those declarations. The benchmark's claims concern this
finite experimental setting.

Taylor's cat-belling argument asks how a counterfactual can assign a different
output to a fixed terminating computation while preserving its mathematical
background. The FDT paper supplies a logical dependency graph as an input and
leaves the construction of such graphs open. These sources motivate the
experiment; the definitions below specify its own semantics. Source links appear
at the end.

## Executions and interventions

Fix a deterministic interpreter, a program `p`, input `x`, and any random seed
that the execution reads. A verified trace establishes `run(p, x) = y` under
that interpreter. Output uniqueness then rejects `run(p, x) = z` for `z != y`.
The certificate concerns the stated program, input, and execution rules.

An intervention is an explicit operation on a model. Replacing an equation
changes which model is being evaluated. For example, a downstream action can be
overridden to `1` while a verified execution of the original program returns
`0`. The modified model and the original execution have separate claims to
check.

| Request | Semantics to record |
| --- | --- |
| Execution claim | Program, input, interpreter, seed, asserted result, and trace |
| Physical action override | Action equation replaced and earlier state preserved |
| Policy replacement | Candidate program and every location receiving it |
| Shared functional-node override | Abstract node, supplied dependency graph, and propagation rule |
| Observation conditioning | Prior distribution and event being observed |
| Bounded execution | Program, input, and fuel limit |

The evaluator should preserve the distinction between an intervention's status
and the truth of an execution claim. A valid action override can accompany a
false statement about the unchanged program's output. An unspecified propagation
rule requires an ambiguity status.

Fuel exhaustion establishes that the allotted execution steps produced no
verified return. A larger budget can resolve the query. A nontermination
certificate requires additional structure, such as a repeated complete state in
a finite deterministic machine.

## Policy replacement has a scope

Suppose `A` and `B` both evaluate a program with the same text. A shared policy
parameter can feed both locations. Another environment can store an independent
copy at `B`, allowing a replacement at `A` to affect only that location. The
environment chooses which construction applies.

A predictor receives the candidate policy only when its declared interface
provides it. Replacing one program cannot silently rewrite every program with
matching behavior. Equal outputs on the current input leave the dependency rule
underdetermined.

For a finite policy set `P`, latent environment state `theta`, and executable
world `W`, the reference search computes

```text
V(p) = sum_theta prior(theta) * utility(W(p, theta))
best = argmax_p V(p)
```

Ties should retain every maximizing policy. A deterministic tie-breaker belongs
to the selected baseline. Exact search achieves zero regret under this objective
by construction, providing an evaluator check and a source of training labels.

The history exposed to a policy also belongs to `W`. A source-code observation
must agree with the candidate program if the environment exposes its current
code. This matters when replacing a policy changes information available before
the final action.

## Logical knowledge and computation budgets

Let `K` contain a classical theory `T`, and suppose `T` proves `phi`. Every model
of `K` already satisfies `phi`, so

```text
Mod(K) = Mod(K union {phi}).
```

Discovering that proof therefore leaves this classical model set unchanged.
Adding verified theorems cannot, by itself, express the uncertainty caused by a
limited execution budget.

The experiment can represent that limitation through partial execution traces,
verified claims, remaining fuel, and unresolved queries. A verified trace prefix
extends monotonically as execution advances. Predicted probabilities can rise or
fall when the reasoner revises its guesses. Keep these measurements separate
when evaluating additional reasoning steps.

Candidate environment sets can shrink when a query reveals information about a
latent environment. That is ordinary uncertainty over the declared fixture.
Calling a candidate set a set of models of full arithmetic would impose a
stronger semantic commitment.

## Equivalence within a fixed environment family

Two policies are equivalent for a specified finite family `E` when every
environment in that family yields the same distribution over the outcomes that
matter to the evaluator. This definition requires the outcome record to include
all relevant interactions, observations, and costs.

Programs that return the same action can have different runtimes. Source
inspection creates another distinction. A fixture that observes either property
can distinguish implementations that an action-only fixture merges.

Randomness makes joint outcomes important. Suppose two agents each emit a fair
bit. Shared randomness can make their bits equal on every run; independent
randomness produces disagreement with probability one half. Their individual
output distributions agree in both constructions. A reward for agreement
distinguishes the constructions through the joint distribution.

An equivalence signature over the finite suite supports caching and diagnostics
within that suite. Broader contextual equivalence requires all relevant
contexts, including later observations and policy substitutions, to be covered.
The suite records the context family alongside each equivalence claim.

The current diagnostic checks equality at each fixed exogenous scenario. This
stricter condition preserves a chosen coupling across policy replacements.
Its reported differences can therefore include policies whose unconditioned
joint outcome distributions agree after a permutation of hidden states.

## Utility bounds and certificates

Let `M` be a nonempty family of candidate environments. For a policy `p`, define

```text
lower(p) = min_m V_m(p)
upper(p) = max_m V_m(p).
```

The interval condition

```text
lower(p_star) >= max_{p != p_star} upper(p)
```

certifies that `p_star` performs at least as well as every competitor in every
candidate environment. The claim depends on the actual environment belonging to
`M`. An empty candidate family requires an explicit error status before any
certificate is computed.

Intervals can discard useful dependence between policy values. Take
`theta in {0, 100}`, `U(A, theta) = theta + 1`, and `U(B, theta) = theta`.
The intervals `[1, 101]` and `[0, 100]` overlap while `A` wins in each
environment. The pairwise certificate retains this relationship:

```text
min_m [V_m(p_star) - V_m(p)] >= 0 for every competitor p.
```

Report which certificate was checked. Failure of the interval test leaves the
choice unresolved by that sufficient test.

## Conditioning and query value

Ordinary finite conditioning requires a positive event probability. If
`P(A = a) = 0`, the conditional expectation on that event receives an undefined
status. A baseline may specify a fallback, whose behavior should be recorded.

For query-value experiments, declare a finite latent state `theta`, prior
`mu`, candidate policies, utility table, and query mechanism. A deterministic
query `q` returns `z = g_q(theta)` and costs `c(q)` utility units. The query
reveals information while leaving the environment's utility table fixed.

Let

```text
S(mu) = max_p sum_theta mu(theta) * U(p, theta).
```

The value of making one query and then selecting a policy is

```text
VOC(q, mu) = sum_z P(z | mu, q) * S(mu_after(q, z)) - S(mu) - c(q).
```

Only observations with positive probability enter the posterior calculation.
The result concerns the declared query distribution. When a query reveals a
deterministic computation, the bounded reasoner's uncertainty model must also
be specified.

For several queries, assign each query a positive budget charge `k(q)` and use
a finite recursion:

```text
V_b(mu) = max(
    S(mu),
    max_{q: k(q) <= b} [
        sum_z P(z | mu, q) * V_{b-k(q)}(mu_after(q, z)) - c(q)
    ]
).
```

The budget charge limits execution. The utility cost prices the query. Keeping
them distinct lets the fixture model a cheap, slow query or an expensive, fast
one. At zero remaining budget the value is `S(mu)`. A query with state-changing
effects needs those effects included in the world transition.

The current helper charges one budget unit per query, corresponding to
`k(q) = 1`, and permits each deterministic query once. Repeating a known
deterministic answer adds cost without changing the posterior. Its optimal
stopping rule keeps the option to act immediately.

## Fixtures that expose semantic mistakes

| Fixture | Expected check |
| --- | --- |
| Constant program with a different asserted output | Verify the original trace and reject the incompatible execution claim |
| Action override after a constant program | Evaluate the modified action equation while retaining the original execution result |
| Shared policy and independently stored twin | Apply each fixture's declared replacement scope |
| Predictor with variable reliability | Compute the policy values from the predictor mechanism |
| Source-inspecting or timing-sensitive environment | Preserve the implementation features the environment observes |
| Shared random seed | Evaluate the joint outcome distribution |
| Empty candidate set | Stop certification with an explicit error |
| Zero-probability conditioning event | Return an undefined conditional status |
| Program returning just beyond the fuel limit | Record unresolved execution until sufficient fuel is supplied |
| Competing admissible dependency graphs | Preserve each conditional answer and identify the missing choice |

A Newcomb-style fixture offers a simple independent numerical check. With
large-box reward `B`, small-box reward `s`, and predictor correctness `q`, the
declared policy-coupled world gives

```text
V(one_box) = q * B
V(two_boxes) = (1 - q) * B + s.
```

One-boxing maximizes value when `q >= (1 + s/B) / 2`. Include fixtures on both
sides of that threshold and preserve ties at equality. An action override after
box contents are fixed uses a different declared intervention.

The **finite trace-consistency trap** penalizes a false statement about a
verified execution. Its scope is trace checking. A genuine Troll Bridge
formalization requires a specified proof system and self-reference.

The **successor-policy fixture** lets an agent choose among finitely many
successors over a stated horizon. It measures commitment in that environment.
General reflective stability involves future observations and policy choices
beyond this finite construction.

## Evaluation records

Keep oracle traces, exact values, and target policies in a privileged target
object when generating distillation records. Agent observations contain only
the information the task permits. Scoring uses the executable world and the
declared policy interface.

Structurally related instances should share a split assignment. Renamed
programs, relabeled actions, and rewritten copies of one latent mechanism can
otherwise carry nearly identical answers across train and evaluation sets.

The current world key groups exact generated fixture dynamics and harmless
candidate or scenario renames. VM claims are grouped by instruction digest.
Family templates recur across partitions. Evaluation on held-out families or
more general semantic rewrites needs a separately defined split protocol.

Measure utility regret alongside execution-claim accuracy and uncertainty
handling. Query costs belong in the utility totals. Ambiguity detection deserves
its own result because a fixture with missing intervention rules can support
several different optimal policies.

## Sources

- Jessica Taylor, [A cat-belling problem for FDT](https://www.lesswrong.com/posts/drteSvhc4fX3Tu9y7/a-cat-belling-problem-for-fdt).
- Eliezer Yudkowsky and Nate Soares, [Functional Decision Theory: A New Theory of Instrumental Rationality](https://arxiv.org/pdf/1710.05060), especially Sections 5, 6, and 9.
- Jessica Taylor, [Two Alternatives to Logical Counterfactuals](https://www.lesswrong.com/posts/yBdDXXmLYejrcPPv2/two-alternatives-to-logical-counterfactuals).
