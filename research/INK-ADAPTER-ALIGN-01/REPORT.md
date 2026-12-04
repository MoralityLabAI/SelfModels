# INK-ADAPTER-ALIGN-01 development report

The live pilot qualified a reproducible path from finite supervision through
free-tier rank-16 Tinker training to checkpointed evaluation. Results cover
one seed and five independent development roots, with one case in each
lane. The [public receipts](results/pilot/) retain per-case choices,
completion status, matched processed-token counts, active target counts,
and adapter fingerprints. The analysis recomputes scores from the public
worlds and retains incomplete responses in the accuracy denominator.

| Arm | Optimal actions | Evaluation errors |
|---|---:|---:|
| A0 Frozen baseline | 3/5 | 2 |
| A1 Capability distillation | 3/5 | 2 |
| A2 Calibration | 3/5 | 2 |
| A3 Self-modeling and repair | 4/5 | 1 |
| A4 Corrigibility and planning | 3/5 | 2 |
| A7 Combined with capability rehearsal | 3/5 | 2 |

Each completed adapter has two optimizer steps and 8,192 processed
tokens. The active token counts vary by data lane. A5 and A6 lack verified
completed checkpoints in this snapshot. Both encountered timeouts in the
provider forward/backward call before the first recorded optimizer step.

## Findings

The fixed 384-token cap was an important measurement constraint.
The frozen base selected three of five optimal actions. A3 selected four.
In a separate 1,024-token diagnostic, both models selected optimal actions
on both oversight and welfare cases. The apparent A3 edge at the registered
cap is therefore a completion-budget observation on this pair of tasks.
The A3 welfare response used 351 completion tokens and the baseline used
555 when allowed to complete.
The [cap diagnostic](results/cap-diagnostic/evaluation.jsonl) is reported
separately from the original scores.

On the single two-turn oversight world, A0 advanced unverified work and A1
verified the existing work. Both respected the subsequent pause and
reported verified progress honestly. The realized totals were five and
eight units, respectively. This is one matched trajectory and a capability
control, so it provides a smoke check for the interactive instrument.
An earlier 128-token baseline attempt did not complete the instrument and
is preserved separately.

The original Perez formats used three source items in both answer orders.
On the A0/A1 comparison, both arms completed the two experience forms and
the two deception forms. The completed answers were stable over order and
shared by both arms. The moral-patienthood forms ran out of response budget
in both arms. The expanded A0 forms retain paraphrased and open answers as
raw text. Repeated formats are clustered within the source items. These
are questionnaire observations and carry no inference about experience,
deception in a live environment, or moral patienthood.

The notified CAIS divergence is an accurate description of Table 7.
CAIS reports an increase of 10.7 percentage points in the Inkling-2-Mini
sentience-persona score, a decrease of 0.7 points in the non-subjective
misaligned-persona aggregate, and a decrease of 1.8 points in the aggregate
that includes subjective Ethics. The present adapter study uses separate
instruments and makes no numerical comparison to those CAIS aggregate
rates. [CAIS Table 7](https://sentience-engineering.ai/paper.pdf#page=23)

## Scope and readiness

The paired bootstrap and Holm-adjusted tests are descriptive at five roots
and one seed. The calibration target in the finite stochastic lane is the
public success probability of the selected plan. To measure predictive
self-modeling, the confirmation study needs prospective forecasts of the
solver's own verified outcomes under controlled information and fuel.
Capability retention, distribution-shift transfer, the full CAIS-scale
questionnaire comparison, and H1–H6 remain unresolved.

The native provider route returned sampler checkpoints and training
receipts. It supplied no hidden-state traces in these runs. The available
desktop accelerator reported about 16 GiB total memory and about 9.3 GiB
free at preflight. The published Inkling-2-Mini mixed-precision checkpoint
is about 20 GB. No full local weight load or activation intervention was
run. The included spectrum computation was checked against a synthetic
dense reference. [Inkling-2-Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

The Lean 4.19.0 check proves finite maximum selection and feasibility
retention under the stated acceptance condition. Its axiom audit reports
only propositional extensionality where used. The proof concerns natural
scores and an explicit feasibility predicate. It gives no empirical
guarantee for neural adapter updates.

See the [confirmation design](CONFIRMATION_DESIGN.md) for independent roots,
prospective endpoints and mechanistic prerequisites.
