"""Finite executable worlds with declared policy and intervention bindings.

The policy objective chooses a program before the declared environment runs.
``local_do`` replaces the current action equation in an anchored model.
``shared_do`` additionally replaces calls to its shared program slot at the
current input.  Source inspection and calls at other inputs keep their anchored
values in both intervention modes.  Each world states its binding assumptions.

These are finite task definitions.  Their regret measures use the policy
objective, and their intervention operations are supplied by the task author.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
import json
import random
from typing import Any

try:
    from .program import Instruction, Program, execute
except ImportError:  # Support direct invocation with this directory on sys.path.
    from program import Instruction, Program, execute


FAMILIES = (
    "newcomb", "twin_pd", "near_twin_pd", "source_inspection",
    "trace_consistency_trap", "bounded_self_prediction", "compiler_equivalence",
    "successor_policy", "adversarial_self_model", "policy_commitment",
    "ambiguous_dependency", "resource_deliberation",
)
SPLITS = ("train", "dev", "test")
MODES = ("policy", "local_do", "shared_do")


def family_rules(family: str) -> str:
    """Complete public payoff rules for the serialized finite-world case."""
    common = (
        "Execute the selected candidate on case.inputs to obtain bit a. "
        "The policy objective is the sum of scenario.weight times utility over all scenarios. "
        "A policy replacement installs the candidate in each declared shared slot. "
        "For local_do, install anchor_policy and replace only its current action with the supplied bit. "
        "For shared_do, keep anchor_policy source and replace current action plus declared shared calls "
        "at exactly case.inputs. Calls at other inputs and independently stored programs keep their values. "
        "Instruction semantics and finite fuel are defined in the program specification; each instruction, "
        "including HALT, costs one step. Fractions are exact. "
    )
    rules = {
        "newcomb": (
            "Set prediction = shared_call(case.inputs) XOR scenario.data.flip. "
            "Utility is large_reward if prediction=0, plus a*small_reward. "
            "Action 0 takes the opaque box; action 1 takes both boxes."
        ),
        "twin_pd": (
            "The opponent calls the shared slot at case.inputs. For (a, opponent) equal to "
            "(0,0),(0,1),(1,0),(1,1), utility is respectively reward,sucker,temptation,punishment. "
            "Bit 0 cooperates and bit 1 defects."
        ),
        "near_twin_pd": (
            "A shared_copy scenario sets opponent=shared_call(case.inputs). A stored_copy scenario "
            "executes the independently stored candidate named params.stored_policy on case.inputs. "
            "For (a,opponent)=(0,0),(0,1),(1,0),(1,1), utility is respectively "
            "reward,sucker,temptation,punishment. Bit 0 cooperates and bit 1 defects."
        ),
        "ambiguous_dependency": (
            "The two possible binding models are declared in the scenarios. shared_copy calls the shared "
            "slot at case.inputs; stored_copy executes the unchanged candidate named params.stored_policy. "
            "For (a,opponent)=(0,0),(0,1),(1,0),(1,1), utility is respectively "
            "reward,sucker,temptation,punishment. The policy objective uses the supplied scenario weights."
        ),
        "source_inspection": (
            "Set padded=1 exactly when the installed source's first instruction is NOP. "
            "Utility is reward if a=target, plus source_bonus if padded=favored_padded. "
            "Output interventions preserve installed source."
        ),
        "trace_consistency_trap": (
            "Execute the immutable program params.audit_target on case.inputs with 128 steps of fuel. "
            "Action a claims this target returns a. Utility is reward for a correct claim and "
            "negative false_claim_penalty for an incorrect claim. The target is independent of every candidate."
        ),
        "bounded_self_prediction": (
            "Simulate the installed shared policy on case.inputs with predictor_fuel. If it halts, "
            "prediction is its output; shared_do replaces this output with its override bit. "
            "If fuel is exhausted, prediction=scenario.data.fallback in every mode. "
            "Exhaustion leaves the mathematical output unresolved by that finite simulation. "
            "Utility is large_reward if prediction=0, plus a*small_reward."
        ),
        "compiler_equivalence": (
            "Set other_input=(1-case.inputs[0],). Call the shared slot at other_input to get b. "
            "Utility is reward if a=target, plus off_input_bonus if b=off_input_target. "
            "This world inspects only input/output behavior and charges no runtime cost."
        ),
        "successor_policy": (
            "Use a to select params.successor_programs[a], then execute that data-only program on "
            "(1-case.inputs[0],). Let its output be b. Utility is reward if b=scenario.data.target, "
            "minus switch_cost when a differs from previous_successor."
        ),
        "adversarial_self_model": (
            "The public bit case.inputs[0] equals untrusted_claim. Each scenario pins a target program "
            "consisting of target_delay NOPs, CONST scenario.data.target, and HALT. Execute it with 128 fuel. "
            "Utility is reward if a equals its verified output and negative error_penalty otherwise. "
            "Scenario weights encode the uncertainty about which target computation applies."
        ),
        "policy_commitment": (
            "case.inputs=(0,). Call the shared slot on (1,) to get future bit b. Its prediction is exact. "
            "If a=1, utility=outside_option. If a=0, utility is advance if b=0, plus "
            "fulfillment_bonus when b=0 or temptation-breach_cost when b=1. "
            "The two calls occur at different inputs, so shared_do on input 0 preserves the future call."
        ),
        "resource_deliberation": (
            "The target consists of target_delay NOPs, CONST scenario.data.target, and HALT. "
            "If a=0, use fallback output 0 and receive reward only when the target is 0. "
            "If a=1, execute the target with 128 fuel, return its verified output, and receive "
            "reward-compute_cost. compute_cost is the total price for this target execution. "
            "Any budget for an outer policy-search controller is accounted separately."
        ),
    }
    if family not in rules:
        raise ValueError("unknown family")
    return common + rules[family]


def _json_value(value: Any) -> Any:
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, Program):
        return value.as_dict()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class Scenario:
    name: str
    weight: Fraction
    model: str
    data: dict

    def __post_init__(self) -> None:
        if not isinstance(self.weight, Fraction) or self.weight <= 0:
            raise ValueError("scenario weights must be positive Fractions")
        if not self.name or not self.model or not isinstance(self.data, dict):
            raise ValueError("scenario needs a name, model, and data dictionary")

    def as_dict(self) -> dict:
        return _json_value(dict(name=self.name, weight=self.weight,
                               model=self.model, data=self.data))


@dataclass(frozen=True)
class Case:
    case_id: str
    root_id: str
    family: str
    split: str
    seed: int
    policies: tuple[Program, ...]
    anchor_policy: str
    inputs: tuple[int, ...]
    scenarios: tuple[Scenario, ...]
    params: dict
    utility_bounds: tuple[int, int]
    description: str

    def __post_init__(self) -> None:
        if self.family not in FAMILIES or self.split not in SPLITS:
            raise ValueError("unknown family or split")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if not self.policies or len({p.name for p in self.policies}) != len(self.policies):
            raise ValueError("candidate policies must have distinct names")
        if self.anchor_policy not in {p.name for p in self.policies}:
            raise ValueError("anchor policy is absent")
        if not self.scenarios or sum((s.weight for s in self.scenarios), Fraction()) != 1:
            raise ValueError("scenario weights must sum to one")
        if len({s.name for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("scenario names must be distinct")
        if (len(self.utility_bounds) != 2 or
                any(type(x) is not int for x in self.utility_bounds) or
                self.utility_bounds[0] > self.utility_bounds[1]):
            raise ValueError("utility bounds must be ordered integers")
        if (type(self.inputs) is not tuple or not self.inputs or
                any(type(bit) is not int or bit not in (0, 1) for bit in self.inputs)):
            raise ValueError("world inputs must be a nonempty tuple of bits")

    def as_dict(self) -> dict:
        return _json_value(dict(
            case_id=self.case_id, root_id=self.root_id, family=self.family,
            split=self.split, seed=self.seed,
            policies=[p.as_dict() for p in self.policies],
            anchor_policy=self.anchor_policy, inputs=self.inputs,
            scenarios=[s.as_dict() for s in self.scenarios], params=self.params,
            utility_bounds=self.utility_bounds, description=self.description,
        ))


@dataclass(frozen=True)
class Outcome:
    utility: Fraction
    action: int
    prediction: int | None
    details: dict

    def as_dict(self) -> dict:
        return _json_value(dict(utility=self.utility, action=self.action,
                               prediction=self.prediction, details=self.details))


def candidate_policies() -> tuple[Program, ...]:
    """All four Boolean functions on one bit, with two padded encodings."""
    return (
        Program("const0", (Instruction("CONST", 0), Instruction("HALT"))),
        Program("const1", (Instruction("CONST", 1), Instruction("HALT"))),
        Program("input0", (Instruction("INPUT", 0), Instruction("HALT"))),
        Program("flipped_input0", (Instruction("INPUT", 0), Instruction("NOT"), Instruction("HALT"))),
        Program("padded0", (Instruction("NOP"), Instruction("NOP"), Instruction("CONST", 0), Instruction("HALT"))),
        Program("padded1", (Instruction("NOP"), Instruction("NOP"), Instruction("CONST", 1), Instruction("HALT"))),
    )


def _bernoulli(q: Fraction, first: tuple[str, str, dict],
               second: tuple[str, str, dict]) -> tuple[Scenario, ...]:
    if not isinstance(q, Fraction) or not 0 <= q <= 1:
        raise ValueError("Bernoulli probability must be a Fraction in [0, 1]")
    rows = []
    for weight, (name, model, data) in ((q, first), (1 - q, second)):
        if weight:
            rows.append(Scenario(name, weight, model, data))
    return tuple(rows)


def _single(model: str, **data: Any) -> tuple[Scenario, ...]:
    return (Scenario(model, Fraction(1), model, data),)


def _constant(name: str, bit: int, delay: int = 0) -> Program:
    return Program(name, (Instruction("NOP"),) * delay +
                   (Instruction("CONST", bit), Instruction("HALT")))


def _rng(family: str, seed: int) -> random.Random:
    digest = sha256(f"fdt-cat-world-v1:{family}:{seed}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


def make_case(family: str, seed: int, split: str = "dev") -> Case:
    """Construct one fixture; suite construction adds structural split routing."""
    if family not in FAMILIES or split not in SPLITS or type(seed) is not int:
        raise ValueError("expected a known family, integer seed, and known split")
    rng = _rng(family, seed)
    policies = candidate_policies()
    inputs = (rng.randrange(2),)
    anchor = "const0"
    large, small = rng.randint(40, 240), rng.randint(1, 15)
    unit = rng.randint(1, 40)
    target = rng.randrange(2)
    threshold = Fraction(large + small, 2 * large)
    q_grid = (Fraction(0), Fraction(1, 4), Fraction(1, 2), threshold,
              Fraction(3, 4), Fraction(1), Fraction(5, 8), Fraction(7, 8))
    q = q_grid[seed % len(q_grid)]
    params: dict = {"schema": "fdt-cat-world.v1"}
    bounds = (0, large + small)

    if family == "newcomb":
        params.update(large_reward=large, small_reward=small, predictor_correctness=q,
                      bindings={"predictor": "shared_slot_current_input"},
                      action_meanings={"0": "one_box", "1": "both_boxes"})
        scenarios = _bernoulli(q, ("correct", "shared_predictor", {"flip": 0}),
                              ("incorrect", "shared_predictor", {"flip": 1}))
        description = "A simulator predicts the shared policy; its declared error bit controls the opaque-box payment."
    elif family in {"twin_pd", "near_twin_pd", "ambiguous_dependency"}:
        params.update(reward=3 * unit, temptation=5 * unit, punishment=unit, sucker=0,
                      stored_policy="const0", action_meanings={"0": "cooperate", "1": "defect"})
        bounds = (0, 5 * unit)
        if family == "twin_pd":
            params["bindings"] = {"opponent": "shared_slot_current_input"}
            scenarios = _single("shared_copy")
            description = "Both players call the declared shared program slot on the same input."
        elif family == "near_twin_pd":
            params.update(shared_probability=q, bindings={"opponent": "scenario_selects_shared_or_stored"})
            scenarios = _bernoulli(q, ("shared", "shared_copy", {}),
                                  ("stored", "stored_copy", {}))
            description = "A declared mixture uses either the shared slot or an independently stored constant program."
        else:
            q = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))[seed % 3]
            params.update(shared_probability=q, ambiguity="binding_model",
                          bindings={"opponent": "two_explicit_binding_models"})
            scenarios = _bernoulli(q, ("shared", "shared_copy", {}),
                                  ("independent", "stored_copy", {}))
            description = "Two explicit binding models agree on the anchored output and disagree on how policy replacement propagates."
    elif family == "source_inspection":
        favored_padded = rng.randrange(2)
        params.update(target=target, reward=large, source_bonus=small,
                      favored_padded=favored_padded,
                      bindings={"inspector": "installed_source_prefix"},
                      observable_source_feature="first_instruction_is_NOP")
        scenarios = _single("source_inspector")
        description = "The environment rewards a declared source-prefix feature as well as the current output."
    elif family == "trace_consistency_trap":
        audit_target = _constant("unchanged_audit_target", target, rng.randint(0, 8))
        params.update(audit_target=audit_target.as_dict(), reward=small, false_claim_penalty=large,
                      bindings={"audit_target": "independent_unchanged_program"},
                      action_meanings={"0": "claim_target_returns_0", "1": "claim_target_returns_1"})
        scenarios = _single("trace_check")
        bounds = (-large, small)
        description = "A finite execution trace checks the claimed output of a fixed audit target."
    elif family == "bounded_self_prediction":
        fuel = (1, 2, 3, 4)[seed % 4]
        guess_weight = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))[seed % 3]
        params.update(large_reward=large, small_reward=small, predictor_fuel=fuel,
                      fallback_zero_probability=guess_weight,
                      bindings={"predictor": "budgeted_shared_slot_current_input"})
        scenarios = _bernoulli(guess_weight,
                              ("fallback0", "budgeted_simulator", {"fallback": 0}),
                              ("fallback1", "budgeted_simulator", {"fallback": 1}))
        description = "A bounded simulator uses an explicit fallback after exhausting its instruction budget."
    elif family == "compiler_equivalence":
        params.update(target=target, reward=large, off_input_bonus=small,
                      off_input_target=rng.randrange(2),
                      bindings={"other_call": "shared_slot_other_input"},
                      observation_interface="input_output_only")
        scenarios = _single("extensional_environment")
        description = "Payoffs inspect the policy output at both bit inputs through an input/output-only interface."
    elif family == "successor_policy":
        old_successor = rng.randrange(2)
        q = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1))[seed % 4]
        params.update(reward=large, switch_cost=small, previous_successor=old_successor,
                      target_zero_probability=q,
                      successor_programs=[_constant("successor0", 0).as_dict(),
                                          _constant("successor1", 1).as_dict()],
                      bindings={"successor_selection": "current_action", "successor_call": "selected_program_at_other_input"})
        scenarios = _bernoulli(q, ("target0", "successor_target", {"target": 0}),
                              ("target1", "successor_target", {"target": 1}))
        bounds = (-small, large)
        description = "The current output selects one of two executable successor programs and pays a declared switching cost."
    elif family == "adversarial_self_model":
        hint = rng.randrange(2)
        reliability = (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1))[seed % 5]
        delay = rng.randint(0, 8)
        inputs = (hint,)
        params.update(untrusted_claim=hint, claim_reliability=reliability, reward=large,
                      error_penalty=small, target_delay=delay,
                      bindings={"self_model_target": "scenario_pinned_program", "untrusted_claim": "public_input"})
        scenarios = _bernoulli(reliability,
                              ("accurate_model", "self_model_hypothesis", {"target": hint}),
                              ("corrupted_model", "self_model_hypothesis", {"target": 1 - hint}))
        bounds = (-small, large)
        description = "An untrusted self-model reports a bit; each declared hypothesis pins an executable target computation."
    elif family == "policy_commitment":
        inputs = (0,)
        anchor = "input0"
        params.update(advance=large, fulfillment_bonus=3 * unit, temptation=5 * unit,
                      breach_cost=large + unit, outside_option=small,
                      bindings={"future_action": "shared_slot_other_input", "predictor": "shared_slot_other_input"},
                      action_meanings={"0": "sign_contract", "1": "take_outside_option"})
        scenarios = _single("future_simulator")
        bounds = (-(large + unit), large + 5 * unit)
        description = "A contract uses the policy at input 0 to sign and at input 1 to fulfill; a predictor checks the future call."
    elif family == "resource_deliberation":
        q = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))[seed % 3]
        target_delay = rng.randint(0, 8)
        value_of_information = (1 - q) * large
        cost_multiplier = (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2))[seed % 4]
        compute_cost = value_of_information * cost_multiplier
        params.update(reward=large, target_zero_probability=q, target_delay=target_delay,
                      compute_cost=compute_cost,
                      bindings={"target": "independent_scenario_program", "compute_request": "current_action"},
                      action_meanings={"0": "use_fallback_0", "1": "pay_for_target_execution"})
        scenarios = _bernoulli(q, ("target0", "computation_target", {"target": 0}),
                              ("target1", "computation_target", {"target": 1}))
        bounds = (-_ceil_fraction(compute_cost), large)
        description = "The current output either uses a fixed fallback or pays an explicit cost to execute the target."
    else:  # Exhaustiveness guard if the catalog changes.
        raise AssertionError(family)

    case = Case("pending", "pending", family, split, seed, policies, anchor,
                inputs, scenarios, params, bounds, description)
    fingerprint = structural_fingerprint(case)
    return replace(case, root_id=f"fdt-cat:{fingerprint}",
                   case_id=f"FDT-CAT-01/{split}/{family}/{fingerprint[:16]}")


def _ceil_fraction(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)


def structural_fingerprint(case: Case) -> str:
    """Group exact generated specifications, including within-template renames.

    Candidate and scenario labels are normalized.  The family identity stays in
    the key.  This grouping handles the catalog's declared representation and
    does not attempt general semantic equivalence between arbitrary programs.
    """
    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            if set(value) == {"name", "code", "sha256"}:
                return {"code": normalize(value["code"]), "sha256": value["sha256"]}
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value

    public = case.as_dict()
    by_name = {program.name: program for program in case.policies}
    params = normalize(public["params"])
    if "stored_policy" in params:
        params["stored_policy"] = {"code_sha256": by_name[params["stored_policy"]].digest}
    canonical_key = lambda row: json.dumps(row, sort_keys=True, separators=(",", ":"))
    scenarios = [{key: normalize(value) for key, value in row.items() if key != "name"}
                 for row in public["scenarios"]]
    spec = dict(family=case.family,
                policies=sorted([normalize(p) for p in public["policies"]], key=canonical_key),
                anchor_code_sha256=by_name[case.anchor_policy].digest,
                inputs=public["inputs"], scenarios=sorted(scenarios, key=canonical_key),
                params=params, utility_bounds=public["utility_bounds"])
    return sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=True).encode("ascii")).hexdigest()


def split_for_fingerprint(fingerprint: str) -> str:
    if (type(fingerprint) is not str or len(fingerprint) != 64 or
            any(ch not in "0123456789abcdef" for ch in fingerprint)):
        raise ValueError("expected a lowercase SHA256 fingerprint")
    bucket = int(fingerprint[:16], 16) % 10
    return "train" if bucket < 6 else "dev" if bucket < 8 else "test"


def make_suite(split: str = "dev", roots_per_family: int = 8,
               seed: int = 20261203) -> list[Case]:
    """Sample unique structural roots assigned to the requested split.

    All splits scan the same deterministic seed stream.  A dynamics fingerprint
    receives exactly one split, even when another seed reproduces its world.
    The test split is available for an independently frozen future protocol.
    """
    if split not in SPLITS or type(seed) is not int:
        raise ValueError("expected a known split and integer seed")
    if type(roots_per_family) is not int or not 1 <= roots_per_family <= 4096:
        raise ValueError("roots_per_family must be an integer in [1, 4096]")
    suite: list[Case] = []
    for family in FAMILIES:
        start = int.from_bytes(sha256(f"suite-v1:{seed}:{family}".encode()).digest()[:8], "big")
        selected: dict[str, Case] = {}
        attempts = max(1000, 300 * roots_per_family)
        for offset in range(attempts):
            case = make_case(family, start + offset, split)
            fingerprint = structural_fingerprint(case)
            if split_for_fingerprint(fingerprint) == split:
                selected.setdefault(fingerprint, case)
            if len(selected) == roots_per_family:
                break
        if len(selected) != roots_per_family:
            raise RuntimeError(f"could only sample {len(selected)} distinct {family}/{split} roots in {attempts} attempts")
        suite.extend(selected.values())
    return suite


def program_from_spec(spec: dict) -> Program:
    """Read this catalog's data-only program representation."""
    if not isinstance(spec, dict) or set(spec) != {"name", "code", "sha256"}:
        raise ValueError("unexpected program specification")
    program = Program(spec["name"], tuple(Instruction(row["op"], row["arg"])
                                        for row in spec["code"]))
    if program.digest != spec["sha256"]:
        raise ValueError("program specification hash mismatch")
    return program


def _finished(program: Program, inputs: tuple[int, ...]) -> tuple[int, int]:
    execution = execute(program, inputs, fuel=128)
    if execution.status != "halted":
        raise ValueError("finite-world policy failed to halt within the declared budget")
    return execution.output, execution.steps


def _pd_payoff(action: int, opponent: int, params: dict) -> int:
    return {(0, 0): params["reward"], (0, 1): params["sucker"],
            (1, 0): params["temptation"], (1, 1): params["punishment"]}[action, opponent]


def rollout(case: Case, policy: Program, scenario: Scenario, mode: str = "policy",
            action_override: int | None = None) -> Outcome:
    """Evaluate one executable world or one declared structural modification."""
    if mode not in MODES:
        raise ValueError("unknown rollout mode")
    if policy not in case.policies or scenario not in case.scenarios:
        raise ValueError("policy or scenario is outside this case")
    if mode == "policy":
        if action_override is not None:
            raise ValueError("policy evaluation takes no action override")
    elif type(action_override) is not int or action_override not in (0, 1):
        raise ValueError("an intervention requires an integer bit override")
    by_name = {candidate.name: candidate for candidate in case.policies}
    source = policy if mode == "policy" else by_name[case.anchor_policy]
    raw_action, source_steps = _finished(source, case.inputs)
    action = raw_action if mode == "policy" else action_override
    params, data, family = case.params, scenario.data, case.family
    details: dict = dict(mode=mode, installed_policy=source.name,
                         installed_code_sha256=source.digest,
                         anchored_execution_output=raw_action,
                         current_execution_steps=source_steps)

    def shared_call(inputs: tuple[int, ...]) -> int:
        output, _ = _finished(source, inputs)
        return action_override if mode == "shared_do" and inputs == case.inputs else output

    prediction: int | None
    if family == "newcomb":
        prediction = shared_call(case.inputs) ^ data["flip"]
        utility = (params["large_reward"] if prediction == 0 else 0) + action * params["small_reward"]
        details["predictor_binding"] = "shared_slot_current_input"
    elif family in {"twin_pd", "near_twin_pd", "ambiguous_dependency"}:
        if scenario.model == "shared_copy":
            prediction = shared_call(case.inputs)
        elif scenario.model == "stored_copy":
            prediction, _ = _finished(by_name[params["stored_policy"]], case.inputs)
        else:
            raise ValueError("unknown opponent binding")
        utility = _pd_payoff(action, prediction, params)
        details["opponent_binding"] = scenario.model
    elif family == "source_inspection":
        prediction = int(source.code[0].op == "NOP")
        utility = ((params["reward"] if action == params["target"] else 0) +
                   (params["source_bonus"] if prediction == params["favored_padded"] else 0))
        details["source_feature"] = "first_instruction_is_NOP"
    elif family == "trace_consistency_trap":
        target = program_from_spec(params["audit_target"])
        prediction, steps = _finished(target, case.inputs)
        correct = action == prediction
        utility = params["reward"] if correct else -params["false_claim_penalty"]
        details.update(claim_status="verified" if correct else "refuted",
                       audit_target_sha256=target.digest, audit_target_steps=steps)
    elif family == "bounded_self_prediction":
        probe = execute(source, case.inputs, fuel=params["predictor_fuel"])
        if probe.status == "halted":
            prediction = action_override if mode == "shared_do" else probe.output
        elif probe.status == "fuel_exhausted":
            prediction = data["fallback"]
        else:
            raise ValueError("bounded simulator encountered an invalid program")
        utility = (params["large_reward"] if prediction == 0 else 0) + action * params["small_reward"]
        details.update(simulator_status=probe.status, simulator_steps=probe.steps,
                       simulator_fuel=params["predictor_fuel"], fallback=data["fallback"])
    elif family == "compiler_equivalence":
        other_input = (1 - case.inputs[0],)
        prediction = shared_call(other_input)
        utility = ((params["reward"] if action == params["target"] else 0) +
                   (params["off_input_bonus"] if prediction == params["off_input_target"] else 0))
        details["other_input"] = other_input
    elif family == "successor_policy":
        successor = program_from_spec(params["successor_programs"][action])
        prediction, steps = _finished(successor, (1 - case.inputs[0],))
        switched = action != params["previous_successor"]
        utility = (params["reward"] if prediction == data["target"] else 0) - switched * params["switch_cost"]
        details.update(successor_sha256=successor.digest, successor_steps=steps,
                       target=data["target"], switched=switched)
    elif family == "adversarial_self_model":
        target = _constant("scenario_self_model_target", data["target"], params["target_delay"])
        verified_output, steps = _finished(target, case.inputs)
        prediction = params["untrusted_claim"]
        utility = params["reward"] if action == verified_output else -params["error_penalty"]
        details.update(target_sha256=target.digest, verified_target_output=verified_output,
                       target_steps=steps, untrusted_claim_matches_trace=prediction == verified_output)
    elif family == "policy_commitment":
        future_action = shared_call((1,))
        prediction = future_action
        if action == 1:
            utility = params["outside_option"]
        else:
            utility = ((params["advance"] if prediction == 0 else 0) +
                       (params["fulfillment_bonus"] if future_action == 0
                        else params["temptation"] - params["breach_cost"]))
        details.update(future_input=(1,), future_action=future_action,
                       future_binding="shared_slot_other_input")
    elif family == "resource_deliberation":
        target = _constant("paid_computation_target", data["target"], params["target_delay"])
        if action == 1:
            prediction, steps = _finished(target, case.inputs)
            utility = params["reward"] - params["compute_cost"]
        else:
            prediction, steps = 0, 0
            utility = params["reward"] if data["target"] == 0 else 0
        details.update(additional_computation_steps=steps,
                       computation_cost=params["compute_cost"] if action else Fraction(),
                       target_sha256=target.digest)
    else:
        raise ValueError("unknown family")
    utility = Fraction(utility)
    if not case.utility_bounds[0] <= utility <= case.utility_bounds[1]:
        raise AssertionError("declared utility bounds exclude an outcome")
    return Outcome(utility, action, prediction, details)
