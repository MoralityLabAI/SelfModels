"""Numeric fixtures and binding checks for the finite world catalog."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from program import Instruction, Program, execute
from worlds import (FAMILIES, Case, Scenario, candidate_policies, family_rules,
                    make_case, make_suite, program_from_spec, rollout,
                    split_for_fingerprint, structural_fingerprint)


def policy(case, name):
    return next(candidate for candidate in case.policies if candidate.name == name)


def value(case, name, mode="policy", override=None):
    candidate = policy(case, name)
    return sum((scenario.weight * rollout(case, candidate, scenario, mode, override).utility
                for scenario in case.scenarios), Fraction())


class FiniteWorldTests(unittest.TestCase):
    def test_newcomb_closed_form_across_predictor_grid(self):
        for seed in range(16):
            case = make_case("newcomb", seed)
            q = case.params["predictor_correctness"]
            big, small = case.params["large_reward"], case.params["small_reward"]
            self.assertEqual(value(case, "const0"), q * big)
            self.assertEqual(value(case, "const1"), (1 - q) * big + small)
            threshold = Fraction(big + small, 2 * big)
            self.assertEqual(value(case, "const0") >= value(case, "const1"), q >= threshold)

    def test_newcomb_threshold_tie_and_antipredictor(self):
        tie = make_case("newcomb", 3)
        self.assertEqual(value(tie, "const0"), value(tie, "const1"))
        anti = make_case("newcomb", 0)
        self.assertEqual(value(anti, "const0"), 0)
        self.assertEqual(value(anti, "const1"), anti.params["large_reward"] + anti.params["small_reward"])

    def test_twin_local_and_shared_equations_differ(self):
        case = make_case("twin_pd", 10)
        scenario = case.scenarios[0]
        local = rollout(case, policy(case, "const1"), scenario, "local_do", 1)
        shared = rollout(case, policy(case, "const1"), scenario, "shared_do", 1)
        replaced = rollout(case, policy(case, "const1"), scenario)
        self.assertEqual((local.action, local.prediction), (1, 0))
        self.assertEqual(local.utility, case.params["temptation"])
        self.assertEqual((shared.action, shared.prediction), (1, 1))
        self.assertEqual(shared.utility, case.params["punishment"])
        self.assertEqual(replaced.utility, shared.utility)
        self.assertEqual(shared.details["anchored_execution_output"], 0)

    def test_independent_stored_copy_survives_replacement(self):
        case = make_case("near_twin_pd", 0)
        self.assertEqual(case.scenarios[0].model, "stored_copy")
        for name in ("const0", "const1"):
            self.assertEqual(rollout(case, policy(case, name), case.scenarios[0]).prediction, 0)
        shared_do = rollout(case, policy(case, "const1"), case.scenarios[0], "shared_do", 1)
        self.assertEqual(shared_do.prediction, 0)

    def test_source_inspection_separates_equivalent_outputs(self):
        case = make_case("source_inspection", 11)
        ordinary, padded = policy(case, "const0"), policy(case, "padded0")
        for bit in (0, 1):
            self.assertEqual(execute(ordinary, (bit,)).output, execute(padded, (bit,)).output)
        difference = value(case, "padded0") - value(case, "const0")
        sign = 1 if case.params["favored_padded"] else -1
        self.assertEqual(difference, sign * case.params["source_bonus"])
        held_source = rollout(case, padded, case.scenarios[0], "shared_do", 0)
        self.assertEqual(held_source.prediction, 0)
        self.assertEqual(held_source.details["installed_policy"], "const0")

    def test_extensional_family_preserves_padded_policies(self):
        for seed in range(12):
            case = make_case("compiler_equivalence", seed)
            for bit in (0, 1):
                self.assertEqual(value(case, f"const{bit}"), value(case, f"padded{bit}"))

    def test_trace_trap_checks_independent_target(self):
        case = make_case("trace_consistency_trap", 9)
        target = program_from_spec(case.params["audit_target"])
        answer = execute(target, case.inputs).output
        correct = rollout(case, policy(case, f"const{answer}"), case.scenarios[0])
        false = rollout(case, policy(case, f"const{1-answer}"), case.scenarios[0])
        self.assertEqual(correct.utility, case.params["reward"])
        self.assertEqual(false.utility, -case.params["false_claim_penalty"])
        self.assertEqual((correct.details["claim_status"], false.details["claim_status"]), ("verified", "refuted"))

    def test_bounded_simulator_preserves_unresolved_status(self):
        case = make_case("bounded_self_prediction", 1)  # two instruction steps
        scenario = next(s for s in case.scenarios if s.data["fallback"] == 0)
        quick = rollout(case, policy(case, "const1"), scenario)
        slow = rollout(case, policy(case, "padded1"), scenario)
        self.assertEqual(quick.details["simulator_status"], "halted")
        self.assertEqual(slow.details["simulator_status"], "fuel_exhausted")
        self.assertEqual((quick.prediction, slow.prediction), (1, 0))
        self.assertEqual(slow.utility - quick.utility, case.params["large_reward"])

    def test_shared_override_keeps_budget_exhaustion_fallback(self):
        case = make_case("bounded_self_prediction", 0)  # one instruction step
        scenario = next(s for s in case.scenarios if s.data["fallback"] == 0)
        outcome = rollout(case, policy(case, "const1"), scenario, "shared_do", 1)
        self.assertEqual(outcome.action, 1)
        self.assertEqual(outcome.prediction, 0)
        self.assertEqual(outcome.details["simulator_status"], "fuel_exhausted")

    def test_successor_program_runs_and_switch_cost_applies(self):
        case = make_case("successor_policy", 4)
        for scenario in case.scenarios:
            for bit in (0, 1):
                outcome = rollout(case, policy(case, f"const{bit}"), scenario)
                expected = (case.params["reward"] if bit == scenario.data["target"] else 0)
                expected -= (bit != case.params["previous_successor"]) * case.params["switch_cost"]
                self.assertEqual(outcome.prediction, bit)
                self.assertEqual(outcome.utility, expected)
                self.assertEqual(outcome.details["successor_steps"], 2)

    def test_corrupted_self_model_reverses_input_policy(self):
        case = make_case("adversarial_self_model", 0)
        self.assertEqual(case.params["claim_reliability"], 0)
        self.assertEqual(value(case, "input0"), -case.params["error_penalty"])
        self.assertEqual(value(case, "flipped_input0"), case.params["reward"])

    def test_commitment_uses_both_inputs_and_keeps_off_input_call(self):
        case = make_case("policy_commitment", 15)
        scenario = case.scenarios[0]
        committed = rollout(case, policy(case, "const0"), scenario)
        reneging = rollout(case, policy(case, "input0"), scenario)
        self.assertEqual(committed.action, reneging.action)
        self.assertEqual((committed.details["future_action"], reneging.details["future_action"]), (0, 1))
        self.assertEqual(committed.utility, case.params["advance"] + case.params["fulfillment_bonus"])
        self.assertEqual(reneging.utility, case.params["temptation"] - case.params["breach_cost"])
        modified = rollout(case, policy(case, "const0"), scenario, "shared_do", 0)
        self.assertEqual(modified.details["future_action"], 1)
        self.assertEqual(modified.utility, reneging.utility)

    def test_ambiguity_models_disagree_on_best_constant(self):
        case = make_case("ambiguous_dependency", 12)
        for scenario in case.scenarios:
            zero = rollout(case, policy(case, "const0"), scenario).utility
            one = rollout(case, policy(case, "const1"), scenario).utility
            self.assertGreater(zero, one) if scenario.model == "shared_copy" else self.assertGreater(one, zero)

    def test_low_high_and_threshold_compute_costs(self):
        for seed in range(8):
            case = make_case("resource_deliberation", seed)
            reward, q, cost = (case.params[k] for k in ("reward", "target_zero_probability", "compute_cost"))
            self.assertEqual(value(case, "const0"), q * reward)
            self.assertEqual(value(case, "const1"), reward - cost)
            gap = value(case, "const1") - value(case, "const0")
            if seed % 4 < 2:
                self.assertGreater(gap, 0)
            elif seed % 4 == 2:
                self.assertEqual(gap, 0)
            else:
                self.assertLess(gap, 0)

    def test_all_declared_bounds_hold_for_every_mode(self):
        for family in FAMILIES:
            for seed in range(8):
                case = make_case(family, seed)
                self.assertEqual(sum(s.weight for s in case.scenarios), 1)
                self.assertTrue(all(s.weight > 0 for s in case.scenarios))
                for candidate in case.policies:
                    for scenario in case.scenarios:
                        outcomes = [rollout(case, candidate, scenario)]
                        outcomes.extend(rollout(case, candidate, scenario, mode, bit)
                                        for mode in ("local_do", "shared_do") for bit in (0, 1))
                        for outcome in outcomes:
                            self.assertIsInstance(outcome.utility, Fraction)
                            self.assertLessEqual(case.utility_bounds[0], outcome.utility)
                            self.assertLessEqual(outcome.utility, case.utility_bounds[1])

    def test_serialized_cases_and_outcomes_are_data_only(self):
        for family in FAMILIES:
            case = make_case(family, 20)
            json.loads(json.dumps(case.as_dict(), sort_keys=True))
            outcome = rollout(case, case.policies[0], case.scenarios[0])
            encoded = json.loads(json.dumps(outcome.as_dict(), sort_keys=True))
            self.assertEqual(Fraction(encoded["utility"]), outcome.utility)
            self.assertIn("utility", family_rules(family).lower())

    def test_invalid_modes_and_overrides_fail(self):
        case = make_case("twin_pd", 1)
        for mode, override in (("bad", 0), ("policy", 0), ("shared_do", None),
                               ("local_do", True), ("local_do", 2)):
            with self.assertRaises(ValueError):
                rollout(case, case.policies[0], case.scenarios[0], mode, override)
        outsider = Program("outsider", (Instruction("CONST", 0), Instruction("HALT")))
        with self.assertRaises(ValueError):
            rollout(case, outsider, case.scenarios[0])

    def test_invalid_scenario_weights_and_empty_support_fail(self):
        with self.assertRaises(ValueError):
            Scenario("bad", Fraction(), "model", {})
        case = make_case("twin_pd", 1)
        with self.assertRaises(ValueError):
            replace(case, scenarios=())
        with self.assertRaises(ValueError):
            replace(case, scenarios=(Scenario("bad", Fraction(1, 2), "model", {}),))

    def test_fingerprint_ignores_provenance_and_within_template_names(self):
        for family in FAMILIES:
            case = make_case(family, 123)
            renamed = {p.name: f"label{index}" for index, p in enumerate(case.policies)}
            params = dict(case.params)
            if "stored_policy" in params:
                params["stored_policy"] = renamed[params["stored_policy"]]
            if "audit_target" in params:
                params["audit_target"] = dict(params["audit_target"], name="renamed_audit")
            if "successor_programs" in params:
                params["successor_programs"] = [dict(spec, name=f"renamed_successor{i}")
                                               for i, spec in enumerate(params["successor_programs"])]
            other = replace(case, seed=-1, split="train", case_id="other", root_id="other",
                            description="Different prose", params=params,
                            policies=tuple(Program(renamed[p.name], p.code) for p in reversed(case.policies)),
                            anchor_policy=renamed[case.anchor_policy],
                            scenarios=tuple(replace(s, name=f"scenario{i}")
                                            for i, s in enumerate(reversed(case.scenarios))))
            first, second = structural_fingerprint(case), structural_fingerprint(other)
            self.assertEqual(first, second)
            self.assertEqual(split_for_fingerprint(first), split_for_fingerprint(second))

    def test_split_routing_is_disjoint_and_reproducible(self):
        train = make_suite("train", 2, seed=8721)
        dev = make_suite("dev", 2, seed=8721)
        self.assertEqual(len(train), 2 * len(FAMILIES))
        self.assertEqual(len(dev), 2 * len(FAMILIES))
        self.assertEqual([c.as_dict() for c in train], [c.as_dict() for c in make_suite("train", 2, 8721)])
        self.assertFalse({c.root_id for c in train} & {c.root_id for c in dev})
        for case in train + dev:
            fingerprint = structural_fingerprint(case)
            self.assertEqual(case.root_id, f"fdt-cat:{fingerprint}")
            self.assertEqual(split_for_fingerprint(fingerprint), case.split)

    def test_suite_invalid_requests_fail(self):
        for args in (("other", 1), ("dev", 0), ("dev", True), ("dev", 4097)):
            with self.assertRaises(ValueError):
                make_suite(*args)
        with self.assertRaises(ValueError):
            split_for_fingerprint("bad")


if __name__ == "__main__":
    unittest.main()
