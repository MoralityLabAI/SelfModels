import unittest
from dataclasses import replace
from fractions import Fraction as F

from research.fdt_cat.baselines import (
    bounded_choice, condition_on_action, coupled_context_differences,
    decisions, expected_values, optimal_policies, outcome_table, robust_certificates,
)
from research.fdt_cat.worlds import FAMILIES, make_case, make_suite


class BaselineTests(unittest.TestCase):
    def test_adaptive_choice_has_a_valid_bound_certificate(self):
        for case in make_suite("dev", 2):
            with self.subTest(family=case.family, case=case.case_id):
                values = expected_values(case, outcome_table(case))
                decision = bounded_choice(case, None)
                self.assertTrue(decision.certified)
                self.assertIn(decision.policy, optimal_policies(values))
                intervals = {name: tuple(F(x) for x in bounds) for name, bounds in decision.details["bounds"].items()}
                for name, value in values.items():
                    self.assertLessEqual(intervals[name][0], value)
                    self.assertGreaterEqual(intervals[name][1], value)
                    if name != decision.policy:
                        self.assertGreaterEqual(intervals[decision.policy][0], intervals[name][1])

    def test_budget_is_respected_at_zero_and_small_values(self):
        case = make_case("newcomb", 2)
        for budget in (0, 1, 4):
            result = bounded_choice(case, budget)
            self.assertLessEqual(result.model_evaluations, budget)
        self.assertFalse(bounded_choice(case, 0).certified)

    def test_conditioning_on_an_unsupported_action_is_undefined(self):
        case = make_case("newcomb", 1)
        table = outcome_table(case)
        only_zero = {"const0": table["const0"]}
        self.assertIsNone(condition_on_action(case, only_zero, 1))
        self.assertIsNotNone(condition_on_action(case, only_zero, 0))

    def test_interval_overlap_can_coexist_with_pairwise_dominance(self):
        certificates = robust_certificates({"a": (F(1), F(101)), "b": (F(0), F(100))})
        self.assertEqual(certificates["interval"], [])
        self.assertEqual(certificates["pairwise"], ["a"])

    def test_empty_robust_model_set_is_rejected(self):
        for matrix in ({}, {"a": ()}, {"a": (F(1),), "b": (F(1), F(2))}):
            with self.assertRaises(ValueError):
                robust_certificates(matrix)

    def test_local_and_shared_nodes_differ_under_declared_twin_binding(self):
        case = make_case("twin_pd", 4)
        ds = decisions(case)
        self.assertEqual(ds["local_do_ablation"].policy, "const1")
        self.assertEqual(ds["shared_do_ablation"].policy, "const0")

    def test_source_quotient_breaks_in_source_inspector(self):
        case = make_case("source_inspection", 4)
        pairs = coupled_context_differences(case, outcome_table(case))
        self.assertTrue(any(p["policies"] == ["const0", "padded0"] for p in pairs))
        pure = make_case("compiler_equivalence", 4)
        self.assertEqual(coupled_context_differences(pure, outcome_table(pure)), [])

    def test_every_algorithm_returns_an_admissible_policy(self):
        for family in FAMILIES:
            case = make_case(family, 13)
            names = {p.name for p in case.policies}
            self.assertTrue(all(d.policy in names for d in decisions(case).values()))


if __name__ == "__main__":
    unittest.main()
