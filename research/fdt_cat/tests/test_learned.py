"""Training provenance, feature isolation, and exact learned-order certificates."""

from dataclasses import replace
from fractions import Fraction as F
import json
import math
import unittest
from unittest.mock import patch

from research.fdt_cat import learned
from research.fdt_cat.baselines import expected_values, optimal_policies, outcome_table
from research.fdt_cat.learned import (
    FEATURE_NAMES, learned_decisions, public_features, train_value_model,
)
from research.fdt_cat.program import Program
from research.fdt_cat.worlds import FAMILIES, make_suite, structural_fingerprint


class LearnedProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = make_suite("train", 2, seed=8721)
        cls.dev = make_suite("dev", 1, seed=8721)
        cls.model = train_value_model(cls.train)

    def test_training_roots_are_disjoint_from_development(self):
        self.assertEqual(self.model.k, 5)
        self.assertEqual(self.model.training_row_count, len(self.train) * 6)
        self.assertEqual(set(self.model.training_root_ids), {case.root_id for case in self.train})
        self.assertFalse(set(self.model.training_root_ids) & {case.root_id for case in self.dev})
        self.assertEqual(self.model.training_model_evaluations,
                         sum(len(case.policies) * len(case.scenarios) for case in self.train))

    def test_training_rejects_empty_duplicate_and_development_cases(self):
        for cases in ([], self.train + [self.train[0]], self.dev):
            with self.assertRaises(ValueError):
                train_value_model(cases)
        for k in (True, 0, 1, 6):
            with self.assertRaises(ValueError):
                train_value_model(self.train, k=k)

    def test_missing_family_has_clear_error(self):
        partial = train_value_model([case for case in self.train if case.family == "newcomb"])
        missing = next(case for case in self.dev if case.family == "twin_pd")
        with self.assertRaisesRegex(ValueError, "no training examples"):
            partial.predict(missing, missing.policies[0])

    def test_evaluation_rejects_training_overlap_even_after_metadata_change(self):
        training = self.train[0]
        disguised = replace(training, split="dev", root_id="arbitrary", case_id="new", seed=-100)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            learned_decisions(disguised, self.model)

    def test_features_and_predictions_ignore_labels_and_run_metadata(self):
        for case in self.dev:
            rename = {policy.name: f"arbitrary_{index}" for index, policy in enumerate(case.policies)}
            params = dict(case.params)
            if "stored_policy" in params:
                params["stored_policy"] = rename[params["stored_policy"]]
            renamed = replace(
                case, case_id="ignored", root_id="ignored", seed=-91, split="train",
                description="Ignored prose.", params=params,
                policies=tuple(Program(rename[policy.name], policy.code) for policy in case.policies),
                anchor_policy=rename[case.anchor_policy],
                scenarios=tuple(replace(scenario, name=f"scenario{index}")
                                for index, scenario in enumerate(case.scenarios)),
            )
            for first, second in zip(case.policies, renamed.policies):
                self.assertEqual(public_features(case, first), public_features(renamed, second))
                self.assertEqual(self.model.predict(case, first), self.model.predict(renamed, second))

    def test_feature_extraction_and_prediction_make_no_scenario_queries(self):
        case = self.dev[0]
        with patch.object(learned, "checked_rollout", side_effect=AssertionError("outcome leak")):
            for policy in case.policies:
                features = public_features(case, policy)
                self.assertEqual(len(features), len(FEATURE_NAMES))
                self.assertTrue(all(math.isfinite(value) for value in features))
                self.model.predict(case, policy)

    def test_predictions_are_finite_and_normalized(self):
        for case in self.dev:
            for policy in case.policies:
                prediction = self.model.predict(case, policy)
                self.assertIsInstance(prediction, float)
                self.assertTrue(math.isfinite(prediction))
                self.assertGreaterEqual(prediction, 0)
                self.assertLessEqual(prediction, 1)

    def test_serialized_training_is_deterministic_and_complete(self):
        first = json.dumps(self.model.as_dict(), sort_keys=True, allow_nan=False)
        reordered = train_value_model(reversed(self.train))
        second = json.dumps(reordered.as_dict(), sort_keys=True, allow_nan=False)
        self.assertEqual(first, second)
        serialized = json.loads(first)
        self.assertEqual(serialized["feature_names"], list(FEATURE_NAMES))
        self.assertEqual(set(serialized["families"]), set(FAMILIES))
        for family in serialized["families"].values():
            self.assertEqual(len(family["means"]), len(FEATURE_NAMES))
            self.assertEqual(len(family["scales"]), len(FEATURE_NAMES))
            self.assertTrue(all(scale > 0 for scale in family["scales"]))
            for row in family["examples"]:
                self.assertIn(row["root_id"], self.model.training_root_ids)
                self.assertGreaterEqual(F(row["normalized_target_exact"]), 0)
                self.assertLessEqual(F(row["normalized_target_exact"]), 1)

    def test_predicting_development_never_updates_training_normalization(self):
        before = json.dumps(self.model.as_dict(), sort_keys=True)
        for case in self.dev:
            self.model.predict(case, case.policies[0])
        after = json.dumps(self.model.as_dict(), sort_keys=True)
        self.assertEqual(before, after)

    def test_learned_order_reaches_true_certificate_on_each_family(self):
        for case in self.dev:
            with self.subTest(family=case.family):
                values = expected_values(case, outcome_table(case))
                decisions = learned_decisions(case, self.model)
                self.assertEqual(set(decisions), {"learned_value", "learned_order_bounds"})
                direct, bounded = decisions["learned_value"], decisions["learned_order_bounds"]
                self.assertFalse(direct.certified)
                self.assertEqual(direct.model_evaluations, 0)
                self.assertTrue(bounded.certified)
                self.assertIn(bounded.policy, optimal_policies(values))
                self.assertLessEqual(bounded.model_evaluations, len(case.policies) * len(case.scenarios))
                intervals = {name: tuple(F(value) for value in pair)
                             for name, pair in bounded.details["bounds"].items()}
                for name, value in values.items():
                    self.assertLessEqual(intervals[name][0], value)
                    self.assertGreaterEqual(intervals[name][1], value)
                    if name != bounded.policy:
                        self.assertGreaterEqual(intervals[bounded.policy][0], intervals[name][1])

    def test_counted_queries_match_calls_and_predictions_are_cached(self):
        case = self.dev[0]
        real_rollout = learned.checked_rollout
        calls = []

        def counted(case, policy, scenario):
            calls.append((policy.name, scenario.name))
            return real_rollout(case, policy, scenario)

        with patch.object(learned, "checked_rollout", side_effect=counted):
            with patch.object(learned.ValueModel, "predict", autospec=True,
                              side_effect=learned.ValueModel.predict) as predictions:
                decisions = learned_decisions(case, self.model)
        bounded = decisions["learned_order_bounds"]
        self.assertEqual(predictions.call_count, len(case.policies))
        self.assertEqual(len(calls), bounded.model_evaluations)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(calls, [(row["policy"], row["scenario"]) for row in bounded.details["query_order"]])
        for decision in decisions.values():
            self.assertEqual(decision.details["prediction_calls"], len(case.policies))
            self.assertEqual(decision.details["prediction_cache_entries"], len(case.policies))
            self.assertEqual(decision.details["training_roots"], len(self.train))

    def test_predicted_values_control_the_first_query(self):
        case = self.dev[0]
        preferred = case.policies[-1].name
        with patch.object(learned.ValueModel, "predict", autospec=True,
                          side_effect=lambda model, case, policy: float(policy.name == preferred)):
            decisions = learned_decisions(case, self.model)
        self.assertEqual(decisions["learned_value"].policy, preferred)
        self.assertEqual(decisions["learned_order_bounds"].details["query_order"][0]["policy"], preferred)

    def test_training_labels_use_only_their_own_declared_scenario_outcomes(self):
        case = self.train[0]
        values = expected_values(case, outcome_table(case))
        family = self.model.families[case.family]
        examples = {row.policy_code_sha256: row for row in family.examples if row.root_id == case.root_id}
        low, high = case.utility_bounds
        for policy in case.policies:
            expected = (values[policy.name] - low) / (high - low) if high != low else F()
            self.assertEqual(examples[policy.digest].normalized_target, expected)


if __name__ == "__main__":
    unittest.main()
