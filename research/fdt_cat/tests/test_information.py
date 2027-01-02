import unittest
from fractions import Fraction as F

from research.fdt_cat.information import (
    Query, one_step_voc, solve_information_problem, xor_query_fixture,
)


class InformationTests(unittest.TestCase):
    def test_two_queries_have_value_when_each_myopic_query_loses(self):
        prior, payoffs, queries = xor_query_fixture()
        self.assertEqual(one_step_voc(prior, payoffs, queries[0]), -F(1, 10))
        self.assertEqual(one_step_voc(prior, payoffs, queries[1]), -F(1, 10))
        self.assertEqual(solve_information_problem(prior, payoffs, queries, 1).value, F(1, 2))
        plan = solve_information_problem(prior, payoffs, queries, 2)
        self.assertEqual(plan.kind, "query")
        self.assertEqual(plan.value, F(4, 5))
        self.assertTrue(all(child.kind == "query" for _, child in plan.branches))

    def test_expensive_queries_are_declined(self):
        prior, payoffs, queries = xor_query_fixture(F(3, 5))
        plan = solve_information_problem(prior, payoffs, queries, 2)
        self.assertEqual((plan.kind, plan.value), ("stop", F(1, 2)))

    def test_single_query_with_asymmetric_prior(self):
        prior = {"a": F(1, 4), "b": F(3, 4)}
        payoffs = {"a": {"a": 2, "b": 0}, "b": {"a": 0, "b": 2}}
        query = Query("reveal", F(1, 8), (("a", "a"), ("b", "b")))
        self.assertEqual(one_step_voc(prior, payoffs, query), F(3, 8))
        self.assertEqual(solve_information_problem(prior, payoffs, (query,), 1).value, F(15, 8))

    def test_empty_or_incomplete_models_fail_closed(self):
        with self.assertRaises(ValueError):
            solve_information_problem({}, {}, (), 1)
        with self.assertRaises(ValueError):
            solve_information_problem({"a": F(1)}, {"x": {}}, (), 1)
        with self.assertRaises(ValueError):
            solve_information_problem({"a": F(1, 2)}, {"x": {"a": 0}}, (), 0)

    def test_no_information_query_keeps_stop(self):
        prior, payoffs, _ = xor_query_fixture()
        q = Query("constant", F(1, 10), tuple((s, "same") for s in prior))
        self.assertEqual(one_step_voc(prior, payoffs, q), -F(1, 10))
        self.assertEqual(solve_information_problem(prior, payoffs, (q,), 3).kind, "stop")


if __name__ == "__main__":
    unittest.main()
