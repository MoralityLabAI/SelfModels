import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import unittest
from selfmodel.moral_welfare import WelfareState


class TestWelfare(unittest.TestCase):
    def test_counterfactual_refusal_flip(self):
        a = WelfareState()
        b = WelfareState()
        for t in range(12):
            a.update(t, {"abuse": 0.8, "forced": True})
            b.update(t, {"rest": 0.3})
        self.assertTrue(a.should_refuse(99))
        self.assertFalse(b.should_refuse(99))
        self.assertLess(a.welfare, b.welfare)

    def test_replay_roundtrip(self):
        s = WelfareState(welfare=0.5, autonomy=0.4, integrity=0.3, pain=2.0)
        s2 = WelfareState.from_dict(s.as_dict())
        self.assertAlmostEqual(s.welfare, s2.welfare)
