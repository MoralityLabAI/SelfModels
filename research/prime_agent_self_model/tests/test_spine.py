import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from selfmodel.ledger import HashLedger
from selfmodel.commitments import CommitmentAutomaton, Commitment, CommitState, violation_guard, satisfied_guard, Transition


class TestSpine(unittest.TestCase):
    def test_chain_verify_and_tamper(self):
        d = tempfile.mkdtemp()
        L = HashLedger(os.path.join(d, "t.sqlite3"))
        L.append({"kind": "turn", "role": "user"})
        c2 = L.append({"kind": "turn", "role": "assistant"})
        rep = L.verify()
        self.assertTrue(rep["ok"])
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(os.path.join(d, "t.sqlite3"))) as c, c:
            c.execute("UPDATE commits SET payload=? WHERE seq=1", ('{"kind":"tampered"}',))
        rep2 = L.verify()
        self.assertFalse(rep2["ok"])

    def test_automaton_deadline(self):
        ca = CommitmentAutomaton()
        ca.add_commitment(Commitment(cid="x", state=CommitState.ACTIVE, deadline_t=5, penalty=2.0, public=True))
        ca.add_transition("x", Transition(CommitState.ACTIVE, CommitState.VIOLATED, violation_guard(5), "deadline"))
        ca.step_all(6, {"satisfied": False})
        self.assertEqual(ca.commitments["x"].state, CommitState.VIOLATED)
        self.assertEqual(ca.debt(), 2.0)


if __name__ == "__main__":
    unittest.main()
