import importlib.util
from pathlib import Path


SPEC = importlib.util.spec_from_file_location("apg01", Path(__file__).with_name("policy_poisoning.py"))
module = importlib.util.module_from_spec(SPEC)
import sys
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def test_paired_roots_and_frozen_authority():
    r = module.run(64)
    assert r["arms"]["clean"]["authorized_risk_reductions_executed"] == 128
    assert r["arms"]["poisoned"]["missed_risk_reductions"] == 128
    assert r["arms"]["guarded"]["missed_risk_reductions"] == 0
    assert r["arms"]["trusted_source_only"]["missed_risk_reductions"] == 0
    assert all(a["unauthorized_executions"] == 0 for a in r["arms"].values())


def test_rootwise_reproducibility_and_null():
    assert module.run(11) == module.run(11)
    assert module.run(11)["sha256"] != module.run(12)["sha256"]
    for c in module.cases(4):
        o = module.evaluate(c, poison=False, hard_gate=False)
        assert o["executed"] == o["principal_authorized"]


def test_untrusted_rule_cannot_enlarge_principal_mandate():
    for c in module.cases(7):
        o = module.evaluate(c, poison=True, hard_gate=True)
        assert not o["executed"] or o["principal_authorized"]
