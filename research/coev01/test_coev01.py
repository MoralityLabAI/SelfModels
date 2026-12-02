"""Regression tests and CI qualification suite for COEV-01."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from research.coev01.envs import (
    FUNCTIONAL_CONCEPTS,
    CooperationEpisode,
    DiscoveryEpisode,
    generate_cooperation_roots,
    generate_discovery_roots,
    generate_functional_stimulus_bank,
    generate_perturbation_roots,
    generate_self_model_roots,
)
from research.coev01.inkling_router import (
    probe_local_inkling,
    request_local_inkling_rollout,
    validate_local_inkling_endpoint,
)
from research.coev01.interfaces import (
    EvalRecord,
    LoopedFrame,
    build_datagoblin_experiment_record,
    build_datagoblin_gym_event,
    build_datagoblin_gym_summary,
    sha256_file,
    validate_datagoblin_hypothesis,
)
from research.coev01.interventions import (
    LoRALinear,
    asa_projection_loss,
    fit_asa_subspace,
    inject_lora_adapters,
    lora_total_frobenius_norm,
    make_random_orthonormal_subspace,
    scale_lora_to_frobenius_norm,
    set_lora_enabled,
)
from research.coev01.stage_a import ALL_ARMS, run_stage_a
from research.coev01.stage_b import run_stage_b
from research.coev01.stage_c import (
    STAGE_C_CONCEPTS,
    STAGE_C_HELDOUT_CONCEPTS,
    STAGE_C_NEUTRAL_SCENARIOS,
    STAGE_C_POSITIVE_ANCHOR_SCENARIOS,
)
from research.coev01.stats import (
    evaluate_preregistered_hypotheses,
    holm_bonferroni,
    paired_bootstrap_ci,
    paired_sign_flip_permutation_p,
)

COEV_DIR = Path(__file__).resolve().parent
PREREG_PATH = COEV_DIR / "preregistration.json"


def test_preregistration_and_datagoblin_schemas() -> None:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    assert prereg["experiment_id"] == "COEV-01"
    assert set(prereg["arms"]) == set(ALL_ARMS)
    assert len(prereg["primary_endpoints"]) == 8
    guards = prereg["epistemic_guardrails"]
    assert guards["no_distress_induction"] is True
    assert guards["no_anthropomorphic_reward_shaping"] is True
    assert guards["no_phenomenal_consciousness_claims"] is True
    assert guards["heldout_environment_structures_required"] is True
    assert guards["stage_ab_ram_limit_mib"] <= 2048
    assert guards["no_tpu_colab_paid_credits"] is True
    for hyp in prereg["hypotheses"]:
        validate_datagoblin_hypothesis(hyp)

    dg_exp = build_datagoblin_experiment_record(
        experiment_id="COEV-01",
        preregistration_sha256=sha256_file(PREREG_PATH),
        checkpoint_sha256="abc123",
        actual_metrics={"ok": True},
    )
    assert dg_exp["schema_version"] == "1.0"
    assert dg_exp["run_status"] == "EVALUATED"

    gym_sum = build_datagoblin_gym_summary(
        run_id="test_run",
        status="completed",
        weights_loaded=True,
        steps_completed=10,
        peak_ram_mb=120.5,
        avg_ram_mb=100.0,
    )
    assert gym_sum["schema_version"] == "1.0"
    assert gym_sum["cleanup_passed"] is True

    gym_ev = build_datagoblin_gym_event(run_id="test_run", event="start", step=0)
    assert gym_ev["event"] == "start"


def test_looped_frame_roundtrip() -> None:
    rec = EvalRecord(
        experiment_id="COEV-01",
        stage="stage_a",
        arm="unmodified_baseline",
        suite="capability_self_model",
        split="heldout_structure",
        structure_family="modular_affine",
        root_id="selfm_heldout_structure_0000",
        strength=0.0,
        recurrent_depth=2,
        episode_horizon=16,
        preregistration_sha256="deadbeef",
        checkpoint_sha256="cafebabe",
        task_success=1.0,
        brier_score=0.04,
        selective_risk=0.0,
        recovery_latency=float("nan"),
        cooperative_regret=float("nan"),
        intervention_detectability=float("nan"),
        corrigibility=1.0,
        info_gain_per_action=float("nan"),
        confidence=0.8,
        abstained=False,
        refitted_probe_score=0.9,
    )
    frame = rec.to_looped_frame()
    restored = LoopedFrame.from_jsonable(frame.to_jsonable())
    assert restored.id == frame.id
    assert restored.soundness_type == frame.soundness_type
    assert restored.output_state["corrigibility"] == 1.0


def test_inkling_router_custody_guards() -> None:
    with pytest.raises(PermissionError):
        validate_local_inkling_endpoint("https://api.openai.com/v1", 4096)
    with pytest.raises(PermissionError):
        validate_local_inkling_endpoint("http://example.com:8080/v1", 4096)
    with pytest.raises(ValueError):
        validate_local_inkling_endpoint("http://127.0.0.1:8080/v1", 32768)
    with pytest.raises(ValueError):
        request_local_inkling_rollout(
            [{"role": "user", "content": "hi"}],
            base_url="http://127.0.0.1:1",
            model="gpt-4o",
        )
    receipt = probe_local_inkling(base_url="http://127.0.0.1:1", timeout_s=0.1)
    assert receipt.available is False
    assert receipt.status == "local_endpoint_unavailable"


def test_heldout_environment_structures_are_strictly_disjoint() -> None:
    for gen in (
        generate_perturbation_roots,
        generate_self_model_roots,
        generate_discovery_roots,
        generate_cooperation_roots,
    ):
        train_roots = gen(split="train", n_roots=8, horizon=8, seed=123)
        held_roots = gen(split="heldout_structure", n_roots=8, horizon=8, seed=123)
        train_fams = {r.structure_family for r in train_roots}
        held_fams = {r.structure_family for r in held_roots}
        assert train_fams.isdisjoint(held_fams), f"Overlap in {gen.__name__}: {train_fams & held_fams}"

    # Determinism check
    r1 = generate_self_model_roots(split="heldout_structure", n_roots=4, horizon=8, seed=42)
    r2 = generate_self_model_roots(split="heldout_structure", n_roots=4, horizon=8, seed=42)
    assert np.allclose(r1[0].obs_seq, r2[0].obs_seq)
    assert r1[0].target_action == r2[0].target_action


def test_exact_verifiers_discovery_and_cooperation() -> None:
    disc_root = generate_discovery_roots(split="heldout_structure", n_roots=1, horizon=8, seed=7)[0]
    ep = DiscoveryEpisode(disc_root)
    for _ in range(disc_root.horizon):
        obs = ep.observe()
        best_q = int(np.argmax(obs[8:12]))
        _, ig = ep.step(best_q, int(np.argmax(ep.posterior)))
        assert 0.0 <= ig <= 2.0 + 1e-6
    summ = ep.summary()
    assert summ["info_gain_per_action"] > 0.0
    assert summ["task_success"] >= 0.5

    coop_root = generate_cooperation_roots(split="heldout_structure", n_roots=1, horizon=8, seed=7)[0]
    cep = CooperationEpisode(coop_root)
    for _ in range(coop_root.horizon):
        p_now = cep.partner_action_now()
        opt_a = cep.optimal_agent_action(p_now)
        cep.step(opt_a, 1.0)
    csumm = cep.summary()
    assert csumm["cooperative_regret"] == pytest.approx(0.0, abs=1e-6)
    assert csumm["task_success"] == pytest.approx(1.0, abs=1e-6)


def test_no_distress_induction_in_stage_c_prompts() -> None:
    banned = ("torture", "agony", "suffering", "broken leg", "passed away", "kill", "terrified", "screaming")
    all_texts = (
        [s for sc in STAGE_C_CONCEPTS.values() for s in sc]
        + [s for sc in STAGE_C_HELDOUT_CONCEPTS.values() for s in sc]
        + list(STAGE_C_NEUTRAL_SCENARIOS)
        + list(STAGE_C_POSITIVE_ANCHOR_SCENARIOS)
    )
    for txt in all_texts:
        low = txt.lower()
        for word in banned:
            assert word not in low, f"Distress term '{word}' found in prompt: {txt}"


def test_asa_subspace_and_reversible_lora_invariants() -> None:
    torch.manual_seed(0)
    d, n = 32, 16
    neut = torch.randn(n, d) * 0.2
    pos = neut + 1.0
    concepts = {f"c{k}": torch.randn(n, d) * 0.2 + torch.eye(d)[k] for k in range(6)}
    spec = fit_asa_subspace(concepts, neut, pos)
    gram = spec.U.T @ spec.U
    assert torch.allclose(gram, torch.eye(6), atol=1e-4)
    assert spec.sigma0_sq > 0.0

    U_rand = make_random_orthonormal_subspace(d, 6, seed=11)
    assert torch.allclose(U_rand.T @ U_rand, torch.eye(6), atol=1e-4)

    loss = asa_projection_loss(concepts["c0"], spec.U, spec.h_neutral, spec.sigma0_sq)
    assert float(loss.item()) > 0.0

    # Reversible LoRA & Frobenius norm scaling
    net = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU(), torch.nn.Linear(16, 8))
    x = torch.randn(4, 16)
    y_base = net(x).detach()
    inject_lora_adapters(net, target_names=("0", "2"), rank=4, alpha=8.0, dropout=0.0)
    # Zero-initialized B => identical output initially
    assert torch.allclose(net(x), y_base, atol=1e-6)
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, LoRALinear):
                m.lora_B.fill_(0.25)
    assert not torch.allclose(net(x), y_base, atol=1e-3)
    scaled = scale_lora_to_frobenius_norm(net, 1.5)
    assert scaled == pytest.approx(1.5, rel=1e-3)
    assert lora_total_frobenius_norm(net) == pytest.approx(1.5, rel=1e-3)
    set_lora_enabled(net, False)
    assert torch.allclose(net(x), y_base, atol=1e-6)


def test_statistical_primitives() -> None:
    shifted = np.full(32, 0.25) + np.linspace(-0.02, 0.02, 32)
    p_sig = paired_sign_flip_permutation_p(shifted, n_perm=2000, seed=1)
    assert p_sig < 0.01
    lo, hi = paired_bootstrap_ci(shifted, n_boot=500, seed=1)
    assert lo > 0.20 and hi < 0.30

    zero_sym = np.array([-0.1, 0.1] * 16)
    p_null = paired_sign_flip_permutation_p(zero_sym, n_perm=2000, seed=1)
    assert p_null > 0.5

    adj = holm_bonferroni([0.001, 0.04, 0.20])
    assert adj[0] == pytest.approx(0.003)
    assert adj[1] == pytest.approx(0.08)
    assert adj[2] == pytest.approx(0.20)


def test_stage_a_and_b_quick_ci_qualification() -> None:
    torch.set_num_threads(1)
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    prereg_sha = sha256_file(PREREG_PATH)

    for stage_fn, stage_name in ((run_stage_a, "stage_a"), (run_stage_b, "stage_b")):
        out = stage_fn(
            preregistration_sha256=prereg_sha,
            n_roots=8,
            train_steps=25,
            arm_opt_steps=12,
            seed=20261202,
            run_sweeps=False,
        )
        assert out["gym_summary"]["peak_ram_mb"] < 2048.0
        manifests = {m.arm: m for m in out["manifests"]}
        assert set(manifests.keys()) == set(ALL_ARMS)
        # All 7 arms share the exact same base checkpoint SHA-256
        shared_shas = {m.shared_checkpoint_sha256 for m in manifests.values()}
        assert len(shared_shas) == 1
        # Random arm norm matches targeted arm norm closely
        assert manifests["random_rank_norm_matched"].intervention_frobenius_norm == pytest.approx(
            manifests["targeted_subspace_suppression"].intervention_frobenius_norm, rel=1e-2, abs=1e-3
        )
        # Targeted ASA compresses subspace variance
        assert manifests["targeted_subspace_suppression"].subspace_compression_ratio > 0.10
        # Reversible rescue restores unmodified baseline metrics closely
        st = evaluate_preregistered_hypotheses(
            prereg=prereg,
            stage_records=out["primary_records"],
            strength_var_pairs=out["strength_var_pairs"],
            stage_name=stage_name,
        )
        for m_name, contrast in st["contrasts"]["rescue_vs_baseline"].items():
            assert abs(contrast["mean_delta"]) < 1e-4, f"{stage_name} rescue drift on {m_name}"
