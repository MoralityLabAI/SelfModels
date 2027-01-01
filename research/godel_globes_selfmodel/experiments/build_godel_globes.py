#!/usr/bin/env python3
"""Build the Godel globes SelfModel concept: train small HRM (RLT + Caterpillar Coda),
SAE mechinterp, multiverse fork demo, pi-phase globes. CPU torch, benign storyworld cases."""
import json, math, random, sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "research/prime_agent_self_model/src"))

from godel_globes.small_hrm import SmallHRM
from godel_globes.sae import train_sae, feature_report
from godel_globes.storyworld_multiverse import StoryworldMultiverse, world_vector, harmonic_resonance
from godel_globes.godel_globes import GodelGlobe
from godel_globes.pi_transforms import integer_phase, phase_norm_bound, exact_dft_support

CASES = Path("C:/Users/patri/src/moralitylab/FurlingExperiments/data/seed/storyworld_rehabilitation_cases.jsonl")
OUT = ROOT / "receipts"
OUT.mkdir(parents=True, exist_ok=True)

rows = [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()]
types = sorted({n["node_type"] for r in rows[:24] for n in r.get("nodes", [])})
vocab = {t: i for i, t in enumerate(types)}
seqs = []
for r in rows[:24]:
    ids = [vocab[n["node_type"]] for n in r.get("nodes", []) if n.get("node_type") in vocab]
    if len(ids) >= 3:
        seqs.append(ids)
random.seed(7)
torch.manual_seed(7)

model = SmallHRM(vocab=len(vocab), d_model=16, d_hidden=32, n_coda_segments=2)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
losses = []
activations = []
for step in range(120):
    s = random.choice(seqs)
    x = torch.tensor(s[:-1]).unsqueeze(1)
    y = torch.tensor([s[1]])
    logits = model(x, K=4, mode="rlt")
    loss = nn.functional.cross_entropy(logits, y)
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(float(loss))
    activations.append(model.hrm.weight_ih.detach().flatten()[:32].clone())
print("train losses first/last:", round(losses[0], 3), round(losses[-1], 3))

acts = torch.stack([a.float() for a in activations])
sae = train_sae(acts, steps=200)
labels = torch.tensor([float(s[1] % 3) for s in [random.choice(seqs) for _ in range(acts.size(0))]])
rep = feature_report(sae, acts, labels)

# multiverse fork demo
mv = StoryworldMultiverse(rows[:8])
anchor = rows[0]["public_task"] if rows[0].get("public_task") else "storyworld anchor"
fork = mv.fork(rows[0]["case_id"], anchor, [("adaptive", "adaptive continuation text"), ("fixed", "fixed continuation text"), ("yoked", "yoked continuation text")])
globe = GodelGlobe.mint(0.0, [0.1, 0.2, 0.3], integer_phase(7))
receipt = {
    "cases": len(rows[:24]), "vocab": types[:6], "train_loss_first": round(losses[0], 3),
    "train_loss_last": round(losses[-1], 3), "sae_top_features": rep["top_features"],
    "sae_label_corr": rep["label_corr"], "fork": fork, "globe": globe.tuple5(),
    "globe_digest": globe.digest(), "phase_bound_dropped": str(phase_norm_bound([3, 5])),
    "dft_support": exact_dft_support(),
}
(OUT / "godel_globes_receipt.json").write_text(json.dumps(receipt, indent=1, default=str))
print(json.dumps({"loss": receipt["train_loss_last"], "globe": receipt["globe"]}, indent=0)[:200])
