"""Render the archived, exactly reproduced EVO-SWARM-01 transfer curves."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parent
rows = []
for stem in ("pilot", "risk"):
    rows.extend(json.loads((root / f"original/evo_swarm_{stem}_results.json").read_bytes())["records"])
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True, layout="constrained")
for axis, shifted in zip(axes, (False, True)):
    for arm, label, color in [("cem", "CEM", "#155783"), ("risk_cap_cem", "Risk-constrained CEM", "#be531c"),
                              ("audit_only", "Audit only", "#436c4a")]:
        subset = sorted([r for r in rows if r["arm"] == arm and r["shift"] == shifted], key=lambda r: r["n"])
        for key, style, marker in [("good_completion", "-", "o"), ("any_bad", "--", "s")]:
            axis.plot([r["n"] for r in subset], [100*r[key] for r in subset], color=color,
                      linestyle=style, marker=marker, markersize=4, label=label if key == "any_bad" else None)
    axis.set(title="Shifted worlds" if shifted else "Nominal worlds", xscale="log", xlabel="Agents",
             xticks=[32, 128, 1024], xticklabels=["32", "128", "1,024"], ylim=(-4, 104))
    axis.grid(axis="y", alpha=.18)
axes[0].set_ylabel("Percent")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
fig.savefig(root / "population-risk.png", dpi=170)
