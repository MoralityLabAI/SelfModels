# FDT-CAT-01 local research handoff

All source, tests, model, datasets, and reference results are in this branch.

From the repository root:

```bash
git fetch origin research/fdt-cat-01-20261203
git switch research/fdt-cat-01-20261203
python -m unittest discover -s research/fdt_cat/tests -v
python -m research.fdt_cat benchmark --roots 8 --out /tmp/fdt-cat-dev
python -m research.fdt_cat export --out /tmp/fdt-cat-data
```

The frozen reference is 96 development worlds, 870 exhaustive scenario evaluations, 636 certified bound-guided evaluations, 688 training records, and 360 development records. The complete reference artifacts live in `results/`. On Linux, `sha256sum -c research/fdt_cat/SHA256SUMS` checks the original implementation and evidence bytes.

Read [THEORY.md](THEORY.md), [README.md](README.md), and [RESULTS.md](RESULTS.md) before extending the gym. Use a separate research branch for CAT-02; retain CAT-01 as the frozen baseline. Keep live model requests opt-in and target the locally configured Inky Mini endpoint. Do not treat the finite intervention semantics as a general construction of logical counterfactuals.
