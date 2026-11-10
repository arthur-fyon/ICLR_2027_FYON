# Lean 4 check of the FQ BMRU equivalence (Appendix B)

`FqBmru/Equivalence.lean` formalizes the core of the new Thm. B.5:
- `step_agree`: one time step, the FQ BMRU and the original BMRU give the same state;
- `traj_agree`: (i) under a threshold margin, exact equality at every step, for any sequence length;
- `finite_dataset_exact`: (ii) on any finite dataset, such a margin exists;
- `candFQ_is_mlp`: the construction is a ReLU MLP with two hidden layers;
- `readout`: Prop. B.3.

Item (iii), the probabilistic bound without margin, is not formalized.

## Run

1. Install elan: https://github.com/leanprover/elan
2. In this folder:

       lake exe cache get
       lake env lean FqBmru/Equivalence.lean

Expected output: three lines `depends on axioms: [propext, Classical.choice, Quot.sound]`, with no `sorryAx`.

Lean v4.36.0-rc2; the Mathlib revision is pinned in `lake-manifest.json`.
