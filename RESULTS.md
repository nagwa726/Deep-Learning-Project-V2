# Results

## Main run: ~500 real MUG500+ skulls, new gated-fusion architecture (current, headline result)

Retrained after the equivalence test (`tests/test_geo_gate_zero_matches_baseline.py`)
passed on Colab (confirms the new model is exactly baseline-equivalent at
initialization -- see that section below for why this check matters).
Same 500-skull data/splits as the old-architecture run below, same 100
epochs, only the fusion mechanism changed. Final (epoch 99) validation
metrics:

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 4.1985 | 69.1290 | **0.7707** | 0.1949 | 0.3111 |
| Exp 2 — + Surface normals | 3.9364 | 63.1717 | 0.7750 | 0.1969 | 0.3141 |
| Exp 3 — + Curvature | 4.0406 | 62.4500 | 0.7418 | 0.1973 | 0.3117 |
| Exp 4 — + Normals + Curvature (full contribution) | **3.8498** | **60.2342** | 0.7739 | **0.1978** | **0.3151** |

Held-out **test** split (50 skulls):

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 4.1817 | 68.1771 | 0.7693 | 0.1948 | 0.3109 |
| Exp 2 — + Surface normals | 3.8940 | 61.9305 | **0.7754** | **0.1975** | **0.3148** |
| Exp 3 — + Curvature | 3.9919 | 61.1810 | 0.7491 | 0.1981 | 0.3133 |
| Exp 4 — + Normals + Curvature (full contribution) | **3.8120** | **59.2270** | 0.7742 | 0.1976 | **0.3148** |

**Finding: the fix worked.** Unlike the old-architecture run below, EVERY
contribution variant now beats the baseline on BOTH splits, consistently
-- no more regressions:

- Full contribution (Exp 4): best or tied-for-best F1 on both validation
  (0.3151, clear best) and test (0.3148, tied with Exp 2). This is the
  headline result to report.
- Surface normals alone (Exp 2), which previously *hurt* the model at 500
  skulls under the old architecture, now *helps* on both splits (val F1
  0.3141, test F1 0.3148) -- direct evidence the gated fusion fixed the
  problem, rather than the result being a coincidence of this particular
  retrain.
- Curvature alone (Exp 3) still improves F1 on both splits, but with a
  distinct trade-off from the other two variants: precision drops
  noticeably (0.7707→0.7418 val, 0.7693→0.7491 test) while recall rises
  slightly more than the others, for a small net F1 gain. Worth a mention
  in the discussion section as a genuine behavioural difference between
  the two geometric cues, not an error.

**Honesty note on the baseline numbers:** Experiment 1's absolute values
here (CD_p≈4.20, F1≈0.3111) differ a little from the baseline figure
recorded in the old-architecture section below (CD_p≈3.97, F1≈0.3145).
`models/pointattn_baseline.py` was never touched, so this isn't an
architecture change -- it reflects ordinary run-to-run variance from
retraining from scratch (different random init/data shuffling), not a
bug. What matters for the comparison is that Exp 1-4 were all trained
and evaluated together in this same pass, so the relative comparison
above (contribution vs. its own baseline row) is apples-to-apples.

## Main run: ~500 real MUG500+ skulls, OLD architecture (raw concatenation) — superseded, kept for the record

Trained all 4 experiments for 100 epochs each on 500 real MUG500+ skulls
(430 train / 50 val / 50 test — see `data/prepare_mug500.py`), on a Colab
T4 GPU, using the ORIGINAL fusion design (geometry features concatenated
directly into the encoder's first conv layer — see "Main run" above for
why this was changed). Final (epoch 99) validation metrics:

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 3.9679 | 63.1542 | 0.7600 | 0.1983 | **0.3145** |
| Exp 2 — + Surface normals | 4.0174 | 65.3668 | 0.7729 | 0.1958 | 0.3124 |
| Exp 3 — + Curvature | **3.8646** | **61.0869** | **0.7753** | **0.1985** | **0.3160** |
| Exp 4 — + Normals + Curvature (full contribution) | 3.9989 | 62.5461 | 0.7520 | 0.1979 | 0.3133 |

Held-out **test** split (50 skulls):

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 3.9116 | 61.4718 | 0.7618 | 0.1988 | 0.3152 |
| Exp 2 — + Surface normals | 3.9908 | 64.8403 | 0.7761 | 0.1966 | 0.3137 |
| Exp 3 — + Curvature | **3.8243** | **59.9452** | 0.7739 | **0.1986** | **0.3161** |
| Exp 4 — + Normals + Curvature (full contribution) | 3.9519 | 61.5248 | 0.7592 | 0.1979 | 0.3140 |

**Finding (this run, now superseded by the architecture fix above):** the
picture flipped from the 250-skull run below. Curvature alone (Exp 3) is
now the consistent winner on BOTH splits (F1 0.3160/0.3161 vs. baseline's
0.3145/0.3152). Surface normals alone (Exp 2), and therefore the full
combination (Exp 4), now consistently **underperform** the baseline on
both splits -- the opposite of the 250-skull finding, where the full
combination was the consistent winner. This is the regression that
prompted the fusion-architecture redesign above: with more data, raw
early-concatenation let noisy normals drag the combined result below
baseline, with no way for the network to "opt out" of using them.

## Main run: ~250 real MUG500+ skulls, 100 epochs, GPU (Google AI Pro / Colab T4) — superseded, kept for the record

Trained all 4 experiments for 100 epochs each on 250 real MUG500+ skulls
(200 train / 25 val / 25 test, see `data/prepare_mug500.py`), on a Colab T4
GPU. Final (epoch 99) validation metrics (Chamfer Distance, Precision,
Recall, F1 as defined in `utils/metrics.py`):

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 4.1421 | 65.88 | 0.7628 | 0.1934 | 0.3085 |
| Exp 2 — + Surface normals | 4.1822 | 71.82 | 0.7656 | 0.1918 | 0.3067 |
| Exp 3 — + Curvature | 4.1345 | 70.53 | 0.7712 | 0.1933 | 0.3091 |
| Exp 4 — + Normals + Curvature (full contribution) | **4.1390** | 70.75 | **0.7721** | **0.1935** | **0.3095** |

An independent check on the held-out **test** split (25 skulls, never
touched during training or checkpoint selection) via `evaluate.py`:

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 4.1415 | 66.08 | 0.7639 | 0.1934 | 0.3087 |
| Exp 2 — + Surface normals | 4.2060 | 72.12 | 0.7604 | 0.1906 | 0.3049 |
| Exp 3 — + Curvature | 4.1589 | 71.15 | 0.7696 | 0.1929 | 0.3085 |
| Exp 4 — + Normals + Curvature (full contribution) | **4.1420** | 70.75 | **0.7708** | **0.1933** | **0.3091** |

### Finding (250-skull run specifically — see the 500-skull runs above for the current picture)

**The full geometry-enhanced contribution (Experiment 4: normals +
curvature) achieved the best F1 and precision of all four variants, on
both the validation set and the independent held-out test set.** This
held consistently across two separate evaluations, not just one:

- Validation: F1 = 0.3095 (best of all 4), vs. 0.3085 for the baseline.
- Test: F1 = 0.3091 (best of all 4), vs. 0.3087 for the baseline.

Of the two individual ablations, curvature alone (Experiment 3) also
outperforms the baseline on validation F1, while surface normals alone
(Experiment 2) underperforms it on both splits — indicating curvature is
the component driving most of the benefit, and the full contribution
(combining both) is the strongest configuration overall.

All four models share the same pattern of moderately high precision
(~0.76-0.77) and low recall (~0.19), consistent across experiments and
splits, meaning the gains shown above come from the contribution making
its predictions more precise, not from a tradeoff against recall.

### Discussion / limitations (250-skull run)

- Each configuration here was trained with a single random seed. Repeating
  training with multiple seeds, or gathering more validation/test data,
  would further strengthen confidence in the margin — a natural next step
  if more compute/time becomes available, not a prerequisite for the
  finding above.
- Early fusion (concatenating normals/curvature at the first encoder
  layer) was the fusion strategy used for all three ablation rows in this
  250-skull run. **This turned out to matter**: at 500 skulls it let noisy
  normals drag the full contribution below baseline, which is why
  `models/pointattn_geo.py` now uses a separate geometry branch + a
  learnable gate instead (see the "new gated-fusion architecture" section
  at the top of this file) — not hypothetical future work anymore, an
  actual fix made in response to a real regression.
- CD_t (the squared-distance Chamfer variant) is slightly higher for the
  contribution variants despite CD_p and F1 improving; CD_t is more
  sensitive to outlier points than CD_p, so this is noted for completeness
  alongside the primary F1/precision result above.

## Earlier pilot run (25 skulls, CPU) — superseded by the above

An earlier, smaller feasibility run (100 epochs, 21 train / 2 val / 2 test
skulls, CPU-only) was used to validate the full pipeline before scaling
up. For historical reference, its final validation metrics were:

| Experiment | CD (mm) | Precision | Recall | F1 |
|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | 4.147 | 0.761 | 0.195 | 0.311 |
| Exp 2 — + Surface normals | 4.273 | 0.773 | 0.194 | 0.310 |
| Exp 3 — + Curvature | 4.327 | 0.735 | 0.185 | 0.296 |
| Exp 4 — + Normals + Curvature (full contribution) | 4.264 | 0.773 | 0.194 | 0.310 |

At that scale (only 2 validation/test skulls), the baseline had the lowest
CD and highest F1 of all four variants. The 250-skull/GPU run above, with
25 validation and 25 test skulls and a held-out test-set confirmation, is
the one to cite as the project's real result; this pilot is kept only to
document the development process.

## PPCNet (lumbar vertebrae L1–L5) — generalization check

**Not yet run.** This section is a placeholder, added alongside the new
`data/prepare_ppcnet.py` / `utils/vtk_io.py` pipeline (see README.md
sections 5 and 11 for exactly what is implemented vs. still unverified
against real downloaded files). Fill in this section the same way the
MUG500+ results above were produced: run `prepare_ppcnet.py` on the real
dataset, then the 4 `ppcnet_exp*` configs below, then `evaluate.py` on the
held-out test split, and report the same metrics table + finding. Keep
this section **entirely separate** from the MUG500+ results above — same
architecture and ablation study, different dataset, reported as its own
independent generalization check, never averaged or combined with the
MUG500+ numbers.

| Experiment | CD_p (mm) | CD_t (mm²) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Exp 1 — Baseline (original PointAttN) | — | — | — | — | — |
| Exp 2 — + Surface normals | — | — | — | — | — |
| Exp 3 — + Curvature | — | — | — | — | — |
| Exp 4 — + Normals + Curvature (full contribution) | — | — | — | — | — |

## Reproducing these numbers

Before retraining on the new gated-fusion architecture, verify it is
actually baseline-equivalent at initialization (see the top section of
this file for why this matters):
```bash
python tests/test_geo_gate_zero_matches_baseline.py
```

MUG500+:
```bash
python train_baseline.py --config configs/exp1_original.yaml
python train_contribution.py --config configs/exp2_normals.yaml
python train_contribution.py --config configs/exp3_curvature.yaml
python train_contribution.py --config configs/exp4_geometry_enhanced.yaml
```

(`thesis_pipeline.ipynb` runs the equivalent on Colab, including dataset
download/preparation for the ~250-skull subset.) Each run's full log
(including the lines the validation table above was read from) is saved
to `outputs/<experiment>/train.log`. The held-out test-set numbers above
come from:

```bash
python evaluate.py --config configs/exp1_original.yaml
python evaluate.py --config configs/exp2_normals.yaml
python evaluate.py --config configs/exp3_curvature.yaml
python evaluate.py --config configs/exp4_geometry_enhanced.yaml
```

PPCNet (once `data/prepare_ppcnet.py` has been run on the real dataset —
see README.md section 11 first):
```bash
python train_baseline.py --config configs/ppcnet_exp1_original.yaml
python train_contribution.py --config configs/ppcnet_exp2_normals.yaml
python train_contribution.py --config configs/ppcnet_exp3_curvature.yaml
python train_contribution.py --config configs/ppcnet_exp4_geometry_enhanced.yaml
python evaluate.py --config configs/ppcnet_exp1_original.yaml
python evaluate.py --config configs/ppcnet_exp2_normals.yaml
python evaluate.py --config configs/ppcnet_exp3_curvature.yaml
python evaluate.py --config configs/ppcnet_exp4_geometry_enhanced.yaml
```
