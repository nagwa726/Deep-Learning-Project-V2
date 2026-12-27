# Geometry-Enhanced PointAttN — 3D Anatomical Point Cloud Completion

Master's thesis project: completing missing regions of 3D anatomical point
clouds with deep learning, built on top of the **PointAttN** baseline
(Wang et al., AAAI 2024), with a proposed encoder modification that fuses
**Surface Normals** and **Curvature** into the model's feature extraction.
The same architecture and ablation study are evaluated on **two
independent real datasets**: MUG500+ (skulls, primary) and PPCNet (lumbar
vertebrae, generalization check) — see section 5.

This README explains the project end to end: the research idea, the exact
architectural change, the data pipeline(s), how to run everything, and what
is still outstanding before real results can be produced.

## 1. Research idea

Each skull is a 3D point cloud (X, Y, Z per point). We take a complete
skull, remove a spatially-contiguous region to simulate missing bone, and
train a deep network to reconstruct the missing part so the output matches
the original (ground truth) as closely as possible — preserving fine
geometric detail and curvature, not just the rough outline.

## 2. Baseline model

**PointAttN: You Only Need Attention for Point Cloud Completion**
Wang, Cui, Guo, Li, Liu, Shen — AAAI 2024. DOI: 10.1609/aaai.v38i6.28356.
Upstream code: https://github.com/ohhhyeahhh/PointAttN

We keep the original architecture and completion mechanism unchanged for
the baseline (Experiment 1) — see `LICENSE_NOTE.md` for exactly what was
adapted and why (CPU compatibility only, not an architectural change).

## 3. Our contribution: Geometry-Enhanced PointAttN

We add two geometric descriptors, computed per point:

- **Surface Normals** (3 values): local surface orientation.
- **Curvature** (1 value): local surface bending (Pauly et al.'s PCA
  surface-variation measure, `λ₀ / (λ₀+λ₁+λ₂)` from the point's local
  neighbourhood covariance).

**Where the change lives (the most important design decision) — REVISED
after the 500-skull run:** the first version of this fused both features
directly into the Encoder's *first* convolution via raw concatenation. At
250 skulls that gave the full contribution the best result; at 500 skulls
it regressed below baseline (noisy normals had no way to be "ignored").
The fusion mechanism was therefore redesigned: geometry now goes through
its own small branch, fused in as a **learnable, zero-initialized gated
residual** — so the model is provably identical to the baseline at
initialization (`tests/test_geo_gate_zero_matches_baseline.py` proves
this numerically) and can only incorporate geometry if doing so actually
reduces the training loss. Point sampling/gathering inside the encoder
still operates on plain XYZ either way, so the network's spatial reasoning
is unaffected; only the *per-point feature content* changes. See the full
rationale in `models/pointattn_geo.py`'s docstring, and compare
`PCT_encoder.forward` (baseline) with `PCT_encoder_geo.forward`
(contribution) side by side. **Confirmed fixed by retraining**: with the
new fusion, all three variants (normals, curvature, and the full
combination) beat the baseline on both validation and the held-out test
set, with no regressions — see `RESULTS.md`'s "new gated-fusion
architecture" section for the full numbers.

## 4. Ablation study (4 experiments, same code/config otherwise)

| # | Model                                   | `geo_mode` | Script                   | Config                                  |
|---|------------------------------------------|-----------|--------------------------|------------------------------------------|
| 1 | Original PointAttN                        | `none`    | `train_baseline.py`      | `configs/exp1_original.yaml`             |
| 2 | PointAttN + Surface Normals               | `normals` | `train_contribution.py`  | `configs/exp2_normals.yaml`              |
| 3 | PointAttN + Curvature                     | `curvature` | `train_contribution.py` | `configs/exp3_curvature.yaml`            |
| 4 | **Geometry-Enhanced PointAttN** (ours)     | `both`    | `train_contribution.py`  | `configs/exp4_geometry_enhanced.yaml`    |

All four share identical batch size, epochs, optimizer, learning-rate
schedule, F1 threshold and missingness generation — only the encoder input
differs — so the comparison is fair.

## 5. Datasets

- **MUG500+** (primary): 500 intact skulls (we use the "A-cases"/healthy
  ones). **The real dataset does not ship point clouds** — each skull is a
  folder (e.g. `A0001/`) containing a `.nrrd` raw CT volume and a `.stl`
  surface mesh (sometimes also a cleaner `_clear.stl` variant); only the
  `.stl` is used here (`utils/stl_io.py` reads it and samples points off
  its surface — pure NumPy, no Open3D dependency). We sample 8192
  points/skull off the mesh surface, then farthest-point-sample down to
  2048 for training. Missing region = one-sided, X-percentile-based removal
  targeting ~30% missing / ~70% kept (NOT random point deletion — this
  simulates a spatially contiguous real-world defect). **The partial cloud
  is then tiled/padded back up to exactly 2048 points** before being fed to
  the network — this is not optional: PointAttN's encoder has a fixed-size
  seed-generation stage (`ConvTranspose1d(..., kernel_size=128)` feeding a
  reshape that only works arithmetically when the input is exactly 2048
  points), so the network's *input tensor size* is always 2048 regardless of
  missingness; the missing-ness shows up in how many of those 2048 points
  are genuine vs. tiled duplicates, not in the tensor's length. (Found by
  actually running the pipeline on Colab — see git history for the fix.)
- **PPCNet** (secondary, generalization check): lumbar vertebrae L1–L5
  ground-truth point clouds, 1,037 patients derived from the public VerSe +
  CTSpine1K datasets (Projection-Conditioned Point Cloud Reconstruction of
  Spinal Vertebrae from Biplanar Radiographs, MICCAI 2026 MLMI workshop),
  pre-split 829/103/105 (train/val/test, matching the paper's reported 105
  held-out test patients). **We only use PPCNet's ground-truth 3D point
  clouds** — not its own task (reconstructing a vertebra from two biplanar
  X-ray images + projection matrices), and not its own model. We synthesize
  our own partial/incomplete input the same way as MUG500+ (one-sided
  region removal), so the SAME architecture/ablation study runs unchanged
  on a second real dataset. Kept and reported as an **independent**
  experiment — never mixed with MUG500+ numbers (see RESULTS.md).
  `data/prepare_ppcnet.py` handles this dataset's `.vtk` point-cloud files
  (`utils/vtk_io.py`); its module docstring explains exactly what is
  assumed about the real file layout/format (not yet verified against an
  actual download — see "Known limitations", section 11) and what to check
  first.

Run `data/prepare_mug500.py` once to turn the raw `.stl` skull meshes into
the normalized, fixed-size `.npz` samples the training scripts consume
(see "How to run" below). It recursively finds every skull folder under
`--raw_dir` (so it doesn't matter whether you extracted one zip range or
several side by side), so there is no need to flatten anything by hand.
Run `data/prepare_ppcnet.py` the same way for the PPCNet dataset — it
writes to a *separate* `data/processed/ppcnet_lumbar/` folder, with its own
`configs/ppcnet_exp1..4_*.yaml`, so the two datasets' processed samples,
checkpoints and results never collide or get mixed up.
**Medical data (meshes, CT volumes, processed point clouds) is never
committed to this repo** — `data/processed/` and `data/raw/` are
gitignored, per the report's own requirement; only the code is tracked.

## 6. Normalization, denormalization, physical units

- Normalization: `P_normalized = (P_original - Center) / Scale`, with
  `Center` = centroid and `Scale` = max radius of the *complete* skull
  (one scalar, not per-axis, so shape/curvature isn't distorted).
  `Center`/`Scale` are saved per sample (`*_norm.json`).
- Before computing any metric, both the completed output and the ground
  truth are denormalized back to physical units (`utils/normalization.py`,
  `denormalize()`), using that sample's own saved Center/Scale.
- **Units: mm**, confirmed against the MUG500+ dataset's own data-descriptor
  paper (Li et al., *Data in Brief*, 2021), which reports CT slice
  thickness as 1.5mm (healthy skulls) / 0.5mm (craniotomy skulls) — see
  Table 1 of that paper. For PPCNet, this has **not** yet been separately
  confirmed against its own documentation; do the same check (find the
  dataset's stated physical unit, don't assume mm) before reporting any
  PPCNet metric in a physical unit in the thesis.

## 7. Metrics (`utils/metrics.py`)

Chamfer Distance (`cd_p` linear units, `cd_t` squared units), Precision,
Recall, F1-Score — all derived from the same pair of nearest-neighbour
distance arrays and the same fixed threshold across every experiment, with
each metric's exact definition spelled out in the module docstring (this
mirrors the report's explicit instruction to pin down what "precision" and
"recall" mean rather than trust the baseline repo's ambiguous variable
names).

## 8. Repository layout

```
configs/                        one YAML per ablation experiment
  exp1..4_*.yaml                 MUG500+ (skull) experiments
  ppcnet_exp1..4_*.yaml           PPCNet (lumbar vertebrae) experiments
data/
  prepare_mug500.py              offline data-prep: raw .stl meshes -> normalized .npz (MUG500+)
  prepare_ppcnet.py               offline data-prep: raw .vtk point clouds -> normalized .npz (PPCNet)
  skull_dataset.py                PyTorch Dataset over the prepared .npz files (dataset-agnostic,
                                   despite the name -- used for BOTH MUG500+ and PPCNet)
models/
  cpu_ops.py              CPU replacements for CUDA-only FPS/gather (see below)
  pointattn_baseline.py   Experiment 1: original architecture, CPU-adapted
  pointattn_geo.py        Experiments 2-4: our geometry-enhanced encoder
utils/
  stl_io.py               pure-NumPy .stl mesh reading + surface point sampling (MUG500+)
  vtk_io.py               pure-NumPy legacy-VTK point-cloud reading, ASCII+BINARY (PPCNet)
  geometry_features.py    surface normal + curvature computation (PCA-based)
  normalization.py        normalize / denormalize, center+scale persistence
  metrics.py              Chamfer Distance, Precision, Recall, F1
train_baseline.py          <- training script for Experiment 1 (either dataset, via --config)
train_contribution.py      <- training script for Experiments 2/3/4 (either dataset, via --config)
evaluate.py                 <- held-out test-set evaluation (either dataset, via --config)
tests/
  test_pipeline_smoke.py          end-to-end CPU smoke test, MUG500+ path, synthetic data
  test_ppcnet_pipeline_smoke.py    end-to-end CPU smoke test, PPCNet path, synthetic data
LICENSE_NOTE.md             attribution / licensing for adapted upstream code
```

## 9. Why the code differs from the upstream repo (portable CPU/GPU ops)

The original PointAttN repo's point-sampling ops (`furthest_point_sample`,
`gather_points`) come from a **compiled CUDA extension**
(`utils/mm3d_pn2`), and its Chamfer-distance loss uses another CUDA
kernel. Both are GPU-only, and only buildable with a CUDA toolchain.
`models/cpu_ops.py` reimplements the two sampling ops in plain PyTorch, and
`utils/metrics.py` uses the upstream repo's *own* pure-Python Chamfer
distance fallback (`chamfer_python.py`) instead of the CUDA kernel. The
model architecture itself is byte-for-byte the same logic as upstream —
only the compute backend changed. This is documented in detail at the top
of `models/cpu_ops.py` and `models/pointattn_baseline.py`.

Because all of this is plain PyTorch (no compiled extension), it follows
whichever device the input tensors are on: `train_baseline.py` /
`train_contribution.py` / `evaluate.py` auto-detect
`torch.cuda.is_available()` and move the model + batches to GPU when one is
present, with no other code changes needed. Training started out CPU-only
(confirmed with the supervisor, back when only free Colab CPU was
available); GPU access (Google AI Pro / Colab GPU runtime) is now used when
available, and the project still runs correctly on CPU as a fallback.

## 10. How to run

```bash
pip install -r requirements.txt

# 1) Smoke-test everything on synthetic data first (no real dataset needed):
python tests/test_pipeline_smoke.py           # MUG500+ path
python tests/test_ppcnet_pipeline_smoke.py    # PPCNet path

# 2a) Prepare MUG500+ (after downloading + extracting one or more zip
#     ranges from figshare, e.g. "A0001-A0020.zip", so you end up with
#     .../A0001/A0001.stl, .../A0001/A0001_clear.stl, etc.):
python data/prepare_mug500.py --raw_dir /path/to/extracted/MUG500plus \
                               --out_dir data/processed/mug500

# 2b) Prepare PPCNet (after downloading its ground-truth .vtk point
#     clouds -- see data/prepare_ppcnet.py's docstring for what to verify
#     first against the real files, same spirit as MUG500+'s own
#     discovery process):
python data/prepare_ppcnet.py --raw_dir /path/to/extracted/PPCNet \
                               --out_dir data/processed/ppcnet_lumbar

# 3) Train the baseline (Experiment 1):
python train_baseline.py --config configs/exp1_original.yaml
python train_baseline.py --config configs/ppcnet_exp1_original.yaml

# 4) Train the contribution (Experiments 2-4):
python train_contribution.py --config configs/exp2_normals.yaml
python train_contribution.py --config configs/exp3_curvature.yaml
python train_contribution.py --config configs/exp4_geometry_enhanced.yaml
python train_contribution.py --config configs/ppcnet_exp2_normals.yaml
python train_contribution.py --config configs/ppcnet_exp3_curvature.yaml
python train_contribution.py --config configs/ppcnet_exp4_geometry_enhanced.yaml

# 5) Held-out test-set evaluation (either dataset, same script):
python evaluate.py --config configs/exp1_original.yaml
python evaluate.py --config configs/ppcnet_exp1_original.yaml
```

## 11. Known limitations / what's still open

- **Not yet run on real data or a real PyTorch runtime.** This code was
  written and unit-tested piece-by-piece (data prep, normalization,
  geometry features all verified against synthetic cases with known
  correct answers — see each module's `__main__` block and
  `tests/test_pipeline_smoke.py`'s docstring for exactly what was and
  wasn't verified), but the environment that produced it had no PyTorch
  installed and no internet access, so **no PyTorch model has actually
  been executed yet.** Run `tests/test_pipeline_smoke.py` first in your
  Colab notebook to confirm the full pipeline runs before trusting any
  real training results.
- The real MUG500+ figshare article bundles the 500 healthy skulls into
  many range-archives (`A0001-A0020.zip`, `A0021-A0030.zip`, ...), each
  several GB, mostly because the `.nrrd` CT volumes (which this project
  does not need) are bundled together with the `.stl` meshes. There is no
  need to download the full ~200GB article — a subset of range-archives
  (picked via figshare's `GET /v2/articles/9616319/files` API, which lists
  every archive and its size) is enough. The project started with a ~25
  skull pilot subset on CPU and has since scaled up to a ~250 skull subset
  on GPU (see `thesis_pipeline.ipynb`, which queries the API itself,
  picks the most storage-efficient archives first, and downloads/processes
  them one at a time so local disk never has to hold the whole subset at
  once). `prepare_mug500.py --raw_dir` recursively searches for `.stl`
  files under whatever you extracted, so partial downloads work with no
  changes to the script, and repeated runs **merge** newly processed
  skulls into any existing `data/processed/mug500/manifest.json` instead
  of overwriting it (see that script's own docstring).
- 21 of the real `.stl`/`.nrrd` files are reported as corrupted by a
  related paper using this dataset; `prepare_mug500.py` already skips any
  mesh file it fails to read (with a printed warning) instead of crashing
  the whole data-prep run, but this hasn't been exercised on a real
  corrupted file yet (only on a synthetic one in testing).
- **PPCNet's `.vtk` loader (`utils/vtk_io.py`, `data/prepare_ppcnet.py`) is
  implemented and passes its own synthetic self-test
  (`tests/test_ppcnet_pipeline_smoke.py`), but has NOT been verified
  against an actual downloaded PPCNet file** — the dataset could not be
  reached from the sandbox this was written in. Before trusting any
  PPCNet result: download the real dataset, run
  `python utils/vtk_io.py --inspect <one_real_file.vtk>` on a single file
  and confirm it reports a sane point count and a plausible single-vertebra
  bounding box (a few cm across), then run
  `python data/prepare_ppcnet.py --raw_dir <real_path> --out_dir data/processed/ppcnet_lumbar`
  and read its printed warnings (file count — per-patient vs. per-vertebra,
  see `data/prepare_ppcnet.py`'s docstring — and whether an official split
  file was found or the paper-proportions fallback was used instead). This
  is the exact same "assume, run, verify, fix" process MUG500+'s `.stl`
  discovery already went through (see git history) — expect at least one
  similar fix here once real files are available.
- The `f1_threshold_mm: 2.0` value in the PPCNet configs was copied from
  MUG500+'s whole-skull-scale choice and has not been reconsidered for
  PPCNet's much smaller, single-vertebra scale — revisit before reporting
  PPCNet F1 numbers (see `utils/metrics.py`).
- CloudCompare visual-comparison exports (Ground Truth / Incomplete Input /
  Completed Output triplets, report section 9) are not yet automated.
