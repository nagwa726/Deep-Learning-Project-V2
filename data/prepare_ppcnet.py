"""
prepare_ppcnet.py
--------------------
Offline data-preparation script for the PPCNet dataset, used here as a
SECOND, independent real-data source for the exact same point-cloud
completion task as prepare_mug500.py -- same architecture, same ablation
study (geo_mode none/normals/curvature/both), just a different real
dataset, reported as its own, separate generalization-check experiment
(never mixed with MUG500+ numbers -- see README.md section 5 and
RESULTS.md).

WHAT PPCNET ACTUALLY IS (checked against the published paper, MICCAI 2026
MLMI workshop -- "PPCNet: Projection-Conditioned Point Cloud Reconstruction
of Spinal Vertebrae from Biplanar Radiographs"):
  - PPCNet's OWN task is reconstructing a 3D point cloud of a lumbar
    vertebra from two calibrated biplanar X-ray images (DRRs) + their
    projection matrices. That is a completely different task from ours
    (2D images -> 3D shape, vs. our partial-3D -> complete-3D).
  - We do NOT use PPCNet's images, projection matrices, or its own model.
    We ONLY use its GROUND-TRUTH 3D point clouds (1,037 patients, lumbar
    spine L1-L5, derived from the public VerSe + CTSpine1K datasets; a
    pre-defined 829/103/105 train/val/test split, matching the paper's
    "105 held-out patients" test set). Those complete point clouds are
    exactly the kind of input prepare_mug500.py's pipeline needs -- we
    synthesize our OWN partial/incomplete version the same way (one-sided
    region removal), rather than using PPCNet's biplanar-image inputs.

FILE FORMAT, HONESTLY FLAGGED (same spirit as prepare_mug500.py's own STL
discovery note): the ground-truth point clouds are shipped as legacy VTK
(.vtk) files (see utils/vtk_io.py). This script's file-discovery and
reading logic was written against the PUBLISHED VerSe-style directory
convention and the standard legacy-VTK spec -- it could NOT be verified
against an actually-downloaded PPCNet file from this sandbox (no reachable
download link was found). BEFORE RUNNING THIS ON REAL DATA:
  1. Download the dataset and look at the actual folder layout yourself.
  2. Run `python utils/vtk_io.py --inspect <one_real_file.vtk>` on a single
     real file and confirm it prints a sane point count (hundreds to a few
     thousand points per vertebra) and a plausible bounding box (a single
     lumbar vertebra is on the order of 3-5cm across).
  3. If the real layout or format differs from what `discover_ppcnet_files`
     assumes below (see its docstring), adjust that one function -- the
     rest of the pipeline (region removal, normalization, geometry
     features, resizing, npz/manifest saving) is UNCHANGED from
     prepare_mug500.py and does not need to be touched.
This mirrors exactly what happened with MUG500+: the first assumption
(".ply point clouds") was wrong (real files were ".stl meshes"), discovered
only by actually trying to run the pipeline on real data, then fixed in one
place. Expect the same here.

GRANULARITY ASSUMPTION (also unverified, flagged clearly): the paper
reports results per-patient (105 held-out patients) AND per-vertebra (525
vertebrae = 105 patients x 5 lumbar levels for clinical validation), which
is consistent with either (a) one point-cloud file per patient covering
the whole L1-L5 lumbar region, or (b) one file per individual vertebra (5
files/patient). This script DISCOVERS whichever granularity the actual
downloaded files turn out to be (it does not assume either one) and treats
EVERY discovered point-cloud file as one independent completion sample --
if that turns out to be per-vertebra, you get ~5x more (smaller) training
samples than per-patient; either is a valid, honestly-reportable choice,
but note in the thesis which one was actually used (print at the end of a
real run makes this explicit).

Usage (after downloading the PPCNet dataset's ground-truth point clouds):
    python data/prepare_ppcnet.py \\
        --raw_dir  /path/to/extracted/PPCNet \\
        --out_dir  data/processed/ppcnet_lumbar \\
        --n_complete 2048 --missing_ratio 0.30 --knn_geo 20

Run with --self_test to generate synthetic vertebra-like point clouds
instead of reading real files -- verifies the whole pipeline runs
correctly before the real dataset is available (see tests/).

SPLIT: if --raw_dir contains an official split file (tried, in order:
"split.json", "splits.json", "train_val_test_split.json" -- each expected
to map {"train": [...ids], "val": [...ids], "test": [...ids]}), that exact
official split is used (so results stay comparable to anyone else using
PPCNet's own benchmark split). If no such file is found, this script falls
back to a deterministic split matching the PAPER'S OWN REPORTED
proportions (829/103/105 out of 1037 total -> ~79.9%/9.9%/10.1%) via
--val_frac/--test_frac, with a clear warning printed that this is a
fallback, not the dataset's actual official split -- verify the real
split file's name against what you downloaded and adjust the list of
tried filenames above if needed.
"""

from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.normalization import compute_center_scale, normalize, save_norm_params
from utils.geometry_features import compute_normals_and_curvature
from utils.vtk_io import read_vtk_points

# Reuse the exact same generic point-cloud-processing building blocks
# already written (and tested) for MUG500+ -- none of this logic is
# skull-specific, it operates on any (N,3) point cloud. Reusing by import
# (rather than copy-pasting) keeps one single source of truth for the
# region-removal / resize / normalize / save steps across both datasets.
from data.prepare_mug500 import (
    farthest_point_sample_np,
    process_one_skull,  # name is historical (written for MUG500+ first); fully generic, takes any (8192,3) cloud
    _save_sample,
)

_SPLIT_FILE_CANDIDATES = ["split.json", "splits.json", "train_val_test_split.json"]
# Paper-reported proportions (829/103/105 out of 1037), used only as a
# FALLBACK if no official split file is found under --raw_dir.
_PAPER_TRAIN_FRAC = 829 / 1037
_PAPER_VAL_FRAC = 103 / 1037
_PAPER_TEST_FRAC = 105 / 1037


def discover_ppcnet_files(raw_dir: str) -> dict[str, str]:
    """
    Finds every ground-truth lumbar vertebra/spine point-cloud file under
    --raw_dir, however it is laid out.

    ASSUMPTION (flagged in the module docstring -- verify against the real
    download): any `.vtk` file found anywhere under --raw_dir is one
    ground-truth point cloud sample; the sample_id is derived from the
    file's own name (without extension), prefixed by its parent folder
    name if that folder looks like a patient id (so two patients' files
    named identically, e.g. "L1.vtk", don't collide) -- e.g.
    `<raw_dir>/patient_0001/L1.vtk` -> sample_id "patient_0001_L1", while
    `<raw_dir>/patient_0001.vtk` -> sample_id "patient_0001".

    Returns: {sample_id: vtk_path}, sorted by sample_id.
    """
    found: dict[str, str] = {}
    for dirpath, _dirnames, filenames in os.walk(raw_dir):
        vtk_files = [f for f in filenames if f.lower().endswith(".vtk")]
        for fname in vtk_files:
            stem = os.path.splitext(fname)[0]
            parent = os.path.basename(os.path.normpath(dirpath))
            if parent and parent != os.path.basename(os.path.normpath(raw_dir)):
                sample_id = f"{parent}_{stem}"
            else:
                sample_id = stem
            found[sample_id] = os.path.join(dirpath, fname)
    return dict(sorted(found.items()))


def _load_ppcnet_points(vtk_path: str, n_target: int, rng) -> np.ndarray:
    """
    Loads one ground-truth point cloud and returns exactly `n_target`
    points, so it can feed process_one_skull() the same way prepare_mug500
    feeds it an 8192-point raw cloud (process_one_skull itself then
    farthest-point-samples down to args.n_complete).

    Unlike MUG500+ (a MESH we sample points FROM), PPCNet's ground truth is
    ALREADY a point cloud (per the paper: "a dense 8,192-point cloud"), so
    there is no surface-sampling step here -- we just load it and resize
    to exactly n_target via farthest-point sampling (if it has more points
    than n_target) or by reusing farthest_point_sample_np with
    replacement-free padding (if it somehow has fewer -- unlikely for this
    dataset, but handled defensively).
    """
    points = read_vtk_points(vtk_path)
    if points.shape[0] >= n_target:
        idx = farthest_point_sample_np(points, n_target, seed=int(rng.integers(1 << 30)))
        return points[idx]
    # Fewer points than requested (unexpected for this dataset, but handled
    # rather than crashing): tile + randomly pad, same technique as
    # prepare_mug500.resize_to_fixed_count.
    from data.prepare_mug500 import resize_to_fixed_count
    return resize_to_fixed_count(points, n_target, rng)


def make_synthetic_vertebra(n_points: int, rng) -> np.ndarray:
    """
    Generates a bumpy, roughly vertebra-sized point cloud (a few cm across,
    with an irregular process sticking out, standing in for the spinous/
    transverse processes of a real vertebra) for --self_test and
    tests/test_ppcnet_pipeline_smoke.py -- NOT used for anything reported
    in the thesis, purely an engineering smoke test (same role as
    prepare_mug500.make_synthetic_skull).
    """
    phi = rng.uniform(0, 2 * np.pi, n_points)
    costheta = rng.uniform(-1, 1, n_points)
    theta = np.arccos(costheta)
    base = np.stack([
        np.sin(theta) * np.cos(phi) * 20,   # rough single-vertebra scale in mm
        np.sin(theta) * np.sin(phi) * 18,
        np.cos(theta) * 15,
    ], axis=1)
    # a bump standing in for the spinous process
    bump = 6.0 * np.clip(np.cos(phi), 0, None)[:, None] * np.array([[0, 1, 0]]) * rng.normal(1, 0.1, (n_points, 1))
    return base + bump


def _resolve_split(ids: list[str], raw_dir: str | None, val_frac: float, test_frac: float, seed: int) -> dict:
    """Prefers an official PPCNet split file if one is found under
    --raw_dir; otherwise falls back to a deterministic split matching the
    paper's reported proportions (see module docstring)."""
    if raw_dir:
        for candidate in _SPLIT_FILE_CANDIDATES:
            split_path = os.path.join(raw_dir, candidate)
            if os.path.exists(split_path):
                with open(split_path) as f:
                    official = json.load(f)
                print(f"[prepare_ppcnet] using OFFICIAL split file: {split_path}")
                # Only keep ids we actually found/processed, so a split
                # file that lists more ids than were downloaded doesn't error.
                id_set = set(ids)
                return {
                    k: [i for i in v if i in id_set]
                    for k, v in official.items()
                    if k in ("train", "val", "test")
                }
        print(
            f"[prepare_ppcnet] WARNING: no official split file found under {raw_dir} "
            f"(tried {_SPLIT_FILE_CANDIDATES}) -- falling back to a deterministic split "
            f"matching the PAPER'S REPORTED proportions (829/103/105 of 1037), NOT the "
            f"dataset's actual official split file. Verify this against the real download."
        )

    rng = np.random.default_rng(seed)
    shuffled = sorted(ids)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_val = max(1, int(round(n * val_frac))) if n > 2 else 0
    n_test = max(1, int(round(n * test_frac))) if n > 2 else 0
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", type=str, default=None,
                    help="dir containing extracted PPCNet ground-truth .vtk point clouds")
    p.add_argument("--raw_n_points", type=int, default=8192,
                    help="points loaded per file before FPS down to --n_complete "
                         "(PPCNet's own ground truth is already this dense, per the paper)")
    p.add_argument("--out_dir", type=str, default="data/processed/ppcnet_lumbar")
    p.add_argument("--n_complete", type=int, default=2048)
    p.add_argument("--missing_ratio", type=float, default=0.30)
    p.add_argument("--knn_geo", type=int, default=20)
    p.add_argument("--val_frac", type=float, default=_PAPER_VAL_FRAC,
                    help="fallback split fraction, only used if no official split file is found")
    p.add_argument("--test_frac", type=float, default=_PAPER_TEST_FRAC,
                    help="fallback split fraction, only used if no official split file is found")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self_test", action="store_true",
                    help="use synthetic vertebra point clouds instead of --raw_dir (no real data needed)")
    p.add_argument("--self_test_n", type=int, default=12)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.self_test:
        sample_ids = [f"synthetic_{i:04d}" for i in range(args.self_test_n)]
        raw_clouds = {sid: make_synthetic_vertebra(args.raw_n_points, rng) for sid in sample_ids}
    else:
        if not args.raw_dir:
            raise SystemExit("--raw_dir is required unless --self_test is set")
        ppcnet_files = discover_ppcnet_files(args.raw_dir)
        if not ppcnet_files:
            raise SystemExit(f"no .vtk files found anywhere under {args.raw_dir!r}")
        print(f"[prepare_ppcnet] found {len(ppcnet_files)} point-cloud files under {args.raw_dir}")
        print(
            "[prepare_ppcnet] NOTE: if this count looks like ~1037 you likely have one file "
            "per PATIENT; if it looks like ~5185 (1037*5) you likely have one file per "
            "VERTEBRA (L1-L5 each) -- either is fine (see module docstring), just note which "
            "one this run actually used when writing up the thesis."
        )

        sample_ids = []
        raw_clouds = {}
        for sid, vtk_path in ppcnet_files.items():
            try:
                raw_clouds[sid] = _load_ppcnet_points(vtk_path, args.raw_n_points, rng)
                sample_ids.append(sid)
            except Exception as e:
                print(f"[prepare_ppcnet] WARNING: skipping {sid} ({vtk_path}): {e}")

    new_samples_by_id: dict[str, dict] = {}
    for sid in sample_ids:
        try:
            sample = process_one_skull(raw_clouds[sid], sid, args, rng)
        except Exception as e:
            print(f"[prepare_ppcnet] WARNING: skipping {sid} during processing: {e}")
            continue
        path = _save_sample(sample, args.out_dir)
        new_samples_by_id[sid] = {
            "id": sid, "path": os.path.basename(path),
            "actual_kept_fraction_before_resize": sample["actual_kept_fraction_before_resize"],
        }
        print(f"[prepare_ppcnet] {sid}: kept_fraction(before resize)="
              f"{sample['actual_kept_fraction_before_resize']:.3f} "
              f"(target={1 - args.missing_ratio:.2f})")

    # ---- merge with any samples already in --out_dir (same incremental
    # behaviour as prepare_mug500.py, useful if PPCNet is also downloaded
    # in chunks) ----
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    samples_by_id: dict[str, dict] = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            old_manifest = json.load(f)
        n_stale = 0
        for s in old_manifest.get("samples", []):
            if os.path.exists(os.path.join(args.out_dir, s["path"])):
                samples_by_id[s["id"]] = s
            else:
                n_stale += 1
        if n_stale:
            print(f"[prepare_ppcnet] NOTE: dropped {n_stale} stale manifest entries whose .npz no longer exists")
        if samples_by_id:
            print(f"[prepare_ppcnet] merging with {len(samples_by_id)} sample(s) already in {args.out_dir}")
    samples_by_id.update(new_samples_by_id)

    manifest = {"samples": list(samples_by_id.values()), "args": vars(args)}

    ids = sorted(samples_by_id.keys())
    split = _resolve_split(ids, args.raw_dir, args.val_frac, args.test_frac, args.seed)
    manifest["split"] = split

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    n = len(ids)
    print(f"\nWrote {n} samples to {args.out_dir}")
    print(f"split sizes -> train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])}")


if __name__ == "__main__":
    main()
