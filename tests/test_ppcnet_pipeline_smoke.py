"""
test_ppcnet_pipeline_smoke.py
-------------------------------
Same role as tests/test_pipeline_smoke.py, but exercising the PPCNet data
path (data/prepare_ppcnet.py + utils/vtk_io.py) instead of MUG500+'s. Runs
entirely on synthetic data (--self_test), so no real PPCNet download is
needed to confirm the pipeline's plumbing is sound end to end: data prep
-> dataset loading -> model forward -> loss -> backward -> optimizer step
-> eval -> metrics -> denormalization.

This does NOT check that the real PPCNet .vtk reader (utils/vtk_io.py) or
file-discovery logic (discover_ppcnet_files) work against an actual
downloaded file -- that cannot be verified without the real dataset (see
prepare_ppcnet.py's module docstring for exactly what to check first, by
hand, once you have real files: `python utils/vtk_io.py --inspect <file>`).

Also reuses data/skull_dataset.py (SkullCompletionDataset) UNCHANGED --
that class only ever reads the generic manifest.json/.npz schema, which
both prepare_mug500.py and prepare_ppcnet.py produce identically, so no
PPCNet-specific dataset class was needed.

Run:
    pip install -r requirements.txt
    python tests/test_ppcnet_pipeline_smoke.py
"""

import os
import shutil
import subprocess
import sys

import torch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.skull_dataset import SkullCompletionDataset, collate_skull_batch
from models.pointattn_baseline import Model as BaselineModel
from utils.metrics import evaluate_batch
from utils.normalization import load_norm_params, denormalize


def _prepare_synthetic_data(out_dir: str, n_samples: int = 8):
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    cmd = [
        sys.executable, os.path.join(ROOT, "data", "prepare_ppcnet.py"),
        "--self_test", "--self_test_n", str(n_samples),
        "--out_dir", out_dir,
    ]
    subprocess.run(cmd, check=True)


def _one_step(model, loader, geo: bool):
    import torch.optim as optim
    opt = optim.Adam(model.parameters(), lr=1e-4)
    batch = next(iter(loader))
    partial, complete = batch["partial"], batch["complete"]

    opt.zero_grad()
    if geo:
        _, loss2, total_loss = model(partial, batch["geo_feats"], complete, is_training=True)
    else:
        _, loss2, total_loss = model(partial, complete, is_training=True)
    assert torch.isfinite(total_loss), "training loss is not finite"
    total_loss.backward()
    opt.step()

    model.eval()
    with torch.no_grad():
        if geo:
            result = model(partial, batch["geo_feats"], complete, is_training=False)
        else:
            result = model(partial, complete, is_training=False)
    assert result["out2"].shape == complete.shape, (result["out2"].shape, complete.shape)
    return result, batch


def main():
    out_dir = "/tmp/ppcnet_pipeline_smoke_data"
    _prepare_synthetic_data(out_dir, n_samples=8)

    # ---- Experiment 1 analogue: baseline (no geometry) ----
    ds = SkullCompletionDataset(out_dir, split="train", geo_mode="none")
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True, collate_fn=collate_skull_batch)
    baseline = BaselineModel(type("A", (), {"dataset": "pcn"})())
    result, batch = _one_step(baseline, loader, geo=False)
    print("[ppcnet baseline] one train+eval step OK. out2 shape:", result["out2"].shape)

    fine1_mm = torch.empty_like(result["out2"])
    complete_mm = torch.empty_like(batch["complete"])
    for b, sid in enumerate(batch["sample_id"]):
        center, scale, _ = load_norm_params(os.path.join(out_dir, f"{sid}_norm.json"))
        fine1_mm[b] = torch.from_numpy(denormalize(result["out2"][b].numpy(), center, scale).astype("float32"))
        complete_mm[b] = torch.from_numpy(denormalize(batch["complete"][b].numpy(), center, scale).astype("float32"))
    metrics = evaluate_batch(complete_mm, fine1_mm, threshold=2.0)
    print("[ppcnet baseline] metrics on one batch (untrained, expect poor but FINITE numbers):",
          {k: round(v.mean().item(), 4) for k, v in metrics.items()})
    for k, v in metrics.items():
        assert torch.isfinite(v).all(), f"metric {k} produced non-finite values"

    # ---- Experiment 4 analogue: geometry-enhanced (normals + curvature) ----
    from models.pointattn_geo import ModelGeo
    ds_geo = SkullCompletionDataset(out_dir, split="train", geo_mode="both")
    loader_geo = torch.utils.data.DataLoader(ds_geo, batch_size=2, shuffle=True, collate_fn=collate_skull_batch)
    geo_model = ModelGeo(type("A", (), {"dataset": "pcn"})(), geo_dim=4)
    result_geo, _ = _one_step(geo_model, loader_geo, geo=True)
    print("[ppcnet geometry-enhanced] one train+eval step OK. out2 shape:", result_geo["out2"].shape)

    print("\nALL PPCNET SMOKE TESTS PASSED (baseline + geometry-enhanced, CPU, synthetic data).")
    print("Reminder: this only verifies the pipeline's plumbing. Before trusting real PPCNet")
    print("results, verify utils/vtk_io.py and discover_ppcnet_files() against real downloaded")
    print("files first -- see data/prepare_ppcnet.py's module docstring.")


if __name__ == "__main__":
    main()
