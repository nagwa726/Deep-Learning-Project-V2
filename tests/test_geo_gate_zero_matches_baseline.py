"""
test_geo_gate_zero_matches_baseline.py
-----------------------------------------
Proves the key correctness property of the NEW gated-residual-fusion design
in models/pointattn_geo.py (see that file's module docstring for the full
story of why the fusion mechanism changed): with `geo_gate` at its
initialization value of exactly 0, `ModelGeo` must produce EXACTLY the same
output as `models.pointattn_baseline.Model`, no matter what `geo_feats` is
(even garbage/NaN input) -- the geometry branch is provably inert until
training actually moves `geo_gate` away from zero.

This directly targets what went wrong with the OLD raw-concatenation design
(where geometry always affected the very first learned feature, with no way
to "opt out"): if this test passes, we have a hard guarantee that our
modified model can never start out WORSE than the baseline purely because
of how geometry is wired in -- any regression vs. baseline after training
has to come from the optimizer actually choosing to move geo_gate in a
direction that hurts (which gradient descent should avoid, since it is
trained to reduce the same loss the baseline is measured on).

HOW: two freshly-constructed models have independently-randomly-initialized
weights, so we can't just build both and compare -- we explicitly copy the
baseline's encoder/refine/refine1 weights into the geo model's matching
submodules (they are literally the same classes with the same parameter
names, see pointattn_geo.py's docstring), leaving only `geo_embed`/
`geo_gate` as extra, geo-model-only parameters. `geo_gate` already defaults
to 0 at construction, so no change needed there.

The two models' internal farthest-point-sampling (models/cpu_ops.py) draws
from a RANDOM starting point each call (`torch.randint(...)`), so the torch
RNG is explicitly reset to the same seed immediately before EACH model's
forward call below -- otherwise the two models would sample different
points even with identical weights/input, which would look like a
real difference but would actually just be an RNG-ordering artifact.

HONESTY NOTE: this was written and reasoned through carefully, but COULD
NOT be executed in the sandbox this project is otherwise developed in (no
PyTorch available there, no internet to install it -- see other tests'
notes for the same limitation). Run this FIRST on Colab, before spending
any GPU time retraining all 4 experiments on the new architecture -- if it
fails, something about the weight-copying or RNG-reset logic above needs
fixing before the retrain is worth trusting.

Run:
    pip install -r requirements.txt
    python tests/test_geo_gate_zero_matches_baseline.py
"""

import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.pointattn_baseline import Model as BaselineModel
from models.pointattn_geo import ModelGeo


class _Args:
    dataset = "pcn"


def main():
    torch.manual_seed(0)
    baseline = BaselineModel(_Args())
    geo = ModelGeo(_Args(), geo_dim=4)

    # geo_gate must start at exactly 0 -- the whole guarantee rests on this.
    assert torch.all(geo.encoder.geo_gate == 0), (
        f"geo_gate did not start at 0 (got {geo.encoder.geo_gate.item()}) -- "
        f"the zero-init in PCT_encoder_geo.__init__ is broken, fix that first."
    )

    # Copy the baseline's weights into the geo model's matching submodules.
    # strict=False on the encoder because the geo encoder has two EXTRA
    # parameters (geo_embed.*, geo_gate) that simply don't exist in the
    # baseline's state dict -- everything else must match by name exactly
    # (same class, same submodule names, by construction).
    missing, unexpected = geo.encoder.load_state_dict(baseline.encoder.state_dict(), strict=False)
    assert set(missing) == {"geo_embed.weight", "geo_embed.bias", "geo_gate"}, (
        f"unexpected missing keys when copying encoder weights: {missing} -- "
        f"the two encoders' shared layer names no longer match, update this test "
        f"(and double-check pointattn_geo.py wasn't accidentally restructured)."
    )
    assert not unexpected, f"unexpected keys found: {unexpected}"
    geo.refine.load_state_dict(baseline.refine.state_dict())
    geo.refine1.load_state_dict(baseline.refine1.state_dict())

    baseline.eval()
    geo.eval()

    torch.manual_seed(123)
    xyz = torch.randn(2, 3, 2048)
    gt = torch.randn(2, 2048, 3)
    # Deliberately ugly/garbage geo_feats, INCLUDING non-finite values -- if
    # the "geo_gate=0 => inert" guarantee holds, this must have literally NO
    # effect on the output (see the nan_to_num safety net in
    # PCT_encoder_geo.forward, which this specifically exercises).
    geo_feats = torch.randn(2, 4, 2048) * 1000.0
    geo_feats[0, 0, 0] = float("nan")
    geo_feats[0, 1, 1] = float("inf")

    SEED = 999  # must reset right before EACH forward call -- see module docstring
    with torch.no_grad():
        torch.manual_seed(SEED)
        base_out = baseline(xyz, gt, is_training=False)

        torch.manual_seed(SEED)
        geo_out = geo(xyz, geo_feats, gt, is_training=False)

    for key in ("out1", "out2", "cd_p", "cd_t", "cd_p_coarse", "cd_t_coarse"):
        a, b = base_out[key], geo_out[key]
        assert torch.allclose(a, b, atol=1e-5), (
            f"'{key}' differs between baseline and geo-with-zero-gate "
            f"(max abs diff = {(a - b).abs().max().item():.3e}) -- the "
            f"geo_gate=0 guarantee is broken, do not trust a retrain until this "
            f"is fixed."
        )

    print("PASSED: ModelGeo with geo_gate=0 is numerically IDENTICAL to the baseline")
    print("model (max output diff < 1e-5), even with garbage/NaN/Inf geo_feats.")
    print("The geometry branch is confirmed inert at initialization -- any change")
    print("in behaviour after training comes only from the optimizer choosing to")
    print("move geo_gate away from 0.")


if __name__ == "__main__":
    main()
