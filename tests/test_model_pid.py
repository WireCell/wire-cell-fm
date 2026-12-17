"""`PidTerm`: the supervised per-pixel PID reference.

The controlling test is `test_the_loss_is_the_balanced_mean_over_the_truth_pixels`: labels are
joined to `out` by row, and a shifted join gives a loss that descends and means nothing.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("warpconvnet")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from wcfm.model.augment import Augment, FeatureLogTransform, PixelMasker  # noqa: E402
from wcfm.model.modules import SslModule  # noqa: E402
from wcfm.model.terms import PidTerm, balanced_cross_entropy  # noqa: E402

from .fake_backbone import LinearBackbone, make_batch  # noqa: E402

pytestmark = pytest.mark.stack


def test_balanced_cross_entropy_averages_the_present_classes():
    torch.manual_seed(0)
    logits = torch.randn(12, 6)
    target = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 5, 5])
    ce = F.cross_entropy(logits, target, reduction="none")
    expected = torch.stack([ce[target == c].mean() for c in (0, 2, 5)]).mean()
    assert torch.allclose(balanced_cross_entropy(logits, target), expected)


def labelled(counts=(40, 30), seed=0):
    batch = make_batch(counts, seed=seed)
    rng = np.random.default_rng(seed)
    batch.meta["pixel_labels"] = [
        rng.integers(0, 7, len(x)).astype(np.int8) for x in batch.meta["pixel_labels"]
    ]
    return batch


def module_with(term: PidTerm, masker: bool = False) -> SslModule:
    return SslModule(
        backbone=LinearBackbone(in_dim=1, hidden=8, out_dim=8),
        terms={"pid": term},
        augment=Augment(masker=PixelMasker(ratio=0.5) if masker else None),
        normalize=FeatureLogTransform(min_val=1.0, max_val=200.0),
    )


@pytest.mark.parametrize("masker", [False, True])
def test_the_loss_is_the_balanced_mean_over_the_truth_pixels(masker):
    """With a masker the view keeps a subset of rows and its labels are gathered with them."""
    term = PidTerm()
    module = module_with(term, masker=masker)
    batch = labelled()
    module.normalize(batch.voxels)
    plan = module.augment(batch)
    view = plan.views[0]
    bundle = module.backbone(view.voxels, None, ())
    head = term.head_forward(bundle)
    out = term.compute(bundle, head, 0, plan, None, None)

    labels = torch.as_tensor(np.concatenate(view.meta["pixel_labels"])).long()
    keep = labels > 0
    expected = balanced_cross_entropy(head.feature_tensor[keep], labels[keep] - 1)
    assert torch.allclose(out.loss, expected)
    assert out.scalars["pid_pixels"] == float(keep.sum())
    assert out.counts["pid_pixels"] == 0


def test_five_classes_leave_other_out_of_the_loss():
    """`n_classes=5`: a pixel labelled Other (6) is not scored, as Background (0) is not."""
    term = PidTerm(n_classes=5)
    module = module_with(term)
    batch = labelled()
    module.normalize(batch.voxels)
    plan = module.augment(batch)
    view = plan.views[0]
    bundle = module.backbone(view.voxels, None, ())
    head = term.head_forward(bundle)
    out = term.compute(bundle, head, 0, plan, None, None)

    labels = torch.as_tensor(np.concatenate(view.meta["pixel_labels"])).long()
    keep = (labels > 0) & (labels < 6)
    assert head.feature_tensor.shape[1] == 5
    expected = balanced_cross_entropy(head.feature_tensor[keep], labels[keep] - 1)
    assert torch.allclose(out.loss, expected)
    assert out.scalars["pid_pixels"] == float(keep.sum())


def test_without_pixel_truth_it_names_the_fix():
    term = PidTerm()
    module = module_with(term)
    batch = make_batch((20, 18), pixel_truth=False)
    plan = module.augment(batch)
    bundle = module.backbone(plan.views[0].voxels, None, ())
    with pytest.raises(ValueError, match="return_pixel_truth"):
        term.compute(bundle, term.head_forward(bundle), 0, plan, None, None)


def test_a_view_whose_output_rows_differ_is_refused():
    term = PidTerm()
    module = module_with(term)
    batch = labelled()
    plan = module.augment(batch)
    plan.views[0].meta["pixel_labels"][0] = plan.views[0].meta["pixel_labels"][0][:-1]
    bundle = module.backbone(plan.views[0].voxels, None, ())
    with pytest.raises(RuntimeError, match="joins labels"):
        term.compute(bundle, term.head_forward(bundle), 0, plan, None, None)


def test_a_joined_read_feeds_the_head_the_columns_in_the_order_written():
    """`read="out+hidden"` gives the head `out` and the tap side by side on `out`'s rows, the
    column order of the extraction's `out+hidden`, so a head trained here applies to it."""
    term = PidTerm(read="out+hidden")
    module = module_with(term)
    assert module.required_taps == ("hidden",)
    assert term.head.block.weight.shape == (6, 16)
    batch = labelled()
    module.normalize(batch.voxels)
    plan = module.augment(batch)
    bundle = module.backbone(plan.views[0].voxels, None, module.required_taps)
    head = term.head_forward(bundle)
    joined = torch.cat([bundle.out.feature_tensor, bundle.taps["hidden"].feature_tensor], dim=1)
    assert torch.allclose(head.feature_tensor, term.head.block(joined))
    assert torch.equal(head.offsets, bundle.out.offsets)
    term.compute(bundle, head, 0, plan, None, None)


def test_a_read_of_a_tap_the_backbone_lacks_is_refused():
    with pytest.raises(ValueError, match="pid reads"):
        module_with(PidTerm(read="out+bottleneck_attn"))
