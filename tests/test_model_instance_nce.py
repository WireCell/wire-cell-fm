"""``InstanceNceTerm``, its loss and its labeller, on CPU.

Parity with the reference implementations (partitions on real events, the loss on shared draws)
is measured offline, outside this suite; what is pinned here is the geometry each piece promises
and the one join that is easy to get wrong: the term reads rows the masker removed, so their
labels must come from the source image rather than from the view's meta.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("warpconvnet")

import torch  # noqa: E402

from wcfm.data.voxels import voxels_from  # noqa: E402
from wcfm.model.augment import Augment, BlockMasker, Cropper  # noqa: E402
from wcfm.model.modules import NoTeacher, SslModule  # noqa: E402
from wcfm.model.terms import ChargeTerm, InstanceNceTerm  # noqa: E402
from wcfm.model.terms.instance_labels import connected_components  # noqa: E402
from wcfm.model.terms.instance_nce import labels_at  # noqa: E402
from wcfm.model.terms.losses import instance_nce_loss  # noqa: E402

from .fake_backbone import LinearBackbone, make_batch  # noqa: E402
from .test_model_ssl import ctx_for  # noqa: E402

pytestmark = pytest.mark.stack


def _coords(*images):
    cs = [torch.as_tensor(c, dtype=torch.int64).reshape(-1, 2) for c in images]
    offsets = torch.tensor([0, *torch.tensor([c.shape[0] for c in cs]).cumsum(0).tolist()])
    return torch.cat(cs), offsets


def _partition(labels):
    groups: dict[int, set[int]] = {}
    for i, v in enumerate(labels.tolist()):
        groups.setdefault(v, set()).add(i)
    return sorted(sorted(g) for g in groups.values())


# ------------------------------------------------------------------- connected components


def test_dilation_2_joins_pixels_5_apart_and_not_6():
    """Two 3x3 dilations grow each pixel to a 5x5 square; squares touch when the centres are at
    most 5 apart in either axis."""
    coords, off = _coords([[0, 0], [5, 0], [11, 0], [16, 5]])
    assert _partition(connected_components(coords, off, dilate=2)) == [[0, 1], [2, 3]]


def test_components_never_cross_images_and_every_row_is_labelled():
    coords, off = _coords([[0, 0], [1, 1]], [[0, 0], [1, 1]])
    lab = connected_components(coords, off)
    assert (lab > 0).all()
    assert _partition(lab) == [[0, 1], [2, 3]]


def test_a_chain_is_one_component_whatever_its_row_order():
    xs = torch.randperm(200)
    coords, off = _coords(torch.stack([xs * 3, torch.zeros_like(xs)], 1))
    assert len(set(connected_components(coords, off).tolist())) == 1


def _feats_for(labels, separable: bool):
    g = torch.Generator().manual_seed(0)
    if separable:
        basis = torch.eye(8)
        return basis[labels % 8] + 0.01 * torch.randn(labels.shape[0], 8, generator=g)
    return torch.randn(labels.shape[0], 8, generator=g)


def test_separable_instances_score_lower_than_random_features():
    labels = torch.arange(200) // 50 + 1
    coords = torch.stack([torch.arange(200), torch.zeros(200, dtype=torch.long)], 1)
    counts = torch.tensor([200])
    torch.manual_seed(1)
    good, n = instance_nce_loss(_feats_for(labels, True), coords, labels, counts, window=300)
    torch.manual_seed(1)
    bad, _ = instance_nce_loss(_feats_for(labels, False), coords, labels, counts, window=300)
    assert n > 0 and good < 0.5 * bad


def test_one_instance_or_no_neighbour_in_window_gives_no_anchor_and_a_zero_loss():
    coords = torch.stack([torch.arange(100) * 10, torch.zeros(100, dtype=torch.long)], 1)
    feats = torch.randn(100, 4, requires_grad=True)
    counts = torch.tensor([100])
    loss, n = instance_nce_loss(feats, coords, torch.ones(100, dtype=torch.long), counts)
    assert n == 0 and float(loss.detach()) == 0.0 and loss.requires_grad
    alternating = torch.arange(100) % 2 + 1
    _, n = instance_nce_loss(feats, coords, alternating, counts, window=9)
    assert n == 0  # every other row is 10 px away, outside a 9-px window


def test_unlabelled_rows_are_never_negatives():
    """One labelled instance among unlabelled rows has positives and nothing to push from."""
    coords = torch.zeros(100, 2, dtype=torch.long)
    labels = torch.zeros(100, dtype=torch.long)
    labels[:50] = 1
    _, n = instance_nce_loss(torch.randn(100, 4), coords, labels, torch.tensor([100]))
    assert n == 0


def test_unlabelled_rows_do_not_change_the_draw():
    """Unlabelled rows interleaved into each image leave the loss and the anchors as they were."""
    torch.manual_seed(0)
    counts = torch.tensor([60, 40])
    coords = torch.randint(0, 50, (100, 2))
    labels = torch.randint(1, 4, (100,))
    feats = torch.randn(100, 8)
    torch.manual_seed(1)
    ref, n_ref = instance_nce_loss(feats, coords, labels, counts, window=60)

    pad = torch.zeros(100, dtype=torch.bool)
    pad[torch.randperm(100)[:30]] = True
    rows, padded = [], []
    for start, n in ((0, 60), (60, 40)):
        for i in range(start, start + n):
            rows.append(i)
            padded.append(False)
            if pad[i]:
                rows.append(i)
                padded.append(True)
    rows, padded = torch.tensor(rows), torch.tensor(padded)
    pl = labels[rows].masked_fill(padded, 0)
    pc = torch.tensor([int((rows < 60).sum()), int((rows >= 60).sum())])
    torch.manual_seed(1)
    got, n_got = instance_nce_loss(feats[rows], coords[rows], pl, pc, window=60)
    assert n_got == n_ref
    assert torch.allclose(got, ref)


# ------------------------------------------------------------------------------- the join


def test_labels_at_takes_the_lowest_indexed_source_row_of_each_block():
    src, src_off = _coords([[0, 0], [1, 1], [6, 6]], [[0, 0]])
    src_labels = torch.tensor([7, 8, 9, 5])
    rows = voxels_from(
        torch.tensor([[0, 0], [3, 3], [1, 1], [0, 0]], dtype=torch.int32),
        torch.zeros(4, 1),
        torch.tensor([0, 3, 4]),
    )
    # image 0: (0,0) holds rows 0 and 1 at stride 2 -> 7; (3,3) holds (6,6) -> 9; (1,1) empty
    assert labels_at(rows, src, src_off, src_labels, 2).tolist() == [7, 9, 0, 5]


# ------------------------------------------------------------------------------ the term


def _module(term, **aug):
    torch.manual_seed(0)
    masker = BlockMasker(ratio=0.5, win_ch=2, win_tick=2)
    return SslModule(
        backbone=LinearBackbone(in_dim=1, hidden=8, out_dim=8),
        terms={"charge": ChargeTerm(weight=0.1), "instance_nce": term},
        augment=Augment(masker=masker, copies=2, **aug),
        teacher=NoTeacher(),
    )


@pytest.mark.parametrize("tap", ["out", "hidden"])
def test_every_row_the_backbone_emits_is_labelled_masked_ones_included(tap):
    """The fake backbone emits the visible pixels plus the injected masked ones, all pixels of
    the source image, so a join that read the view's meta would leave the masked half out."""
    m = _module(InstanceNceTerm(tap=tap, window_px=200))
    out = m.training_step(make_batch((60, 50), blob=True), ctx_for(m))
    assert out.scalars["nce_labelled"] == 1.0
    assert out.scalars["nce_anchors"] > 0 and out.loss.requires_grad


def test_a_cropper_an_unknown_tap_and_a_window_off_the_stride_are_refused():
    with pytest.raises(ValueError, match="cropper"):
        SslModule(
            backbone=LinearBackbone(),
            terms={"instance_nce": InstanceNceTerm()},
            augment=Augment(cropper=Cropper(image_w=64, image_h=48)),
            teacher=NoTeacher(),
        )
    with pytest.raises(ValueError, match="reads tap"):
        _module(InstanceNceTerm(tap="nowhere"))

    class Strided(LinearBackbone):
        TAP_STRIDE = {"enc0": 1, "hidden": 2}

    with pytest.raises(ValueError, match="multiple"):
        SslModule(
            backbone=Strided(),
            terms={"instance_nce": InstanceNceTerm(tap="hidden", window_px=63)},
            augment=Augment(masker=BlockMasker(ratio=0.5, win_ch=2, win_tick=2)),
            teacher=NoTeacher(),
        )
