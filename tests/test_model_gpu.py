"""The real backbone on a device: the one thing no CPU test can reach.

Sparse convolutions raise without CUDA, so injection through the actual U-Net -- tokens at
the skips changing where the decoder emits -- and ``SslModule`` over ``MinkUNetAttention``
are asserted here. ``wcfm test --gpu`` runs this suite.
"""

from __future__ import annotations

import random

import pytest

pytest.importorskip("torch")
pytest.importorskip("warpconvnet")

import torch  # noqa: E402

from wcfm.model.augment import Augment, BlockMasker, Cropper  # noqa: E402
from wcfm.model.backbones import Injection, InjectionGroup, MinkUNetAttention  # noqa: E402
from wcfm.model.modules import EmaTeacher, SslModule  # noqa: E402
from wcfm.model.terms import ChargeTerm, DinoTerm  # noqa: E402

from .fake_backbone import as_pairs, batch_loader, make_batch, rows_of  # noqa: E402

pytestmark = pytest.mark.gpu

W, H = 64, 64


@pytest.fixture
def device():
    return torch.device("cuda")


def scene(device):
    """Active structure, a hole punched in it, the hole as masked coordinates."""
    full = torch.tensor(
        [[c, t] for c in range(0, 64, 2) for t in range(0, 64, 2)], dtype=torch.int32
    )
    inside = (full[:, 0] >= 20) & (full[:, 0] < 40) & (full[:, 1] >= 20) & (full[:, 1] < 40)
    kept, removed = full[~inside], full[inside]
    from wcfm.data.voxels import voxels_from

    xs = voxels_from(
        kept.to(device),
        torch.ones(kept.shape[0], 1, device=device),
        torch.tensor([0, kept.shape[0]]),
    )
    return xs, removed.to(device)


def test_injected_coordinates_appear_in_the_output_and_are_reported(device):
    torch.manual_seed(0)
    m = MinkUNetAttention(encoding_range=64).to(device).eval()
    xs, removed = scene(device)
    inject = Injection([InjectionGroup(t, [removed], "masked", 1) for t in ("enc0", "enc1")])
    with torch.no_grad():
        plain = m(xs, None, ("enc0", "enc1", "dec_half"))
        bundle = m(xs, inject, ("enc0", "enc1", "dec_half"))
    out = as_pairs(bundle.out.coordinate_tensor)
    assert as_pairs(removed) <= out, "every masked coordinate has a feature in the output"
    assert as_pairs(plain.out.coordinate_tensor) == as_pairs(xs.coordinate_tensor)
    assert not (as_pairs(removed) & as_pairs(plain.out.coordinate_tensor))
    # taps report the encoder's own outputs, not the augmented skips
    assert as_pairs(bundle.taps["enc0"].coordinate_tensor) == as_pairs(
        plain.taps["enc0"].coordinate_tensor
    )
    # and the decoder's half-res stage grew by the injected half-res cells
    assert (
        bundle.taps["dec_half"].coordinate_tensor.shape[0]
        > plain.taps["dec_half"].coordinate_tensor.shape[0]
    )
    roles = {(g.tap, g.role, g.stride) for g in bundle.injected.groups}
    assert roles == {("enc0", "masked", 1), ("enc1", "masked", 2)}
    enc1 = next(g for g in bundle.injected.groups if g.tap == "enc1")
    assert as_pairs(enc1.coords[0]) == as_pairs(
        torch.div(removed, 2, rounding_mode="floor")
    ) - as_pairs(plain.taps["enc1"].coordinate_tensor)


def test_the_backbone_refuses_taps_and_roles_it_does_not_have(device):
    m = MinkUNetAttention(encoding_range=64, inject_roles=()).to(device)
    xs, removed = scene(device)
    with pytest.raises(ValueError, match="no tap"):
        m(xs, None, ("nowhere",))
    with pytest.raises(ValueError, match="cannot inject"):
        m(xs, Injection([InjectionGroup("enc0", [removed], "masked", 1)]))


def test_out_dim_and_width_flags_are_honoured(device):
    m = MinkUNetAttention(
        encoding_range=64, widths=(16, 16, 32, 32), out_dim=24, attention=False
    ).to(device)
    xs, _ = scene(device)
    with torch.no_grad():
        b = m(xs, None, ("bottleneck",))
    assert (
        b.out.feature_tensor.shape[1] == 24 and b.taps["bottleneck"].feature_tensor.shape[1] == 32
    )


def test_tokens_injected_at_the_input_pass_through_the_encoder(device):
    torch.manual_seed(0)
    m = MinkUNetAttention(encoding_range=64, inject_at="input").to(device).eval()
    xs, removed = scene(device)
    inject = Injection([InjectionGroup("enc0", [removed], "masked", 1)])
    with torch.no_grad():
        plain = m(xs, None, ("bottleneck",))
        bundle = m(xs, inject, ("enc0", "bottleneck"))
    assert as_pairs(removed) <= as_pairs(bundle.out.coordinate_tensor)
    assert as_pairs(removed) <= as_pairs(bundle.taps["enc0"].coordinate_tensor)
    # the hole holds whole stride-4 cells, which only the tokens can have created
    assert (
        bundle.taps["bottleneck"].coordinate_tensor.shape[0]
        > plain.taps["bottleneck"].coordinate_tensor.shape[0]
    )
    assert {(g.tap, g.role) for g in bundle.injected.groups} == {("enc0", "masked")}


@pytest.mark.parametrize("stage3, side, depth", [(False, 4, 1), (True, 8, 2)])
def test_without_a_decoder_each_pixel_carries_its_cell_on_the_input_rows(
    device, stage3, side, depth
):
    torch.manual_seed(0)
    m = (
        MinkUNetAttention(encoding_range=64, decoder="none", stage3=stage3, bottleneck_depth=depth)
        .to(device)
        .eval()
    )
    xs, removed = scene(device)
    with torch.no_grad():
        out = m(xs).out
    assert torch.equal(out.coordinate_tensor, xs.coordinate_tensor)
    assert torch.equal(out.offsets.cpu(), xs.offsets.cpu())
    _, cell = torch.unique(
        torch.div(xs.coordinate_tensor, side, rounding_mode="floor"), dim=0, return_inverse=True
    )
    first = torch.full((int(cell.max()) + 1,), -1, dtype=torch.long, device=device)
    first.scatter_reduce_(
        0, cell, torch.arange(cell.shape[0], device=device), "amin", include_self=False
    )
    feats = out.feature_tensor
    assert torch.equal(feats, feats[first[cell]]), "pixels of one cell must agree"
    assert not torch.equal(feats, feats[:1].expand_as(feats)), "every cell is the same"
    with pytest.raises(ValueError, match="no tap"):
        m(xs, None, ("dec_full",))
    with pytest.raises(ValueError, match="inject_at='input'"):
        m(xs, Injection([InjectionGroup("enc0", [removed], "masked", 1)]))


def test_stage3_with_the_unet_decoder_emits_per_pixel_on_the_input_rows(device):
    torch.manual_seed(0)
    m = MinkUNetAttention(encoding_range=64, stage3=True, bottleneck_depth=2).to(device).eval()
    xs, removed = scene(device)
    inject = Injection([InjectionGroup("enc0", [removed], "masked", 1)])
    with torch.no_grad():
        out = m(xs).out
        masked = m(xs, inject)
    assert as_pairs(out.coordinate_tensor) == as_pairs(xs.coordinate_tensor)
    assert as_pairs(removed) <= as_pairs(masked.out.coordinate_tensor)
    # unlike decoder='none', the pixels of one stride-8 cell do not all share a vector
    _, cell = torch.unique(
        torch.div(out.coordinate_tensor, 8, rounding_mode="floor"), dim=0, return_inverse=True
    )
    first = torch.full((int(cell.max()) + 1,), -1, dtype=torch.long, device=device)
    first.scatter_reduce_(
        0, cell, torch.arange(cell.shape[0], device=device), "amin", include_self=False
    )
    feats = out.feature_tensor
    assert not torch.equal(feats, feats[first[cell]])


def test_stage3_quarter_taps_share_the_encoders_rows(device):
    m = MinkUNetAttention(encoding_range=64, stage3=True).to(device).eval()
    xs, _ = scene(device)
    with torch.no_grad():
        taps = m(xs, None, ("enc2", "dec_quarter")).taps
    assert as_pairs(taps["dec_quarter"].coordinate_tensor) == as_pairs(
        taps["enc2"].coordinate_tensor
    )
    assert {t.feature_tensor.shape[1] for t in taps.values()} == {m.tap_dim("enc2")}


def test_qk_norm_flash_and_dense_paths_agree(device):
    torch.manual_seed(0)
    flash = MinkUNetAttention(encoding_range=64, qk_norm=True, bottleneck_depth=2).to(device)
    dense = MinkUNetAttention(
        encoding_range=64, qk_norm=True, bottleneck_depth=2, flash_attention=False
    ).to(device)
    dense.load_state_dict(flash.state_dict())
    xs, _ = scene(device)
    with torch.no_grad():
        a, b = flash.eval()(xs).out, dense.eval()(xs).out
    assert torch.equal(a.coordinate_tensor, b.coordinate_tensor)
    # flash runs q, k and v in fp16
    torch.testing.assert_close(a.feature_tensor, b.feature_tensor, rtol=2e-2, atol=2e-2)


def test_a_prenorm_bottleneck_with_silent_blocks_is_its_two_projections(device):
    """The identity path: with every block's attention and MLP output zeroed, a depth-8 stack
    is `out_proj(norm(in_proj(x)))`, and the encoder below it still receives a gradient."""
    torch.manual_seed(0)
    m = MinkUNetAttention(
        encoding_range=64, stage3=True, bottleneck_depth=8, bottleneck_prenorm=True
    ).to(device)
    b = m.bottleneck
    with torch.no_grad():
        for blk in b.blocks:
            for lin in (blk.attn.proj, blk.mlp[2]):
                lin.weight.zero_()
                lin.bias.zero_()
    xs, _ = scene(device)
    with torch.no_grad():
        taps = m.eval()(xs, None, ("bottleneck", "bottleneck_attn")).taps
        direct = b.out_proj(b.norm(b.in_proj(taps["bottleneck"])))
    torch.testing.assert_close(direct.feature_tensor, taps["bottleneck_attn"].feature_tensor)
    m.train()(xs).out.feature_tensor.square().sum().backward()
    assert m.conv3[0].weight.grad.abs().sum() > 0


def test_the_plain_decoder_emits_on_the_input_rows(device):
    m = MinkUNetAttention(encoding_range=64, decoder="plain").to(device).eval()
    xs, removed = scene(device)
    with torch.no_grad():
        b = m(xs, None, ("dec_half",))
    assert as_pairs(b.out.coordinate_tensor) == as_pairs(xs.coordinate_tensor)
    with pytest.raises(ValueError, match="inject_at='input'"):
        m(xs, Injection([InjectionGroup("enc0", [removed], "masked", 1)]))


def _module(**backbone):
    random.seed(0)
    torch.manual_seed(0)
    return SslModule(
        backbone=MinkUNetAttention(encoding_range=64, **backbone),
        terms={
            "dino": DinoTerm(
                score_injected=True, proj_head={"hidden_dim": 32, "output_dim": 16, "n_layers": 2}
            ),
            "charge": ChargeTerm(weight=0.1),
        },
        augment=Augment(
            cropper=Cropper(
                image_w=W, image_h=H, n_global=1, n_local=1, min_active_pixels=5, blur_sigma_px=2.0
            ),
            masker=BlockMasker(ratio=0.4, win_ch=2, win_tick=2),
        ),
        teacher=EmaTeacher(0.9, 1.0),
    )


@pytest.mark.parametrize(
    "inject_at, decoder",
    [("skips", "unet"), ("input", "unet"), ("input", "plain"), ("input", "none")],
)
def test_hybrid_plus_charge_trains_on_the_real_backbone(shared_tmp, inject_at, decoder):
    """Three steps of the real model through the Trainer at `32-true`, the one precision
    `MinkUNetAttention` runs at, for every place a token can enter. The masked token moving off
    its initial value is the gradient having reached it."""
    from lightning_fabric import Fabric

    from wcfm.engine.trainer import Trainer

    from .test_engine import cfg

    module = _module(decoder=decoder, inject_at=inject_at)
    token = module.backbone.tokens["enc0__masked"]
    before = token.detach().clone()
    trainer = Trainer(
        cfg(shared_tmp, optim__epochs=1, metrics__step_cadence=1, run__precision="32-true"),
        module,
        fabric=Fabric(accelerator="cuda", devices=1, precision="32-true"),
        loader=batch_loader(steps=3, counts=(300, 250), width=W, height=H, blob=True),
        run_dir=shared_tmp / f"gpu_{inject_at}_{decoder}",
    )
    result = trainer.fit()
    assert result["steps"] == 3 and result["skipped_nonfinite"] == 0
    assert not torch.equal(token.detach().cpu(), before.cpu()), "the token received no gradient"


def test_region_scene_charge_target_alignment(device):
    """The charge head is read at exactly the masked coordinates; a miss would raise."""
    torch.manual_seed(0)
    b = make_batch((200,), width=W, height=H, blob=True)
    b = b.to(device)
    m = SslModule(
        backbone=MinkUNetAttention(encoding_range=64),
        terms={"charge": ChargeTerm(weight=1.0)},
        augment=Augment(masker=BlockMasker(ratio=0.4, win_ch=2, win_tick=2)),
    ).to(device)

    from wcfm.engine.protocol import StepContext

    ctx = StepContext(
        step=0,
        epoch=1,
        device=device,
        module=m,
        all_reduce=lambda x, **k: x,
    )
    out = m.training_step(b, ctx)
    assert torch.isfinite(torch.tensor(out.scalars["loss_charge"]))
    assert rows_of(b.voxels, 0).shape[0] == 200


def test_term_gradients_refuse_a_sparse_conv_backbone(device):
    """warpconvnet's sparse-conv backward frees its kernel map, so every `autograd.grad` after
    the first over one forward gets `None` through the convolutions and the per-term vectors
    come out wrong without an error. `term_gradients` refuses such a backbone, and
    `training_step` leaves `last_term_gradients` unset so the engine skips `TermGrad`.
    """
    module = _module().to(device)
    batch = make_batch(counts=(300, 250), width=W, height=H, blob=True).to(device)
    with pytest.raises(ValueError, match="kernel map"):
        module.term_gradients(batch)

    from wcfm.engine.protocol import StepContext

    ctx = StepContext(
        step=0,
        epoch=1,
        device=device,
        module=module,
        all_reduce=lambda x, **k: x,
        extra={"collect_term_gradients": True},
    )
    out = module.training_step(batch, ctx)
    assert module.last_term_gradients is None
    out.loss.backward()
    assert any(p.grad is not None for p in module.backbone.conv0.parameters())


# ------------------------------------------------------------------- generative occupancy


def test_the_grown_base_is_the_real_bottlenecks_coordinates(device):
    """`OccupancyTerm` grows candidates before the forward from `unique(visible // 8)`; that
    is only the bottleneck's support if the strided stages floor-divide and attention keeps
    the coordinates. Asserted on the real backbone, two images, one with a hole."""
    from wcfm.data.voxels import voxels_from

    m = MinkUNetAttention(encoding_range=64, stage3=True, bottleneck_depth=2).to(device).eval()
    xs, _ = scene(device)
    other = torch.tensor([[3, 60], [17, 9], [63, 0], [40, 41]], dtype=torch.int32, device=device)
    coords = torch.cat([xs.coordinate_tensor, other])
    n0 = xs.coordinate_tensor.shape[0]
    ones = torch.ones(coords.shape[0], 1, device=device)
    two = voxels_from(coords, ones, torch.tensor([0, n0, coords.shape[0]]))
    with torch.no_grad():
        bott = m(two, None, ("bottleneck_attn",)).taps["bottleneck_attn"]
    for b in range(2):
        want = torch.unique(torch.div(rows_of(two, b), 8, rounding_mode="floor"), dim=0)
        assert as_pairs(rows_of(bott, b)) == as_pairs(want)


def test_enc2_injection_reaches_the_quarter_stage_and_is_reported(device):
    torch.manual_seed(0)
    m = (
        MinkUNetAttention(
            encoding_range=64, stage3=True, inject_roles=("masked", "candidate"), inject_enc2=True
        )
        .to(device)
        .eval()
    )
    xs, removed = scene(device)
    inject = Injection([InjectionGroup(t, [removed], "masked", 1) for t in ("enc0", "enc2")])
    with torch.no_grad():
        plain = m(xs, None, ("dec_quarter",))
        bundle = m(xs, inject, ("dec_quarter",))
    quarter = as_pairs(bundle.taps["dec_quarter"].coordinate_tensor)
    assert as_pairs(torch.div(removed, 4, rounding_mode="floor")) <= quarter
    assert len(quarter) > len(as_pairs(plain.taps["dec_quarter"].coordinate_tensor))
    assert {(g.tap, g.stride) for g in bundle.injected.groups} == {("enc0", 1), ("enc2", 4)}
    assert as_pairs(removed) <= as_pairs(bundle.out.coordinate_tensor)


@pytest.mark.parametrize("grow_enc2", [False, True])
def test_grown_candidates_have_a_quarter_parent_only_with_grow_enc2(device, grow_enc2):
    """With `grow_enc2` every `dec_half` row's `// 2` is a `dec_quarter` row, so the
    transposed convolution hands each candidate a parent; without it the grown ring around the
    hole has none."""
    from wcfm.model.augment.masking import MaskResult
    from wcfm.model.augment.views import View
    from wcfm.model.terms import OccupancyTerm

    torch.manual_seed(0)
    m = (
        MinkUNetAttention(
            encoding_range=64, stage3=True, inject_roles=("masked", "candidate"), inject_enc2=True
        )
        .to(device)
        .eval()
    )
    term = OccupancyTerm(candidates="grown", grow_iters=3, grow_enc2=grow_enc2)
    term.build(m)
    xs, removed = scene(device)
    mask = MaskResult(
        student=xs,
        keep=torch.ones(0),
        masked_coords=[removed],
        masked_feats=[torch.ones(removed.shape[0], 1, device=device)],
    )
    view = View(voxels=xs, clean=xs, is_global=True, mask=mask)
    with torch.no_grad():
        bundle = m(xs, term.injection_request(view), ("dec_quarter", "dec_half"))
    half = bundle.taps["dec_half"].coordinate_tensor
    parents = as_pairs(torch.div(half, 2, rounding_mode="floor"))
    quarter = as_pairs(bundle.taps["dec_quarter"].coordinate_tensor)
    placed = {(g.tap, g.stride, g.role) for g in bundle.injected.groups}
    assert ("enc1", 2, "candidate") in placed
    assert (("enc2", 4, "candidate") in placed) == grow_enc2
    assert (parents <= quarter) == grow_enc2


@pytest.mark.parametrize(
    "charge_taps, grow_enc2, token_norm, used",
    [
        (("enc0", "enc2"), False, False, ("enc0__masked", "enc2__masked", "enc1__candidate")),
        (("enc0",), True, False, ("enc0__masked", "enc1__candidate", "enc2__candidate")),
        (("enc0",), True, True, ("enc0__masked", "enc1__candidate", "enc2__candidate")),
    ],
    ids=["masked_enc2", "grow_enc2", "grow_enc2_token_norm"],
)
def test_grown_occupancy_with_charge_trains_on_the_real_backbone(
    shared_tmp, charge_taps, grow_enc2, token_norm, used
):
    """Charge at the masked pixels plus grown occupancy on three region-wiped copies, through
    the Trainer, with the stride-4 skip given either the `masked` token at the removed pixels or
    the grown candidates' parents. Every token a term uses must move."""
    from lightning_fabric import Fabric

    from wcfm.engine.trainer import Trainer
    from wcfm.model.augment import RegionMasker
    from wcfm.model.modules import NoTeacher
    from wcfm.model.terms import OccupancyTerm

    from .test_engine import cfg

    random.seed(0)
    torch.manual_seed(0)
    module = SslModule(
        backbone=MinkUNetAttention(
            encoding_range=64,
            stage3=True,
            bottleneck_depth=2,
            inject_roles=("masked", "candidate"),
            inject_enc2=True,
            token_norm=token_norm,
        ),
        terms={
            "charge": ChargeTerm(weight=2.0, inject_taps=charge_taps),
            "occupancy": OccupancyTerm(
                weight=0.3, candidates="grown", grow_iters=3, grow_enc2=grow_enc2
            ),
        },
        augment=Augment(
            masker=RegionMasker(image_w=W, image_h=H, cell_w=16, cell_h=25, wipe_max=0.5),
            copies=3,
        ),
        teacher=NoTeacher(),
    )
    before = {k: module.backbone.tokens[k].detach().clone() for k in used}
    trainer = Trainer(
        cfg(shared_tmp, optim__epochs=1, metrics__step_cadence=1, run__precision="32-true"),
        module,
        fabric=Fabric(accelerator="cuda", devices=1, precision="32-true"),
        loader=batch_loader(steps=3, counts=(300, 250), width=W, height=H, blob=True),
        run_dir=shared_tmp / f"gpu_mae_grown_{int(grow_enc2)}{int(token_norm)}",
    )
    result = trainer.fit()
    assert result["steps"] == 3 and result["skipped_nonfinite"] == 0
    for k in used:
        assert not torch.equal(module.backbone.tokens[k].detach().cpu(), before[k].cpu()), k


@pytest.mark.parametrize("occ", ["FullOccupancyTerm", "BlockOccupancyTerm"])
def test_dense_cells_injected_at_the_input_train_charge_and_occupancy(shared_tmp, occ):
    """Direction A: a `candidate` token at every pixel of every wiped cell, entering after
    `conv0`; occupancy per pixel at `dec_full`, or per 2x2 block at `dec_half`; charge places
    no token and reads the rows the grid created. 16x25 cells do not tile the 64x64 canvas, so
    partial cells are clipped."""
    from lightning_fabric import Fabric

    from wcfm.engine.trainer import Trainer
    from wcfm.model import terms
    from wcfm.model.augment import RegionMasker
    from wcfm.model.modules import NoTeacher

    from .test_engine import cfg

    random.seed(0)
    torch.manual_seed(0)
    module = SslModule(
        backbone=MinkUNetAttention(
            encoding_range=64,
            stage3=True,
            bottleneck_depth=2,
            inject_roles=("candidate",),
            inject_at="input",
            bottleneck_prenorm=True,
            token_norm=True,
        ),
        terms={
            "charge": ChargeTerm(weight=2.0, inject=False),
            "occupancy": getattr(terms, occ)(weight=0.3, candidates="dense"),
        },
        augment=Augment(
            masker=RegionMasker(
                image_w=W,
                image_h=H,
                cell_w=16,
                cell_h=25,
                wipe_max=0.5,
                build_candidates=True,
                cand_stride=1,
            ),
        ),
        teacher=NoTeacher(),
    )
    before = module.backbone.tokens["enc0__candidate"].detach().clone()
    trainer = Trainer(
        cfg(shared_tmp, optim__epochs=1, metrics__step_cadence=1, run__precision="32-true"),
        module,
        fabric=Fabric(accelerator="cuda", devices=1, precision="32-true"),
        loader=batch_loader(steps=3, counts=(300, 250), width=W, height=H, blob=True),
        run_dir=shared_tmp / f"gpu_mae_dense_input_{occ}",
    )
    result = trainer.fit()
    assert result["steps"] == 3 and result["skipped_nonfinite"] == 0
    assert not torch.equal(module.backbone.tokens["enc0__candidate"].detach().cpu(), before.cpu())
    import json

    rows = [
        json.loads(line)
        for line in (shared_tmp / f"gpu_mae_dense_input_{occ}" / "metrics" / "step.jsonl")
        .read_text()
        .splitlines()
    ]
    assert all("charge_missed" in r and "loss_occ" in r for r in rows)
    assert all(r["occ_dropped"] == 0 and r["occ_candidates"] > 0 for r in rows)


@pytest.mark.parametrize("read", ["out", "out+bottleneck_attn"])
def test_supervised_pid_trains_on_the_real_backbone(shared_tmp, read):
    """The whole image in, no masker: `out` is on the input rows in their order, which is
    the join `PidTerm` relies on. A joined read upcasts the stride-8 bottleneck onto them."""
    import numpy as np
    from lightning_fabric import Fabric
    from torch.utils.data import DataLoader

    from wcfm.engine.trainer import Trainer
    from wcfm.model.modules import NoTeacher
    from wcfm.model.terms import PidTerm

    from .test_engine import cfg

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    batches = []
    for seed in range(3):
        b = make_batch((300, 250), width=W, height=H, seed=seed, blob=True)
        b.meta["pixel_labels"] = [
            rng.integers(0, 7, len(x)).astype(np.int8) for x in b.meta["pixel_labels"]
        ]
        batches.append(b)
    module = SslModule(
        backbone=MinkUNetAttention(
            encoding_range=64,
            stage3=True,
            bottleneck_depth=2,
            inject_roles=("masked", "candidate"),
            inject_at="input",
            bottleneck_prenorm=True,
            token_norm=True,
        ),
        terms={"pid": PidTerm(read=read)},
        augment=Augment(),
        teacher=NoTeacher(),
    )
    backbone = module.backbone
    width = backbone.out_dim + (backbone.tap_dim("bottleneck_attn") if "+" in read else 0)
    assert module.terms["pid"].head.block.weight.shape[1] == width
    before = module.terms["pid"].head.block.weight.detach().clone()
    trainer = Trainer(
        cfg(shared_tmp, optim__epochs=1, metrics__step_cadence=1, run__precision="32-true"),
        module,
        fabric=Fabric(accelerator="cuda", devices=1, precision="32-true"),
        loader=DataLoader(batches, batch_size=None, shuffle=False),
        run_dir=shared_tmp / f"gpu_pid_{read.replace('+', '_')}",
    )
    result = trainer.fit()
    assert result["steps"] == 3 and result["skipped_nonfinite"] == 0
    after = module.terms["pid"].head.block.weight.detach()
    assert not torch.equal(after.cpu(), before.cpu())


def test_instance_nce_reads_every_row_of_out_on_the_real_backbone(device):
    """At `out` every row is a pixel of the source (visible, or injected at a masked pixel), so
    every row is labelled, and the term's loss reaches the backbone through the one backward."""
    from wcfm.model.augment import RegionMasker
    from wcfm.model.modules import NoTeacher
    from wcfm.model.terms import InstanceNceTerm, OccupancyTerm

    from .test_model_ssl import ctx_for

    random.seed(0)
    torch.manual_seed(0)
    module = SslModule(
        backbone=MinkUNetAttention(
            encoding_range=64,
            stage3=True,
            bottleneck_depth=2,
            bottleneck_prenorm=True,
            inject_roles=("masked", "candidate"),
        ),
        terms={
            "charge": ChargeTerm(weight=2.0),
            "occupancy": OccupancyTerm(weight=0.3, candidates="grown", grow_iters=3),
            "instance_nce": InstanceNceTerm(window_px=128),
        },
        augment=Augment(
            masker=RegionMasker(image_w=W, image_h=H, cell_w=16, cell_h=25, wipe_max=0.5),
        ),
        teacher=NoTeacher(),
    ).to(device)
    batch = make_batch((300, 250), width=W, height=H, blob=True).to(device)
    out = module.training_step(batch, ctx_for(module))
    assert out.scalars["nce_labelled"] == 1.0
    assert out.scalars["nce_anchors"] > 0 and torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in module.backbone.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
