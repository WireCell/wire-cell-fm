"""Role-typed injection: the coordinate arithmetic in front of every backbone.

``project_coords`` carries the old repo's ``test_maskproj_keys.py``: the key-wrap bug where a
masked coordinate to the right of every skip coordinate was silently dropped as a duplicate,
leaving no token there. ``inject_into_skip`` is new and is what the union of terms relies on.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("warpconvnet")

import torch  # noqa: E402
from warpconvnet.geometry.coords.integer import IntCoords  # noqa: E402
from warpconvnet.geometry.features.cat import CatFeatures  # noqa: E402
from warpconvnet.geometry.types.voxels import Voxels  # noqa: E402

from wcfm.data.voxels import upcast  # noqa: E402
from wcfm.model.backbones import (  # noqa: E402
    Injection,
    InjectionGroup,
    MinkUNetAttention,
    inject_into_skip,
    project_coords,
)

from .fake_backbone import as_pairs  # noqa: E402

pytestmark = pytest.mark.stack


def skip_of(coords, feats=None, stride=None) -> Voxels:
    coords = torch.as_tensor(coords, dtype=torch.int32)
    offsets = torch.tensor([0, coords.shape[0]], dtype=torch.int64)
    feats = torch.zeros(coords.shape[0], 4) if feats is None else feats
    return Voxels(
        batched_coordinates=IntCoords(coords, offsets=offsets, tensor_stride=stride),
        batched_features=CatFeatures(feats, offsets=offsets),
        offsets=offsets,
    )


# --------------------------------------------------------------------- project_coords


def test_a_far_right_coordinate_is_not_swallowed_by_a_key_wrap():
    """(100, 0) sets the skip's largest x; (105, 3) wraps onto (3, 4)'s key if W is sized from
    the skip alone: 3*102+105 == 4*102+3."""
    skip = skip_of([[100, 0], [3, 4], [7, 9]])
    out = project_coords([torch.tensor([[105, 3]])], skip, 1)[0]
    assert (105, 3) in as_pairs(out), "dropped as a duplicate it is not"


def test_a_real_duplicate_is_still_dropped():
    skip = skip_of([[100, 0], [3, 4], [7, 9]])
    out = as_pairs(project_coords([torch.tensor([[7, 9], [105, 3]])], skip, 1)[0])
    assert (7, 9) not in out and (105, 3) in out


def test_projection_floor_divides_and_dedupes():
    skip = skip_of([[50, 0], [1, 2]])
    out = project_coords([torch.tensor([[211, 7], [210, 6]])], skip, 2)[0]
    # both land on (105, 3): one row, not two
    assert as_pairs(out) == {(105, 3)} and out.shape[0] == 1


def test_empty_inputs_do_not_raise():
    skip = skip_of([[5, 5]])
    assert project_coords([torch.zeros(0, 2, dtype=torch.int64)], skip, 1)[0].shape[0] == 0
    empty_skip = skip_of(torch.zeros(0, 2))
    out = project_coords([torch.tensor([[3, 4]])], empty_skip, 1)
    assert isinstance(out, list) and as_pairs(out[0]) == {(3, 4)}


def test_a_request_list_longer_than_the_skip_is_truncated_to_its_offsets():
    """WarpConvNet's strided conv drops trailing empty images from its offsets."""
    skip = skip_of([[1, 1]])  # B = 1
    out = project_coords([torch.tensor([[2, 2]]), torch.tensor([[9, 9]])], skip, 1)
    assert len(out) == 1


# -------------------------------------------------------------------- inject_into_skip


def _tokens(dim=4):
    return {"masked": torch.full((dim,), 7.0), "candidate": torch.full((dim,), -3.0)}


def test_injected_rows_carry_their_roles_token_and_the_skip_keeps_its_rows():
    skip = skip_of([[1, 1], [2, 2]], feats=torch.ones(2, 4))
    inj = Injection([InjectionGroup("enc0", [torch.tensor([[5, 5], [6, 6]])], "masked", 1)])
    aug, injected = inject_into_skip(skip, "enc0", 1, inj, _tokens())
    assert as_pairs(aug.coordinate_tensor) == {(1, 1), (2, 2), (5, 5), (6, 6)}
    feats = aug.feature_tensor
    assert torch.equal(feats[:2], torch.ones(2, 4)), "the skip's own rows are untouched"
    assert torch.equal(feats[2:], torch.full((2, 4), 7.0)), "injected rows are the token"
    assert len(injected) == 1 and injected[0].role == "masked" and injected[0].stride == 1
    assert as_pairs(injected[0].coords[0]) == {(5, 5), (6, 6)}


def test_a_coordinate_the_skip_already_has_is_not_injected_and_is_reported_absent():
    skip = skip_of([[1, 1], [2, 2]])
    inj = Injection([InjectionGroup("enc0", [torch.tensor([[2, 2], [5, 5]])], "masked", 1)])
    aug, injected = inject_into_skip(skip, "enc0", 1, inj, _tokens())
    assert aug.coordinate_tensor.shape[0] == 3, "(2, 2) must not be doubled"
    assert as_pairs(injected[0].coords[0]) == {(5, 5)}, "the report is what was placed"


def test_two_terms_requesting_the_same_role_get_one_token_per_coordinate():
    """DINO and charge both ask for the masked coordinates: union, not two copies."""
    skip = skip_of([[1, 1]])
    a = InjectionGroup("enc0", [torch.tensor([[5, 5], [6, 6]])], "masked", 1)
    b = InjectionGroup("enc0", [torch.tensor([[6, 6], [7, 7]])], "masked", 1)
    aug, injected = inject_into_skip(skip, "enc0", 1, Injection([a, b]), _tokens())
    assert as_pairs(aug.coordinate_tensor) == {(1, 1), (5, 5), (6, 6), (7, 7)}
    assert aug.coordinate_tensor.shape[0] == 4
    assert len(injected) == 1


def test_two_roles_at_one_tap_get_distinct_tokens():
    skip = skip_of([[1, 1]], feats=torch.zeros(1, 4))
    m = InjectionGroup("enc1", [torch.tensor([[4, 4]])], "masked", 2)
    c = InjectionGroup("enc1", [torch.tensor([[9, 9]])], "candidate", 2)
    aug, injected = inject_into_skip(skip, "enc1", 2, Injection([m, c]), _tokens())
    rows = {
        tuple(int(v) for v in xy): float(f[0])
        for xy, f in zip(aug.coordinate_tensor, aug.feature_tensor, strict=True)
    }
    assert rows[(4, 4)] == 7.0 and rows[(9, 9)] == -3.0
    assert {g.role for g in injected} == {"masked", "candidate"}


def test_the_same_coordinate_under_two_roles_is_refused():
    """Two questions, one token: the design hole role typing exists to close. Stage 4 decides
    what the union does; until then it is an error, not a silent choice."""
    skip = skip_of([[1, 1]])
    m = InjectionGroup("enc1", [torch.tensor([[4, 4]])], "masked", 2)
    c = InjectionGroup("enc1", [torch.tensor([[4, 4]])], "candidate", 2)
    with pytest.raises(ValueError, match="two roles"):
        inject_into_skip(skip, "enc1", 2, Injection([m, c]), _tokens())


def test_full_res_masked_coordinates_project_onto_the_half_res_skip():
    """The DINO/charge request is at stride 1; the enc1 skip is at stride 2."""
    skip = skip_of([[0, 0]], stride=(2, 2))
    m = InjectionGroup("enc1", [torch.tensor([[10, 10], [11, 11], [20, 21]])], "masked", 1)
    aug, injected = inject_into_skip(skip, "enc1", 2, Injection([m]), _tokens())
    assert as_pairs(injected[0].coords[0]) == {(5, 5), (10, 10)}, "floor-divided and deduped"
    assert injected[0].stride == 2, "reported in the tap's units"
    assert aug.batched_coordinates.tensor_stride == (2, 2), "the skip's stride is preserved"


def test_a_stride_that_does_not_divide_the_tap_is_refused():
    skip = skip_of([[0, 0]])
    g = InjectionGroup("enc1", [torch.tensor([[4, 4]])], "masked", 4)
    with pytest.raises(ValueError, match="not divisible"):
        inject_into_skip(skip, "enc1", 2, Injection([g]), _tokens())


def test_nothing_requested_at_this_tap_returns_the_skip_itself():
    skip = skip_of([[1, 1]])
    inj = Injection([InjectionGroup("enc1", [torch.tensor([[4, 4]])], "masked", 1)])
    aug, injected = inject_into_skip(skip, "enc0", 1, inj, _tokens())
    assert aug is skip and injected == []


def test_injection_group_rejects_an_unknown_role():
    with pytest.raises(ValueError, match="unknown injection role"):
        InjectionGroup("enc0", [], "occupied", 1)


def test_merge_of_nothing_is_none():
    assert Injection.merge([None, None]) is None
    g = InjectionGroup("enc0", [torch.zeros(0, 2)], "masked", 1)
    merged = Injection.merge([None, Injection([g]), Injection([g])])
    assert merged is not None and len(merged.groups) == 2


def images_of(*coords_per_image, width=1) -> Voxels:
    """Several images; each row's features are its global row index, repeated `width` times."""
    coords = torch.cat([torch.as_tensor(c, dtype=torch.int32) for c in coords_per_image])
    counts = torch.tensor([len(c) for c in coords_per_image], dtype=torch.int64)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)])
    feats = torch.arange(coords.shape[0], dtype=torch.float32).unsqueeze(1).repeat(1, width)
    return Voxels(
        batched_coordinates=IntCoords(coords, offsets=offsets),
        batched_features=CatFeatures(feats, offsets=offsets),
        offsets=offsets,
    )


def test_upcast_gives_each_fine_row_its_parent_in_the_fine_order():
    fine = images_of([[9, 1], [0, 0], [3, 3], [4, 0]], [[1, 1], [8, 8]])
    coarse = images_of([[1, 0], [0, 0], [2, 0]], [[2, 2], [0, 0]], width=3)
    got = upcast(coarse, fine, 4)[:, 0].tolist()
    # [1, 1] in image 1 floors to [0, 0], which is image 1's own parent, not image 0's
    assert got == [2.0, 1.0, 1.0, 0.0, 4.0, 3.0]
    assert upcast(coarse, fine, 4).shape == (6, 3)


def test_upcast_raises_on_a_row_without_a_parent_and_handles_a_trailing_empty_image():
    fine = images_of([[0, 0]], [[5, 5]])
    with pytest.raises(RuntimeError, match="no parent"):
        upcast(images_of([[0, 0]], [[0, 0]]), fine, 4)
    # a strided conv drops a trailing empty image from its offsets; the fine map has none there
    assert upcast(images_of([[0, 0]]), images_of([[1, 2]], []), 4).tolist() == [[0.0]]


def test_idw_upcast_leans_toward_the_neighbouring_cell_and_matches_parent_inside_one():
    """A pixel at the centre of a cell with no coarse neighbour takes its parent's features;
    near the edge shared with a present neighbour the average moves toward that neighbour,
    weighted by inverse distance between centres, and a neighbour off the canvas is ignored."""
    coarse = images_of([[0, 0], [1, 0]])  # features 0 and 1, cells of 4x4 pixels
    fine = images_of([[1, 1], [3, 1], [4, 1]])
    parent = upcast(coarse, fine, 4)[:, 0].tolist()
    idw = upcast(coarse, fine, 4, "idw")[:, 0]
    assert parent == [0.0, 0.0, 1.0]
    assert 0.0 < idw[0] < idw[1] < 0.5 < idw[2] < 1.0
    # pixel (3, 1): centre (3.5, 1.5); cell centres (2, 2) and (6, 2)
    d_own, d_nb = (1.5**2 + 0.5**2) ** 0.5, (2.5**2 + 0.5**2) ** 0.5
    w_own, w_nb = 1 / (d_own + 1e-3), 1 / (d_nb + 1e-3)
    assert abs(float(idw[1]) - w_nb / (w_own + w_nb)) < 1e-5
    with pytest.raises(ValueError, match="upcast mode"):
        upcast(coarse, fine, 4, "bilinear")


def test_bf16_autocast_is_refused():
    """The refusal comes before the first convolution, so the CPU reaches it; without autocast
    or under fp16 the forward goes on to the convolution, which wants CUDA."""
    m = MinkUNetAttention(encoding_range=64)
    xs = images_of([[1, 1], [2, 2]])
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(RuntimeError, match="bf16"):
        m(xs)
    for ctx in (torch.autocast("cpu", enabled=False), torch.autocast("cpu", dtype=torch.float16)):
        with ctx, pytest.raises(AssertionError, match="CUDA"):
            m(xs)


def test_bottleneck_depth_and_stage3_build_what_they_say():
    """Depth 1 keeps the `bottleneck.*` keys every existing checkpoint has; `stage3` moves the
    bottleneck taps to stride 8 on the instance only, and gives a decoder the stage back."""
    one = MinkUNetAttention(encoding_range=64, decoder="none")
    assert any(k.startswith("bottleneck.attn.") for k in one.state_dict())
    deep = MinkUNetAttention(encoding_range=64, decoder="none", bottleneck_depth=3)
    assert {k.split(".")[1] for k in deep.state_dict() if k.startswith("bottleneck.")} == {
        "0",
        "1",
        "2",
    }
    s3 = MinkUNetAttention(encoding_range=64, decoder="none", stage3=True)
    assert s3.TAP_STRIDE["bottleneck_attn"] == 8 and s3.TAP_STRIDE["enc1"] == 2
    assert s3.TAPS == ("enc0", "enc1", "enc2", "bottleneck", "bottleneck_attn")
    assert s3.TAP_STRIDE["enc2"] == 4 and s3.tap_dim("enc2") == 64
    assert s3.INJECT_TAPS == ("enc0", "enc1")
    assert MinkUNetAttention.TAP_STRIDE["bottleneck_attn"] == 4
    assert MinkUNetAttention(encoding_range=64).TAPS == MinkUNetAttention.TAPS
    assert any(k.startswith("block3.") for k in s3.state_dict())
    assert not any(k.startswith(("convtr4.", "block5.")) for k in s3.state_dict())
    s3_unet = MinkUNetAttention(encoding_range=64, stage3=True)
    assert {k.split(".")[0] for k in s3_unet.state_dict()} >= {"block3", "convtr4", "block5"}
    assert s3_unet.TAPS[-3:] == ("dec_quarter", "dec_half", "dec_full")
    assert s3_unet.TAP_STRIDE["dec_quarter"] == 4 and s3_unet.tap_dim("dec_quarter") == 64
    one_params = sum(p.numel() for p in MinkUNetAttention(encoding_range=64).parameters())
    s3_params = sum(p.numel() for p in s3_unet.parameters())
    stage_params = sum(
        p.numel()
        for m in (s3_unet.conv3, s3_unet.block3, s3_unet.convtr4, s3_unet.block5)
        for p in m.parameters()
    )
    assert s3_params == one_params + stage_params
    with pytest.raises(ValueError, match="bottleneck_depth"):
        MinkUNetAttention(encoding_range=64, bottleneck_depth=0)


def test_bottleneck_prenorm_is_one_stack_between_two_projections():
    """On, the blocks carry no projections and the stack holds one on each side at any depth;
    outside the bottleneck the network is the stream-norm one. The identity path itself is
    pinned by `test_a_prenorm_bottleneck_with_silent_blocks_is_its_two_projections`."""
    kw = dict(encoding_range=64, decoder="none", bottleneck_depth=3)
    stream = MinkUNetAttention(**kw)
    pre = MinkUNetAttention(**kw, bottleneck_prenorm=True)
    keys = [k.split(".") for k in pre.state_dict() if k.startswith("bottleneck.")]
    assert {k[1] for k in keys} == {"in_proj", "blocks", "norm", "out_proj"}
    assert {k[2] for k in keys if k[1] == "blocks"} == {"0", "1", "2"}
    assert not any(n in ("pre_proj", "post_proj") for k in keys for n in k)

    def rest(m):
        return {k: v.shape for k, v in m.state_dict().items() if not k.startswith("bottleneck.")}

    assert rest(pre) == rest(stream)
    with pytest.raises(ValueError, match="needs attention"):
        MinkUNetAttention(encoding_range=64, attention=False, bottleneck_prenorm=True)


def test_inject_enc2_adds_a_stride4_site_and_its_tokens_only_when_asked():
    """Off, a stage3 backbone holds no `enc2` tokens, so its existing checkpoints load
    strictly; on, `enc2` is an injection site with one token per role at its width."""
    roles = ("masked", "candidate")
    off = MinkUNetAttention(encoding_range=64, stage3=True, inject_roles=roles)
    assert off.INJECT_TAPS == ("enc0", "enc1")
    assert not any(k.startswith("tokens.enc2") for k in off.state_dict())
    on = MinkUNetAttention(encoding_range=64, stage3=True, inject_roles=roles, inject_enc2=True)
    assert on.INJECT_TAPS == ("enc0", "enc1", "enc2")
    assert {k for k in on.state_dict() if k.startswith("tokens.enc2")} == {
        "tokens.enc2__masked",
        "tokens.enc2__candidate",
    }
    assert on.tokens["enc2__masked"].shape[0] == on.tap_dim("enc2")
    # the tokens are built after the network, so every other parameter starts the same
    torch.manual_seed(0)
    a = MinkUNetAttention(encoding_range=64, stage3=True, inject_roles=roles).state_dict()
    torch.manual_seed(0)
    b = MinkUNetAttention(
        encoding_range=64, stage3=True, inject_roles=roles, inject_enc2=True
    ).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError, match="needs stage3"):
        MinkUNetAttention(encoding_range=64, inject_enc2=True)


def test_token_norm_fixes_every_token_at_root_width_and_keeps_its_gradient():
    """With `token_norm` each token reaches the skip at norm √width whatever its stored norm,
    and the stored vector still receives a gradient (its direction is learned)."""
    roles = ("masked", "candidate")
    m = MinkUNetAttention(
        encoding_range=64, stage3=True, inject_roles=roles, inject_enc2=True, token_norm=True
    )
    m.tokens["enc2__candidate"].data.mul_(40.0)
    for tap in ("enc0", "enc1", "enc2"):
        for role, t in m._tokens_at(tap).items():
            assert torch.isclose(t.norm(), torch.tensor(m.tap_dim(tap) ** 0.5)), (tap, role)
    probe = torch.randn(m.tap_dim("enc2"))
    (m._tokens_at("enc2")["candidate"] @ probe).backward()
    assert m.tokens["enc2__candidate"].grad.abs().sum() > 0
    free = MinkUNetAttention(encoding_range=64, stage3=True, inject_roles=roles, inject_enc2=True)
    assert free._tokens_at("enc2")["candidate"].norm() < 1.0
    assert set(free.state_dict()) == set(m.state_dict())


def test_zero_roles_inject_a_fixed_zero_vector_with_no_parameter():
    """A role in `zero_roles` has no token parameter at any skip, reaches the skip as zeros (also
    under `token_norm`), and leaves the other roles' tokens learned; an unknown role is refused."""
    roles = ("masked", "candidate")
    m = MinkUNetAttention(
        encoding_range=64,
        stage3=True,
        inject_roles=roles,
        inject_enc2=True,
        token_norm=True,
        zero_roles=["candidate"],
    )
    assert not any("candidate" in k for k in m.state_dict())
    for tap in ("enc0", "enc1", "enc2"):
        tokens = m._tokens_at(tap)
        assert tokens["candidate"].shape == (m.tap_dim(tap),)
        assert not tokens["candidate"].any() and not tokens["candidate"].requires_grad
        assert torch.isclose(tokens["masked"].norm(), torch.tensor(m.tap_dim(tap) ** 0.5))
    with pytest.raises(ValueError, match="zero_roles"):
        MinkUNetAttention(encoding_range=64, inject_roles=("masked",), zero_roles=["candidate"])
