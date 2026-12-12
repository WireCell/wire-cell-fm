"""The occupancy term: at each candidate coordinate, is there a voxel there or not?

The pixel MAE cannot ask its decoder for points that are not in its geometry, so the masker
enumerates candidate coordinates up front and labels each one positive exactly when it
coincides with a voxel masking removed (`label_candidates` in `augment/masking.py`); the term
asks the backbone to inject a `candidate` token at those coordinates, reads a 1x1 head on the
half-resolution decoder output, and takes a focal BCE. Supervised entirely by the input.

It reads `dec_half` rather than `out`. `READ_TAP` and `READ_STRIDE` together ask one question
per 2x2 block of full-resolution pixels, and the candidate coordinates are in those units.
That resolution is a property of the question rather than of the backbone, so the term owns
it.

The role matters. DINO's placeholders and occupancy's candidates are two different questions
-- "predict the feature of a pixel I removed" and "is anything here at all" -- so the request
carries `role="candidate"` and the backbone holds a token of its own for it. Tokens indexed by
resolution instead of by purpose would give both questions the same learned vector. A
coordinate requested under both roles at one tap is refused by the backbone rather than
silently resolved.

The gather is `on_miss="drop"` here and `"raise"` in the charge term. The charge term injects
at full resolution and reads the full-resolution output, so every request must come back and a
miss is a bug. Occupancy's candidates are deduped against the skip: one that coincides with a
surviving voxel is already in the geometry and is not re-injected, and after cropping some can
fall outside the crop entirely. Those are conditions rather than bugs, and they are not silent
either -- the term intersects its labelled candidates against what the backbone reports it
placed, and counts every survivor it had to drop into `occ_dropped`.

With `candidates="grown"` the masker enumerates nothing. The candidates are grown from the
bottleneck's coordinates, `unique(visible // bottleneck_stride)`: each stage doubles them and
adds the 3x3 neighbourhood until they reach the read stride, then `grow_iters - 1` more 3x3
dilations run there. Those are exactly the coordinates a stack of stride-2 kernel-3 generative
transposed convolutions would emit, computed before the forward because they depend on
geometry alone. `grow_pre` first dilates the bottleneck's coordinates that many times at the
bottleneck's stride, which reaches farther into a hole than dilations at the read stride: each
one adds a bottleneck cell on every side. The question is then asked of every row of
`dec_half`, visible structure included, and a row is positive when its 2x2 block holds any
pixel of the unmasked image.
`test_model_gpu.py` pins the grown base against the real `bottleneck_attn` coordinates.

With `grow_enc2` the same grown set is also requested at `PARENT_TAP`, where projecting it
onto the stride-4 skip places a `candidate` token above every grown row. `dec_quarter` then
has a row over each of them, so the kernel-2 transposed convolution into `dec_half` hands
every candidate a parent carrying the bottleneck's context. Where those tokens go depends on
the visible pixels alone. A `masked` token at `enc2` must not be added: placed at the removed
pixels, it gives a `dec_half` row a token parent exactly when its block lost a pixel, which
answers the question. The backbone refuses a coordinate requested under both roles.

With `candidates="dense"` the masker's enumeration is scored whole: every candidate of every
wiped cell, no negatives cap. The token set is then the wiped cells' full grid, which depends on
which cells were wiped and not on where their pixels were; a cap would make the number of
tokens in a cell follow its positives. `FullOccupancyTerm` reads that question per pixel at
`dec_full`, for injection at the encoder input (`inject_at: input`) where the tokens also give
the charge term a row at every removed pixel. `BlockOccupancyTerm` places the same tokens and
asks the question per 2x2 block at `dec_half` instead, pooling each block's candidates.

`ChamferTerm` asks the where-question of PoLAr-MAE, where the decoder emits one token per
masked group and the head predicts the group's points as a set, scored by Chamfer distance.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor
from warpconvnet.geometry.types.voxels import Voxels
from warpconvnet.nn.modules.sparse_conv import SparseConv2d

from wcfm.data.voxels import batched_keys

from ..augment.views import Augment, View, ViewPlan
from ..backbones.base import Backbone, FeatureBundle, Injection, InjectionGroup
from ..backbones.blocks import ResidualSparseBlock2D
from .base import TeacherOutput, Term, TermOutput
from .gather import gather_at_coords
from .losses import occupancy_loss


class OccupancyTerm(Term):
    requires_masking: ClassVar[bool] = True

    #: The decoder resolution the question is asked at.
    READ_TAP: ClassVar[str] = "dec_half"
    READ_STRIDE: ClassVar[int] = 2
    #: Candidates are injected at the skip of the same stride, so the decoder emits a feature
    #: at each of them by the time `READ_TAP` is produced.
    INJECT_TAP: ClassVar[str] = "enc1"
    #: With `grow_enc2`, the skip at twice `READ_STRIDE` that the grown set is projected onto.
    PARENT_TAP: ClassVar[str] = "enc2"
    #: The stride the masker enumerates candidates at and the tokens are placed at; `None` is
    #: `READ_STRIDE`. A finer stride than the read pools each block's candidates into one
    #: question before scoring (`BlockOccupancyTerm`).
    CAND_STRIDE: ClassVar[int | None] = None

    @property
    def cand_stride(self) -> int:
        return self.CAND_STRIDE or self.READ_STRIDE

    def __init__(
        self,
        *,
        weight: float = 1.0,
        alpha: float = 0.25,
        gamma: float = 2.0,
        candidates: str = "masker",
        grow_iters: int = 1,
        grow_enc2: bool = False,
        grow_pre: int = 0,
    ):
        super().__init__(weight=weight)
        if candidates not in ("masker", "grown", "dense"):
            raise ValueError(
                f"candidates must be 'masker', 'grown' or 'dense', got {candidates!r}"
            )
        if grow_iters < 1:
            raise ValueError(f"grow_iters must be at least 1, got {grow_iters}")
        if grow_pre < 0:
            raise ValueError(f"grow_pre must be non-negative, got {grow_pre}")
        if grow_pre and candidates != "grown":
            raise ValueError("grow_pre dilates the grown candidates; set candidates: grown")
        if grow_enc2 and candidates != "grown":
            raise ValueError("grow_enc2 projects the grown candidates; set candidates: grown")
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.grown = candidates == "grown"
        self.dense = candidates == "dense"
        self.grow_iters = int(grow_iters)
        self.grow_enc2 = bool(grow_enc2)
        self.grow_pre = int(grow_pre)
        self._bott_stride = 0
        self.block: ResidualSparseBlock2D | None = None
        self.head: SparseConv2d | None = None
        self._dropped = 0

    # -------------------------------------------------------------- construction

    def build(self, backbone: Backbone) -> None:
        dim = backbone.tap_dim(self.READ_TAP)
        self._bott_stride = int(backbone.TAP_STRIDE.get("bottleneck_attn", 0))
        self.block = ResidualSparseBlock2D(dim, dim, kernel_size=3)
        self.head = SparseConv2d(dim, 1, kernel_size=1, bias=True)

    @property
    def inject_roles(self) -> tuple[str, ...]:
        return ("candidate",)

    def validate(self, backbone: Backbone, augment: Augment, has_teacher: bool) -> None:
        masker = augment.masker
        if masker is None:
            raise ValueError(
                f"term {self.name!r} asks whether a masked coordinate was occupied and no "
                "masker is configured; select an augment with a masker, or remove the term"
            )
        if self.grown:
            self._validate_grown(backbone, masker)
        elif not getattr(masker, "builds_candidates", False):
            raise ValueError(
                f"term {self.name!r} needs the masker to enumerate occupancy candidates, and "
                f"{type(masker).__name__} produces none. Select model/masker=region with "
                "build_candidates: true. The block and pixel maskers have no candidate source: "
                "only the region masker knows the geometry of what it removed well enough to "
                "enumerate one."
            )
        if self.READ_TAP not in backbone.TAPS:
            raise ValueError(
                f"term {self.name!r} reads tap {self.READ_TAP!r} and "
                f"{type(backbone).__name__} has {list(backbone.TAPS)}"
            )
        stride = backbone.TAP_STRIDE.get(self.READ_TAP)
        if stride != self.READ_STRIDE:
            raise ValueError(
                f"term {self.name!r} enumerates candidates in units of stride "
                f"{self.READ_STRIDE} but {type(backbone).__name__} produces tap "
                f"{self.READ_TAP!r} at stride {stride}; the labels and the predictions would "
                "be at different resolutions"
            )
        if not backbone.supports_injection or "candidate" not in backbone.inject_roles:
            raise ValueError(
                f"term {self.name!r} needs a 'candidate' token on the backbone, and "
                f"{type(backbone).__name__} has inject_roles="
                f"{list(backbone.inject_roles)}; add 'candidate' to model.backbone.inject_roles"
            )
        # Both messages name the fix rather than restating the rule: each of these
        # mismatches is expensive to debug from the loss curve alone.
        if getattr(masker, "flavor", "wipe") != "wipe":
            raise ValueError(
                f"term {self.name!r} labels a candidate positive when it coincides with a "
                "removed voxel, which is only a well-posed question if the cell was wiped; "
                f"masker flavor is {getattr(masker, 'flavor', None)!r}, set flavor: wipe"
            )
        if self.grown:
            return
        if getattr(masker, "cand_stride", self.cand_stride) != self.cand_stride:
            raise ValueError(
                f"term {self.name!r} places its candidate tokens at stride {self.cand_stride} "
                f"and the masker enumerates candidates at stride {masker.cand_stride}; "
                f"set model.augment.masker.cand_stride: {self.cand_stride}"
            )
        capped = getattr(masker, "neg_per_pos", None) or getattr(masker, "max_neg", None)
        if self.dense:
            if capped:
                raise ValueError(
                    f"term {self.name!r} scores the wiped cells' full grid, and a negatives cap "
                    "would make each cell's token count follow its positives; unset "
                    "model.augment.masker.neg_per_pos and max_neg"
                )
            return
        if not capped:
            raise ValueError(
                f"term {self.name!r} runs on a candidate set that is overwhelmingly empty and "
                "no negatives cap is set; set model.augment.masker.neg_per_pos or .max_neg, "
                "choosing the cap against the positive rate this masker and grid produce"
            )

    def _validate_grown(self, backbone: Backbone, masker: Any) -> None:
        ratio = self._bott_stride // self.READ_STRIDE
        if self._bott_stride % self.READ_STRIDE or ratio < 1 or ratio & (ratio - 1):
            raise ValueError(
                f"term {self.name!r} grows candidates from the bottleneck by doubling, and "
                f"{type(backbone).__name__} has bottleneck_attn at stride {self._bott_stride}, "
                f"not a power-of-two multiple of {self.READ_STRIDE}"
            )
        if getattr(backbone, "inject_at", "skips") != "skips":
            raise ValueError(
                f"term {self.name!r} grows candidates from the visible pixels' bottleneck; with "
                "inject_at='input' the bottleneck also holds the injected tokens; set "
                "inject_at: skips"
            )
        if getattr(masker, "builds_candidates", False):
            raise ValueError(
                f"term {self.name!r} grows its own candidates, so the masker's enumeration would "
                "be computed and ignored; set build_candidates: false"
            )
        if self.grow_enc2 and (
            self.PARENT_TAP not in backbone.INJECT_TAPS
            or backbone.TAP_STRIDE.get(self.PARENT_TAP) != 2 * self.READ_STRIDE
        ):
            raise ValueError(
                f"term {self.name!r} places the grown candidates' parents at "
                f"{self.PARENT_TAP!r}, and {type(backbone).__name__} injects only at "
                f"{list(backbone.INJECT_TAPS)}; set model.backbone.inject_enc2: true"
            )

    # ------------------------------------------------------ inside the wrapped forward

    def head_forward(self, bundle: FeatureBundle) -> Voxels:
        assert self.block is not None and self.head is not None, "build() was not called"
        tap = bundle.taps.get(self.READ_TAP)
        if tap is None:
            raise KeyError(
                f"term {self.name!r} reads tap {self.READ_TAP!r} and the bundle carries "
                f"{sorted(bundle.taps)}; SslModule must request it"
            )
        return self.head(self.block(tap))

    def wants_taps(self) -> tuple[str, ...]:
        return (self.READ_TAP,)

    # -------------------------------------------------------------------- per step

    def injection_request(self, view: View) -> Injection | None:
        if self.grown:
            if view.mask is None:
                return None
            coords = grow_candidates(
                view.voxels, self._bott_stride, self.READ_STRIDE, self.grow_iters, self.grow_pre
            )
            groups = [InjectionGroup(self.INJECT_TAP, coords, "candidate", self.READ_STRIDE)]
            if self.grow_enc2:
                groups.append(
                    InjectionGroup(self.PARENT_TAP, coords, "candidate", self.READ_STRIDE)
                )
            return Injection(groups)
        if view.mask is None or view.mask.cand_coords is None:
            return None
        return Injection(
            [
                InjectionGroup(
                    self.INJECT_TAP, view.mask.cand_coords, "candidate", self.cand_stride
                )
            ]
        )

    def compute(
        self,
        bundle: FeatureBundle,
        head_out: Voxels,
        view_idx: int,
        plan: ViewPlan,
        teacher: list[TeacherOutput] | None,
        ctx: Any,
    ) -> TermOutput:
        view = plan.views[view_idx]
        assert view.mask is not None, "validate() requires a masker"
        if self.grown:
            return self._compute_grown(bundle, head_out, view)
        coords, targets = view.mask.cand_coords, view.mask.occ_targets
        if coords is None or targets is None:
            raise ValueError(
                f"term {self.name!r} ran on a view whose masker produced no candidates; "
                "validate() should have refused this configuration"
            )
        coords, targets, n_unplaced = self._intersect_with_placed(bundle, coords, targets)
        if self.cand_stride != self.READ_STRIDE:
            coords, targets = pool_to_blocks(coords, targets, self.READ_STRIDE // self.cand_stride)
        pred, target, counts, n_missed = gather_at_coords(
            head_out, coords, targets, on_miss="drop"
        )
        assert target is not None
        loss = occupancy_loss(pred, target, counts, alpha=self.alpha, gamma=self.gamma)
        self._dropped = n_unplaced + n_missed
        n_pos = int(target.sum().item()) if target.numel() else 0
        return TermOutput(
            loss=loss,
            scalars={
                "loss_occ": float(loss.detach()),
                "occ_candidates": float(target.numel()),
                "occ_positive_rate": (n_pos / target.numel()) if target.numel() else 0.0,
                "occ_dropped": float(self._dropped),
            },
        )

    def _compute_grown(self, bundle: FeatureBundle, head_out: Voxels, view: View) -> TermOutput:
        pred = head_out.feature_tensor.reshape(-1)
        target = occupied_at(head_out, view.clean, self.READ_STRIDE).to(pred.dtype)
        # A strided convolution drops trailing empty images from its offsets.
        seg = (head_out.offsets[1:] - head_out.offsets[:-1]).to(torch.int64)
        counts = torch.cat([seg, seg.new_zeros(view.batch_size - seg.shape[0])])
        loss = occupancy_loss(pred, target, counts, alpha=self.alpha, gamma=self.gamma)
        placed = {self.INJECT_TAP: 0, self.PARENT_TAP: 0}
        if bundle.injected is not None:
            for g in bundle.injected.groups:
                if g.tap in placed and g.role == "candidate":
                    placed[g.tap] += sum(int(c.shape[0]) for c in g.coords)
        n = target.numel()
        scalars = {
            "loss_occ": float(loss.detach()),
            "occ_candidates": float(n),
            "occ_positive_rate": float(target.sum().item()) / n if n else 0.0,
            "occ_grown": float(placed[self.INJECT_TAP]),
        }
        if self.grow_enc2:
            scalars["occ_grown_enc2"] = float(placed[self.PARENT_TAP])
        return TermOutput(loss=loss, scalars=scalars)

    def _intersect_with_placed(
        self, bundle: FeatureBundle, coords: list[Tensor], targets: list[Tensor]
    ) -> tuple[list[Tensor], list[Tensor], int]:
        """Keep only the candidates the backbone reports it actually injected.

        A candidate that already coincides with a surviving voxel is deduped against the skip
        and never injected; it is still a legitimate question, but the backbone did not place
        a token for it, so scoring it would be scoring an ordinary feature as though it were a
        prediction. Every candidate dropped here is counted into `occ_dropped`.
        """
        if bundle.injected is None:
            # The backbone does not report what it placed, so there is nothing to intersect
            # against and dropping would be guessing. Backbones that inject must report.
            return coords, targets, 0
        placed: list[Tensor] | None = None
        for g in bundle.injected.groups:
            if g.tap == self.INJECT_TAP and g.role == "candidate":
                placed = g.coords
                break
        if placed is None:
            # It reported, and it placed no `candidate` token anywhere, not even an empty
            # group, so every candidate is unplaced. Returning them unchanged would score
            # ordinary features as predictions: a well-formed scalar computed from the wrong
            # rows, which nothing downstream can tell from a real one.
            placed = []
        kept_c: list[Tensor] = []
        kept_t: list[Tensor] = []
        dropped = 0
        for b, (c, tgt) in enumerate(zip(coords, targets, strict=True)):
            p = placed[b] if b < len(placed) else c.new_zeros(0, c.shape[-1])
            if c.numel() == 0:
                kept_c.append(c)
                kept_t.append(tgt)
                continue
            keep = _rows_in(c, p)
            dropped += int((~keep).sum().item())
            kept_c.append(c[keep])
            kept_t.append(tgt[keep])
        return kept_c, kept_t, dropped

    # ---------------------------------------------------------------- bookkeeping

    def observables(self) -> dict[str, Tensor]:
        return {}


class FullOccupancyTerm(OccupancyTerm):
    """The occupancy question per pixel: injected at `enc0`, read at `dec_full`."""

    READ_TAP: ClassVar[str] = "dec_full"
    READ_STRIDE: ClassVar[int] = 1
    INJECT_TAP: ClassVar[str] = "enc0"


class BlockOccupancyTerm(OccupancyTerm):
    """The occupancy question per 2x2 block, asked of full-resolution input tokens.

    The candidates are enumerated and injected exactly as `FullOccupancyTerm` does (stride 1,
    at `enc0`), so the charge term sees the same input; only the question moves down one
    decoder stage, to `dec_half`. A block is positive when any of its placed candidates
    coincides with a removed voxel. Charge reads `out = final(dec_full)`, so the two heads no
    longer share the last decoder block.
    """

    READ_TAP: ClassVar[str] = "dec_half"
    READ_STRIDE: ClassVar[int] = 2
    INJECT_TAP: ClassVar[str] = "enc0"
    CAND_STRIDE: ClassVar[int | None] = 1


def pool_to_blocks(
    coords: list[Tensor], targets: list[Tensor], factor: int
) -> tuple[list[Tensor], list[Tensor]]:
    """Per image, candidates in units of stride s pooled to blocks of `factor x factor`: the
    block coordinates (units of `factor * s`) and each block's target, the max of its
    candidates' (positive when any of them is)."""
    out_c: list[Tensor] = []
    out_t: list[Tensor] = []
    for c, t in zip(coords, targets, strict=True):
        if c.numel() == 0:
            out_c.append(c)
            out_t.append(t)
            continue
        blocks, inv = torch.unique(
            torch.div(c, factor, rounding_mode="floor"), dim=0, return_inverse=True
        )
        pooled = torch.zeros(blocks.shape[0], dtype=torch.float32, device=t.device)
        pooled.scatter_reduce_(0, inv, t.to(torch.float32), reduce="amax", include_self=True)
        out_c.append(blocks)
        out_t.append(pooled.to(t.dtype))
    return out_c, out_t


def _rows_in(rows: Tensor, other: Tensor) -> Tensor:
    """Boolean mask over `rows`: which of them appear in `other`. Both `[N, 2]` ints.

    Keyed on a single integer per coordinate rather than a pairwise compare, so this stays
    linear in the candidate count -- a region-masked image enumerates tens of thousands.
    """
    if other.numel() == 0:
        return torch.zeros(rows.shape[0], dtype=torch.bool, device=rows.device)
    span = int(max(int(rows[:, 0].max()), int(other[:, 0].max()))) + 1
    key_r = rows[:, 1].long() * span + rows[:, 0].long()
    key_o = other[:, 1].long() * span + other[:, 0].long()
    return torch.isin(key_r, key_o)


_NEIGHBOURS = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]


def grow_candidates(
    voxels: Voxels, bott_stride: int, read_stride: int, iters: int, pre: int = 0
) -> list[Tensor]:
    """Per image, the coordinates grown from the bottleneck, in units of `read_stride`.

    The bottleneck's coordinates are the visible pixels floor-divided by `bott_stride`. Each
    stage doubles every coordinate and adds its 3x3 neighbourhood, until the grid reaches
    `read_stride`; then `iters - 1` more 3x3 dilations run there. `pre` 3x3 dilations run at
    `bott_stride` before the first doubling. Coordinates are clamped at 0
    and not above, and may repeat: `inject_into_skip` deduplicates them against the skip.
    """
    coords = voxels.coordinate_tensor
    off = torch.tensor(_NEIGHBOURS, dtype=coords.dtype, device=coords.device)
    stages = (bott_stride // read_stride).bit_length() - 1
    out: list[Tensor] = []
    for b in range(len(voxels.offsets) - 1):
        c = coords[int(voxels.offsets[b]) : int(voxels.offsets[b + 1])]
        g = torch.unique(torch.div(c, bott_stride, rounding_mode="floor"), dim=0)
        for _ in range(pre):
            g = (g[:, None, :] + off[None, :, :]).reshape(-1, coords.shape[1]).clamp_(min=0)
            g = torch.unique(g, dim=0)
        for step in range(stages + iters - 1):
            if step:
                g = torch.unique(g, dim=0)
            if step < stages:
                g = g * 2
            g = (g[:, None, :] + off[None, :, :]).reshape(-1, coords.shape[1]).clamp_(min=0)
        out.append(g)
    return out


def occupied_at(rows: Voxels, clean: Voxels, stride: int) -> Tensor:
    """Boolean over `rows`: does each row's `stride x stride` block hold a pixel of `clean`?

    `rows` is in units of `stride`, `clean` at full resolution; both carry their own image
    offsets, and a trailing image `rows` dropped simply contributes no rows.
    """
    rc = rows.coordinate_tensor.long()
    if rc.shape[0] == 0:
        return torch.zeros(0, dtype=torch.bool, device=rc.device)
    cc = torch.div(clean.coordinate_tensor.long(), stride, rounding_mode="floor")
    row_keys, clean_keys = batched_keys((rc, rows.offsets), (cc, clean.offsets))
    return torch.isin(row_keys, clean_keys)
