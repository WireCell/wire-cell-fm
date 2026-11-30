"""The instance-contrast term: pull together the features of pixels of one instance, push apart
those of different instances nearby, at one feature map of the student.

Instances are pseudo-labels from the unmasked image (`instance_labels.LABELLERS`): `cc`,
connected components after a 2-pixel dilation, or `hough`, sequential-Hough line segments. They
are computed once per step in `begin_step` from `plan.source` and shared by every view.

Each row of the read map takes the label of the source pixels in its `stride x stride` block,
the one with the lowest row index when they differ. Labels come from the source, not from
`View.meta`: the meta follows the student's rows after masking, and the rows this term reads
include the masked pixels the backbone injected, which are exactly the ones it lacks. A row with
no source pixel in its block (an empty grown candidate at `dec_half`) is unlabelled and takes no
part. The source and a view hold the same images only without a cropper, so `validate` refuses
one.

`window_px` is in full-resolution pixels at every tap; the term divides it by the tap's stride.
The term has no parameters, so `compute` alone is the loss.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from warpconvnet.geometry.types.voxels import Voxels

from wcfm.data.voxels import batched_keys

from ..augment.views import Augment, ViewPlan
from ..backbones.base import Backbone, FeatureBundle
from .base import TeacherOutput, Term, TermOutput
from .instance_labels import LABELLERS
from .losses import instance_nce_loss


class InstanceNceTerm(Term):
    def __init__(
        self,
        *,
        weight: float = 1.0,
        labels: str = "cc",
        tap: str = "out",
        window_px: int = 64,
        temp: float = 0.1,
        samples: int = 256,
    ):
        super().__init__(weight=weight)
        if labels not in LABELLERS:
            raise ValueError(f"labels {labels!r}; expected one of {sorted(LABELLERS)}")
        self.labeller = LABELLERS[labels]
        self.tap = tap
        self.window_px = int(window_px)
        self.temp = float(temp)
        self.samples = int(samples)
        self._stride = 1
        self._source: tuple[Tensor, Tensor, Tensor] | None = None

    def build(self, backbone: Backbone) -> None:
        self._stride = backbone.TAP_STRIDE.get(self.tap, 1) if self.tap != "out" else 1

    def validate(self, backbone: Backbone, augment: Augment, has_teacher: bool) -> None:
        if self.tap != "out" and self.tap not in backbone.TAPS:
            raise ValueError(
                f"term {self.name!r} reads tap {self.tap!r} and {type(backbone).__name__} "
                f"produces {['out', *backbone.TAPS]}"
            )
        if augment.cropper is not None:
            raise ValueError(
                f"term {self.name!r} labels the source image and a cropper makes views that "
                "are not it; remove the cropper or the term"
            )
        if self.window_px % self._stride:
            raise ValueError(
                f"term {self.name!r}: window_px {self.window_px} is not a multiple of tap "
                f"{self.tap!r}'s stride {self._stride}"
            )

    def wants_taps(self) -> tuple[str, ...]:
        return () if self.tap == "out" else (self.tap,)

    def begin_step(self, plan: ViewPlan, teacher: list[TeacherOutput] | None) -> None:
        src = plan.source.voxels
        coords = src.coordinate_tensor.long()
        offsets = src.offsets.to(coords.device)
        self._source = (coords, offsets, self.labeller(coords, offsets))

    def compute(
        self,
        bundle: FeatureBundle,
        head_out: Any,
        view_idx: int,
        plan: ViewPlan,
        teacher: list[TeacherOutput] | None,
        ctx: Any,
    ) -> TermOutput:
        assert self._source is not None, "begin_step() was not called"
        rows = bundle.out if self.tap == "out" else bundle.taps[self.tap]
        labels = labels_at(rows, *self._source, self._stride)
        counts = (rows.offsets[1:] - rows.offsets[:-1]).to(torch.int64)
        loss, n_anchors = instance_nce_loss(
            rows.feature_tensor,
            rows.coordinate_tensor,
            labels,
            counts,
            samples=self.samples,
            window=self.window_px // self._stride,
            temp=self.temp,
        )
        n_rows = labels.shape[0]
        return TermOutput(
            loss=loss,
            scalars={
                "loss_instance_nce": float(loss.detach()),
                "nce_anchors": float(n_anchors),
                "nce_labelled": float((labels > 0).sum()) / n_rows if n_rows else 0.0,
            },
        )


def labels_at(rows: Voxels, coords: Tensor, offsets: Tensor, labels: Tensor, stride: int) -> Tensor:
    """The label of each row of `rows` (in units of `stride`): that of the lowest-indexed source
    row in its block, 0 when the block holds none."""
    rc = rows.coordinate_tensor.long()
    out = torch.zeros(rc.shape[0], dtype=torch.long, device=rc.device)
    if rc.shape[0] == 0 or coords.shape[0] == 0:
        return out
    src = torch.div(coords, stride, rounding_mode="floor")
    row_keys, src_keys = batched_keys((rc, rows.offsets), (src, offsets))
    sorted_keys, order = torch.sort(src_keys, stable=True)
    pos = torch.searchsorted(sorted_keys, row_keys).clamp_(max=sorted_keys.shape[0] - 1)
    hit = sorted_keys[pos] == row_keys
    out[hit] = labels[order[pos[hit]]]
    return out
