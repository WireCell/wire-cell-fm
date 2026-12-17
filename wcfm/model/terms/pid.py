"""Supervised per-pixel PID: a linear head on `out`, cross-entropy against `pixel_labels`.

`read` names what the head reads, as extraction names a probe's features: `"out"`, or taps
joined with `+` (`"out+bottleneck_attn"`), each strided tap written on `out`'s rows by
`wcfm.data.voxels.upcast` (parent mode, as `wcfm eval extract --upcast`), columns in the order
written. A head trained on a joined read is applied to an extraction of the same joined tap.

The classes are `pixel_labels` 1..`n_classes`: with the default 6, the six the PID probe scores;
with 5, the five particle types of its 5-class score (`PID5_CLASSES`), Other (6) left out. A
pixel outside them, Background (0, no truth) included, is not scored. The loss is
class-balanced: the mean over the classes present in the view of each class's mean
cross-entropy, the average macro-F1 is taken over. The class prevalences span two orders of
magnitude, so an unweighted mean would train for Track and Shower alone.

Labels are joined to `out` by row position, as extraction joins them. That holds when nothing
adds rows to the view's forward: no term injects tokens into it, so the backbone emits on the
view's own rows, in their order. `compute` refuses a view whose output rows differ from its
input rows, since a shifted join trains on wrong labels while the loss still falls.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from warpconvnet.geometry.types.voxels import Voxels
from warpconvnet.nn.modules.mlp import Linear

from wcfm.data.voxels import upcast

from ..augment.views import ViewPlan
from ..backbones.base import Backbone, FeatureBundle
from .base import TeacherOutput, Term, TermOutput


def balanced_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean over the classes present in `target` of each class's mean cross-entropy."""
    n_classes = logits.shape[1]
    counts = torch.bincount(target, minlength=n_classes)
    weight = 1.0 / counts.clamp(min=1).to(logits.dtype)
    total = F.cross_entropy(logits, target, weight=weight, reduction="sum")
    return total / (counts > 0).sum()


def _labels(per_image: list[Any], device: torch.device) -> torch.Tensor:
    parts = [torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x) for x in per_image]
    return torch.cat(parts).to(device=device, dtype=torch.long)


class PidTerm(Term):
    """Classify every pixel of the view labelled 1..`n_classes` into those classes."""

    requires_teacher: ClassVar[bool] = False
    requires_masking: ClassVar[bool] = False

    def __init__(self, *, weight: float = 1.0, n_classes: int = 6, read: str = "out") -> None:
        super().__init__(weight=weight)
        self.n_classes = int(n_classes)
        self.read = tuple(str(read).split("+"))
        if len(set(self.read)) != len(self.read):
            raise ValueError(f"pid read {read!r} names a tap twice")
        self._strides: dict[str, int] = {}
        self.head: Linear | None = None

    def build(self, backbone: Backbone) -> None:
        taps = [t for t in self.read if t != "out"]
        if unknown := [t for t in taps if t not in backbone.TAPS]:
            raise ValueError(
                f"pid reads {unknown} and {type(backbone).__name__} produces "
                f"{['out', *backbone.TAPS]}"
            )
        self._strides = {t: int(backbone.TAP_STRIDE[t]) for t in taps}
        dim = sum(backbone.out_dim if t == "out" else backbone.tap_dim(t) for t in self.read)
        self.head = Linear(dim, self.n_classes, bias=True)

    def wants_taps(self) -> tuple[str, ...]:
        return tuple(t for t in self.read if t != "out")

    def head_forward(self, bundle: FeatureBundle) -> Voxels:
        assert self.head is not None, "build() was not called"
        if self.read == ("out",):
            return self.head(bundle.out)
        parts = [
            bundle.out.feature_tensor
            if t == "out"
            else upcast(bundle.taps[t], bundle.out, self._strides[t])
            for t in self.read
        ]
        return self.head(bundle.out.replace(batched_features=torch.cat(parts, dim=1)))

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
        per_image = view.meta.get("pixel_labels")
        if per_image is None:
            raise ValueError(
                "pid needs per-pixel truth: set data.return_pixel_truth=true on a production "
                "that carries it (the Michel-fix production does; the 2M training set does not)"
            )
        logits = head_out.feature_tensor
        labels = _labels(per_image, logits.device)
        if labels.shape[0] != logits.shape[0] or not torch.equal(
            head_out.offsets.cpu(), view.voxels.offsets.cpu()
        ):
            raise RuntimeError(
                f"pid joins labels to `out` by row: the view has {labels.shape[0]} labelled rows "
                f"and `out` {logits.shape[0]}. A term injecting tokens into this view adds rows; "
                "pid cannot share a view with it."
            )
        keep = (labels > 0) & (labels <= self.n_classes)
        target = labels[keep] - 1
        scored = logits[keep]
        if target.numel() == 0:
            loss = logits.sum() * 0.0
            acc = 0.0
        else:
            loss = balanced_cross_entropy(scored, target)
            acc = float((scored.detach().argmax(1) == target).float().mean())
        return TermOutput(
            loss=loss,
            scalars={
                "loss_pid": float(loss.detach()),
                "pid_acc": acc,
                "pid_pixels": float(target.numel()),
            },
            counts={"pid_pixels": 0},
        )
