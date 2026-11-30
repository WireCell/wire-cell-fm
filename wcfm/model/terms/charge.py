"""The charge term: regress the log-charge of every pixel the masker removed.

The masker removes whole pixels, so the network has no input at those coordinates and the
question is asked one pixel at a time. The term requests injection of the `masked` role at
every stride-1 skip so the decoder emits a feature at each removed coordinate, reads a 1x1
head there (inside the wrapped forward, through `head_forward`), and takes an L1 against the
masker's `masked_feats`, normalised per image and then across images. The targets are already
in the normaliser's log space because the transform runs before the masker. Supervised
entirely by the input, with no teacher.

The gather is `on_miss="raise"`: every masked coordinate is injected at the full-resolution
skip and the decoder's output geometry is that skip's, so a miss is a bug in the backbone
rather than a condition to absorb.

With `inject=False` the term places no token. Under `inject_at: input` a `masked` token at the
removed pixels tells the encoder exactly where charge was, which answers any occupancy question
asked in the same model (`SslModule` refuses the pair). There the rows come from an occupancy
term's dense grid over the wiped cells (`candidates: dense`), which covers every removed pixel
of a fully wiped cell. The gather is then `on_miss="drop"`: a removed pixel left
in a partly released cell has no row, and the count is reported as `charge_missed`.

A charge head and a DINO term have never trained together, so this combination has no
reference loss curve to be judged against and is gated on probe numbers instead.

`EnergyTerm` asks the same question of PoLAr-MAE, where masking removes whole groups and the
decoder emits one token per group: its head predicts a charge for every slot of the group from
the token and the group's point positions, with an MSE.
"""


from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

from torch import Tensor
from warpconvnet.geometry.types.voxels import Voxels
from warpconvnet.nn.modules.sparse_conv import SparseConv2d

from ..augment.views import Augment, View, ViewPlan
from ..backbones.base import Backbone, FeatureBundle, Injection, InjectionGroup
from .base import TeacherOutput, Term, TermOutput
from .gather import gather_at_coords
from .losses import charge_loss


class ChargeTerm(Term):
    requires_masking: ClassVar[bool] = True

    def __init__(
        self, *, weight: float = 0.1, inject_taps: Iterable[str] = (), inject: bool = True
    ):
        super().__init__(weight=weight)
        self.inject = bool(inject)
        self.head: SparseConv2d | None = None
        self._requested_taps = tuple(inject_taps)
        self._inject_taps: tuple[str, ...] = ()
        self._last_pred: Tensor | None = None

    def build(self, backbone: Backbone) -> None:
        self.head = SparseConv2d(backbone.out_dim, 1, kernel_size=1, bias=True)
        # Inject where it reads. The head runs on `bundle.out`, whose geometry is the
        # full-resolution skip's, so a stride-1 site is what makes `on_miss="raise"` hold.
        # Requesting the same coordinates at a coarser skip as well lands them on the grid an
        # occupancy term enumerates its candidates on -- and since those candidates cover every
        # cell the masker wiped, every projected coordinate is also a candidate, so the
        # backbone refuses the step for a coordinate carrying two roles. `inject_taps` may add
        # a coarser site no candidate is enumerated at, such as `enc2` under `stage3`.
        self._inject_taps = () if not self.inject else self._requested_taps or tuple(
            t for t in backbone.INJECT_TAPS if backbone.TAP_STRIDE.get(t, 1) == 1
        )

    @property
    def inject_roles(self) -> tuple[str, ...]:
        return ("masked",) if self.inject else ()

    def validate(self, backbone: Backbone, augment: Augment, has_teacher: bool) -> None:
        if augment.masker is None:
            raise ValueError(
                f"term {self.name!r} regresses the charge masking removed and no masker is "
                "configured; select an augment with a masker, or remove the term"
            )
        at_input = getattr(backbone, "inject_at", "skips") == "input"
        if not self.inject:
            if not at_input:
                raise ValueError(
                    f"term {self.name!r} places no token, so the removed pixels have rows only "
                    "if a dense candidate grid enters at the input; set "
                    "model.backbone.inject_at: input with an occupancy term on "
                    "candidates: dense, or inject: true"
                )
            return
        unknown = sorted(set(self._inject_taps) - set(backbone.INJECT_TAPS))
        if unknown:
            raise ValueError(
                f"term {self.name!r} injects at {unknown} and {type(backbone).__name__} injects "
                f"at {list(backbone.INJECT_TAPS)}"
            )
        if not any(backbone.TAP_STRIDE.get(t, 1) == 1 for t in self._inject_taps):
            sites = {t: backbone.TAP_STRIDE.get(t) for t in backbone.INJECT_TAPS}
            raise ValueError(
                f"term {self.name!r} regresses the charge at full resolution and needs a "
                f"stride-1 injection site; {type(backbone).__name__} injects at {sites}"
            )
        if not backbone.supports_injection or "masked" not in backbone.inject_roles:
            raise ValueError(
                f"term {self.name!r} needs the backbone to inject at the masked coordinates, and "
                f"{type(backbone).__name__} has no 'masked' token (inject_roles="
                f"{list(backbone.inject_roles)}); select model/backbone=attn_mae"
            )

    def head_forward(self, bundle: FeatureBundle) -> Voxels:
        assert self.head is not None, "build() was not called"
        return self.head(bundle.out)

    def injection_request(self, view: View) -> Injection | None:
        if view.mask is None or not self.inject:
            return None
        return Injection(
            [
                InjectionGroup(tap, view.mask.masked_coords, "masked", 1)
                for tap in self._inject_taps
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
        feats = view.mask.masked_feats
        if feats and feats[0].shape[-1] != 1:
            raise ValueError(
                f"charge target has {feats[0].shape[-1]} channels; the charge term regresses "
                "the single charge channel"
            )
        pred, target, counts, n_missed = gather_at_coords(
            head_out, view.mask.masked_coords, feats, on_miss="raise" if self.inject else "drop"
        )
        loss = charge_loss(pred, target, counts)
        self._last_pred = pred.detach()
        scalars = {"loss_charge": float(loss.detach())}
        if not self.inject:
            scalars["charge_missed"] = float(n_missed)
        return TermOutput(loss=loss, scalars=scalars)
