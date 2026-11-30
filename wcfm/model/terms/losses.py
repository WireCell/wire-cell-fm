"""The loss of each term: DINO per pixel, charge reconstruction, occupancy, distillation and
instance contrast.

`PixelDINOLoss` creates its centring buffer eagerly, at construction, from the feature
dimension the term knows once it has built its head. A buffer created lazily on first use does
not exist when the setup-time broadcast runs and never reaches a checkpoint, so a resumed run
restarts centring in silence and the loss curve recovers with nothing saying why. A second
buffer, `center_initialized`, makes the first update copy the batch mean rather than decay
towards it from zero.

`update_center` all-reduces a sum and a count rather than averaging per rank, and tests for an
empty batch after the collectives, so every rank returns together or not at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class DinoLossOutput:
    loss: Tensor
    teacher_entropy: float
    student_entropy: float
    kl: float
    cov_penalty: float | None = None
    var_penalty: float | None = None
    loss_masked: float | None = None
    loss_unmasked: float | None = None


def _img_mean(loss_px: Tensor, batch_idx: Tensor, B: int) -> Tensor | None:
    """Per-image means via scatter, then the mean over non-empty images."""
    if loss_px.numel() == 0:
        return None
    per_img = torch.zeros(B, device=loss_px.device, dtype=loss_px.dtype)
    per_img.scatter_add_(0, batch_idx, loss_px)
    cnt = torch.zeros(B, device=loss_px.device, dtype=loss_px.dtype)
    cnt.scatter_add_(0, batch_idx, torch.ones_like(loss_px))
    per_img = per_img / cnt.clamp(min=1.0)
    valid = cnt > 0
    return per_img[valid].mean() if valid.any() else None


def _all_reduce(x: Tensor, op: str = "sum") -> Tensor:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(x, op=dist.ReduceOp.MAX if op == "max" else dist.ReduceOp.SUM)
    return x


@torch.no_grad()
def sinkhorn_knopp(logits: Tensor, temp: float, n_iters: int) -> Tensor:
    """SwAV's Sinkhorn-Knopp over the rows of `logits` (N pixels x K prototypes): `n_iters`
    alternations of "each prototype holds 1/K of the mass" and "each pixel holds 1/N", started
    from `exp(logits / temp)`. Each returned row sums to 1. A few iterations leave the
    prototype marginals near uniform rather than exact. Runs in fp32 and in place; a constant
    added to `logits` changes nothing. Pinned by `tests/test_dino_sinkhorn.py`.

    Under DDP the pixels are those of every rank, so the prototypes are balanced over the step
    rather than over one rank's share of it. It runs `n_iters + 3` all-reduces: every rank must
    call it the same number of times per step, including a rank with no pixels.
    """
    Q = logits.float() / temp
    K = Q.shape[1]
    peak = Q.max().reshape(1) if Q.numel() else Q.new_full((1,), -torch.inf)
    Q.sub_(_all_reduce(peak, "max")).exp_()
    N = _all_reduce(Q.new_full((1,), Q.shape[0]))
    Q.div_(_all_reduce(Q.sum().reshape(1)))
    for _ in range(int(n_iters)):
        Q.div_(_all_reduce(Q.sum(dim=0)).clamp_min_(1e-30)).div_(K)
        Q.div_(Q.sum(dim=1, keepdim=True)).div_(N)
    return Q.mul_(N)


class PixelDINOLoss(nn.Module):
    """Cross-entropy between the teacher's target distribution and `log_softmax(student /
    tau_s)` per matched pixel, with the D-dim feature vector treated as logits, reduced per image
    and then over the batch.

    The teacher's targets are `softmax(teacher / tau_t)` after centring, or, when
    `sinkhorn_iters > 0`, `sinkhorn_knopp` over the pair's matched pixels on every rank, which
    takes the place of centring.
    """

    def __init__(
        self,
        dim: int,
        *,
        center_momentum: float = 0.9,
        use_centering: bool = True,
        teacher_temp: float = 1.0,
        student_temp: float = 1.0,
        normalize_features: bool = True,
        use_cov_penalty: bool = False,
        cov_penalty_weight: float = 1e-3,
        use_var_penalty: bool = False,
        var_penalty_weight: float = 1.0,
        var_gamma: float = 1.0,
        sinkhorn_iters: int = 0,
    ):
        super().__init__()
        if sinkhorn_iters > 0 and use_centering:
            raise ValueError(
                "sinkhorn_iters > 0 replaces centring; set use_centering=false as well"
            )
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.center_momentum = float(center_momentum)
        self.use_centering = bool(use_centering)
        self.teacher_temp = float(teacher_temp)
        self.student_temp = float(student_temp)
        self.normalize_features = bool(normalize_features)
        self.use_cov_penalty = bool(use_cov_penalty)
        self.cov_penalty_weight = float(cov_penalty_weight)
        self.use_var_penalty = bool(use_var_penalty)
        self.var_penalty_weight = float(var_penalty_weight)
        self.var_gamma = float(var_gamma)
        self.register_buffer("center", torch.zeros(int(dim)))
        self.register_buffer("center_initialized", torch.tensor(False))

    def forward(
        self,
        s: Tensor,
        s_backbone: Tensor,
        t: Tensor,
        counts: Tensor,
        is_masked: Tensor | None = None,
    ) -> DinoLossOutput:
        B = counts.shape[0]
        device = s.device
        if self.use_centering:
            t = t - self.center.to(t.dtype)
        if self.normalize_features:
            s = F.normalize(s, dim=-1)
            t = F.normalize(t, dim=-1)

        if self.sinkhorn_iters > 0:
            t_prob = sinkhorn_knopp(t, self.teacher_temp, self.sinkhorn_iters)
        else:
            t_prob = F.softmax(t / self.teacher_temp, dim=-1)
        s_logp = F.log_softmax(s / self.student_temp, dim=-1)
        loss = -(t_prob * s_logp).sum(dim=-1)  # H(P_t, P_s)
        s_prob = F.softmax(s / self.student_temp, dim=-1)
        t_ent_px = -torch.xlogy(t_prob, t_prob).sum(dim=-1)
        s_ent_px = -(s_prob * s_logp).sum(dim=-1)
        kl_px = loss - t_ent_px

        cov = self._cov_penalty(s_backbone) if self.use_cov_penalty else None
        var = self._var_penalty(s_backbone) if self.use_var_penalty else None

        batch_idx = torch.repeat_interleave(torch.arange(B, device=device), counts.to(device))
        scalar = _img_mean(loss, batch_idx, B)
        if scalar is None:  # nothing matched: keep the graph attached, contribute zero
            scalar = s.sum() * 0.0
        if cov is not None:
            scalar = scalar + self.cov_penalty_weight * cov
        if var is not None:
            scalar = scalar + self.var_penalty_weight * var

        def _f(x: Tensor | None) -> float:
            return float(x.item()) if x is not None else float("nan")

        out = DinoLossOutput(
            loss=scalar,
            teacher_entropy=_f(_img_mean(t_ent_px, batch_idx, B)),
            student_entropy=_f(_img_mean(s_ent_px, batch_idx, B)),
            kl=_f(_img_mean(kl_px, batch_idx, B)),
            cov_penalty=float(cov.item()) if cov is not None else None,
            var_penalty=float(var.item()) if var is not None else None,
        )
        if is_masked is not None:
            with torch.no_grad():
                unmasked = ~is_masked
                m = _img_mean(loss[is_masked], batch_idx[is_masked], B)
                um = _img_mean(loss[unmasked], batch_idx[unmasked], B)
                out.loss_masked = float(m.item()) if m is not None else None
                out.loss_unmasked = float(um.item()) if um is not None else None
        return out

    @staticmethod
    def _cov_penalty(s: Tensor) -> Tensor:
        """VICReg-style: squared off-diagonal covariance, over D."""
        N, D = s.shape
        if N < 2:
            return s.new_tensor(0.0)
        z = s - s.mean(dim=0)
        C = (z.T @ z) / (N - 1)
        return (C.pow(2).sum() - C.diagonal().pow(2).sum()) / D

    def _var_penalty(self, s: Tensor) -> Tensor:
        """VICReg-style hinge keeping per-dimension std above `var_gamma`."""
        N, _D = s.shape
        if N < 2:
            return s.new_tensor(0.0)
        std = torch.sqrt(s.var(dim=0) + 1e-4)
        return torch.mean(torch.clamp(self.var_gamma - std, min=0.0))

    @torch.no_grad()
    def update_center(self, teacher_feats: Tensor) -> None:
        """EMA of the teacher features at active positions, over the whole step.

        A sum and a count, so under DDP the centre is the mean over the step rather than one
        mean per rank. The empty check comes after the collectives: an early return on a
        locally empty batch would leave the other ranks in an all-reduce that never comes.
        """
        distributed = dist.is_available() and dist.is_initialized()
        feat_sum = teacher_feats.sum(dim=0).to(self.center.dtype)
        count = torch.tensor([teacher_feats.shape[0]], device=feat_sum.device, dtype=feat_sum.dtype)
        if distributed:
            dist.all_reduce(feat_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
        if count.item() == 0:
            return
        batch_mean = feat_sum / count
        if not bool(self.center_initialized):
            self.center.copy_(batch_mean)
            self.center_initialized.fill_(True)
        else:
            self.center.mul_(self.center_momentum).add_(
                batch_mean, alpha=1.0 - self.center_momentum
            )


def two_stage_mean(per_voxel: Tensor, counts: Tensor) -> Tensor:
    """Mean within each image, then over images -- `PixelDINOLoss`'s reduction, so a busy image
    cannot set the scale for the batch. Stays attached to the graph even when empty."""
    if per_voxel.numel() == 0:
        return per_voxel.sum()
    B = counts.shape[0]
    device = per_voxel.device
    batch_idx = torch.repeat_interleave(torch.arange(B, device=device), counts.to(device))
    per_img = torch.zeros(B, device=device, dtype=per_voxel.dtype)
    per_img.scatter_add_(0, batch_idx, per_voxel)
    counts_f = counts.to(device=device, dtype=per_voxel.dtype)
    per_img = per_img / counts_f.clamp(min=1.0)
    valid = counts_f > 0
    if not bool(valid.any()):
        return per_voxel.sum() * 0.0
    return per_img[valid].mean()


def charge_loss(pred: Tensor, target: Tensor, counts: Tensor) -> Tensor:
    """L1 on the charge masking removed, normalised per image. Both sides are already in the
    normaliser's log space, so no further transform belongs here."""
    if pred.numel() == 0:
        return pred.sum()
    return two_stage_mean((pred - target).abs(), counts)


def occupancy_loss(
    logits: Tensor, target: Tensor, counts: Tensor, *, alpha: float = 0.25, gamma: float = 2.0
) -> Tensor:
    """Focal binary cross-entropy over occupancy candidates, normalised per image.

    The candidate set is mostly empty, so a plain BCE converges to "predict empty everywhere"
    and stays there. `gamma` discounts examples the model already gets right and `alpha`
    reweights the positive class. Both are exposed rather than fixed at their standard values
    because the positive rate depends on how the candidate set was built, and a term that
    cannot be retuned would hide that.

    `two_stage_mean` is per image then over images, as everywhere else, so an image with more
    candidates does not weigh more.
    """
    if logits.numel() == 0:
        return logits.sum()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1.0 - p) * (1.0 - target)  # probability of the true class
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return two_stage_mean(alpha_t * (1.0 - p_t).pow(gamma) * bce, counts)


def distill_loss(pred: Tensor, target: Tensor, counts: Tensor) -> Tensor:
    """Cosine distance to a teacher's features, per image then over images.

    Direction only: the teacher's feature magnitudes need not be commensurate with the
    projected student's, so nothing here depends on the two having been trained to the same
    scale. `F.cosine_similarity` normalises both sides itself.
    """
    if pred.numel() == 0:
        return pred.sum()
    return two_stage_mean(1.0 - F.cosine_similarity(pred, target, dim=-1), counts)


def instance_nce_loss(
    feats: Tensor,
    coords: Tensor,
    labels: Tensor,
    counts: Tensor,
    *,
    samples: int = 256,
    window: int = 64,
    temp: float = 0.1,
) -> tuple[Tensor, int]:
    """InfoNCE over same-instance and different-instance pixel pairs, per image then over
    images. Returns the loss and the number of anchors it averaged.

    Per image, `samples` rows are drawn uniformly with replacement from its labelled rows
    (`labels > 0`) and compared by cosine similarity over `temp`. Unlabelled rows are dropped
    before the draw: a map whose rows are mostly empty candidates would otherwise spend most draws
    on rows that take no part. A pair counts when both rows lie within Chebyshev `window` of each
    other in `coords`' units and are not the same draw. An anchor needs one positive (same label)
    and one negative in its window; its loss is `-log(sum_pos e^s / sum_pairs e^s)`. The mean
    runs over anchors, then over the images that have any. Large instances draw more anchors, in
    proportion to their pixel count. `test_unlabelled_rows_do_not_change_the_draw` pins the drop.
    """
    device = feats.device
    counts = counts.to(device=device, dtype=torch.int64)
    labelled_rows = labels > 0
    if not bool(labelled_rows.all()):
        image = torch.repeat_interleave(torch.arange(counts.shape[0], device=device), counts)
        counts = torch.bincount(image[labelled_rows], minlength=counts.shape[0])
        feats, coords, labels = feats[labelled_rows], coords[labelled_rows], labels[labelled_rows]
    keep = (counts > 0).nonzero(as_tuple=True)[0]
    if feats.shape[0] == 0 or keep.numel() == 0:
        return feats.sum() * 0.0, 0
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])[keep]
    n = counts[keep]
    r = torch.rand(keep.shape[0], samples, device=device)
    idx = starts.unsqueeze(1) + (r * n.unsqueeze(1).float()).long().clamp_max_(n.unsqueeze(1) - 1)
    flat = idx.reshape(-1)
    f = F.normalize(feats[flat].reshape(keep.shape[0], samples, -1), dim=-1)
    sim = torch.bmm(f, f.transpose(1, 2)) / temp
    c = coords[flat].reshape(keep.shape[0], samples, -1).float()
    cheb = (c.unsqueeze(2) - c.unsqueeze(1)).abs().amax(dim=-1)
    lab = labels[flat].reshape(keep.shape[0], samples)
    labelled = lab > 0
    eye = torch.eye(samples, dtype=torch.bool, device=device)
    pairable = labelled.unsqueeze(2) & labelled.unsqueeze(1) & (cheb <= window) & ~eye
    same = lab.unsqueeze(2) == lab.unsqueeze(1)
    anchor = (pairable & same).any(dim=2) & (pairable & ~same).any(dim=2)
    n_anchors = int(anchor.sum())
    if n_anchors == 0:
        return feats.sum() * 0.0, 0
    e = torch.exp(sim) * pairable.float()
    denom = e.sum(dim=2).clamp_min(1e-12)
    num = (e * same.float()).sum(dim=2).clamp_min(1e-12)
    per_anchor = torch.log(denom) - torch.log(num)
    a = anchor.float()
    per_img = (per_anchor * a).sum(dim=1) / a.sum(dim=1).clamp_min(1.0)
    return per_img[anchor.any(dim=1)].mean(), n_anchors
