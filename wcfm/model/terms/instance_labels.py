"""Pseudo-instance labels from the pixels of the clean image alone.

Both labellers take the `(coords, offsets)` of a batch and return one id per row, 0 where the
row has no label. Ids are unique across the batch, so a consumer comparing two rows of one image
compares ids and never needs the image index. Both run on the device the coordinates are on.

- `connected_components`: occupied pixels, dilated `dilate` times by the 3x3 square, then
  labelled with 8-connectivity. Two dilated pixels touch exactly when their Chebyshev distance
  is at most `2 * dilate + 1`, so the labels are the components of that radius graph and no
  dense image is built. Every row is labelled.
- `hough_segments`: sequential Hough on the half-resolution dedup of each image. Take the
  tallest accumulator cell, claim the unclaimed cells within `delta` of its line, split the
  claim at arc gaps wider than `gap`, keep runs of at least `min_hits`, erase the claim's votes,
  repeat until no cell reaches `vote_min` or an image has `k` segments. `delta` and `gap` are in
  half-resolution pixels. Rows of a cell no segment claimed get 0.

The labels are targets computed from the unmasked image; nothing derived from them may enter a
student's input, or the masked pixels' instance membership reaches the encoder.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def _image_index(offsets: Tensor, device: torch.device) -> Tensor:
    counts = (offsets[1:] - offsets[:-1]).to(device)
    return torch.repeat_interleave(torch.arange(counts.shape[0], device=device), counts)


@torch.no_grad()
def connected_components(coords: Tensor, offsets: Tensor, dilate: int = 2) -> Tensor:
    """Component id per row, 1-based: the smallest row index of the component, plus one."""
    n = coords.shape[0]
    device = coords.device
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    r = 2 * dilate + 1
    b = _image_index(offsets, device)
    x = coords[:, 0].long() + r
    y = coords[:, 1].long() + r
    W = int(x.max()) + r + 1
    H = int(y.max()) + r + 1
    key = b * (H * W) + y * W + x
    sorted_key, order = torch.sort(key)

    src, dst = [], []
    for dx in range(-r, r + 1):
        for dy in range(0, r + 1):
            if dy == 0 and dx <= 0:
                continue  # half the offsets: each pair once
            q = key + dy * W + dx
            pos = torch.searchsorted(sorted_key, q).clamp_(max=n - 1)
            hit = sorted_key[pos] == q
            src.append(hit.nonzero(as_tuple=True)[0])
            dst.append(order[pos[hit]])
    i = torch.cat(src)
    j = torch.cat(dst)

    # Union by smallest index with pointer jumping: parents only ever decrease, so the
    # pointers form a forest and the fixed point labels every row with its component's minimum.
    lab = torch.arange(n, device=device)
    while True:
        li, lj = lab[i], lab[j]
        if bool((li == lj).all()):
            break
        lab.scatter_reduce_(0, li, lj, reduce="amin")
        lab.scatter_reduce_(0, lj, li, reduce="amin")
        while True:
            jumped = lab[lab]
            if bool((jumped == lab).all()):
                break
            lab = jumped
    return lab + 1


@torch.no_grad()
def hough_segments(
    coords: Tensor,
    offsets: Tensor,
    k: int = 128,
    n_theta: int = 180,
    rho_bin: float = 1.0,
    delta: float = 4.0,
    vote_min: float = 8.0,
    min_hits: int = 6,
    gap: float = 8.0,
) -> Tensor:
    """Segment id per row, 1-based, 0 for a row no segment claimed.

    Every image runs the peak, claim, split and erase loop in the same iteration: one argmax
    over `[B, rho * theta]` per iteration instead of one per image, which is what keeps the
    device synchronisations per step independent of the batch size.
    """
    device = coords.device
    n = coords.shape[0]
    out = torch.zeros(n, dtype=torch.long, device=device)
    B = offsets.shape[0] - 1
    if n == 0 or B == 0:
        return out
    bidx = _image_index(offsets, device)

    half = torch.div(coords.long(), 2, rounding_mode="floor")
    hkey = bidx * (1 << 40) + half[:, 0] * 100000 + half[:, 1]
    uk, inv = torch.unique(hkey, return_inverse=True)
    M = uk.shape[0]
    ub = torch.div(uk, 1 << 40, rounding_mode="floor")
    rem = uk - ub * (1 << 40)
    p = torch.stack([torch.div(rem, 100000, rounding_mode="floor"), rem % 100000], 1).to(
        torch.float32
    )
    cnt = torch.bincount(ub, minlength=B).clamp(min=1).to(torch.float32)
    p = p - (torch.zeros(B, 2, device=device).index_add_(0, ub, p) / cnt.unsqueeze(1))[ub]

    th = torch.arange(n_theta, device=device, dtype=torch.float32) * (math.pi / n_theta)
    cos_t, sin_t = th.cos(), th.sin()
    rho = p[:, 0:1] * cos_t + p[:, 1:2] * sin_t
    rmax = (
        torch.zeros(B, device=device).scatter_reduce_(
            0, ub, rho.abs().amax(1), reduce="amax", include_self=True
        )
        + rho_bin
    )
    nr = int((2 * rmax / rho_bin).max()) + 2
    width = nr * n_theta
    ri = ((rho + rmax[ub].unsqueeze(1)) / rho_bin).long().clamp_(0, nr - 1)
    flat = ub.unsqueeze(1) * width + ri * n_theta + torch.arange(n_theta, device=device)
    acc = (
        torch.zeros(B * width, device=device)
        .scatter_add_(0, flat.reshape(-1), torch.ones(flat.numel(), device=device))
        .view(B, width)
    )

    seg = torch.full((M,), -1, dtype=torch.long, device=device)
    alive = torch.ones(M, dtype=torch.bool, device=device)
    made = torch.zeros(B, dtype=torch.long, device=device)
    nxt = 0
    for _ in range(4 * k):
        val, cell = acc.max(dim=1)
        run = (val >= vote_min) & (made < k)
        if not bool(run.any()):
            break
        rb = torch.div(cell, n_theta, rounding_mode="floor")
        tb = cell - rb * n_theta
        r0 = rb.to(torch.float32) * rho_bin - rmax
        ct, st = cos_t[tb], sin_t[tb]
        d = (p[:, 0] * ct[ub] + p[:, 1] * st[ub] - r0[ub]).abs()
        inl = alive & (d <= delta) & run[ub]

        # An image whose line claims too few cells retires that cell instead.
        ninl = torch.bincount(ub[inl], minlength=B)
        too_few = run & (ninl < min_hits)
        if bool(too_few.any()):
            acc[too_few, cell[too_few]] = 0.0
            inl &= ~too_few[ub]
        if not bool(inl.any()):
            continue

        idx = inl.nonzero(as_tuple=True)[0]
        a = p[idx, 0] * (-st[ub[idx]]) + p[idx, 1] * ct[ub[idx]]
        order = torch.argsort(ub[idx].to(torch.float64) * 1e9 + a.to(torch.float64))
        idx, a = idx[order], a[order]
        ib = ub[idx]
        brk = torch.ones(idx.shape[0], dtype=torch.bool, device=device)
        brk[1:] = (ib[1:] != ib[:-1]) | ((a[1:] - a[:-1]) > gap)
        run_id = brk.cumsum(0) - 1
        keep = torch.bincount(run_id) >= min_hits
        run_img = torch.zeros_like(keep, dtype=torch.long).scatter_reduce_(
            0, run_id, ib, reduce="amax", include_self=False
        )
        kept = keep.nonzero(as_tuple=True)[0]
        gid = torch.full_like(run_img, -1)
        gid[kept] = torch.arange(kept.shape[0], device=device) + nxt
        nxt += int(kept.shape[0])
        made = made + torch.bincount(run_img[kept], minlength=B)
        good = keep[run_id]
        seg[idx[good]] = gid[run_id][good]

        acc.view(-1).scatter_add_(
            0, flat[inl].reshape(-1), -torch.ones(int(inl.sum()) * n_theta, device=device)
        )
        acc.clamp_(min=0.0)
        alive &= ~inl
    return seg[inv] + 1


LABELLERS = {"cc": connected_components, "hough": hough_segments}
