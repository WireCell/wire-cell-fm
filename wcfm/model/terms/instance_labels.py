"""Pseudo-instance labels from the pixels of the clean image alone.

`connected_components` takes the `(coords, offsets)` of a batch and returns one id per row. The
occupied pixels are dilated `dilate` times by the 3x3 square, then labelled with 8-connectivity.
Two dilated pixels touch exactly when their Chebyshev distance is at most `2 * dilate + 1`, so
the labels are the components of that radius graph and no dense image is built. Every row is
labelled, and ids are unique across the batch, so a consumer comparing two rows of one image
compares ids and never needs the image index. It runs on the device the coordinates are on.

The labels are targets computed from the unmasked image; nothing derived from them may enter a
student's input, or the masked pixels' instance membership reaches the encoder.
"""

from __future__ import annotations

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
