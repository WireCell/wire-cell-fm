""" Common operation for handling WarpConvNet's `Voxels`.
    Definition of the 'Batch' dataclass, which is the common return type of all three readers.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor
from warpconvnet.geometry.coords.integer import IntCoords
from warpconvnet.geometry.features.cat import CatFeatures
from warpconvnet.geometry.types.voxels import Voxels


def voxels_from(coords: Tensor, feats: Tensor, offsets: Tensor) -> Voxels:
    """Build a batched `Voxels` from concatenated coords, features and CSR offsets.

    A wrapper around WarpConvNet's `Voxels` constructor. `offsets` is the CSR row pointer:
    length `B + 1`, `offsets[0] == 0`, and `offsets[-1] == coords.shape[0]`. It is passed to
    the coordinates, the features and the container alike.
    """
    if coords.shape[0] != feats.shape[0]:
        raise ValueError(
            f"coords and feats disagree on row count: {coords.shape[0]} vs {feats.shape[0]}"
        )
    if int(offsets[0]) != 0 or int(offsets[-1]) != coords.shape[0]:
        raise ValueError(
            f"offsets must run 0..{coords.shape[0]}, got {int(offsets[0])}..{int(offsets[-1])}"
        )
    return Voxels(
        batched_coordinates=IntCoords(coords, offsets=offsets),
        batched_features=CatFeatures(feats, offsets=offsets),
        offsets=offsets,
    )


def batched_keys(*parts: tuple[Tensor, Tensor]) -> list[Tensor]:
    """One integer per `(image, x, y)` row, comparable across every `(coords, offsets)` part.

    The grid is sized from the largest coordinate of all the parts together: a coordinate past
    one part's extent would otherwise wrap onto another row's key.
    """
    nonempty = [c for c, _ in parts if c.shape[0]]
    W = int(max(int(c[:, 0].max()) for c in nonempty)) + 1 if nonempty else 1
    H = int(max(int(c[:, 1].max()) for c in nonempty)) + 1 if nonempty else 1
    out = []
    for c, offsets in parts:
        counts = (offsets[1:] - offsets[:-1]).to(c.device)
        b = torch.repeat_interleave(torch.arange(counts.shape[0], device=c.device), counts)
        out.append(b * (H * W) + c[:, 1].long() * W + c[:, 0].long())
    return out


UPCAST_MODES = ("parent", "idw")


def upcast(coarse: Voxels, fine: Voxels, factor: int, mode: str = "parent") -> Tensor:
    """`coarse`'s features at every row of `fine`, in `fine`'s row order.

    `parent`: each row takes the features of its parent, the `coarse` row in the same image at
    the fine coordinate floor-divided by `factor`. `idw`: an inverse-distance average over the
    coarse rows present in the parent's 3x3 neighbourhood, distances from the pixel centre to
    each coarse cell's centre in pixels, so a pixel near a cell edge leans toward the next
    cell, as `PolarMAEBackbone.upsample` averages over the nearest group centres.

    A strided convolution emits a voxel under every input voxel, so a fine map and an encoder
    stage computed from it always have the parents; a row without one raises rather than
    leaving a pixel with no feature.
    """
    if mode not in UPCAST_MODES:
        raise ValueError(f"upcast mode must be one of {UPCAST_MODES}, got {mode!r}")
    fc = fine.coordinate_tensor
    feats = coarse.feature_tensor
    if fc.shape[0] == 0:
        return feats.new_zeros(0, feats.shape[1])
    parent = torch.div(fc, factor, rounding_mode="floor") if factor > 1 else fc
    cc = coarse.coordinate_tensor
    if cc.shape[0] == 0:
        raise RuntimeError(f"{fc.shape[0]} rows have no parent: the coarse map is empty")
    idw = mode == "idw" and factor > 1
    shifts = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)] if idw else [(0, 0)]
    # Neighbours left of or above the canvas are clamped onto it for the key and masked out
    # below. One `batched_keys` call for all of them: it sizes its grid from every part.
    nbs = [parent + torch.tensor(s, dtype=parent.dtype, device=parent.device) for s in shifts]
    c_keys, *nb_keys = batched_keys(
        (cc, coarse.offsets), *((nb.clamp(min=0), fine.offsets) for nb in nbs)
    )
    c_sorted, c_order = c_keys.sort()

    def lookup(keys: Tensor) -> tuple[Tensor, Tensor]:
        pos = torch.searchsorted(c_sorted, keys).clamp(max=c_sorted.shape[0] - 1)
        return c_order[pos], c_sorted[pos] == keys

    rows, found = lookup(nb_keys[shifts.index((0, 0))])
    n_missed = int((~found).sum())
    if n_missed:
        raise RuntimeError(f"{n_missed} of {fc.shape[0]} rows have no parent at {factor}x")
    if not idw:
        return feats[rows]
    centre = fc.float() + 0.5
    acc = torch.zeros(fc.shape[0], feats.shape[1], dtype=torch.float32, device=feats.device)
    wsum = acc.new_zeros(fc.shape[0], 1)
    for nb, keys in zip(nbs, nb_keys, strict=True):
        nb_rows, ok = lookup(keys)
        ok = ok & (nb >= 0).all(dim=1)
        d = ((nb.float() + 0.5) * factor - centre).norm(dim=1, keepdim=True)
        w = ok.unsqueeze(1).float() / (d + 1e-3)
        acc += w * feats[nb_rows].float()
        wsum += w
    return (acc / wsum).to(feats.dtype)


def offsets_from_counts(counts: Tensor | list[int]) -> Tensor:
    """CSR offsets from per-sample row counts. The other half of the duplicated incantation."""
    if not isinstance(counts, Tensor):
        counts = torch.tensor(counts, dtype=torch.int64)
    counts = counts.to(torch.int64)
    return torch.cat([counts.new_zeros(1), counts.cumsum(0)])


@dataclass(frozen=True)
class Batch:
    """What every backend yields: pixels, and the truth that came with them.

    Voxels: sparse representation native of WarpConvNet. 
    Meta: a dict of truth info (tensors and other objects), depending on how much
          truth is returned.

    """

    voxels: Voxels
    meta: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Any]:
        return iter((self.voxels, self.meta))

    @property
    def batch_size(self) -> int:
        return len(self.voxels.offsets) - 1

    def to(self, device: torch.device | str) -> Batch:
        """Move pixels to a device. `meta` tensors move too; lists and strings do not."""
        moved = {
            k: v.to(device) if isinstance(v, Tensor) else v
            for k, v in self.meta.items()
        }
        return Batch(self.voxels.to(device), moved)
