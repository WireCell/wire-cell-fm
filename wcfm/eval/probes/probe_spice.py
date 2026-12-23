"""SPICE probe: can a linear head on frozen features tell individual tracks and showers apart?

After SPICE (Koh et al., arXiv:2007.03083), on the 2D image. Each class in `SPICE_CLASSES` gets
its own head, three linear maps of a pixel's standardized feature vector `f`:

- embedding `x~ + tanh(A f)`, where `x~ = position / HALF - 1` is the pixel's own coordinate, so
  the head starts from pure geometry and the features can only shift a pixel within a unit box;
- spread `sigma = 2 sigmoid(c f)`, floored at `SIGMA_FLOOR`;
- seediness `sigmoid(d f)`.

Loss, per event: each true instance is a Gaussian kernel at its mean embedding with its mean
spread; binary cross-entropy of every pixel's kernel value against its membership, a smoothing
term pulling each pixel's spread to its instance's, a hinge pushing instance means at least
`2 DELTA_D` apart, and the seediness regressed onto the pixel's own (detached) kernel value.

Clustering: pixels in decreasing seediness become seeds while their seediness is at least `s0`;
each seed claims the unclaimed pixels whose kernel value exceeds `p0`, and every pixel finally
takes the seed whose kernel is largest. `s0` and `p0` are chosen on the tuning events by
`ari_ntrue2` over `SEEDINESS_GRID` x `KERNEL_GRID`, then fixed for the test events.

Scores, per event: SPICE purity (mean over predicted clusters of the largest true share) and
efficiency (mean over true instances of the largest predicted share), and the adjusted Rand index.
The headline is `ari_ntrue2`, the ARI averaged over test events with at least two scored true
instances; an event with one instance has ARI 0 whatever the prediction. `ari` is the mean of the
track and shower headlines, one number with equal weight per class.

The population is the extraction's: `spice_<class>_{train,tune,test}` from `wcfm.eval.pools`,
which also defines what an instance is (`spice_instance_keys`) and which are scored. A store
extracted without `spice=True` has no such pools and the probe refuses it.

Its runtime is the clustering, a Python loop per event repeated over the 54-point grid on the
tuning events: about 30 minutes per class on one CPU core. The training rows are held in memory
(fp16), about 6 GB for a 384-dim readout.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..pools import SPICE_CLASSES, SPICE_TABLES, spice_instance_keys
from .features import Features, load_features
from .results import run_header, run_label, write_json

__all__ = ["infer", "main", "run_one", "scores", "spice_metric", "summarize"]

#: The pool constants this probe is written against (`PoolSpec.check`).
POOL_SPEC = {
    "spice": True,
    "spice_tune_events": 300,
    "spice_max_pixels": 1_500,
    "spice_min_pixels": 10,
}

STEPS = 20_000
BATCH_EVENTS = 8
LR = 1e-3
PCT_START = 0.05
CLIP = 1.0
#: The hinge margin between instance means, in embedding units.
DELTA_D = 0.02
#: Positions are scaled by this before the shift: `x~ = position / HALF - 1`.
HALF = 564.5
#: Spread bias at initialization: sigma ~ 0.02, about 11 pixels.
SIGMA_BIAS = -4.6
#: A spread that underflows to 0 makes the kernel 0/0 and the cross-entropy NaN.
SIGMA_FLOOR = 1e-4
SEEDINESS_GRID = (0.0, 0.1, 0.25, 0.5, 0.65, 0.8)
KERNEL_GRID = (0.03, 0.06, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.95)
#: Rows read from the feature block at a time when standardizing.
_CHUNK = 200_000


# ------------------------------------------------------------------------------- metrics


def scores(true: np.ndarray, pred: np.ndarray) -> tuple[float, float, float, int, int]:
    """`(purity, efficiency, ari, n_true, n_pred)` for one event; `pred < 0` is unassigned,
    each such pixel its own cluster."""
    from sklearn.metrics import adjusted_rand_score

    pred = np.asarray(pred).copy()
    neg = pred < 0
    if neg.any():
        pred[neg] = pred.max(initial=-1) + 1 + np.arange(neg.sum())
    _, t = np.unique(true, return_inverse=True)
    _, p = np.unique(pred, return_inverse=True)
    c = np.zeros((t.max() + 1, p.max() + 1), np.int64)
    np.add.at(c, (t, p), 1)
    pur = float(np.mean(c.max(0) / c.sum(0)))
    eff = float(np.mean(c.max(1) / c.sum(1)))
    return pur, eff, float(adjusted_rand_score(t, p)), int(c.shape[0]), int(c.shape[1])


def summarize(rows: list[tuple]) -> dict:
    """Per-event `scores` averaged: purity and efficiency over every event, ARI over events with
    at least two true instances (`ari_ntrue2`; `ari_spice_filter` also needs two predicted), and
    the same by true multiplicity."""
    r = np.array(rows, float)
    if not len(r):
        return {}
    m2 = r[:, 3] >= 2
    both = m2 & (r[:, 4] >= 2)
    out = {
        "events": int(len(r)),
        "purity": round(float(r[:, 0].mean()), 4),
        "efficiency": round(float(r[:, 1].mean()), 4),
        "ari_ntrue2": round(float(r[m2, 2].mean()), 4) if m2.any() else None,
        "events_ntrue2": int(m2.sum()),
        "ari_spice_filter": round(float(r[both, 2].mean()), 4) if both.any() else None,
    }
    for name, sel in (
        ("1", r[:, 3] == 1),
        ("2", r[:, 3] == 2),
        ("3", r[:, 3] == 3),
        ("4+", r[:, 3] >= 4),
    ):
        if sel.any():
            out[f"n{name}"] = {
                "events": int(sel.sum()),
                "purity": round(float(r[sel, 0].mean()), 4),
                "efficiency": round(float(r[sel, 1].mean()), 4),
                "ari": round(float(r[sel, 2].mean()), 4),
            }
    return out


# ------------------------------------------------------------------------------- the head


def _head(d: int):
    import torch

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.off = torch.nn.Linear(d, 2)
            self.sig = torch.nn.Linear(d, 1)
            self.seed = torch.nn.Linear(d, 1)
            # The embedding starts as the pixel's own coordinate.
            torch.nn.init.zeros_(self.off.weight)
            torch.nn.init.zeros_(self.off.bias)
            torch.nn.init.constant_(self.sig.bias, SIGMA_BIAS)

        def forward(self, f, xt):
            e = xt + torch.tanh(self.off(f))
            s = (2 * torch.sigmoid(self.sig(f)).squeeze(1)).clamp_min(SIGMA_FLOOR)
            return e, s, torch.sigmoid(self.seed(f)).squeeze(1)

    return Head()


def _loss(head, f, xt, inst):
    import torch
    import torch.nn.functional as F

    e, s, sd = head(f, xt)
    if not (torch.isfinite(e).all() and torch.isfinite(s).all()):
        raise FloatingPointError(f"non-finite embedding or spread on an event of {len(inst)} px")
    _, inv = torch.unique(inst, return_inverse=True)
    oh = F.one_hot(inv).float()
    k = oh.shape[1]
    cnt = oh.sum(0)
    mu = (oh.T @ e) / cnt[:, None]
    sk = (oh.T @ s) / cnt
    p = torch.exp(-(torch.cdist(e, mu) ** 2) / (2 * sk[None] ** 2)).clamp(1e-6, 1 - 1e-6)
    l_mask = F.binary_cross_entropy(p, oh, reduction="none").mean(0).mean()
    l_smooth = ((s - sk.detach()[inv]) ** 2).mean()
    l_inter = torch.zeros((), device=e.device)
    if k > 1:
        dm = torch.cdist(mu, mu)
        iu = torch.triu_indices(k, k, 1, device=e.device)
        l_inter = (torch.relu(2 * DELTA_D - dm[iu[0], iu[1]]) ** 2).sum() / (k * (k - 1))
    l_seed = ((sd - p[torch.arange(len(inv)), inv].detach()) ** 2).mean()
    return l_mask + l_smooth + l_inter + l_seed


def infer(e: np.ndarray, s: np.ndarray, sd: np.ndarray, s0: float, p0: float) -> np.ndarray:
    """Seed clustering of one event's head outputs (embedding, spread, seediness) -> labels."""
    order = np.argsort(-sd, kind="stable")
    free = np.ones(len(sd), bool)
    seeds = []
    for i in order:
        if sd[i] < s0 or not free.any():
            break
        if not free[i]:
            continue
        pk = np.exp(-((e - e[i]) ** 2).sum(1) / (2 * s[i] ** 2))
        seeds.append(pk)
        free &= pk <= p0
        free[i] = False
    if not seeds:
        return np.zeros(len(sd), int)
    return np.stack(seeds, 1).argmax(1)


# ------------------------------------------------------------------------------- the data


def _tables(fx: Features) -> dict[str, np.ndarray]:
    names = [f"{t}_{c}" for t in SPICE_TABLES for c in ("offsets", "trackid", "motherid", "pid")]
    return {n: np.asarray(fx.eval_set.read(fx.eval_set_root, n)) for n in names}


def _events(fx: Features, rows: np.ndarray, key: np.ndarray) -> list[dict]:
    """The pool's rows split by event, each with its instance index per row."""
    if len(rows) > 1 and not np.all(np.diff(rows) > 0):
        raise ValueError("a SPICE pool is not sorted, so its events are not contiguous")
    cuts = np.flatnonzero(np.diff(fx.pixel_event[rows])) + 1
    return [
        {"rows": r, "inst": np.unique(key[r], return_inverse=True)[1].ravel()}
        for r in np.split(rows, cuts)
        if len(r)
    ]


def _moments(fx: Features, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and (unbiased) standard deviation of the feature columns over `rows`."""
    s = np.zeros(fx.feat.shape[1])
    ss = np.zeros(fx.feat.shape[1])
    for i in range(0, len(rows), _CHUNK):
        x = np.asarray(fx.feat[rows[i : i + _CHUNK]], dtype=np.float64)
        s += x.sum(0)
        ss += (x * x).sum(0)
    n = len(rows)
    mu = s / n
    var = np.maximum(ss / n - mu**2, 0.0) * n / max(n - 1, 1)
    return mu.astype(np.float32), (np.sqrt(var) + 1e-6).astype(np.float32)


# ------------------------------------------------------------------------------- the probe


def _fit_class(fx, cls: str, seed: int, device: str) -> dict:
    import torch

    key = spice_instance_keys(
        fx.truth["pixel_labels"],
        fx.truth["pixel_trackid"],
        fx.offsets,
        cls,
        _tables(fx) if cls == "shower" else None,
    )
    train, tune, test = (
        _events(fx, fx.pool(f"spice_{cls}_{part}"), key) for part in ("train", "tune", "test")
    )
    if not (train and tune and test):
        return {"error": f"an empty SPICE {cls} pool"}
    mu, sd = (
        torch.as_tensor(v, device=device) for v in _moments(fx, fx.pool(f"spice_{cls}_train"))
    )

    def inputs(ev, feat=None):
        f = np.asarray(fx.feat[ev["rows"]] if feat is None else feat, dtype=np.float32)
        xt = fx.positions[ev["rows"]].astype(np.float32) / HALF - 1
        return (
            (torch.as_tensor(f, device=device) - mu) / sd,
            torch.as_tensor(xt, device=device),
        )

    # Training reads each event many times, so its rows are held (fp16); the rest stream.
    for ev in train:
        ev["f"] = np.asarray(fx.feat[ev["rows"]])
        ev["inst_t"] = torch.as_tensor(ev["inst"], device=device)

    torch.manual_seed(seed)
    trng = np.random.default_rng(seed)
    head = _head(fx.feat.shape[1]).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=STEPS, pct_start=PCT_START
    )
    t0 = time.time()
    for step in range(STEPS):
        idx = trng.choice(len(train), BATCH_EVENTS, replace=False)
        loss = (
            sum(_loss(head, *inputs(train[i], train[i]["f"]), train[i]["inst_t"]) for i in idx)
            / BATCH_EVENTS
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), CLIP)
        opt.step()
        sched.step()
        if step % 2000 == 0:
            print(f"  {cls} step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    for ev in train:
        del ev["f"], ev["inst_t"]
    head.eval()

    def outputs(ev):
        with torch.no_grad():
            return tuple(t.cpu().numpy() for t in head(*inputs(ev)))

    tune_out = [outputs(ev) for ev in tune]
    grid = [(s0, p0) for s0 in SEEDINESS_GRID for p0 in KERNEL_GRID]
    swept = {
        (s0, p0): summarize(
            [scores(ev["inst"], infer(*o, s0, p0)) for ev, o in zip(tune, tune_out, strict=True)]
        )
        for s0, p0 in grid
    }
    s0, p0 = max(swept, key=lambda g: swept[g]["ari_ntrue2"] or -1)
    test_scores = summarize([scores(ev["inst"], infer(*outputs(ev), s0, p0)) for ev in test])
    print(
        f"  {cls}: s0={s0} p0={p0}  tune ARI {swept[(s0, p0)]['ari_ntrue2']}  "
        f"test ARI {test_scores['ari_ntrue2']} over {test_scores['events_ntrue2']} events  "
        f"({time.time() - t0:.0f}s)"
    )
    return {
        "s0": s0,
        "p0": p0,
        "n_train_events": len(train),
        "n_tune_events": len(tune),
        "n_test_events": len(test),
        "final_loss": float(loss.item()),
        "tune": swept[(s0, p0)],
        "test": test_scores,
        "ari": test_scores["ari_ntrue2"],
    }


def spice_metric(fx: Features, seed: int, device: str) -> dict:
    """Fit, tune and score one head per class; `ari` is the mean of the classes' headlines."""
    fx.pool_spec.check("probe_spice", **POOL_SPEC)
    res: dict = {}
    for cls in SPICE_CLASSES:
        if not fx.has_pool(f"spice_{cls}_test"):
            res[cls] = {"error": f"no spice_{cls} pools: {fx.pool_spec.notes}"}
            continue
        res[cls] = _fit_class(fx, cls, seed, device)
    aris = [res[c].get("ari") for c in SPICE_CLASSES]
    for cls, a in zip(SPICE_CLASSES, aris, strict=True):
        res[f"ari_{cls}"] = a
    res["ari"] = round(float(np.mean(aris)), 4) if all(a is not None for a in aris) else None
    return res


def run_one(store_root: Path, args) -> dict:
    fx = load_features(
        store_root, source=args.source, tap=args.tap, eval_set_root=args.eval_set_root
    )
    fx.require("pixel_labels", "pixel_trackid")
    if not any(fx.has_pool(f"spice_{c}_test") for c in SPICE_CLASSES):
        raise SystemExit(
            f"{store_root} has no SPICE pools: extract with --spice "
            f"({fx.pool_spec.notes.get('spice', 'no note recorded')})"
        )
    print(f"\n=== {run_label(store_root, args.source, args.tap)} ===")
    entry = run_header(fx, fx.pool_spec.seed, fx.pool_spec.spice_max_pixels)
    entry["metrics_run"] = ["spice"]
    m = spice_metric(fx, args.seed, args.device)
    m["seed"] = int(args.seed)
    entry["spice"] = m
    print(f"  ARI tracks {m['ari_track']}  showers {m['ari_shower']}  mean {m['ari']}")
    return entry


def main(argv: list[str] | None = None) -> int:
    from .runner import probe_argv

    args = probe_argv("spice", argv, default_out="spice.json")
    results = {}
    for store in args.features:
        results[run_label(store, args.source, args.tap)] = run_one(Path(store), args)
        write_json(results, args.out)
    write_json(results, args.out)
    print(f"\nwrote {args.out}")
    return 0
