"""The SPICE probe: its instance truth, its pools, its clustering and metrics, and one end-to-end
run on a synthetic extraction built through the real `draw_pools`.

What these pin, in order of what a mistake would cost:

* the shower key climbs to the topmost e+-/gamma ancestor and stops at anything else, so one
  photon's pixels share a key and a muon's delta ray does not join the muon;
* the pools follow the suite's event split: test pixels only on the held-out side, tuning and
  training events disjoint and on the training side;
* an instance is scored or not on the whole event, before the per-event cap thins it;
* a perfect clustering scores 1 and separable embeddings are recovered by the seed loop.
"""

from __future__ import annotations

import numpy as np
import pytest

from wcfm.eval.balancing import event_split, pixel_event_index
from wcfm.eval.format import EvalSet, FeatureStore, Provenance
from wcfm.eval.pools import (
    EVENT_POOLED_FROM,
    PoolSpec,
    draw_pools,
    mean_pool,
    spice_instance_keys,
    spice_scored,
)

N_EVENTS = 20
DIM = 8


def _event(rng):
    """One event: two tracks, two showers (one in two pieces), and background.

    Ancestry (mcpart): photon 20 -> e- 10 -> e- 12, photon 21 -> e- 11, muon 4 -> delta e- 5.
    Shower pixels carry track ids 10, -12 and 11; the delta ray 5 is labelled Shower too and
    must not climb into the muon.
    """
    tid = np.concatenate([[4] * 15, [7] * 15, [10] * 8, [-12] * 6, [11] * 12, [5] * 11, [0] * 9])
    lab = np.concatenate([[1] * 30, [2] * 37, [0] * 9])
    xy = np.concatenate(
        [
            np.column_stack([np.arange(15) + 100, np.full(15, 100)]),
            np.column_stack([np.arange(15) + 100, np.full(15, 400)]),
            rng.randint(600, 620, (14, 2)),
            rng.randint(800, 820, (12, 2)),
            rng.randint(300, 320, (11, 2)),
            rng.randint(0, 1000, (9, 2)),
        ]
    )
    return tid, lab, xy


MCPART = {"trackid": [20, 10, 12, 21, 11, 4, 5], "motherid": [0, 20, 10, 0, 21, 0, 4],
          "pid": [22, 11, 11, 22, 11, 13, 11]}  # fmt: skip


def _truth(n_events=N_EVENTS, seed=0):
    rng = np.random.RandomState(seed)
    parts = [_event(rng) for _ in range(n_events)]
    per = len(parts[0][0])
    truth = {
        "pixel_trackid": np.concatenate([p[0] for p in parts]).astype(np.int32),
        "pixel_labels": np.concatenate([p[1] for p in parts]).astype(np.int8),
        "labels": np.zeros(n_events, dtype=np.int64),
    }
    n_rows = len(MCPART["trackid"])
    for table in ("mcpart", "simchnl"):
        truth[f"{table}_offsets"] = np.arange(n_events + 1, dtype=np.int64) * n_rows
        for c in ("trackid", "motherid", "pid"):
            truth[f"{table}_{c}"] = np.tile(np.asarray(MCPART[c], np.int32), n_events)
    geometry = {
        "positions": np.concatenate([p[2] for p in parts]).astype(np.int32),
        "charges": rng.uniform(1, 100, per * n_events).astype(np.float32),
        "offsets": np.arange(n_events + 1, dtype=np.int64) * per,
    }
    return truth, geometry


# ------------------------------------------------------------------------------- instance truth


def test_shower_key_is_the_topmost_em_ancestor_and_stops_at_a_muon():
    truth, geometry = _truth(n_events=1)
    key = spice_instance_keys(
        truth["pixel_labels"], truth["pixel_trackid"], geometry["offsets"], "shower", truth
    )
    tid = np.abs(truth["pixel_trackid"])
    assert set(key[np.isin(tid, (10, 12))]) == {20}  # one photon, two pieces
    assert set(key[tid == 11]) == {21}
    assert set(key[tid == 5]) == {5}  # the muon is not an e+-/gamma: the delta ray stops
    assert (key[truth["pixel_labels"] != 2] == 0).all()


def test_track_key_is_the_absolute_track_id_on_track_pixels_only():
    truth, geometry = _truth(n_events=1)
    key = spice_instance_keys(
        truth["pixel_labels"], truth["pixel_trackid"], geometry["offsets"], "track"
    )
    lab = truth["pixel_labels"]
    np.testing.assert_array_equal(key[lab == 1], np.abs(truth["pixel_trackid"][lab == 1]))
    assert (key[lab != 1] == 0).all()


def test_the_first_table_listing_a_track_wins():
    truth, geometry = _truth(n_events=1)
    # simchnl says 10's mother is the muon; mcpart, listed first, says photon 20.
    truth["simchnl_motherid"] = np.where(
        truth["simchnl_trackid"] == 10, 4, truth["simchnl_motherid"]
    ).astype(np.int32)
    key = spice_instance_keys(
        truth["pixel_labels"], truth["pixel_trackid"], geometry["offsets"], "shower", truth
    )
    assert set(key[np.abs(truth["pixel_trackid"]) == 10]) == {20}


def test_an_instance_is_scored_per_event_at_the_minimum_size():
    offsets = np.array([0, 19, 38])
    key = np.array([1] * 9 + [2] * 10 + [1] * 10 + [0] * 9)
    scored = spice_scored(key, offsets, 10)
    assert not scored[:9].any()  # 9 pixels of key 1 in event 0
    assert scored[9:19].all()
    assert scored[19:29].all()  # the same key in event 1 is its own instance
    assert not scored[29:].any()


# ------------------------------------------------------------------------------- the pools


def _spec(**kw):
    return PoolSpec(spice=True, spice_tune_events=3, spice_max_pixels=20, **kw)


def test_spice_pools_follow_the_suite_split():
    truth, geometry = _truth()
    spec = _spec()
    pools = draw_pools(truth=truth, geometry=geometry, spec=spec)
    offsets = geometry["offsets"]
    ev = pixel_event_index(offsets)
    is_train = event_split(N_EVENTS, spec.seed, spec.train_frac)
    for cls in ("track", "shower"):
        tr, tu, te = (pools[f"spice_{cls}_{p}"] for p in ("train", "tune", "test"))
        assert not is_train[ev[te]].any() and is_train[ev[tr]].all() and is_train[ev[tu]].all()
        assert not set(ev[tr]) & set(ev[tu])
        assert len(set(ev[tu])) == 3 and len(set(ev[tr])) == is_train.sum() - 3
        for p in (tr, tu):
            assert np.bincount(ev[p]).max() <= 20
            assert (np.diff(p) > 0).all()
        # every held-out scored pixel, nothing else
        lab = 1 if cls == "track" else 2
        assert (truth["pixel_labels"][te] == lab).all()
    # the delta-ray shower (11 px) is scored, the background is not
    assert (truth["pixel_trackid"][pools["spice_shower_test"]] != 0).all()


def test_spice_pools_are_off_unless_asked_and_need_the_tables_for_showers():
    truth, geometry = _truth()
    spec = PoolSpec()
    pools = draw_pools(truth=truth, geometry=geometry, spec=spec)
    assert not any(k.startswith("spice_") for k in pools)
    assert spec.notes["spice"].startswith("not drawn")

    no_tables = {k: v for k, v in truth.items() if not k.startswith("simchnl_")}
    spec = _spec()
    pools = draw_pools(truth=no_tables, geometry=geometry, spec=spec)
    assert "spice_track_test" in pools and "spice_shower_test" not in pools
    assert "rich-tier" in spec.notes["spice_shower"]


def test_the_cap_does_not_change_which_instances_are_scored():
    """A 12-pixel shower capped to a few rows is still scored: size is judged on the event."""
    truth, geometry = _truth()
    pools = draw_pools(truth=truth, geometry=geometry, spec=_spec())
    tid = np.abs(truth["pixel_trackid"][pools["spice_shower_train"]])
    assert {10, 12, 11, 5} >= set(tid.tolist()) and len(set(tid.tolist())) >= 3


# ------------------------------------------------------------------------------- metrics


def test_a_perfect_clustering_scores_one_whatever_the_label_names():
    from wcfm.eval.probes.probe_spice import scores, summarize

    true = np.array([0, 0, 1, 1, 2, 2])
    pur, eff, ari, nt, npred = scores(true, np.array([5, 5, 9, 9, 1, 1]))
    assert (pur, eff, ari, nt, npred) == (1.0, 1.0, 1.0, 3, 3)
    one = scores(np.zeros(4, int), np.zeros(4, int))
    s = summarize([(pur, eff, ari, nt, npred), one])
    assert s["ari_ntrue2"] == 1.0 and s["events_ntrue2"] == 1 and s["events"] == 2


def test_unassigned_pixels_are_each_their_own_cluster():
    from wcfm.eval.probes.probe_spice import scores

    pur, eff, _, _, npred = scores(np.array([0, 0, 0]), np.array([-1, -1, -1]))
    assert npred == 3 and pur == 1.0 and eff == pytest.approx(1 / 3)


def test_infer_recovers_separable_embeddings():
    from wcfm.eval.probes.probe_spice import infer

    e = np.concatenate([np.zeros((5, 2)), np.ones((5, 2))]).astype(np.float32)
    s = np.full(10, 0.05, np.float32)
    sd = np.linspace(1, 0.5, 10).astype(np.float32)
    lab = infer(e, s, sd, s0=0.1, p0=0.5)
    assert len(set(lab[:5])) == 1 and len(set(lab[5:])) == 1 and lab[0] != lab[5]
    assert (infer(e, s, sd, s0=2.0, p0=0.5) == 0).all()  # no seed clears s0


# ------------------------------------------------------------------------------- end to end


def _store(root, rows="all", spec=None):
    truth, geometry = _truth()
    rng = np.random.RandomState(3)
    es_root = root / "features" / "eval_set"
    EvalSet.create(
        es_root,
        id="set-s",
        event_keys=[f"ev{i}" for i in range(N_EVENTS)],
        truth=truth,
        geometry=geometry,
    )
    spec = spec or _spec()
    pools = draw_pools(truth=truth, geometry=geometry, spec=spec)
    sample = pools.pop(EVENT_POOLED_FROM)
    n = len(truth["pixel_labels"])
    key = np.abs(truth["pixel_trackid"].astype(np.int64))
    block = np.zeros((n, DIM), np.float32)
    block[np.arange(n), key % DIM] = 1.0
    block += rng.normal(0, 0.1, block.shape).astype(np.float32)
    if rows == "pooled":
        row_index = np.unique(np.concatenate([p for p in pools.values() if len(p)]))
        pools = {k: np.searchsorted(row_index, v) for k, v in pools.items()}
    else:
        row_index = np.arange(n)
    store_root = root / "features" / "epoch3"
    store = FeatureStore(store_root)
    store.write_features("student", "out", block[row_index])
    store.write_event_means(
        "student", "out", mean_pool(block, sample, geometry["offsets"], N_EVENTS)
    )
    store.write_pools(row_index=row_index, **pools)
    store.write_provenance(
        Provenance(
            eval_set_id="set-s",
            event_key_hash="h",
            checkpoint="checkpoint_epoch3.pt",
            checkpoint_sha256="beef",
            sources=["student"],
            taps=["out"],
            rows=rows,
            pool_spec=spec.as_dict(),
            pool_per_class=spec.per_class,
            pool_seed=spec.seed,
        )
    )
    return store_root


@pytest.fixture
def fast(monkeypatch):
    from wcfm.eval.probes import probe_spice

    monkeypatch.setattr(probe_spice, "STEPS", 40)
    monkeypatch.setattr(probe_spice, "SEEDINESS_GRID", (0.0, 0.5))
    monkeypatch.setattr(probe_spice, "KERNEL_GRID", (0.3, 0.7))
    monkeypatch.setattr(
        probe_spice, "POOL_SPEC", {**probe_spice.POOL_SPEC, "spice_tune_events": 3,
                                   "spice_max_pixels": 20}
    )  # fmt: skip
    return probe_spice


@pytest.mark.parametrize("rows", ["all", "pooled"])
def test_the_probe_scores_both_classes_and_the_mean(tmp_path, fast, rows):
    out = tmp_path / "spice.json"
    assert fast.main([str(_store(tmp_path / "run", rows)), f"--out={out}"]) == 0
    import json

    (entry,) = json.loads(out.read_text()).values()
    m = entry["spice"]
    for cls in ("track", "shower"):
        assert m[cls]["n_tune_events"] == 3
        assert m[cls]["n_test_events"] == N_EVENTS - int(0.8 * N_EVENTS)
        assert m[f"ari_{cls}"] == m[cls]["test"]["ari_ntrue2"]
    assert m["ari"] == pytest.approx((m["ari_track"] + m["ari_shower"]) / 2, abs=1e-4)


def test_the_probe_refuses_a_store_drawn_without_spice_pools(tmp_path, fast):
    store = _store(tmp_path / "run", spec=PoolSpec())
    with pytest.raises(SystemExit, match="extract with --spice"):
        fast.main([str(store), f"--out={tmp_path / 'x.json'}"])
