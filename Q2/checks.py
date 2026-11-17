"""Validation steps 3 and 4 from CLAUDE.md (step 2 is build_graph.validate).

    transfer_edges(g)      every transfer edge lands on the FIRST W at its stop with
                           time >= arr + walk + min_transfer (exact, all edges)
    loophole(g)            real same-stop connections with 0 <= gap < min_transfer are
                           unreachable on the graph; gaps >= min_transfer are reachable
    cross_check(g, n)      CSA vs graph earliest arrival on random real queries

Each returns a small dict / DataFrame and raises AssertionError on failure.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from build_graph import _KEY, KIND_A, KIND_D, KIND_W, TEGraph, edge_types, walking_pairs
from config import DEFAULT, Config
from csa import CSA
from query import Router
from scipy.sparse.csgraph import dijkstra


# ---------------------------------------------------------------- transfer edges
def transfer_edges(g: TEGraph, cfg: Config = DEFAULT) -> dict:
    """Recompute every transfer edge's target from scratch and compare.

    For each transfer edge A(stop s, time a) -> W(stop s', time t):
      * (s, s') is a walking pair (or s == s'),
      * t >= a + walk(s, s') + min_transfer,
      * the previous W at s' (if any) is < a + walk + min_transfer (it is the FIRST W).
    Also: the number of transfer edges out of each A equals the number of its walking
    pairs that have such a W (none missing).
    """
    u, v, w, t = edge_types(g)
    tr = t == 4
    u, v = u[tr], v[tr]
    pairs = walking_pairs(g.stop_x, g.stop_y, cfg).set_index(["src", "dst"])["walk_s"]
    walk = pairs.reindex(pd.MultiIndex.from_arrays([g.stop[u], g.stop[v]])).to_numpy()
    assert not np.isnan(walk).any(), "transfer edge between stops that are not a walking pair"
    need = g.time[u] + walk.astype(np.int64) + cfg.min_transfer_s
    assert (g.time[v] >= need).all(), "transfer lands before arr + walk + min_transfer"

    Wn = np.flatnonzero(g.kind == KIND_W)                    # W nodes, sorted by (stop, time)
    wkey = g.stop[Wn].astype(np.int64) * _KEY + g.time[Wn]
    assert (np.diff(wkey) > 0).all()
    first = np.searchsorted(wkey, g.stop[v].astype(np.int64) * _KEY + need)
    assert np.array_equal(Wn[first], v), "transfer edge does not go to the first eligible W"

    # completeness: A nodes (non-first calls) x walking pairs that have an eligible W
    A = np.flatnonzero((g.kind == KIND_A) & (g.call_idx[np.maximum(g.call, 0)] > 0))
    p = pairs.reset_index()                                   # sorted by (src, dst)
    cnt = np.bincount(p["src"], minlength=len(g.stop_id))
    off = np.r_[0, np.cumsum(cnt)[:-1]]
    last_w = np.full(len(g.stop_id), -1, np.int64)            # latest W time per stop
    np.maximum.at(last_w, g.stop[Wn], g.time[Wn])
    reps = cnt[g.stop[A]]
    a_rep = np.repeat(A, reps)
    pos = np.repeat(off[g.stop[A]] - np.cumsum(reps) + reps, reps) + np.arange(len(a_rep))
    dst, ws = p["dst"].to_numpy()[pos], p["walk_s"].to_numpy()[pos]
    expected = int((g.time[a_rep] + ws + cfg.min_transfer_s <= last_w[dst]).sum())
    assert expected == len(u), f"transfer edges: {len(u)} stored, {expected} expected"
    return {"transfer_edges": int(len(u)), "walking_pairs_max_per_stop": int(cnt.max())}


# ---------------------------------------------------------------- loophole
def _same_stop_pairs(g: TEGraph, cfg: Config) -> pd.DataFrame:
    """For each alighting call, the first departure of ANOTHER trip at the same stop at or
    after its arrival. Columns: A, D (node ids), gap (s)."""
    n = len(g.call_trip)
    same_next = np.r_[g.call_trip[1:] == g.call_trip[:-1], False]
    same_prev = np.r_[False, g.call_trip[1:] == g.call_trip[:-1]]
    dc = np.flatnonzero(same_next)                           # boardable calls
    dkey = g.call_stop[dc].astype(np.int64) * _KEY + g.call_dep[dc]
    o = np.argsort(dkey, kind="stable")
    dc, dkey = dc[o], dkey[o]
    ac = np.flatnonzero(same_prev)                           # alighting calls
    pos = np.searchsorted(dkey, g.call_stop[ac].astype(np.int64) * _KEY + g.call_arr[ac])
    rows = []
    for off in range(4):                                     # skip the own trip (dwell) / same-trip ties
        p = pos + off
        ok = p < len(dc)
        a, d = ac[ok], dc[p[ok]]
        ok2 = (g.call_stop[d] == g.call_stop[a]) & (g.call_trip[d] != g.call_trip[a])
        rows.append(pd.DataFrame({"a": a[ok2], "d": d[ok2], "gap": g.call_dep[d[ok2]] - g.call_arr[a[ok2]]}))
    df = pd.concat(rows).sort_values(["a", "gap"]).drop_duplicates("a")
    df["A"], df["D"] = df["a"], n + df["d"]                   # node ids (A block, D block)
    return df.reset_index(drop=True)


def loophole(g: TEGraph, cfg: Config = DEFAULT, n: int = 200, seed: int = 0) -> dict:
    """Same-stop connections between different trips.

    gap < min_transfer: D must be unreachable from A (any way off the trip costs at least
    min_transfer, so no path can reach a departure that early).
    gap >= min_transfer (first departure after the gap): D reachable, dist == gap.
    """
    df = _same_stop_pairs(g, cfg)
    rng = np.random.default_rng(seed)
    short = df[df["gap"] < cfg.min_transfer_s]
    ok = df[df["gap"] >= cfg.min_transfer_s]
    short = short.iloc[rng.permutation(len(short))[:n]]
    ok = ok.iloc[rng.permutation(len(ok))[:n]]
    assert len(short), "no real short connection found to test"

    leaks = []
    for A, D, gap in short[["A", "D", "gap"]].itertuples(index=False):
        dist = dijkstra(g.adj, indices=A, limit=cfg.min_transfer_s)
        if np.isfinite(dist[D]):
            leaks.append((g.describe(A), g.describe(D), int(gap)))
    assert not leaks, f"min_transfer loophole: {leaks[:3]}"

    missed = []
    for A, D, gap in ok[["A", "D", "gap"]].itertuples(index=False):
        dist = dijkstra(g.adj, indices=A, limit=gap + 1)
        if dist[D] != gap:
            missed.append((g.describe(A), g.describe(D), int(gap), dist[D]))
    assert not missed, f"valid same-stop transfer not found at its gap: {missed[:3]}"

    ex = short.iloc[0]
    return {"short_tested": len(short), "short_available": int((df["gap"] < cfg.min_transfer_s).sum()),
            "valid_tested": len(ok),
            "example": f"{g.describe(int(ex.A))}  ->x  {g.describe(int(ex.D))} (gap {int(ex.gap)} s)"}


# ---------------------------------------------------------------- CSA vs graph
def random_queries(g: TEGraph, n: int, seed: int = 0) -> pd.DataFrame:
    """Random real (origin, destination, t0): origin has a boardable call, destination an
    arrival, t0 uniform over the service day; every 4th t0 is exactly a departure time at
    the origin (tests the >= boundary)."""
    rng = np.random.default_rng(seed)
    same = g.call_trip[1:] == g.call_trip[:-1]
    board = np.flatnonzero(np.r_[same, False])
    alight = np.flatnonzero(np.r_[False, same])
    o_stops, d_stops = np.unique(g.call_stop[board]), np.unique(g.call_stop[alight])
    o = rng.choice(o_stops, n)
    d = rng.choice(d_stops, n)
    lo, hi = int(g.call_dep[board].min()), int(g.call_dep[board].max())
    t0 = rng.integers(lo, hi, n)
    exact = np.arange(n) % 4 == 0
    for i in np.flatnonzero(exact):                          # n small: loop over queries
        deps = g.call_dep[board[g.call_stop[board] == o[i]]]
        t0[i] = rng.choice(deps)
    q = pd.DataFrame({"origin": g.stop_id[o], "destination": g.stop_id[d], "t0": t0})
    return q[q["origin"] != q["destination"]].reset_index(drop=True)


def cross_check(g: TEGraph, cfg: Config = DEFAULT, n: int = 200, seed: int = 0,
                tiebreak_every: int = 10, verbose: bool = True) -> pd.DataFrame:
    """Graph (query.Router) vs CSA earliest arrival, with and without the final walk.

    Arrivals must agree exactly (both None when unreachable). Every ``tiebreak_every``-th
    query also runs the tie-break search, whose arrival must be the same.
    """
    router, csa = Router(g, cfg), CSA(g, cfg)
    q = random_queries(g, n, seed)
    rows = []
    t_graph = t_csa = 0.0
    for i, (o, d, t0) in enumerate(q.itertuples(index=False)):
        for fw in (True, False):
            s = time.perf_counter()
            tb = i % tiebreak_every == 0
            j = router.earliest_arrival(o, d, int(t0), tiebreak=tb, final_walk=fw)
            t_graph += time.perf_counter() - s
            s = time.perf_counter()
            c = csa.earliest_arrival(o, d, int(t0), final_walk=fw)
            t_csa += time.perf_counter() - s
            ga = None if j is None else j.arrival
            rows.append({"origin": o, "destination": d, "t0": int(t0), "final_walk": fw,
                         "graph": ga, "csa": c, "agree": ga == c,      # None == None when unreachable
                         "tiebreak": tb,
                         "transfers": None if j is None else j.n_transfers})
        if verbose and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(q)} queries", flush=True)
    res = pd.DataFrame(rows)
    res.attrs.update(t_graph=t_graph, t_csa=t_csa)
    bad = res[~res["agree"]]
    assert bad.empty, f"{len(bad)} CSA/graph mismatches:\n{bad.head(10).to_string()}"
    return res


def summarise(res: pd.DataFrame) -> str:
    reach = res["graph"].notna()
    fw = res[res["final_walk"]]
    ex = res[~res["final_walk"]]
    earlier = (fw["graph"].to_numpy(float) < ex["graph"].to_numpy(float)).sum()
    return (f"{len(res) // 2} queries x 2 modes: all agree; reachable {int(reach.sum())}/{len(res)}; "
            f"final walk arrives earlier in {int(earlier)} queries; "
            f"transfers (tie-broken queries) "
            f"{res.loc[reach & res['tiebreak'], 'transfers'].astype(int).value_counts().sort_index().to_dict()}; "
            f"time graph {res.attrs['t_graph']:.1f}s, CSA {res.attrs['t_csa']:.1f}s")
