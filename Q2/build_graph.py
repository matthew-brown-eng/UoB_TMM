"""Build, validate, save and reload the time-expanded graph (scipy CSR).

Node layout (n = number of stop calls, m = number of wait nodes):
    A  arrival    0      .. n-1      one per call   time = arrival
    D  departure  n      .. 2n-1     one per call   time = departure
    W  wait       2n     .. 2n+m-1   one per distinct (stop, departure time)
                                     of boardable calls (not a trip's last call)

Edges (weight = time[v] - time[u], seconds):
    ride      D(i)  -> A(i+1)    same trip
    dwell     A(i)  -> D(i)      calls that are not a trip's last call
    wait      W_k   -> W_k+1     same stop, time-sorted chain (strictly > 0)
    board     W     -> D(i)      same stop and time, boardable calls (0)
    transfer  A(i)  -> first W at stop' with time >= arr + walk + min_transfer,
                       for stop' = own stop or any stop within walk_max_dist_m.
                       Not from a trip's first call (A is unreachable there).
There is deliberately no D -> W edge (see CLAUDE.md).

Zero-weight edges are stored as explicit zeros; scipy.sparse.csgraph treats
explicit zeros in sparse input as edges. validate() checks none were lost.

Saved files (all under cache/, suffixed with cfg.config_hash()):
    graph_<h>.npz        CSR adjacency (scipy.sparse.save_npz)
    graph_nodes_<h>.npz  node + call + stop arrays (np.savez, no pickle)
    graph_<h>.json       config, counts, cleaning report
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from config import DEFAULT, GTFS_ZIP, Config
from filtering import CleanReport, load_clean_feed
from gtfs_io import Feed
from pyproj import Transformer
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Bump when the build logic changes: cached graphs with another version are rebuilt
# (config_hash only covers config.py, not code).
BUILD_VERSION = 2   # 2: stops with bad coordinates get no walking links

KIND_A, KIND_D, KIND_W = 0, 1, 2
KIND_NAMES = ("A", "D", "W")
EDGE_TYPES = ("ride", "dwell", "wait", "board", "transfer")
_KEY = 4 * 86400  # stop * _KEY + time; > any time we search for


# ---------------------------------------------------------------- walking
def project_stops(stops: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 lon/lat -> British National Grid (EPSG:27700) metres."""
    tf = Transformer.from_crs(4326, 27700, always_xy=True)
    x, y = tf.transform(stops["stop_lon"].to_numpy(), stops["stop_lat"].to_numpy())
    return np.asarray(x), np.asarray(y)


def walking_pairs(x: np.ndarray, y: np.ndarray, cfg: Config) -> pd.DataFrame:
    """Directed stop pairs (src, dst) usable for a transfer, *including* src == dst.

    Columns: src, dst (stop indices), dist_m (crow-fly), walk_s (integer
    seconds = ceil(dist * detour / speed); 0 for the same stop). The min
    transfer time is NOT included here; callers add cfg.min_transfer_s.
    Sorted by (src, dst). csa.py must use this same function.
    Stops with non-finite coordinates (flagged by filtering.py) only get their self-pair.
    """
    xy = np.column_stack([x, y])
    ok = np.flatnonzero(np.isfinite(xy).all(axis=1))
    ij = ok[cKDTree(xy[ok]).query_pairs(r=cfg.walk_max_dist_m, output_type="ndarray")]
    s = np.arange(len(xy))
    src = np.concatenate([s, ij[:, 0], ij[:, 1]])
    dst = np.concatenate([s, ij[:, 1], ij[:, 0]])
    dist = np.zeros(len(src))                    # self-pairs 0, also for stops without coordinates
    other = src != dst
    dist[other] = np.hypot(*(xy[src[other]] - xy[dst[other]]).T)
    walk = np.ceil(dist * cfg.walk_detour_factor / cfg.walk_speed_mps).astype(np.int64)
    df = pd.DataFrame({"src": src, "dst": dst, "dist_m": dist, "walk_s": walk})
    return df.sort_values(["src", "dst"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------- graph
@dataclass
class TEGraph:
    adj: sp.csr_matrix          # (N, N) float64, weights in seconds
    kind: np.ndarray            # (N,) int8   KIND_A / KIND_D / KIND_W
    time: np.ndarray            # (N,) int64  seconds since midnight
    stop: np.ndarray            # (N,) int32  index into stop_* arrays
    call: np.ndarray            # (N,) int32  index into call_* arrays (-1 for W)
    # calls (rows of cleaned stop_times, sorted by trip, call_idx)
    call_trip: np.ndarray       # str
    call_route: np.ndarray      # str
    call_idx: np.ndarray        # int32 position within trip
    call_stop: np.ndarray       # int32
    call_arr: np.ndarray        # int64
    call_dep: np.ndarray        # int64
    # stops
    stop_id: np.ndarray         # str
    stop_name: np.ndarray       # str
    stop_lat: np.ndarray
    stop_lon: np.ndarray
    stop_x: np.ndarray          # EPSG:27700
    stop_y: np.ndarray
    meta: dict

    @property
    def n_calls(self) -> int:
        return len(self.call_trip)

    @property
    def n_nodes(self) -> int:
        return self.adj.shape[0]

    def describe(self, v: int) -> str:
        t = int(self.time[v])
        hhmm = f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"
        s = f"{KIND_NAMES[self.kind[v]]} {hhmm} {self.stop_id[self.stop[v]]} {self.stop_name[self.stop[v]]}"
        if self.call[v] >= 0:
            c = self.call[v]
            s += f" [{self.call_route[c]} {self.call_trip[c]} #{self.call_idx[c]}]"
        return s


def _edges(feed: Feed, x: np.ndarray, y: np.ndarray, cfg: Config):
    st, stops = feed.stop_times, feed.stops
    n = len(st)
    sidx = pd.Index(stops["stop_id"]).get_indexer(st["stop_id"]).astype(np.int64)
    assert (sidx >= 0).all()
    trip_codes = pd.factorize(st["trip_id"])[0]
    first = np.r_[True, trip_codes[1:] != trip_codes[:-1]]
    last = np.r_[trip_codes[1:] != trip_codes[:-1], True]
    arr = st["arrival_time"].to_numpy(np.int64)
    dep = st["departure_time"].to_numpy(np.int64)
    calls = np.arange(n)

    # W nodes: distinct (stop, dep) over boardable calls
    board_calls = calls[~last]
    board_keys = sidx[board_calls] * _KEY + dep[board_calls]
    wkeys = np.unique(board_keys)
    m = len(wkeys)
    w_stop, w_time = wkeys // _KEY, wkeys % _KEY
    W0, D0 = 2 * n, n

    E = {}
    i = calls[~last]                                               # ride + dwell
    E["ride"] = (D0 + i, i + 1, arr[i + 1] - dep[i])
    E["dwell"] = (i, D0 + i, dep[i] - arr[i])
    k = np.flatnonzero(w_stop[1:] == w_stop[:-1])                  # wait chain
    E["wait"] = (W0 + k, W0 + k + 1, w_time[k + 1] - w_time[k])
    wk = np.searchsorted(wkeys, board_keys)                        # board
    E["board"] = (W0 + wk, D0 + board_calls, np.zeros(len(board_calls), np.int64))

    # transfer: expand each alighting call over its stop's walking neighbours
    pairs = walking_pairs(x, y, cfg)
    p_src = pairs["src"].to_numpy()
    cnt = np.bincount(p_src, minlength=len(stops))
    off = np.r_[0, np.cumsum(cnt)[:-1]]
    a = calls[~first]
    reps = cnt[sidx[a]]
    a_rep = np.repeat(a, reps)
    within = np.arange(len(a_rep)) - np.repeat(np.cumsum(reps) - reps, reps)
    pos = off[sidx[a_rep]] + within
    dst = pairs["dst"].to_numpy()[pos]
    need = arr[a_rep] + pairs["walk_s"].to_numpy()[pos] + cfg.min_transfer_s
    assert need.max(initial=0) < _KEY, "walk + transfer too long for key packing"
    k = np.searchsorted(wkeys, dst * _KEY + need)
    ok = k < m
    ok[ok] &= w_stop[k[ok]] == dst[ok]
    a_rep, k = a_rep[ok], k[ok]
    E["transfer"] = (a_rep, W0 + k, w_time[k] - arr[a_rep])

    node_kind = np.r_[np.full(n, KIND_A), np.full(n, KIND_D), np.full(m, KIND_W)].astype(np.int8)
    node_time = np.r_[arr, dep, w_time].astype(np.int64)
    node_stop = np.r_[sidx, sidx, w_stop].astype(np.int32)
    node_call = np.r_[calls, calls, np.full(m, -1)].astype(np.int32)
    return E, node_kind, node_time, node_stop, node_call, sidx, len(pairs) - len(stops)


def build_graph(feed: Feed, report: CleanReport | None, cfg: Config = DEFAULT) -> TEGraph:
    if cfg.min_transfer_s <= 0:
        raise ValueError("min_transfer_s must be > 0 so transfers are strictly positive")
    t0 = time.perf_counter()
    stops = feed.stops.reset_index(drop=True)
    st = feed.stop_times.reset_index(drop=True)
    x, y = project_stops(stops)
    E, kind, ntime, nstop, ncall, sidx, n_walk_pairs = _edges(feed, x, y, cfg)

    u = np.concatenate([E[t][0] for t in EDGE_TYPES])
    v = np.concatenate([E[t][1] for t in EDGE_TYPES])
    w = np.concatenate([E[t][2] for t in EDGE_TYPES]).astype(np.float64)
    N = len(kind)
    adj = sp.csr_matrix((w, (u, v)), shape=(N, N))  # keeps explicit zeros; sums duplicates
    adj.sort_indices()

    route_of_trip = feed.trips.set_index("trip_id")["route_id"]
    meta = {
        "config": asdict(cfg),
        "config_hash": cfg.config_hash(),
        "build_version": BUILD_VERSION,
        "gtfs_zip": GTFS_ZIP.name,
        "n_nodes": int(N),
        "n_nodes_by_kind": {KIND_NAMES[k]: int((kind == k).sum()) for k in range(3)},
        "n_edges": int(len(u)),
        "n_edges_by_type": {t: int(len(E[t][0])) for t in EDGE_TYPES},
        "n_trips": int(st["trip_id"].nunique()),
        "n_calls": int(len(st)),
        "n_stops": int(len(stops)),
        "n_walk_pairs": int(n_walk_pairs),  # directed, excluding self
        "clean_report": None if report is None else {
            "trips_in": report.trips_in, "trips_out": report.trips_out,
            "dropped": report.dropped_table().to_dict("records"),
            "trips_outside_window": report.trips_outside_window,
            "stops_bad_coords": report.stops_bad_coords,
        },
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    return TEGraph(
        adj=adj, kind=kind, time=ntime, stop=nstop, call=ncall,
        call_trip=st["trip_id"].to_numpy(str),
        call_route=st["trip_id"].map(route_of_trip).to_numpy(str),
        call_idx=st["call_idx"].to_numpy(np.int32),
        call_stop=sidx.astype(np.int32),
        call_arr=st["arrival_time"].to_numpy(np.int64),
        call_dep=st["departure_time"].to_numpy(np.int64),
        stop_id=stops["stop_id"].to_numpy(str),
        stop_name=stops["stop_name"].fillna("").to_numpy(str),
        stop_lat=stops["stop_lat"].to_numpy(float), stop_lon=stops["stop_lon"].to_numpy(float),
        stop_x=x, stop_y=y, meta=meta,
    )


# ---------------------------------------------------------------- checks
def edge_types(g: TEGraph) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(u, v, w, type_code) for every stored edge; type_code indexes EDGE_TYPES, -1 = illegal."""
    coo = g.adj.tocoo()
    u, v, w = coo.row, coo.col, coo.data
    ku, kv = g.kind[u], g.kind[v]
    cu, cv = g.call[u], g.call[v]
    same_trip = np.zeros(len(u), bool)
    both = (cu >= 0) & (cv >= 0)
    same_trip[both] = g.call_trip[cu[both]] == g.call_trip[cv[both]]
    t = np.full(len(u), -1, np.int8)
    t[(ku == KIND_D) & (kv == KIND_A) & same_trip & (cv == cu + 1)] = 0  # ride
    t[(ku == KIND_A) & (kv == KIND_D) & (cu == cv)] = 1                  # dwell
    t[(ku == KIND_W) & (kv == KIND_W) & (g.stop[u] == g.stop[v])] = 2    # wait
    t[(ku == KIND_W) & (kv == KIND_D) & (g.stop[u] == g.stop[v])] = 3    # board
    t[(ku == KIND_A) & (kv == KIND_W)] = 4                               # transfer
    return u, v, w, t


def validate(g: TEGraph, cfg: Config = DEFAULT) -> dict:
    """Assert the CLAUDE.md invariants; returns a small summary dict."""
    m = g.meta
    assert g.adj.nnz == m["n_edges"], "edges lost/merged in CSR (zeros dropped or duplicates)"
    u, v, w, t = edge_types(g)
    assert (t >= 0).all(), f"{(t < 0).sum()} edges of an illegal kind (e.g. D->W)"
    assert np.array_equal(w, (g.time[v] - g.time[u]).astype(float)), "weight != time difference"
    assert (w >= 0).all()
    assert (w[t == 2] > 0).all(), "wait edge with non-positive weight"
    assert (w[t == 3] == 0).all(), "board edge with non-zero weight"
    assert (w[t == 4] > 0).all(), "transfer edge with non-positive weight"
    assert (w[t == 4] >= cfg.min_transfer_s).all(), "transfer shorter than min_transfer"
    for code, name in enumerate(EDGE_TYPES):
        assert (t == code).sum() == m["n_edges_by_type"][name], f"{name} count mismatch"

    # ride chains match stop_times: one ride per consecutive call pair, weight = arr(i+1) - dep(i)
    same = g.call_trip[1:] == g.call_trip[:-1]
    assert m["n_edges_by_type"]["ride"] == int(same.sum())
    ride = t == 0
    cu = g.call[u[ride]]
    assert np.array_equal(w[ride], (g.call_arr[cu + 1] - g.call_dep[cu]).astype(float))

    n_comp, _ = connected_components(g.adj, directed=True, connection="strong")
    assert n_comp == g.n_nodes, "graph has a cycle"
    assert not (u == v).any(), "self-loop"
    return {"edges": int(len(u)), "acyclic": True}


# ---------------------------------------------------------------- save / load
_ARRAYS = ("kind", "time", "stop", "call", "call_trip", "call_route", "call_idx", "call_stop",
           "call_arr", "call_dep", "stop_id", "stop_name", "stop_lat", "stop_lon", "stop_x", "stop_y")


def _paths(cfg: Config):
    return (cfg.cache_path("graph", ".npz"), cfg.cache_path("graph_nodes", ".npz"),
            cfg.cache_path("graph", ".json"))


def save_graph(g: TEGraph, cfg: Config = DEFAULT) -> None:
    p_adj, p_nodes, p_meta = _paths(cfg)
    p_adj.parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(p_adj, g.adj, compressed=True)
    np.savez_compressed(p_nodes, **{k: getattr(g, k) for k in _ARRAYS})
    p_meta.write_text(json.dumps(g.meta, indent=2, default=str))


def load_graph(cfg: Config = DEFAULT, rebuild: bool = False) -> TEGraph:
    """Load the cached graph for ``cfg``, building (and saving) it if needed."""
    p_adj, p_nodes, p_meta = _paths(cfg)
    if not rebuild and all(p.exists() for p in (p_adj, p_nodes, p_meta)):
        meta = json.loads(p_meta.read_text())
        if meta.get("build_version") == BUILD_VERSION:
            adj = sp.load_npz(p_adj).tocsr()
            with np.load(p_nodes, allow_pickle=False) as z:
                arrays = {k: z[k] for k in _ARRAYS}
            return TEGraph(adj=adj, meta=meta, **arrays)
    feed, report = load_clean_feed(cfg)
    g = build_graph(feed, report, cfg)
    validate(g, cfg)
    save_graph(g, cfg)
    return g


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build/load, validate and summarise the graph.")
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    g = load_graph(DEFAULT, rebuild=args.rebuild)
    print(f"config {DEFAULT.config_hash()}  loaded/built in {time.perf_counter() - t0:.1f}s")
    print(json.dumps({k: g.meta[k] for k in ("n_nodes", "n_nodes_by_kind", "n_edges",
                                              "n_edges_by_type", "n_trips", "n_stops",
                                              "n_walk_pairs")}, indent=2))
    validate(g, DEFAULT)
    print("validate: OK (weights == time diffs, legal edge kinds, ride chains, acyclic)")
    print("files:", *[p.name for p in _paths(DEFAULT)])
