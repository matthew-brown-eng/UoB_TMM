"""Build, validate, save and reload the time-expanded graph (scipy CSR).

Node layout (n = number of stop calls, m = number of wait nodes):
    A  arrival    0      .. n-1      one per call   time = arrival
    D  departure  n      .. 2n-1     one per call   time = departure
    W  wait       2n     .. 2n+m-1   one per distinct (stop, departure time)
                                     of boardable calls (not a trip's last call)

Edges (weight = time of the head node - time of the tail node, in seconds):
    ride      D(i)  -> A(i+1)    same trip
    dwell     A(i)  -> D(i)      calls that are not a trip's last call
    wait      W_k   -> W_k+1     same stop, time-sorted chain
    board     W     -> D(i)      same stop and time (weight 0)
    transfer  A(i)  -> first W at stop' with time >= arrival + walk + min_transfer,
                       for stop' = own stop or any stop within walk_max_dist_m.
                       Not from a trip's first call (that A is unreachable).
There is deliberately no D -> W edge (see CLAUDE.md).

Zero-weight edges are stored as explicit zeros; scipy.sparse.csgraph treats
explicit zeros in sparse input as edges.

Saved files (all under cache/, suffixed with cfg.config_hash()):
    graph_<hash>.npz        CSR adjacency matrix (scipy.sparse.save_npz)
    graph_nodes_<hash>.npz  node, call and stop arrays (np.savez, no pickle)
    graph_<hash>.json       config, counts, cleaning report
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from config import DEFAULT, Config
from filtering import CleanReport, load_clean_feed
from gtfs_io import Feed
from pyproj import Transformer
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Bump when the build logic changes: cached graphs with another version are rebuilt
# (config_hash only covers config.py, not code).
BUILD_VERSION = 4

KIND_A, KIND_D, KIND_W = 0, 1, 2
EDGE_TYPES = ("ride", "dwell", "wait", "board", "transfer")


STOP_KEY_SCALE = 1_000_000   # larger than any time of day in seconds


def stop_time_key(stop, time):
    """Pack (stop, time) into one integer that sorts by stop, then time."""
    return np.asarray(stop, dtype=np.int64) * STOP_KEY_SCALE + time


# ---------------------------------------------------------------- walking
def project_stops(stops: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 longitude/latitude -> British National Grid (EPSG:27700) metres."""
    to_grid = Transformer.from_crs(4326, 27700, always_xy=True)
    x, y = to_grid.transform(stops["stop_lon"].to_numpy(), stops["stop_lat"].to_numpy())
    return np.asarray(x), np.asarray(y)


def walking_pairs(x: np.ndarray, y: np.ndarray, cfg: Config) -> pd.DataFrame:
    """Directed stop pairs usable for a transfer, *including* each stop with itself.

    Columns: from_stop, to_stop (stop indices), distance_m (crow-fly), walk_seconds
    (ceil(distance * detour / speed); 0 for the same stop). min_transfer is NOT
    included. Sorted by (from_stop, to_stop). Stops without coordinates only get
    the pair with themselves.
    """
    coordinates = np.column_stack([x, y])
    n_stops = len(coordinates)
    located = np.flatnonzero(np.isfinite(coordinates).all(axis=1))
    tree = cKDTree(coordinates[located])
    nearby = located[tree.query_pairs(r=cfg.walk_max_dist_m, output_type="ndarray")]  # each pair once

    every_stop = np.arange(n_stops)
    from_stop = np.concatenate([every_stop, nearby[:, 0], nearby[:, 1]])
    to_stop = np.concatenate([every_stop, nearby[:, 1], nearby[:, 0]])
    distance = np.zeros(len(from_stop))                  # the first n_stops rows are self-pairs
    offset = coordinates[from_stop[n_stops:]] - coordinates[to_stop[n_stops:]]
    distance[n_stops:] = np.hypot(offset[:, 0], offset[:, 1])
    walk_seconds = np.ceil(distance * cfg.walk_detour_factor / cfg.walk_speed_mps).astype(np.int64)

    pairs = pd.DataFrame({"from_stop": from_stop, "to_stop": to_stop,
                          "distance_m": distance, "walk_seconds": walk_seconds})
    return pairs.sort_values(["from_stop", "to_stop"]).reset_index(drop=True)


# ---------------------------------------------------------------- graph
@dataclass
class TimeExpandedGraph:
    adjacency: sp.csr_matrix    # (N, N) float64, edge weights in seconds
    # per node
    kind: np.ndarray            # int8   KIND_A / KIND_D / KIND_W
    time: np.ndarray            # int64  seconds since midnight
    stop: np.ndarray            # int32  index into the stop_* arrays
    call: np.ndarray            # int32  index into the call_* arrays (-1 for W)
    # per call (rows of the cleaned stop_times, sorted by trip, then position in trip)
    call_trip: np.ndarray       # str
    call_route: np.ndarray      # str
    call_index: np.ndarray      # int32  position within the trip
    call_stop: np.ndarray       # int32
    call_arrival: np.ndarray    # int64
    call_departure: np.ndarray  # int64
    # per stop
    stop_id: np.ndarray         # str
    stop_name: np.ndarray       # str
    stop_lat: np.ndarray
    stop_lon: np.ndarray
    stop_x: np.ndarray          # EPSG:27700 metres
    stop_y: np.ndarray
    meta: dict

    @property
    def n_calls(self) -> int:
        return len(self.call_trip)


def _transfer_targets(pairs, call_stop, arrival, alighting_calls, wait_keys, cfg: Config):
    """For each alighting call and each walking pair from its stop: the first W at the
    pair's to_stop with time >= arrival + walk + min_transfer.

    Returns (call, wait node number) for every pair where such a W exists.
    """
    # Repeat each alighting call once per walking pair of its stop. pairs is sorted by
    # from_stop, so the pairs of stop s are rows first_row[s] .. first_row[s] + n_pairs[s] - 1.
    n_pairs = np.bincount(pairs["from_stop"], minlength=call_stop.max() + 1)
    first_row = np.r_[0, np.cumsum(n_pairs)[:-1]]
    repeats = n_pairs[call_stop[alighting_calls]]
    call = np.repeat(alighting_calls, repeats)
    nth_pair = np.arange(len(call)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
    row = first_row[call_stop[call]] + nth_pair

    to_stop = pairs["to_stop"].to_numpy()[row]
    ready_time = arrival[call] + pairs["walk_seconds"].to_numpy()[row] + cfg.min_transfer_s
    wait_node = np.searchsorted(wait_keys, stop_time_key(to_stop, ready_time))
    last = len(wait_keys) - 1
    found = (wait_node <= last) & (wait_keys[np.minimum(wait_node, last)] // STOP_KEY_SCALE == to_stop)
    return call[found], wait_node[found]


def build_graph(feed: Feed, report: CleanReport, cfg: Config = DEFAULT) -> TimeExpandedGraph:
    stop_times, stops = feed.stop_times, feed.stops
    n_calls = len(stop_times)
    calls = np.arange(n_calls)
    call_stop = pd.Index(stops["stop_id"]).get_indexer(stop_times["stop_id"]).astype(np.int64)
    assert (call_stop >= 0).all(), "stop_times references a stop missing from stops.txt"
    arr_times = stop_times["arrival_time"].to_numpy(np.int64)
    dep_times = stop_times["departure_time"].to_numpy(np.int64)
    trip = stop_times["trip_id"].to_numpy()
    is_last_call = np.r_[trip[1:] != trip[:-1], True]
    is_first_call = np.r_[True, trip[1:] != trip[:-1]]
    x, y = project_stops(stops)
    pairs = walking_pairs(x, y, cfg)

    # W nodes: distinct (stop, departure time) over boardable calls, sorted by (stop, time)
    boardable = calls[~is_last_call]
    boarding_keys = stop_time_key(call_stop[boardable], dep_times[boardable])
    wait_keys = np.unique(boarding_keys)
    wait_stop, wait_time = wait_keys // STOP_KEY_SCALE, wait_keys % STOP_KEY_SCALE
    n_wait = len(wait_keys)
    first_D, first_W = n_calls, 2 * n_calls        # node number of the first D and first W

    edges = {}                                     # type -> (from node, to node, weight)
    # departure to arrival
    edges["ride"] = (first_D + boardable, boardable + 1, arr_times[boardable + 1] - dep_times[boardable])
    # arrival to departure (same trip)
    edges["dwell"] = (boardable, first_D + boardable, dep_times[boardable] - arr_times[boardable])
    chain = np.flatnonzero(wait_stop[1:] == wait_stop[:-1])
    edges["wait"] = (first_W + chain, first_W + chain + 1, wait_time[chain + 1] - wait_time[chain])
    # get on a bus
    edges["board"] = (first_W + np.searchsorted(wait_keys, boarding_keys), first_D + boardable,
                      np.zeros(len(boardable), np.int64))
    transfer_call, transfer_wait = _transfer_targets(pairs, call_stop, arr_times, calls[~is_first_call],
                                                     wait_keys, cfg)
    edges["transfer"] = (transfer_call, first_W + transfer_wait,
                         wait_time[transfer_wait] - arr_times[transfer_call])

    from_node = np.concatenate([edges[t][0] for t in EDGE_TYPES])
    to_node = np.concatenate([edges[t][1] for t in EDGE_TYPES])
    weight = np.concatenate([edges[t][2] for t in EDGE_TYPES]).astype(np.float64)
    n_nodes = 2 * n_calls + n_wait
    adjacency = sp.csr_matrix((weight, (from_node, to_node)), shape=(n_nodes, n_nodes))  # keeps zeros
    adjacency.sort_indices()

    meta = {
        "config": asdict(cfg),
        "config_hash": cfg.config_hash(),
        "build_version": BUILD_VERSION,
        "n_nodes": n_nodes,
        "n_nodes_by_kind": {"A": n_calls, "D": n_calls, "W": n_wait},
        "n_edges": len(from_node),
        "n_edges_by_type": {t: len(edges[t][0]) for t in EDGE_TYPES},
        "n_trips": len(feed.trips),
        "n_stops": len(stops),
        "n_walk_pairs": len(pairs) - len(stops),  # directed, excluding self-pairs
        "clean_report": {"trips_in": report.trips_in, "trips_out": report.trips_out,
                         "dropped": report.dropped_table().to_dict("records"),
                         "stops_bad_coords": report.stops_bad_coords},
    }
    route_of_trip = feed.trips.set_index("trip_id")["route_id"]
    return TimeExpandedGraph(
        adjacency=adjacency,
        kind=np.r_[np.full(n_calls, KIND_A), np.full(n_calls, KIND_D), np.full(n_wait, KIND_W)].astype(np.int8),
        time=np.r_[arr_times, dep_times, wait_time].astype(np.int64),
        stop=np.r_[call_stop, call_stop, wait_stop].astype(np.int32),
        call=np.r_[calls, calls, np.full(n_wait, -1)].astype(np.int32),
        call_trip=trip.astype(str),
        call_route=stop_times["trip_id"].map(route_of_trip).to_numpy(str),
        call_index=stop_times["call_index"].to_numpy(np.int32),
        call_stop=call_stop.astype(np.int32),
        call_arrival=arr_times,
        call_departure=dep_times,
        stop_id=stops["stop_id"].to_numpy(str),
        stop_name=stops["stop_name"].fillna("").to_numpy(str),
        stop_lat=stops["stop_lat"].to_numpy(float),
        stop_lon=stops["stop_lon"].to_numpy(float),
        stop_x=x, stop_y=y, meta=meta,
    )


# ---------------------------------------------------------------- checks
def validate(g: TimeExpandedGraph, cfg: Config = DEFAULT) -> None:
    """Assert the CLAUDE.md invariants (raises AssertionError)."""
    assert g.adjacency.nnz == g.meta["n_edges"], "edges lost/merged in CSR (zeros dropped or duplicates)"
    edges = g.adjacency.tocoo()
    from_node, to_node, weight = edges.row, edges.col, edges.data
    from_kind, to_kind = g.kind[from_node], g.kind[to_node]
    assert np.array_equal(weight, (g.time[to_node] - g.time[from_node]).astype(float)), \
        "weight != time difference"
    assert (weight >= 0).all(), "negative weight"

    is_ride = (from_kind == KIND_D) & (to_kind == KIND_A)
    is_transfer = (from_kind == KIND_A) & (to_kind == KIND_W)
    is_dwell = (from_kind == KIND_A) & (to_kind == KIND_D)
    is_wait_or_board = (from_kind == KIND_W) & (g.stop[from_node] == g.stop[to_node])
    legal = is_ride | is_transfer | is_dwell | is_wait_or_board
    assert legal.all(), f"{(~legal).sum()} edges of an illegal kind (e.g. D->W)"
    assert (weight[is_transfer] >= cfg.min_transfer_s).all(), "transfer shorter than min_transfer"

    # ride chains match stop_times: exactly one ride per consecutive call pair of a trip
    next_call_same_trip = g.call_trip[1:] == g.call_trip[:-1]
    ride_from_call, ride_to_call = g.call[from_node[is_ride]], g.call[to_node[is_ride]]
    assert (is_ride.sum() == next_call_same_trip.sum()
            and (ride_to_call == ride_from_call + 1).all()
            and next_call_same_trip[ride_from_call].all()), "ride edges do not match stop_times"

    n_components, _ = connected_components(g.adjacency, directed=True, connection="strong")
    assert n_components == g.adjacency.shape[0], "graph has a cycle"


# ---------------------------------------------------------------- save / load
_ARRAYS = ("kind", "time", "stop", "call", "call_trip", "call_route", "call_index", "call_stop",
           "call_arrival", "call_departure", "stop_id", "stop_name", "stop_lat", "stop_lon",
           "stop_x", "stop_y")


def load_graph(cfg: Config = DEFAULT, rebuild: bool = False) -> TimeExpandedGraph:
    """Load the cached graph for ``cfg``, building, validating and saving it if needed."""
    adjacency_path = cfg.cache_path("graph", ".npz")
    nodes_path = cfg.cache_path("graph_nodes", ".npz")
    meta_path = cfg.cache_path("graph", ".json")

    if not rebuild and all(p.exists() for p in (adjacency_path, nodes_path, meta_path)):
        meta = json.loads(meta_path.read_text())
        if meta.get("build_version") == BUILD_VERSION:
            with np.load(nodes_path, allow_pickle=False) as saved:
                arrays = {name: saved[name] for name in _ARRAYS}
            return TimeExpandedGraph(adjacency=sp.load_npz(adjacency_path).tocsr(), meta=meta, **arrays)

    g = build_graph(*load_clean_feed(cfg), cfg)
    validate(g, cfg)
    adjacency_path.parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(adjacency_path, g.adjacency, compressed=True)
    np.savez_compressed(nodes_path, **{name: getattr(g, name) for name in _ARRAYS})
    meta_path.write_text(json.dumps(g.meta, indent=2, default=str))
    return g
