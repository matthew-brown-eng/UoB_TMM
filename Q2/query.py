"""Earliest-arrival journeys on the time-expanded graph (scipy.sparse.csgraph).

Query semantics (CLAUDE.md):
  * source      = first W at the origin stop with time >= t0 (no transfer penalty)
  * destination = earliest reachable A at the destination stop
Because every edge weight is a time difference, dist(source, v) = time[v] - time[source],
so the shortest path is the earliest arrival.

Tie-break (default on): the earliest arrival T comes from a plain forward search.
Among all journeys arriving at T, a backward search on
    w' = w + TR_PENALTY * [edge is a transfer]
picks the fewest transfers, then the latest departure from the origin (what a
journey planner shows). The stored graph is untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from config import DEFAULT, Config
from scipy.sparse.csgraph import dijkstra

from build_graph import KIND_A, KIND_D, KIND_W, TEGraph, load_graph, walking_pairs

TR_PENALTY = 1_000_000  # > any journey duration in seconds, so transfers dominate


# ---------------------------------------------------------------- helpers
def hms(t: int) -> str:
    t = int(t)
    return f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"


def parse_time(s: str | int) -> int:
    """'HH:MM' or 'HH:MM:SS' (or int seconds) -> seconds since midnight."""
    if isinstance(s, (int, np.integer)):
        return int(s)
    parts = [int(p) for p in s.split(":")]
    parts += [0] * (3 - len(parts))
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def find_stops(g: TEGraph, pattern: str) -> pd.DataFrame:
    """Stops whose name or ID contains ``pattern`` (case-insensitive), with routes served."""
    names = pd.Series(g.stop_name)
    ids = pd.Series(g.stop_id)
    hit = names.str.contains(pattern, case=False, regex=False) | ids.str.contains(pattern, regex=False)
    served = (pd.DataFrame({"stop": g.call_stop, "route": g.call_route}).drop_duplicates()
              .groupby("stop")["route"].agg(lambda r: ",".join(sorted(r))))
    idx = np.flatnonzero(hit.to_numpy())
    return pd.DataFrame({"stop_id": g.stop_id[idx], "stop_name": g.stop_name[idx],
                         "routes": served.reindex(idx).to_numpy()})


def stop_index(g: TEGraph, stop_id: str) -> int:
    hit = np.flatnonzero(g.stop_id == str(stop_id))
    if len(hit) == 0:
        raise KeyError(f"stop_id {stop_id!r} not in graph (use find_stops)")
    return int(hit[0])


# ---------------------------------------------------------------- journey
@dataclass
class Leg:
    kind: str                 # "ride" | "transfer" | "walk" (final walk to the destination)
    from_stop: int
    to_stop: int
    t_from: int               # ride: departure; transfer/walk: arrival time it starts from
    t_to: int                 # ride: arrival; transfer: next departure; walk: arrival at destination
    route: str = ""
    trip: str = ""
    n_stops: int = 0          # ride: stops travelled
    walk_s: int = 0           # transfer/walk: walking time (0 = same stop)
    dist_m: float = 0.0


@dataclass
class Journey:
    origin: int
    destination: int
    t0: int
    arrival: int
    legs: list[Leg] = field(default_factory=list)
    nodes: np.ndarray | None = None

    @property
    def departure(self) -> int:
        rides = [l for l in self.legs if l.kind == "ride"]
        return rides[0].t_from if rides else self.t0

    @property
    def n_transfers(self) -> int:
        return sum(l.kind == "transfer" for l in self.legs)

    def table(self, g: TEGraph) -> pd.DataFrame:
        rows = []
        for l in self.legs:
            if l.kind == "ride":
                what = f"{l.route} ({l.n_stops} stops)"
            elif l.kind == "walk":
                what = f"walk {l.dist_m:.0f} m ({l.walk_s}s) to destination"
            elif l.from_stop == l.to_stop:
                what = f"change, wait {l.t_to - l.t_from}s"
            else:
                what = f"walk {l.dist_m:.0f} m ({l.walk_s}s), wait {l.t_to - l.t_from - l.walk_s}s"
            rows.append({"leg": l.kind, "detail": what,
                         "from": f"{g.stop_name[l.from_stop]} [{g.stop_id[l.from_stop]}]",
                         "dep": hms(l.t_from),
                         "to": f"{g.stop_name[l.to_stop]} [{g.stop_id[l.to_stop]}]",
                         "arr": hms(l.t_to)})
        return pd.DataFrame(rows)

    def summary(self, g: TEGraph) -> str:
        return (f"{g.stop_name[self.origin]} -> {g.stop_name[self.destination]}, "
                f"ready {hms(self.t0)}: depart {hms(self.departure)}, arrive {hms(self.arrival)} "
                f"({(self.arrival - self.t0) / 60:.0f} min from t0, "
                f"{(self.arrival - self.departure) / 60:.0f} min in transit), "
                f"{self.n_transfers} transfer(s)")


def _legs(g: TEGraph, path: np.ndarray, pairs: pd.DataFrame) -> list[Leg]:
    """Compress a node path into ride / transfer legs (loop over the path only).

    ``pairs`` = walking_pairs(...) indexed by (src, dst).
    """
    legs: list[Leg] = []
    i = 0
    while i < len(path):
        v = path[i]
        if g.kind[v] == KIND_D:                               # boarded: ride until alighting
            c0 = g.call[v]
            j = i
            while j + 1 < len(path) and g.kind[path[j + 1]] in (KIND_A, KIND_D) \
                    and g.call_trip[g.call[path[j + 1]]] == g.call_trip[c0]:
                j += 1
            c1 = g.call[path[j]]                              # path[j] is an A (we end on A)
            legs.append(Leg("ride", int(g.call_stop[c0]), int(g.call_stop[c1]),
                            int(g.call_dep[c0]), int(g.call_arr[c1]),
                            route=str(g.call_route[c0]), trip=str(g.call_trip[c0]),
                            n_stops=int(g.call_idx[c1] - g.call_idx[c0])))
            i = j + 1
        elif g.kind[v] == KIND_W and i > 0 and g.kind[path[i - 1]] == KIND_A:   # transfer
            a = path[i - 1]
            k = i
            while g.kind[path[k + 1]] == KIND_W:              # waits until boarding
                k += 1
            s0, s1 = int(g.stop[a]), int(g.stop[v])
            pr = pairs.loc[(s0, s1)]
            legs.append(Leg("transfer", s0, s1, int(g.time[a]), int(g.time[path[k + 1]]),
                            walk_s=int(pr["walk_s"]), dist_m=float(pr["dist_m"])))
            i = k + 1
        else:                                                 # origin waiting chain
            i += 1
    return legs


class Router:
    """Holds the graph plus the reversed tie-break matrix (built once, reused per query)."""

    def __init__(self, g: TEGraph, cfg: Config = DEFAULT):
        self.g, self.cfg = g, cfg
        self._rev: sp.csr_matrix | None = None
        # same walking model as transfers (build_graph.walking_pairs), incl. self-pairs
        self.pairs = walking_pairs(g.stop_x, g.stop_y, cfg).set_index(["src", "dst"])
        self._walk_in = self.pairs.reset_index().set_index("dst")   # who can walk to a stop

    @property
    def rev(self) -> sp.csr_matrix:
        """Transposed graph with weight w + TR_PENALTY * [transfer edge]."""
        if self._rev is None:
            g = self.g
            adj = g.adj.copy()
            rows = np.repeat(np.arange(adj.shape[0]), np.diff(adj.indptr))
            is_transfer = (g.kind[rows] == KIND_A) & (g.kind[adj.indices] == KIND_W)
            adj.data = adj.data + TR_PENALTY * is_transfer   # same pattern, explicit zeros kept
            rev = adj.T.tocsr()
            assert rev.nnz == g.adj.nnz, "explicit zeros lost in transpose"
            self._rev = rev
        return self._rev

    def egress(self, sd: int) -> pd.DataFrame:
        """Stops from which the destination ``sd`` can be reached on foot (incl. sd, walk 0)."""
        return self._walk_in.loc[[sd], ["src", "walk_s", "dist_m"]].reset_index(drop=True)

    def earliest_arrival(self, origin: str, destination: str, t0: str | int,
                         tiebreak: bool = True, final_walk: bool = True) -> Journey | None:
        """Earliest arrival at ``destination`` leaving ``origin`` no earlier than ``t0``.

        1. Forward Dijkstra from the first W at the origin with time >= t0.
           Arrival T = min over reachable A at a stop s of time[A] + walk(s -> destination),
           where s is the destination itself (walk 0) or, if ``final_walk``, any stop
           within walk_max_dist_m. The final walk has no min_transfer and is not a transfer.
        2. If ``tiebreak``: backward multi-source Dijkstra from every A achieving T,
           on weights w + TR_PENALTY * transfer. Among origin W nodes (time >= t0)
           that reach one, pick the fewest transfers, then the latest departure.
           T is unchanged by construction.
        ``origin`` / ``destination`` are stop_ids. Returns None if unreachable that day.
        """
        g = self.g
        t0 = parse_time(t0)
        so, sd = stop_index(g, origin), stop_index(g, destination)
        W = np.flatnonzero((g.kind == KIND_W) & (g.stop == so) & (g.time >= t0))
        if len(W) == 0:
            return None
        src = int(W[np.argmin(g.time[W])])
        dist, pred = dijkstra(g.adj, indices=src, return_predecessors=True)

        eg = self.egress(sd) if final_walk else pd.DataFrame({"src": [sd], "walk_s": [0], "dist_m": [0.0]})
        walk_to = pd.Series(eg["walk_s"].to_numpy(), index=eg["src"].to_numpy())
        A = np.flatnonzero((g.kind == KIND_A) & np.isin(g.stop, eg["src"].to_numpy()) & np.isfinite(dist))
        if len(A) == 0:
            return None
        assert np.array_equal(dist[A], (g.time[A] - g.time[src]).astype(float)), "dist != time diff"
        at_dest = g.time[A] + walk_to.reindex(g.stop[A]).to_numpy()
        arrival = int(at_dest.min())
        hits = A[at_dest == arrival]

        if not tiebreak:
            best = int(hits[np.argmin(walk_to.reindex(g.stop[hits]).to_numpy())])  # least walking
            path = [best]
            while path[-1] != src:
                path.append(int(pred[path[-1]]))
            path = np.array(path[::-1])
        else:
            rdist, rpred, _ = dijkstra(self.rev, indices=hits, min_only=True, return_predecessors=True)
            ok = W[np.isfinite(rdist[W])]
            assert len(ok), "forward-reachable target not reachable backwards"
            # transfers = rdist // TR_PENALTY (journey durations << TR_PENALTY);
            # fewest transfers first, then the latest departure from the origin
            n_tr = np.floor(rdist[ok] / TR_PENALTY)
            start = int(ok[np.lexsort((-g.time[ok], n_tr))[0]])
            path = [start]
            while rpred[path[-1]] >= 0:          # predecessor in reversed graph = next node
                path.append(int(rpred[path[-1]]))
            path = np.array(path)
            assert path[-1] in set(hits.tolist())

        legs = _legs(g, path, self.pairs)
        last = int(g.stop[path[-1]])
        if last != sd:
            pr = self.pairs.loc[(last, sd)]
            legs.append(Leg("walk", last, sd, int(g.time[path[-1]]), arrival,
                            walk_s=int(pr["walk_s"]), dist_m=float(pr["dist_m"])))
        return Journey(origin=so, destination=sd, t0=t0, arrival=arrival, legs=legs, nodes=path)


def earliest_arrival(g: TEGraph, origin: str, destination: str, t0: str | int,
                     cfg: Config = DEFAULT, tiebreak: bool = True,
                     final_walk: bool = True) -> Journey | None:
    """One-off convenience wrapper; use Router for many queries."""
    return Router(g, cfg).earliest_arrival(origin, destination, t0, tiebreak, final_walk)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Earliest-arrival query on the cached graph.")
    ap.add_argument("--find", help="list stops whose name/ID contains this text")
    ap.add_argument("--from", dest="origin", help="origin stop_id")
    ap.add_argument("--to", dest="dest", help="destination stop_id")
    ap.add_argument("--at", default="08:00", help="earliest departure HH:MM[:SS]")
    ap.add_argument("--no-tiebreak", action="store_true", help="don't prefer fewer transfers")
    ap.add_argument("--exact-stop", action="store_true", help="no final walk: must alight at the destination")
    args = ap.parse_args()

    g = load_graph(DEFAULT)
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    if args.find:
        print(find_stops(g, args.find).to_string(index=False))
    elif args.origin and args.dest:
        j = earliest_arrival(g, args.origin, args.dest, args.at, tiebreak=not args.no_tiebreak,
                             final_walk=not args.exact_stop)
        if j is None:
            print("No journey found on", DEFAULT.service_date)
        else:
            print(j.summary(g))
            print(j.table(g).to_string(index=False))
    else:
        ap.error("use --find TEXT or --from STOP --to STOP [--at HH:MM]")
