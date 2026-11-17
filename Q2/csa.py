"""Connection Scan Algorithm (CSA): an independent earliest-arrival router.

Used to cross-check query.Router (Dijkstra on the time-expanded graph). It shares
the timetable (the cleaned calls stored in the TEGraph) and the walking model
(build_graph.walking_pairs), but none of the graph's nodes or edges.

Rules, identical to the graph (CLAUDE.md):
  * connection = consecutive calls (i, i+1) of one trip: dep(i) -> arr(i+1)
  * at the origin you may board any connection departing at or after t0 (no penalty,
    no initial walk)
  * once on a trip you may stay on it (dwell)
  * alighting at stop s at time a lets you board at stop s' (s itself or within
    walk_max_dist_m) any connection departing at or after a + walk(s, s') + min_transfer
  * arrival at the destination = min over alightings at s of a + walk(s, destination),
    s = destination (walk 0) or, with final_walk, any stop within walk_max_dist_m
    (no min_transfer, not a transfer)

Connections are scanned in order of (departure, call index); the second key keeps a
trip's zero-duration connections in trip order. Every transfer takes > 0 s, so a
connection can only be enabled by connections earlier in the scan order.

The scan is a plain Python loop over connections (the algorithm is sequential); it
starts at the first departure >= t0 and stops once departures pass the best arrival.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from config import DEFAULT, Config

from build_graph import TEGraph, walking_pairs
from query import parse_time, stop_index

INF = 1 << 62


class CSA:
    def __init__(self, g: TEGraph, cfg: Config = DEFAULT):
        self.g, self.cfg = g, cfg
        c = np.flatnonzero(g.call_trip[1:] == g.call_trip[:-1])       # call c -> c + 1
        c = c[np.lexsort((c, g.call_dep[c]))]
        self.dep_sorted = g.call_dep[c]                                 # for searchsorted
        self.dep = g.call_dep[c].tolist()
        self.arr = g.call_arr[c + 1].tolist()
        self.from_stop = g.call_stop[c].tolist()
        self.to_stop = g.call_stop[c + 1].tolist()
        self.trip = pd.factorize(g.call_trip)[0][c].tolist()
        self.n_trips = int(pd.factorize(g.call_trip)[0].max()) + 1
        self.n_stops = len(g.stop_id)

        pairs = walking_pairs(g.stop_x, g.stop_y, cfg)                  # includes self-pairs
        src, dst = pairs["src"].to_numpy(), pairs["dst"].to_numpy()
        walk = pairs["walk_s"].to_numpy()
        # transfer footpaths: stop -> [(stop', walk + min_transfer), ...]
        self.out = [[] for _ in range(self.n_stops)]
        for s, d, t in zip(src.tolist(), dst.tolist(), (walk + cfg.min_transfer_s).tolist()):
            self.out[s].append((d, t))
        # final walks: destination -> {stop it can be reached from: walk}
        self.walk_in = [dict() for _ in range(self.n_stops)]
        for s, d, t in zip(src.tolist(), dst.tolist(), walk.tolist()):
            self.walk_in[d][s] = t

    def earliest_arrival(self, origin: str, destination: str, t0: str | int,
                         final_walk: bool = True) -> int | None:
        """Earliest arrival time (seconds since midnight) or None if unreachable that day."""
        t0 = parse_time(t0)
        so, sd = stop_index(self.g, origin), stop_index(self.g, destination)
        egress = self.walk_in[sd] if final_walk else {sd: 0}

        dep, arr, fs, ts, trip, out = (self.dep, self.arr, self.from_stop, self.to_stop,
                                       self.trip, self.out)
        ready = [INF] * self.n_stops       # earliest time a connection may depart from a stop
        ready[so] = t0
        on_trip = bytearray(self.n_trips)
        best = INF
        for k in range(int(np.searchsorted(self.dep_sorted, t0)), len(dep)):
            if dep[k] >= best:             # every later arrival is >= its departure >= best
                break
            tr = trip[k]
            if not on_trip[tr]:
                if ready[fs[k]] > dep[k]:
                    continue
                on_trip[tr] = 1
            a, s = arr[k], ts[k]
            w = egress.get(s)
            if w is not None and a + w < best:
                best = a + w
            for s2, wt in out[s]:
                if a + wt < ready[s2]:
                    ready[s2] = a + wt
        return None if best == INF else best
