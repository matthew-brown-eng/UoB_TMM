"""Connection Scan Algorithm (CSA): an independent earliest-arrival router, and the
cross-check of query.Router against it (validation step 3 in CLAUDE.md).

CSA shares the timetable (the cleaned calls stored in the graph) and the walking
model (build_graph.walking_pairs) with the graph, but none of its nodes or edges.
Rules, identical to the graph:
  * connection = consecutive calls (i, i+1) of one trip: departure(i) -> arrival(i+1)
  * at the origin you may board any connection departing at or after the ready time
  * once on a trip you may stay on it
  * alighting at stop s at time a lets you board at stop s' (s itself or within
    walk_max_dist_m) any connection departing at or after a + walk(s, s') + min_transfer
  * arrival = min over alightings at s of a + walk(s, destination), s = destination
    or, with final_walk, any stop within walk_max_dist_m (no min_transfer)

Connections are scanned in order of (departure, call number); the second key keeps a
trip's zero-duration connections in trip order. The scan is a plain Python loop
(the algorithm is sequential), the one allowed exception to the no-row-loops rule.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from config import DEFAULT, Config

from build_graph import TimeExpandedGraph, walking_pairs
from query import Router, parse_time, stop_index

NEVER = 1 << 62   # "infinite" time


class CSA:
    def __init__(self, g: TimeExpandedGraph, cfg: Config = DEFAULT):
        self.g = g
        # connection k goes from call first_call[k] to call first_call[k] + 1
        first_call = np.flatnonzero(g.call_trip[1:] == g.call_trip[:-1])
        first_call = first_call[np.lexsort((first_call, g.call_departure[first_call]))]
        trip_number = pd.factorize(g.call_trip)[0]
        self.sorted_departures = g.call_departure[first_call]           # for searchsorted
        # plain lists: much faster than numpy arrays inside the Python loop
        self.departure = g.call_departure[first_call].tolist()
        self.arrival = g.call_arrival[first_call + 1].tolist()
        self.from_stop = g.call_stop[first_call].tolist()
        self.to_stop = g.call_stop[first_call + 1].tolist()
        self.trip = trip_number[first_call].tolist()
        self.n_trips = int(trip_number.max()) + 1
        n_stops = len(g.stop_id)

        pairs = walking_pairs(g.stop_x, g.stop_y, cfg)                  # includes self-pairs
        # transfers_from[stop] = [(other stop, walk + min_transfer), ...]
        # walks_into[destination] = {stop it can be reached from on foot: walk}
        self.transfers_from = [[] for _ in range(n_stops)]
        self.walks_into = [{} for _ in range(n_stops)]
        for from_stop, to_stop, walk in zip(pairs["from_stop"].tolist(), pairs["to_stop"].tolist(),
                                            pairs["walk_seconds"].tolist()):
            self.transfers_from[from_stop].append((to_stop, walk + cfg.min_transfer_s))
            self.walks_into[to_stop][from_stop] = walk

    def earliest_arrival(self, origin: str, destination: str, ready_time: str | int,
                         final_walk: bool = True) -> int | None:
        """Earliest arrival time (seconds since midnight) or None if unreachable that day."""
        ready_time = parse_time(ready_time)
        origin_stop, destination_stop = stop_index(self.g, origin), stop_index(self.g, destination)
        walk_to_destination = self.walks_into[destination_stop] if final_walk else {destination_stop: 0}

        can_board_from = [NEVER] * len(self.transfers_from)   # earliest boarding time per stop
        can_board_from[origin_stop] = ready_time
        on_trip = bytearray(self.n_trips)
        best = NEVER
        first = int(np.searchsorted(self.sorted_departures, ready_time))
        for k in range(first, len(self.departure)):
            if self.departure[k] >= best:     # every later arrival is >= its departure >= best
                break
            if not on_trip[self.trip[k]]:
                if can_board_from[self.from_stop[k]] > self.departure[k]:
                    continue
                on_trip[self.trip[k]] = 1
            arrival, stop = self.arrival[k], self.to_stop[k]
            walk = walk_to_destination.get(stop)
            if walk is not None and arrival + walk < best:
                best = arrival + walk
            for other_stop, transfer_time in self.transfers_from[stop]:
                if arrival + transfer_time < can_board_from[other_stop]:
                    can_board_from[other_stop] = arrival + transfer_time
        return None if best == NEVER else best


# ---------------------------------------------------------------- cross-check
def random_queries(g: TimeExpandedGraph, n: int, seed: int = 0) -> pd.DataFrame:
    """Random (origin, destination, ready_time): the origin has a boardable call, the
    destination an arrival, ready_time is uniform over the service day, except every
    4th one is exactly a departure time at the origin (tests the >= boundary)."""
    rng = np.random.default_rng(seed)
    next_call_same_trip = g.call_trip[1:] == g.call_trip[:-1]
    boardable = np.flatnonzero(np.r_[next_call_same_trip, False])
    alightable = np.flatnonzero(np.r_[False, next_call_same_trip])
    origin = rng.choice(np.unique(g.call_stop[boardable]), n)
    destination = rng.choice(np.unique(g.call_stop[alightable]), n)
    departures = g.call_departure[boardable]
    ready_time = rng.integers(departures.min(), departures.max(), n)
    for i in range(0, n, 4):
        ready_time[i] = rng.choice(departures[g.call_stop[boardable] == origin[i]])
    queries = pd.DataFrame({"origin": g.stop_id[origin], "destination": g.stop_id[destination],
                            "ready_time": ready_time})
    return queries[queries["origin"] != queries["destination"]].reset_index(drop=True)


def cross_check(g: TimeExpandedGraph, cfg: Config = DEFAULT, n: int = 200, seed: int = 0) -> str:
    """Graph vs CSA earliest arrival on ``n`` random queries, with and without the final
    walk. Arrivals must agree exactly (both None when unreachable). Every 10th query
    also uses the tie-break search. Returns a one-line summary."""
    router, csa = Router(g, cfg), CSA(g, cfg)
    rows = []
    graph_seconds = csa_seconds = 0.0
    queries = random_queries(g, n, seed)
    for i, (origin, destination, ready_time) in enumerate(queries.itertuples(index=False)):
        for final_walk in (True, False):
            started = time.perf_counter()
            journey = router.earliest_arrival(origin, destination, int(ready_time),
                                              tiebreak=i % 10 == 0, final_walk=final_walk)
            graph_seconds += time.perf_counter() - started
            started = time.perf_counter()
            csa_arrival = csa.earliest_arrival(origin, destination, int(ready_time), final_walk=final_walk)
            csa_seconds += time.perf_counter() - started
            graph_arrival = None if journey is None else journey.arrival
            rows.append({"origin": origin, "destination": destination, "ready_time": int(ready_time),
                         "final_walk": final_walk, "graph": graph_arrival, "csa": csa_arrival,
                         "agree": graph_arrival == csa_arrival})   # None == None if unreachable
        if (i + 1) % 50 == 0:
            print(f"  {i + 1} queries", flush=True)

    results = pd.DataFrame(rows)
    mismatches = results[~results["agree"]]
    assert mismatches.empty, f"{len(mismatches)} CSA/graph mismatches:\n{mismatches.head(10).to_string()}"
    return (f"{len(results)} queries agree, {int(results['graph'].notna().sum())} reachable; "
            f"graph {graph_seconds:.1f}s, CSA {csa_seconds:.1f}s")
