"""Earliest-arrival journeys on the time-expanded graph (scipy.sparse.csgraph).

Query semantics (CLAUDE.md):
  * source      = first W at the origin stop with time >= start time (no transfer penalty)
  * destination = earliest reachable A at the destination stop, or (final walk) at a
                  stop within walk_max_dist_m plus the walk time
Because every edge weight is a time difference, the shortest path is the earliest arrival.

Tie-break (default on): among all journeys arriving at that time, a backward search on
    weight + TRANSFER_PENALTY * [edge is a transfer]
picks the fewest transfers, then the latest departure from the origin (what a
journey planner shows). The arrival time is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from config import DEFAULT, Config
from scipy.sparse.csgraph import dijkstra

from build_graph import KIND_A, KIND_D, KIND_W, TimeExpandedGraph, walking_pairs

TRANSFER_PENALTY = 1_000_000  # > any journey duration in seconds, so transfers dominate


# ---------------------------------------------------------------- helpers
def format_time(seconds: int) -> str:
    """Seconds since midnight -> 'HH:MM:SS'."""
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def parse_time(text: str | int) -> int:
    """'HH:MM' or 'HH:MM:SS' (or int seconds) -> seconds since midnight."""
    if isinstance(text, (int, np.integer)):
        return int(text)
    hours, minutes, seconds = ([int(part) for part in text.split(":")] + [0])[:3]
    return hours * 3600 + minutes * 60 + seconds


def find_stops(g: TimeExpandedGraph, pattern: str) -> pd.DataFrame:
    """Stops whose name or ID contains ``pattern`` (case-insensitive), with routes served."""
    matches = (pd.Series(g.stop_name).str.contains(pattern, case=False, regex=False)
               | pd.Series(g.stop_id).str.contains(pattern, regex=False))
    stops = np.flatnonzero(matches.to_numpy())
    routes_served = (pd.DataFrame({"stop": g.call_stop, "route": g.call_route}).drop_duplicates()
                     .groupby("stop")["route"].agg(lambda routes: ",".join(sorted(routes))))
    return pd.DataFrame({"stop_id": g.stop_id[stops], "stop_name": g.stop_name[stops],
                         "routes": routes_served.reindex(stops).to_numpy()})


def stop_index(g: TimeExpandedGraph, stop_id: str) -> int:
    matches = np.flatnonzero(g.stop_id == str(stop_id))
    if len(matches) == 0:
        raise KeyError(f"stop_id {stop_id!r} not in graph (use find_stops)")
    return int(matches[0])


# ---------------------------------------------------------------- journey
@dataclass
class Leg:
    kind: str                 # "ride" | "transfer" | "walk" (final walk to the destination)
    from_stop: int
    to_stop: int
    start_time: int           # ride: departure; transfer/walk: the arrival it starts from
    end_time: int             # ride: arrival; transfer: next departure; walk: arrival at destination
    route: str = ""
    trip: str = ""
    n_stops: int = 0          # ride: stops travelled
    walk_seconds: int = 0     # transfer/walk: walking time (0 = same stop)
    distance_m: float = 0.0


@dataclass
class Journey:
    origin: int
    destination: int
    ready_time: int
    arrival: int
    legs: list[Leg] = field(default_factory=list)
    nodes: np.ndarray | None = None   # graph node path (used by viz.te_diagram)

    @property
    def departure(self) -> int:
        rides = [leg for leg in self.legs if leg.kind == "ride"]
        return rides[0].start_time if rides else self.ready_time

    @property
    def n_transfers(self) -> int:
        return sum(leg.kind == "transfer" for leg in self.legs)

    def table(self, g: TimeExpandedGraph) -> pd.DataFrame:
        rows = []
        for leg in self.legs:
            if leg.kind == "ride":
                detail = f"{leg.route} ({leg.n_stops} stops)"
            elif leg.kind == "walk":
                detail = f"walk {leg.distance_m:.0f} m ({leg.walk_seconds}s) to destination"
            elif leg.from_stop == leg.to_stop:
                detail = f"change, wait {leg.end_time - leg.start_time}s"
            else:
                wait = leg.end_time - leg.start_time - leg.walk_seconds
                detail = f"walk {leg.distance_m:.0f} m ({leg.walk_seconds}s), wait {wait}s"
            rows.append({"leg": leg.kind, "detail": detail,
                         "from": f"{g.stop_name[leg.from_stop]} [{g.stop_id[leg.from_stop]}]",
                         "dep": format_time(leg.start_time),
                         "to": f"{g.stop_name[leg.to_stop]} [{g.stop_id[leg.to_stop]}]",
                         "arr": format_time(leg.end_time)})
        return pd.DataFrame(rows)

    def summary(self, g: TimeExpandedGraph) -> str:
        return (f"{g.stop_name[self.origin]} -> {g.stop_name[self.destination]}, "
                f"ready {format_time(self.ready_time)}: depart {format_time(self.departure)}, "
                f"arrive {format_time(self.arrival)} "
                f"({(self.arrival - self.ready_time) / 60:.0f} min after ready time, "
                f"{(self.arrival - self.departure) / 60:.0f} min in transit), "
                f"{self.n_transfers} transfer(s)")


class Router:
    """Holds the graph, its walking pairs and the reversed tie-break matrix (reused per query)."""

    def __init__(self, g: TimeExpandedGraph, cfg: Config = DEFAULT):
        self.g = g
        # same walking model as the transfer edges, incl. self-pairs; indexed by (from_stop, to_stop)
        self.walks = walking_pairs(g.stop_x, g.stop_y, cfg).set_index(["from_stop", "to_stop"])
        # tie-break graph: reversed, with TRANSFER_PENALTY added to every transfer edge
        edges = g.adjacency.tocoo()
        is_transfer = (g.kind[edges.row] == KIND_A) & (g.kind[edges.col] == KIND_W)
        self.reversed_penalised = sp.csr_matrix(
            (edges.data + TRANSFER_PENALTY * is_transfer, (edges.col, edges.row)),
            shape=g.adjacency.shape)   # keeps explicit zeros

    def _walk(self, from_stop: int, to_stop: int) -> dict:
        walk = self.walks.loc[(from_stop, to_stop)]
        return {"walk_seconds": int(walk["walk_seconds"]), "distance_m": float(walk["distance_m"])}

    def earliest_arrival(self, origin: str, destination: str, ready_time: str | int,
                         tiebreak: bool = True, final_walk: bool = True) -> Journey | None:
        """Earliest arrival at ``destination`` leaving ``origin`` no earlier than ``ready_time``.

        ``origin`` / ``destination`` are stop_ids. Returns None if unreachable that day.
        """
        g = self.g
        ready_time = parse_time(ready_time)
        origin_stop, destination_stop = stop_index(g, origin), stop_index(g, destination)

        # forward search from the first W at the origin at or after the ready time
        origin_waits = np.flatnonzero((g.kind == KIND_W) & (g.stop == origin_stop) & (g.time >= ready_time))
        if len(origin_waits) == 0:
            return None
        source = origin_waits[np.argmin(g.time[origin_waits])]
        distance, predecessor = dijkstra(g.adjacency, indices=source, return_predecessors=True)

        # arrival = min over reachable A at a stop s of time[A] + walk(s -> destination)
        if final_walk:
            walk_to_destination = self.walks.xs(destination_stop, level="to_stop")["walk_seconds"]
        else:
            walk_to_destination = pd.Series({destination_stop: 0})
        arrivals = np.flatnonzero((g.kind == KIND_A) & np.isfinite(distance)
                                  & np.isin(g.stop, walk_to_destination.index))
        if len(arrivals) == 0:
            return None
        time_at_destination = g.time[arrivals] + walk_to_destination.reindex(g.stop[arrivals]).to_numpy()
        arrival = int(time_at_destination.min())
        best_arrivals = arrivals[time_at_destination == arrival]

        if tiebreak:
            # search backwards from every best A; penalised distance // TRANSFER_PENALTY = transfers
            back_distance, back_predecessor, _ = dijkstra(
                self.reversed_penalised, indices=best_arrivals, min_only=True, return_predecessors=True)
            starts = origin_waits[np.isfinite(back_distance[origin_waits])]
            n_transfers = back_distance[starts] // TRANSFER_PENALTY
            fewest_transfers_then_latest = np.lexsort((-g.time[starts], n_transfers))[0]
            path = [int(starts[fewest_transfers_then_latest])]
            while back_predecessor[path[-1]] >= 0:   # predecessor in the reversed graph = next node
                path.append(int(back_predecessor[path[-1]]))
        else:
            path = [int(best_arrivals[0])]
            while path[-1] != source:
                path.append(int(predecessor[path[-1]]))
            path.reverse()

        legs = self._legs(np.array(path))
        last_stop = int(g.stop[path[-1]])
        if last_stop != destination_stop:
            legs.append(Leg("walk", last_stop, destination_stop, int(g.time[path[-1]]), arrival,
                            **self._walk(last_stop, destination_stop)))
        return Journey(origin=origin_stop, destination=destination_stop, ready_time=ready_time,
                       arrival=arrival, legs=legs, nodes=np.array(path))

    def _legs(self, path: np.ndarray) -> list[Leg]:
        """Compress a node path into ride / transfer legs."""
        g = self.g
        legs: list[Leg] = []
        i = 0
        while i < len(path):
            node = path[i]
            if g.kind[node] == KIND_D:                            # boarded: ride until alighting
                board_call = g.call[node]
                j = i
                while (j + 1 < len(path) and g.kind[path[j + 1]] != KIND_W
                       and g.call_trip[g.call[path[j + 1]]] == g.call_trip[board_call]):
                    j += 1
                alight_call = g.call[path[j]]                     # an A: paths end on A
                legs.append(Leg("ride", int(g.call_stop[board_call]), int(g.call_stop[alight_call]),
                                int(g.call_departure[board_call]), int(g.call_arrival[alight_call]),
                                route=str(g.call_route[board_call]), trip=str(g.call_trip[board_call]),
                                n_stops=int(g.call_index[alight_call] - g.call_index[board_call])))
                i = j + 1
            elif g.kind[node] == KIND_W and i > 0 and g.kind[path[i - 1]] == KIND_A:   # transfer
                alight_node = path[i - 1]
                while g.kind[path[i + 1]] == KIND_W:              # wait until boarding
                    i += 1
                from_stop, to_stop = int(g.stop[alight_node]), int(g.stop[node])
                legs.append(Leg("transfer", from_stop, to_stop, int(g.time[alight_node]),
                                int(g.time[path[i + 1]]), **self._walk(from_stop, to_stop)))
                i += 1
            else:                                                 # waiting at the origin
                i += 1
        return legs
