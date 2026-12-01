"""Clean a scoped feed so build_graph.py can trust it.

Trips are always dropped whole, never a single call mid-trip:
  1. trips with a null or >= 24:00:00 arrival/departure time,
  2. trips with fewer than 2 calls (no ride edge),
  3. trips whose times go backwards (departure < arrival at a call, or the next
     arrival < this departure).
Then times become int64 seconds, ``call_index`` (0..n-1 position within the trip)
is added, and trips / routes / stops are pruned to what survives. Graph nodes are
keyed by (trip_id, call_index), not (trip_id, stop_id), so loops are fine.

Stops with implausible coordinates (e.g. 0,0 placeholders) keep their calls but
get NaN coordinates: no walking links, not drawn.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from config import DEFAULT, Config
from gtfs_io import Feed, load_feed

SECONDS_PER_DAY = 24 * 3600
# plausible stop coordinates (Great Britain)
LATITUDE_RANGE, LONGITUDE_RANGE = (49.0, 61.0), (-9.0, 2.0)


@dataclass
class CleanReport:
    trips_in: int = 0
    trips_out: int = 0
    dropped: dict[str, list[str]] = field(default_factory=dict)   # reason -> trip_ids
    stops_bad_coords: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [f"trips in        {self.trips_in}"]
        lines += [f"  dropped: {reason:<14} {len(trips)}  e.g. {trips[:3]}"
                  for reason, trips in self.dropped.items() if trips]
        lines += [f"trips out       {self.trips_out}",
                  f"stops with bad coordinates (kept, no walking links): {self.stops_bad_coords}"]
        return "\n".join(lines)

    def dropped_table(self) -> pd.DataFrame:
        """One row per dropped trip: trip_id, reason."""
        rows = [(trip, reason) for reason, trips in self.dropped.items() for trip in trips]
        return pd.DataFrame(rows, columns=["trip_id", "reason"])


def clean_feed(feed: Feed, cfg: Config = DEFAULT) -> tuple[Feed, CleanReport]:
    report = CleanReport(trips_in=len(feed.trips))
    # this sorting allows the graph to be built with array arithmetic instead of loops
    stop_times = feed.stop_times.sort_values(["trip_id", "stop_sequence"], kind="stable")

    def drop(reason: str, bad_trips) -> pd.DataFrame:
        report.dropped[reason] = sorted(set(bad_trips))
        return stop_times[~stop_times["trip_id"].isin(report.dropped[reason])]

    # 1. null or >= 24h times
    times = stop_times[["arrival_time", "departure_time"]]
    bad_row = times.isna().any(axis=1) | (times >= SECONDS_PER_DAY).any(axis=1)
    bad_trips = stop_times.loc[bad_row, "trip_id"].unique()
    if len(bad_trips) and not cfg.drop_trips_with_bad_times:
        raise ValueError(f"{len(bad_trips)} trip(s) have null or >= 24h times, e.g. {list(bad_trips[:5])}")
    stop_times = drop("bad times", bad_trips)

    # 2. fewer than 2 calls
    n_calls = stop_times.groupby("trip_id").size()
    stop_times = drop("< 2 calls", n_calls.index[n_calls < 2])

    # 3. time goes backwards (row i and i+1 compared within the same trip)
    trip = stop_times["trip_id"].to_numpy()
    arrival = stop_times["arrival_time"].to_numpy()
    departure = stop_times["departure_time"].to_numpy()
    next_row_same_trip = trip[1:] == trip[:-1]
    next_arrives_early = np.r_[next_row_same_trip & (arrival[1:] < departure[:-1]), False]
    stop_times = drop("time decreases", trip[(departure < arrival) | next_arrives_early]).copy()

    time_columns = ["arrival_time", "departure_time"]
    stop_times[time_columns] = stop_times[time_columns].astype(np.int64)
    stop_times["call_index"] = stop_times.groupby("trip_id").cumcount().astype(np.int64)
    stop_times = stop_times.reset_index(drop=True)

    trips = feed.trips[feed.trips["trip_id"].isin(stop_times["trip_id"])].reset_index(drop=True)
    routes = feed.routes[feed.routes["route_id"].isin(trips["route_id"])].reset_index(drop=True)
    stops = feed.stops[feed.stops["stop_id"].isin(stop_times["stop_id"])].reset_index(drop=True)

    bad_coords = (~stops["stop_lat"].between(*LATITUDE_RANGE)
                  | ~stops["stop_lon"].between(*LONGITUDE_RANGE))     # NaN counts as bad too
    stops.loc[bad_coords, ["stop_lat", "stop_lon"]] = np.nan
    report.stops_bad_coords = sorted(stops.loc[bad_coords, "stop_id"])

    report.trips_out = len(trips)
    clean = Feed(stops=stops, routes=routes, trips=trips, stop_times=stop_times,
                 service_ids=feed.service_ids)
    return clean, report


def load_clean_feed(cfg: Config = DEFAULT) -> tuple[Feed, CleanReport]:
    return clean_feed(load_feed(cfg), cfg)
