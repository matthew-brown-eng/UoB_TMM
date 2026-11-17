"""Clean and validate a scoped feed so build_graph.py can trust it.

Steps (all vectorised, whole trips only, never a single row mid-trip):
  1. Drop trips with any null or >= 24:00:00 arrival/departure time.
  2. Optional time window ``[window_start_s, window_end_s]``: keep a trip if its
     span [first departure, last arrival] overlaps the window. Trips are kept
     whole, never cut at the window edge.
  3. Drop trips with fewer than 2 calls (they give no ride edge).
  4. Drop (and report, by reason) trips violating an invariant, then cast
     times to int64 seconds:
       - integer seconds,
       - stop_sequence strictly increasing (also catches duplicates),
       - departure >= arrival at every call,
       - next arrival >= this departure along every trip.
  5. Prune trips / routes / stops to what survives.

Adds ``call_idx`` (0..n-1 position within the trip) to stop_times; graph
nodes are keyed by (trip_id, call_idx), not (trip_id, stop_id).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from config import DEFAULT, Config
from gtfs_io import Feed, load_feed

DAY_S = 24 * 3600
GB_LAT, GB_LON = (49.0, 61.0), (-9.0, 2.0)   # plausible stop coordinates (Great Britain)


@dataclass
class CleanReport:
    trips_in: int = 0
    trips_bad_times: list[str] = field(default_factory=list)
    trips_outside_window: int = 0
    trips_too_short: list[str] = field(default_factory=list)
    trips_invalid: dict[str, list[str]] = field(default_factory=dict)  # reason -> trip_ids
    trips_out: int = 0
    stop_times_out: int = 0
    dwell_calls: int = 0              # calls with departure > arrival
    trips_noncontiguous_seq: int = 0  # informational: gaps in stop_sequence are fine
    trips_repeat_stop: int = 0        # informational: loops are fine (nodes keyed by call_idx)
    stops_bad_coords: list[str] = field(default_factory=list)  # coords set to NaN, no walking

    @property
    def n_invalid(self) -> int:
        return len({t for ts in self.trips_invalid.values() for t in ts})

    def __str__(self) -> str:
        lines = [
            f"trips in                 {self.trips_in}",
            f"  dropped bad times      {len(self.trips_bad_times)}",
            f"  dropped outside window {self.trips_outside_window}",
            f"  dropped < 2 calls      {len(self.trips_too_short)}",
            f"  dropped invalid        {self.n_invalid}",
        ]
        for why, ts in self.trips_invalid.items():
            lines.append(f"    {why}: {len(ts)}, e.g. {ts[:3]}")
        return "\n".join(lines + [
            f"trips out                {self.trips_out}",
            f"stop_times out           {self.stop_times_out}",
            f"calls with dwell         {self.dwell_calls} "
            f"({100 * self.dwell_calls / max(self.stop_times_out, 1):.1f}%)",
            f"trips w/ seq gaps        {self.trips_noncontiguous_seq}",
            f"trips w/ repeated stop   {self.trips_repeat_stop}",
            f"stops w/ bad coords      {len(self.stops_bad_coords)} {self.stops_bad_coords[:5]}"
            " (kept, no walking links)",
        ])

    def dropped_table(self) -> pd.DataFrame:
        """One row per dropped trip and reason (window drops are counted only)."""
        rows = [(t, "bad times") for t in self.trips_bad_times]
        rows += [(t, "< 2 calls") for t in self.trips_too_short]
        rows += [(t, why) for why, ts in self.trips_invalid.items() for t in ts]
        return pd.DataFrame(rows, columns=["trip_id", "reason"])


def _drop_trips(st: pd.DataFrame, bad: pd.Index) -> pd.DataFrame:
    return st[~st["trip_id"].isin(bad)]


def _invalid_trips(st: pd.DataFrame) -> dict[str, list[str]]:
    """Trips violating each invariant, keyed by reason (sorted trip_id lists).

    ``st`` must be sorted by (trip_id, stop_sequence). A duplicate
    (trip_id, stop_sequence) shows up as "stop_sequence not increasing".
    """
    trip = st["trip_id"].to_numpy()
    seq = st["stop_sequence"].to_numpy()
    arr = st["arrival_time"].to_numpy()
    dep = st["departure_time"].to_numpy()
    same = trip[1:] == trip[:-1]  # row i and i+1 belong to the same trip

    masks = {
        "non-integer seconds": (arr != np.round(arr)) | (dep != np.round(dep)),
        "stop_sequence not increasing": np.r_[same & (seq[1:] <= seq[:-1]), False],
        "departure before arrival": dep < arr,
        "time decreases along trip": np.r_[same & (arr[1:] < dep[:-1]), False],
    }
    return {why: sorted(pd.unique(trip[m])) for why, m in masks.items() if m.any()}


def clean_feed(feed: Feed, cfg: Config = DEFAULT) -> tuple[Feed, CleanReport]:
    rep = CleanReport(trips_in=feed.trips["trip_id"].nunique())
    st = feed.stop_times.sort_values(["trip_id", "stop_sequence"], kind="stable")

    # 1. null / >= 24h times -> drop whole trip
    times = st[["arrival_time", "departure_time"]]
    bad_row = times.isna().any(axis=1) | (times >= DAY_S).any(axis=1)
    bad = pd.Index(st.loc[bad_row, "trip_id"].unique())
    if len(bad) and not cfg.drop_trips_with_bad_times:
        raise ValueError(f"{len(bad)} trip(s) have null or >= 24h times, e.g. {list(bad[:5])}")
    rep.trips_bad_times = sorted(bad)
    st = _drop_trips(st, bad)

    # 2. time window on trip span
    if cfg.window_start_s is not None or cfg.window_end_s is not None:
        span = st.groupby("trip_id", sort=False).agg(
            first_dep=("departure_time", "first"), last_arr=("arrival_time", "last"))
        keep = pd.Series(True, index=span.index)
        if cfg.window_start_s is not None:
            keep &= span["last_arr"] >= cfg.window_start_s
        if cfg.window_end_s is not None:
            keep &= span["first_dep"] <= cfg.window_end_s
        rep.trips_outside_window = int((~keep).sum())
        st = _drop_trips(st, span.index[~keep])

    # 3. trips with < 2 calls
    n_calls = st.groupby("trip_id", sort=False).size()
    short = n_calls.index[n_calls < 2]
    rep.trips_too_short = sorted(short)
    st = _drop_trips(st, short)

    # 4. invariants -> drop offending trips whole, then integer seconds
    rep.trips_invalid = _invalid_trips(st)
    st = _drop_trips(st, pd.Index([t for ts in rep.trips_invalid.values() for t in ts])).copy()
    for c in ("arrival_time", "departure_time"):
        st[c] = st[c].to_numpy().astype(np.int64)

    g = st.groupby("trip_id", sort=False)
    st["call_idx"] = g.cumcount().astype(np.int64)
    st = st.reset_index(drop=True)

    # informational stats
    seq = g["stop_sequence"].agg(["first", "last", "size"])
    rep.trips_noncontiguous_seq = int((seq["last"] - seq["first"] + 1 != seq["size"]).sum())
    rep.trips_repeat_stop = int(st.duplicated(["trip_id", "stop_id"]).groupby(st["trip_id"]).any().sum())
    rep.dwell_calls = int((st["departure_time"] > st["arrival_time"]).sum())

    # 5. prune dependent tables
    trips = feed.trips[feed.trips["trip_id"].isin(st["trip_id"])].reset_index(drop=True)
    routes = feed.routes[feed.routes["route_id"].isin(trips["route_id"])].reset_index(drop=True)
    stops = feed.stops[feed.stops["stop_id"].isin(st["stop_id"])].reset_index(drop=True)
    if stops["stop_id"].nunique() != st["stop_id"].nunique():
        raise ValueError("stop_times references stop_ids missing from stops.txt")
    # Implausible coordinates (e.g. 0,0 placeholders) -> NaN. The stop keeps its calls
    # (same-stop transfers still work) but gets no walking links and is not drawn.
    lat, lon = stops["stop_lat"], stops["stop_lon"]
    bad = lat.isna() | lon.isna() | ~lat.between(*GB_LAT) | ~lon.between(*GB_LON)
    rep.stops_bad_coords = sorted(stops.loc[bad, "stop_id"])
    if bad.any():
        stops = stops.copy()
        stops.loc[bad, ["stop_lat", "stop_lon"]] = np.nan

    rep.trips_out = len(trips)
    rep.stop_times_out = len(st)
    return Feed(stops=stops, routes=routes, trips=trips, stop_times=st,
                service_ids=feed.service_ids), rep


def load_clean_feed(cfg: Config = DEFAULT) -> tuple[Feed, CleanReport]:
    return clean_feed(load_feed(cfg), cfg)


if __name__ == "__main__":
    f, report = load_clean_feed(DEFAULT)
    print(f"config {DEFAULT.config_hash()} date {DEFAULT.service_date}")
    print(report)
    print(f.summary())
