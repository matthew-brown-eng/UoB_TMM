"""Read the Intalink GTFS feed and scope it to one service date (+ optional routes).

Returns plain DataFrames with all IDs as ``str``, cached as parquet under
cache/feed_<config_hash>/. Times are partridge's seconds-since-midnight floats
(NaN where blank); cleaning them is the job of ``filtering.py``.
"""
from __future__ import annotations

import datetime as dt
import zipfile
from dataclasses import dataclass

import pandas as pd
import partridge as ptg
from config import DEFAULT, GTFS_ZIP, Config

# Columns kept per table (others are empty / unused in this feed).
COLUMNS = {
    "stops": ["stop_id", "stop_name", "stop_lat", "stop_lon"],
    "routes": ["route_id", "agency_id", "route_short_name", "route_type"],
    "trips": ["trip_id", "route_id", "service_id", "trip_headsign", "direction_id", "shape_id"],
    "stop_times": ["trip_id", "stop_sequence", "stop_id", "arrival_time", "departure_time"],
}
ID_COLUMNS = ("stop_id", "trip_id", "route_id", "service_id", "agency_id", "shape_id")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


@dataclass
class Feed:
    stops: pd.DataFrame
    routes: pd.DataFrame
    trips: pd.DataFrame
    stop_times: pd.DataFrame
    service_ids: frozenset[str]

    def summary(self) -> str:
        return (
            f"services={len(self.service_ids)} routes={len(self.routes)} "
            f"trips={len(self.trips)} stop_times={len(self.stop_times)} stops={len(self.stops)}"
        )


def _read_csv_from_zip(name: str, **read_csv_options) -> pd.DataFrame:
    with zipfile.ZipFile(GTFS_ZIP) as archive, archive.open(name) as file:
        return pd.read_csv(file, dtype=str, keep_default_na=False, **read_csv_options)


def service_ids_for_date(date: str) -> frozenset[str]:
    """Active service_ids on ``date`` (YYYYMMDD).

    Done by hand because ``ptg.read_service_ids_by_date`` expands every date in
    the feed (~2 min on this 60 MB calendar_dates.txt).
    """
    weekday = WEEKDAYS[dt.datetime.strptime(date, "%Y%m%d").weekday()]

    calendar = _read_csv_from_zip("calendar.txt", usecols=["service_id", "start_date", "end_date", weekday])
    in_range = (calendar["start_date"] <= date) & (calendar["end_date"] >= date)  # YYYYMMDD sorts as text
    regular = set(calendar.loc[in_range & (calendar[weekday] == "1"), "service_id"])

    exceptions = _read_csv_from_zip("calendar_dates.txt")
    exceptions = exceptions[exceptions["date"] == date]
    added = set(exceptions.loc[exceptions["exception_type"] == "1", "service_id"])
    removed = set(exceptions.loc[exceptions["exception_type"] == "2", "service_id"])
    return frozenset((regular | added) - removed)


def _load_from_zip(cfg: Config) -> Feed:
    service_ids = service_ids_for_date(cfg.service_date)
    if not service_ids:
        raise ValueError(f"No active services on {cfg.service_date}")

    trip_filter: dict[str, object] = {"service_id": service_ids}
    if cfg.route_ids:
        trip_filter["route_id"] = list(cfg.route_ids)
    feed = ptg.load_feed(str(GTFS_ZIP), view={"trips.txt": trip_filter})

    tables = {}
    for name, columns in COLUMNS.items():
        table = getattr(feed, name)[columns].copy()
        for column in ID_COLUMNS:
            if column in table.columns:
                table[column] = table[column].astype(str)
        tables[name] = table.reset_index(drop=True)
    tables["stop_times"]["stop_sequence"] = tables["stop_times"]["stop_sequence"].astype("int64")

    missing = set(cfg.route_ids) - set(tables["trips"]["route_id"])
    if missing:
        raise ValueError(f"Routes with no trips on {cfg.service_date}: {sorted(missing)}")
    return Feed(**tables, service_ids=service_ids)


def load_feed(cfg: Config = DEFAULT) -> Feed:
    """Scoped feed for ``cfg``; parquet-cached under cache/feed_<hash>/."""
    cache_dir = cfg.cache_path("feed", "")
    table_files = {name: cache_dir / f"{name}.parquet" for name in COLUMNS}
    service_ids_file = cache_dir / "service_ids.txt"

    if service_ids_file.exists() and all(path.exists() for path in table_files.values()):
        tables = {name: pd.read_parquet(path) for name, path in table_files.items()}
        return Feed(**tables, service_ids=frozenset(service_ids_file.read_text().split()))

    feed = _load_from_zip(cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, path in table_files.items():
        getattr(feed, name).to_parquet(path, index=False)
    service_ids_file.write_text("\n".join(sorted(feed.service_ids)))
    return feed


def load_shapes(shape_ids, cfg: Config = DEFAULT) -> pd.DataFrame:
    """shapes.txt rows for ``shape_ids``, sorted by (shape, sequence). Drawing only.

    The first call reads the shapes of every trip in the scoped feed and caches
    them as cache/feed_<hash>/shapes.parquet.
    """
    path = cfg.cache_path("feed", "") / "shapes.parquet"
    if path.exists():
        shapes = pd.read_parquet(path)
    else:
        shapes = _read_csv_from_zip(
            "shapes.txt", usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"])
        shapes = shapes[shapes["shape_id"].isin(load_feed(cfg).trips["shape_id"])]
        shapes = shapes.astype({"shape_pt_lat": float, "shape_pt_lon": float, "shape_pt_sequence": "int64"})
        shapes = shapes.sort_values(["shape_id", "shape_pt_sequence"]).reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        shapes.to_parquet(path, index=False)
    return shapes[shapes["shape_id"].isin(set(shape_ids))].reset_index(drop=True)


def load_agencies() -> pd.DataFrame:
    """agency.txt (agency_id, agency_name)."""
    return _read_csv_from_zip("agency.txt", usecols=["agency_id", "agency_name"])
