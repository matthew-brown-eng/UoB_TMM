"""Read the Intalink GTFS feed and scope it to one service date (+ optional routes).

Responsibilities (and nothing more):
  * resolve the active service_ids for ``cfg.service_date`` (calendar + calendar_dates),
  * load a partridge view restricted to those services and ``cfg.route_ids``,
  * return plain DataFrames with all IDs as ``str``,
  * cache the scoped tables as parquet keyed by ``cfg.config_hash()``.

Cleaning (dropping trips with bad times, monotonicity asserts, time window) is
the job of ``filtering.py``. Times here are partridge's seconds-since-midnight
floats (NaN where blank) and are not yet validated.
"""
from __future__ import annotations

import datetime as dt
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import partridge as ptg
from config import DEFAULT, GTFS_ZIP, Config

TABLES = ("stops", "routes", "trips", "stop_times")

# Columns kept per table (others are empty / unused in this feed).
COLUMNS = {
    "stops": ["stop_id", "stop_name", "stop_lat", "stop_lon"],
    "routes": ["route_id", "agency_id", "route_short_name", "route_type"],
    "trips": ["trip_id", "route_id", "service_id", "trip_headsign", "direction_id", "shape_id"],
    "stop_times": ["trip_id", "stop_sequence", "stop_id", "arrival_time", "departure_time"],
}
ID_COLS = ("stop_id", "trip_id", "route_id", "service_id", "agency_id", "shape_id")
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


def _read_zip_csv(zip_path: Path, name: str, **kw) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf, zf.open(name) as fh:
        return pd.read_csv(fh, dtype=str, keep_default_na=False, **kw)


def service_ids_for_date(date: str, zip_path: Path = GTFS_ZIP) -> frozenset[str]:
    """Active service_ids on ``date`` (YYYYMMDD), vectorised.

    Avoids ``ptg.read_service_ids_by_date``, which expands every date in the
    feed (~2 min on this 60 MB calendar_dates.txt).
    """
    day = dt.datetime.strptime(date, "%Y%m%d").date()
    weekday = WEEKDAYS[day.weekday()]

    cal = _read_zip_csv(zip_path, "calendar.txt",
                        usecols=["service_id", "start_date", "end_date", weekday])
    in_range = (cal["start_date"] <= date) & (cal["end_date"] >= date)  # YYYYMMDD sorts lexically
    base = set(cal.loc[in_range & (cal[weekday] == "1"), "service_id"])

    cd = _read_zip_csv(zip_path, "calendar_dates.txt")
    cd = cd[cd["date"] == date]
    added = set(cd.loc[cd["exception_type"] == "1", "service_id"])
    removed = set(cd.loc[cd["exception_type"] == "2", "service_id"])
    return frozenset((base | added) - removed)


def _load_from_zip(cfg: Config, zip_path: Path) -> Feed:
    sids = service_ids_for_date(cfg.service_date, zip_path)
    if not sids:
        raise ValueError(f"No active services on {cfg.service_date}")

    trip_view: dict[str, object] = {"service_id": sids}
    if cfg.route_ids:
        trip_view["route_id"] = list(cfg.route_ids)
    feed = ptg.load_feed(str(zip_path), view={"trips.txt": trip_view})

    out = {}
    for name in TABLES:
        df = getattr(feed, name)
        df = df[[c for c in COLUMNS[name] if c in df.columns]].copy()
        for c in ID_COLS:
            if c in df.columns:
                df[c] = df[c].astype(str)
        out[name] = df.reset_index(drop=True)

    # partridge prunes stops/routes to those referenced by the view; make sure.
    st, tr = out["stop_times"], out["trips"]
    out["stops"] = out["stops"][out["stops"]["stop_id"].isin(st["stop_id"])].reset_index(drop=True)
    out["routes"] = out["routes"][out["routes"]["route_id"].isin(tr["route_id"])].reset_index(drop=True)
    st["stop_sequence"] = st["stop_sequence"].astype("int64")
    out["stop_times"] = st.sort_values(["trip_id", "stop_sequence"], kind="stable").reset_index(drop=True)

    if cfg.route_ids:
        missing = set(cfg.route_ids) - set(tr["route_id"])
        if missing:
            raise ValueError(f"Routes with no trips on {cfg.service_date}: {sorted(missing)}")
    return Feed(**out, service_ids=sids)


def load_feed(cfg: Config = DEFAULT, zip_path: Path = GTFS_ZIP, use_cache: bool = True) -> Feed:
    """Scoped feed for ``cfg``; parquet-cached under cache/feed_<hash>/."""
    cache_dir = cfg.cache_path("feed", "")
    files = {n: cache_dir / f"{n}.parquet" for n in TABLES}
    sid_file = cache_dir / "service_ids.txt"

    if use_cache and sid_file.exists() and all(p.exists() for p in files.values()):
        tables = {n: pd.read_parquet(p) for n, p in files.items()}
        sids = frozenset(sid_file.read_text().split())
        return Feed(**tables, service_ids=sids)

    feed = _load_from_zip(cfg, zip_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for n, p in files.items():
        getattr(feed, n).to_parquet(p, index=False)
    sid_file.write_text("\n".join(sorted(feed.service_ids)))
    return feed


def load_shapes(shape_ids, cfg: Config = DEFAULT, zip_path: Path = GTFS_ZIP,
                use_cache: bool = True) -> pd.DataFrame:
    """shapes.txt rows for ``shape_ids`` (sorted by shape, sequence); for drawing only.

    Cached as cache/feed_<hash>/shapes.parquet (the scoped feed's shapes).
    """
    wanted = sorted({str(s) for s in shape_ids if pd.notna(s) and str(s)})
    path = cfg.cache_path("feed", "") / "shapes.parquet"
    cached = set()
    if use_cache and path.exists():
        df = pd.read_parquet(path)
        if set(wanted) <= set(df["shape_id"]):
            return df[df["shape_id"].isin(wanted)].reset_index(drop=True)
        cached = set(df["shape_id"])
    keep = set(wanted) | cached          # grow the cache, never shrink it
    df = _read_zip_csv(zip_path, "shapes.txt",
                       usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"])
    df = df[df["shape_id"].isin(keep)].copy()
    df["shape_pt_lat"] = df["shape_pt_lat"].astype(float)
    df["shape_pt_lon"] = df["shape_pt_lon"].astype(float)
    df["shape_pt_sequence"] = df["shape_pt_sequence"].astype("int64")
    df = df.sort_values(["shape_id", "shape_pt_sequence"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df[df["shape_id"].isin(wanted)].reset_index(drop=True)


def load_agencies(zip_path: Path = GTFS_ZIP) -> pd.DataFrame:
    """agency.txt (agency_id, agency_name), IDs as str."""
    return _read_zip_csv(zip_path, "agency.txt", usecols=["agency_id", "agency_name"])


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Load the scoped GTFS feed and print a summary.")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    f = load_feed(DEFAULT, use_cache=not args.no_cache)
    print(f"config {DEFAULT.config_hash()} date {DEFAULT.service_date}: {f.summary()}")
    print(f.trips.groupby(["route_id", "direction_id"]).size().rename("trips").to_string())
    first = f.stop_times["trip_id"].iloc[0]
    calls = f.stop_times[f.stop_times["trip_id"] == first].merge(
        f.stops[["stop_id", "stop_name"]], on="stop_id", how="left")
    calls["arr"] = pd.to_timedelta(calls["arrival_time"], unit="s")
    calls["dep"] = pd.to_timedelta(calls["departure_time"], unit="s")
    print(f"\nExample trip {first}:")
    print(calls[["stop_sequence", "stop_id", "stop_name", "arr", "dep"]].to_string(index=False))
