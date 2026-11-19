"""Central configuration for the Q2 time-expanded GTFS graph.

Everything that changes what the graph contains lives here, so the cache key
(config_hash) changes whenever a rebuild is needed.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
GTFS_ZIP = DATA_DIR / "intalink_1794560242.zip"


@dataclass(frozen=True)
class Config:
    # Routes to include, e.g. ("ARHE:302", "SULV:84"). Empty tuple = whole feed.
    route_ids: tuple[str, ...] = ()
    # One real date (YYYYMMDD). calendar.txt has every weekday flag = 0 in this
    # feed, so service comes from calendar_dates.txt. Monday 2026-11-23.
    service_date: str = "20261123"

    # Transfer / walking model
    min_transfer_s: int = 120        # min time between alighting and boarding
    walk_speed_mps: float = 1.2
    walk_detour_factor: float = 1.3  # crow-fly distance multiplier
    walk_max_dist_m: float = 250.0   # crow-fly threshold for walking transfers

    # Trips with a null or >= 24:00:00 time: drop them (True) or raise (False).
    drop_trips_with_bad_times: bool = True

    def config_hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]

    def cache_path(self, name: str, suffix: str) -> Path:
        return CACHE_DIR / f"{name}_{self.config_hash()}{suffix}"


DEFAULT = Config()
