"""Central configuration for the Q2 time-expanded GTFS graph.

Everything that changes what the graph contains lives here, so the cache key
(config_hash) changes whenever a rebuild is needed.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
GTFS_ZIP = DATA_DIR / "intalink_1794560242.zip"


@dataclass(frozen=True)
class Config:
    # --- scoping -------------------------------------------------------
    # Empty tuple = all routes.
    route_ids: tuple[str, ...] = ()#"ARHE:302", "SULV:84")
    # One real date (YYYYMMDD), resolved via calendar.txt + calendar_dates.txt.
    # NOTE: calendar.txt in this feed has all weekday flags = 0, so service
    # comes from calendar_dates.txt. Monday 2026-11-23.
    service_date: str = "20261123"
    # Optional time window in seconds since midnight (None = whole day).
    window_start_s: int | None = None
    window_end_s: int | None = None

    # --- transfer / walking model -------------------------------------
    min_transfer_s: int = 120        # min time between alighting and boarding
    walk_speed_mps: float = 1.2
    walk_detour_factor: float = 1.3  # crow-fly distance multiplier
    walk_max_dist_m: float = 250.0   # crow-fly threshold for walking transfers

    # --- cleaning ------------------------------------------------------
    drop_trips_with_bad_times: bool = True  # null or >= 24:00:00 -> drop whole trip

    def config_hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]

    def cache_path(self, name: str, suffix: str) -> Path:
        return CACHE_DIR / f"{name}_{self.config_hash()}{suffix}"


DEFAULT = Config()
