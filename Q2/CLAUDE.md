# Q2 – Time-expanded graph from GTFS

Scope: only work inside this folder (`Q2/`). Other folders in the workspace are unrelated; do not read or edit them.

## Goal
Build a time-expanded graph from the Intalink GTFS feed (`data/intalink_1794560242.zip`), save it, reload it, and find journeys between stops (earliest arrival). First target: a two-route Google Maps comparison using routes `ARHE:302` and `SULV:84`. Validation against Google is done manually by the user.

## Hard rules
- Real data only. No toy/synthetic timetables.
- Read all IDs (stop_id, trip_id, route_id, service_id) as **strings** (`dtype=str`); leading zeros matter.
- Vectorised numpy/pandas/scipy. No Python loops over stop_times rows.
- Do NOT build or run queries with networkx. Use `scipy.sparse` CSR + `scipy.sparse.csgraph` (or a time-ordered DAG sweep). networkx only for drawing small subgraphs.
- Never pickle a networkx graph. Save arrays (`.npz`, `scipy.sparse.save_npz`) + a JSON metadata file.
- All tunables live in `config.py`; cache filenames include `config_hash()`.
- Don't run the full feed unless asked; default config is the two-route, one-date cut.

## Data findings (verified on the two-route sample)
- `calendar.txt`: every weekday flag is 0 -> service is defined by `calendar_dates.txt`. Filter by ONE real date (`service_date`), not by weekday.
- `stop_times`: no nulls, no times >= 24:00:00, `stop_sequence` contiguous from 1, no repeated stop within a trip, times never decrease; pickup/drop-off all 0 (ignored). ~1.9% of calls have arrival != departure.
- Drop a trip entirely if any call has a null or >=24h time (never drop a single row mid-trip).
- Order by `stop_sequence`; assert times are monotone. Key nodes by `(trip, sequence)`, not `(trip, stop)`.
- `stops.txt`: no parent stations; stops of one place are tens of metres apart with different IDs, so walking transfers use crow-fly distance (EPSG:27700 + cKDTree). No OSM routing.
- The two routes share 5 stop IDs (Victoria St, St Albans), so the transfer point can be ambiguous. Compare arrival times and route sequence with Google, not the exact stop.
- Full feed, 2026-11-23: 22 operators, 256 routes, 6,260 trips. 59 trips have times >= 24:00 (dropped), 640 trips repeat a stop (loops; fine). 3 London stops have (0, 0) coordinates (`490006456`, `490001040N`, `490000009E1`); filtering sets them to NaN: their calls stay, they get no walking links and are not drawn. `build_graph.BUILD_VERSION` must be bumped when build logic changes (cache key only covers config).

## Graph design
Nodes: **A** arrival (per stop call), **D** departure (per stop call), **W** stop-wait node (per distinct stop+departure time).
Edges (weight = time difference, seconds):
- Ride: D(i) -> A(i+1) on the same trip
- Dwell: A(i) -> D(i) on the same trip
- Wait: W_k -> W_{k+1} at the same stop (time-sorted chain)
- Board: W -> every D at that stop and time (weight 0)
- Transfer: A -> first W at stop' (stop' = same stop or neighbour within walking threshold) with time >= arrival + walk time + min_transfer
- There is deliberately **no D -> W edge**. Otherwise staying on a trip, then waiting along the chain, bypasses the minimum transfer.
- Transfer durations must be strictly positive (graph stays a DAG).
- Query: source = first W at origin stop with time >= t0 (no transfer penalty). Destination = earliest A at the destination stop **or at any stop within walk_max_dist_m, plus the walk time** (final walk: same crow-fly walk model, no min_transfer, not counted as a transfer). `final_walk=False` gives exact-stop semantics.
- Tie-break among equal arrivals: fewest transfers, then latest departure (backward search on w + 1e6·[transfer]). Arrival time is never affected.
- Because every edge weight equals a time difference, shortest path == earliest arrival. Minimum-duration or fewest-transfers queries need extra work (scan origin departures / penalty weights).

## Defaults (see config.py)
service_date 2026-11-23 (Monday), min_transfer 120 s, walk 1.2 m/s, detour x1.3, threshold 250 m.

## Modules
`gtfs_io.py` (read + filter, partridge), `filtering.py`, `build_graph.py`, `query.py`, `csa.py` (connection scan cross-check, same transfer/walk rules), `checks.py` (validation steps 3-4), `viz.py` (folium), `main.py` (CLI entry: build / clean / find / route / check; `--routes`, `--date` override config).

`csa.py` scans connections in a Python loop (inherently sequential; no numba). It is the one allowed exception to the no-row-loops rule and is used only for checking.

Logic in .py, jupyter notebooks for exploration.

## Validation (user does Google check manually)
1. Early check: print/map a few trips and their stop calls.
2. Invariants: acyclic, weights == time diffs, ride chains match stop_times.
3. Loophole test: a real connection with gap < min_transfer must be rejected.
4. CSA vs graph earliest arrival on many random queries must agree exactly.
5. Then the Google Maps two-route comparison.

Steps 2-4: `python main.py check [--n 200]` (exit code 1 on failure). Step 3 is checked two ways: every transfer edge recomputed exactly (first eligible W, none missing), and sampled real same-stop connections with gap < min_transfer are unreachable by Dijkstra while gap >= min_transfer is reachable at exactly the gap. Step 4 runs each random query with and without the final walk. A CSA run with min_transfer 60 s against the 120 s graph gives mismatches, so the cross-check does catch rule differences.

## Environment notes

- Launch Claude Code from inside `Q2/`.
