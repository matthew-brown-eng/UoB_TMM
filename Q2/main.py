"""Command-line entry point for Q2 (run from inside Q2/).

    python main.py build [--rebuild]                 build/load + validate, print counts
    python main.py clean                             cleaning report for the scoped feed
    python main.py find "Victoria St"                stops by name/ID, with routes served
    python main.py route FROM TO [--at 08:00] [--exact-stop] [--no-tiebreak] [--csa]
    python main.py check [--n 200] [--seed 0]        validation steps 2-4 (CLAUDE.md)

Global options (before the command) override config.DEFAULT for this run:
    --date YYYYMMDD    --routes ARHE:302,SULV:84    (a new config builds a new cache)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

import pandas as pd
from config import DEFAULT, Config


def _cfg(args) -> Config:
    kw = {}
    if args.date:
        kw["service_date"] = args.date
    if args.routes is not None:
        kw["route_ids"] = tuple(r for r in args.routes.split(",") if r)
    return dataclasses.replace(DEFAULT, **kw)


def cmd_build(cfg: Config, args) -> None:
    from build_graph import load_graph, validate
    t = time.perf_counter()
    g = load_graph(cfg, rebuild=args.rebuild)
    print(f"loaded/built in {time.perf_counter() - t:.1f}s")
    print(json.dumps({k: g.meta[k] for k in ("n_nodes", "n_nodes_by_kind", "n_edges", "n_edges_by_type",
                                              "n_trips", "n_stops", "n_walk_pairs")}, indent=2))
    validate(g, cfg)
    print("validate: OK")


def cmd_clean(cfg: Config, args) -> None:
    from filtering import load_clean_feed
    feed, report = load_clean_feed(cfg)
    print(report)
    print(feed.summary())


def cmd_find(cfg: Config, args) -> None:
    from build_graph import load_graph
    from query import find_stops
    print(find_stops(load_graph(cfg), args.text).to_string(index=False))


def cmd_route(cfg: Config, args) -> None:
    from build_graph import load_graph
    from query import Router, hms
    g = load_graph(cfg)
    j = Router(g, cfg).earliest_arrival(args.origin, args.dest, args.at, tiebreak=not args.no_tiebreak,
                                        final_walk=not args.exact_stop)
    if j is None:
        print("No journey found on", cfg.service_date)
    else:
        print(j.summary(g))
        print(j.table(g).to_string(index=False))
    if args.csa:
        from csa import CSA
        c = CSA(g, cfg).earliest_arrival(args.origin, args.dest, args.at, final_walk=not args.exact_stop)
        graph_arr = None if j is None else j.arrival
        print(f"\nCSA arrival: {'none' if c is None else hms(c)} "
              f"({'agrees' if c == graph_arr else 'DISAGREES'} with the graph)")


def cmd_check(cfg: Config, args) -> None:
    import checks
    from build_graph import load_graph, validate

    g = load_graph(cfg)
    steps = [
        ("2. invariants (acyclic, weights == time diffs, ride chains)", lambda: validate(g, cfg)),
        ("3a. transfer edges (first eligible W, none missing)", lambda: checks.transfer_edges(g, cfg)),
        (f"3b. loophole (same-stop gap < {cfg.min_transfer_s}s rejected)",
         lambda: checks.loophole(g, cfg, n=args.n, seed=args.seed)),
    ]
    if not args.skip_csa:
        steps.append((f"4. CSA vs graph, {args.n} random queries",
                      lambda: checks.summarise(checks.cross_check(g, cfg, n=args.n, seed=args.seed))))
    failed = 0
    for name, fn in steps:
        print(f"{name} ...", flush=True)
        t = time.perf_counter()
        try:
            out = fn()
            print(f"   OK ({time.perf_counter() - t:.1f}s): {out}")
        except AssertionError as e:
            failed += 1
            print(f"   FAILED: {e}")
    print("all checks passed" if not failed else f"{failed} check(s) failed")
    sys.exit(1 if failed else 0)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="service date YYYYMMDD (default from config.py)")
    ap.add_argument("--routes", help="comma-separated route_ids; empty string = full feed")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="build/load the graph and validate it")
    p.add_argument("--rebuild", action="store_true")
    sub.add_parser("clean", help="print the cleaning report")
    p = sub.add_parser("find", help="search stops by name or ID")
    p.add_argument("text")
    p = sub.add_parser("route", help="earliest-arrival journey")
    p.add_argument("origin", help="origin stop_id")
    p.add_argument("dest", help="destination stop_id")
    p.add_argument("--at", default="08:00", help="ready at HH:MM[:SS] (default 08:00)")
    p.add_argument("--exact-stop", action="store_true", help="no final walk: alight at the destination")
    p.add_argument("--no-tiebreak", action="store_true", help="don't prefer fewer transfers")
    p.add_argument("--csa", action="store_true", help="also compute the arrival with CSA")
    p = sub.add_parser("check", help="run validation steps 2-4")
    p.add_argument("--n", type=int, default=200, help="random queries / sampled connections")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-csa", action="store_true")

    args = ap.parse_args(argv)
    cfg = _cfg(args)
    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(f"config {cfg.config_hash()}  date {cfg.service_date}  "
          f"routes {','.join(cfg.route_ids) or 'all'}")
    {"build": cmd_build, "clean": cmd_clean, "find": cmd_find,
     "route": cmd_route, "check": cmd_check}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
