"""Command-line entry point for Q2 (run from inside Q2/).

    python main.py build [--rebuild]                 build/load + validate, print counts
    python main.py clean                             cleaning report for the scoped feed
    python main.py find "Victoria St"                stops by name/ID, with routes served
    python main.py route FROM TO [--at 08:00] [--exact-stop] [--no-tiebreak] [--csa]
    python main.py check [--n 200] [--seed 0]        graph invariants + CSA cross-check

Global options (before the command) override config.DEFAULT for this run:
    --date YYYYMMDD    --routes ARHE:302,SULV:84    (a new config builds a new cache)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys

import pandas as pd
from build_graph import load_graph, validate
from config import DEFAULT, Config
from csa import CSA, cross_check
from filtering import load_clean_feed
from query import Router, find_stops, format_time


def run_build(cfg: Config, args) -> None:
    g = load_graph(cfg, rebuild=args.rebuild)
    keys = ("n_nodes", "n_nodes_by_kind", "n_edges", "n_edges_by_type", "n_trips", "n_stops", "n_walk_pairs")
    print(json.dumps({key: g.meta[key] for key in keys}, indent=2))
    validate(g, cfg)
    print("validate: OK")


def run_clean(cfg: Config, args) -> None:
    feed, report = load_clean_feed(cfg)
    print(report)
    print(feed.summary())


def run_find(cfg: Config, args) -> None:
    print(find_stops(load_graph(cfg), args.text).to_string(index=False))


def run_route(cfg: Config, args) -> None:
    g = load_graph(cfg)
    final_walk = not args.exact_stop
    journey = Router(g, cfg).earliest_arrival(args.origin, args.destination, args.at,
                                              tiebreak=not args.no_tiebreak, final_walk=final_walk)
    if journey is None:
        print("No journey found on", cfg.service_date)
    else:
        print(journey.summary(g))
        print(journey.table(g).to_string(index=False))
    if args.csa:
        csa_arrival = CSA(g, cfg).earliest_arrival(args.origin, args.destination, args.at,
                                                   final_walk=final_walk)
        agrees = csa_arrival == (None if journey is None else journey.arrival)
        print(f"\nCSA arrival: {'none' if csa_arrival is None else format_time(csa_arrival)} "
              f"({'agrees' if agrees else 'DISAGREES'} with the graph)")


def run_check(cfg: Config, args) -> None:
    g = load_graph(cfg)
    try:
        validate(g, cfg)
        print("graph invariants: OK")
        print(f"CSA vs graph, {args.n} random queries ...", flush=True)
        print("   OK:", cross_check(g, cfg, n=args.n, seed=args.seed))
    except AssertionError as error:
        print("FAILED:", error)
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", help="service date YYYYMMDD (default from config.py)")
    parser.add_argument("--routes", help="comma-separated route_ids; empty string = full feed")
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="build/load the graph and validate it")
    build.add_argument("--rebuild", action="store_true")
    commands.add_parser("clean", help="print the cleaning report")
    find = commands.add_parser("find", help="search stops by name or ID")
    find.add_argument("text")
    route = commands.add_parser("route", help="earliest-arrival journey")
    route.add_argument("origin", help="origin stop_id")
    route.add_argument("destination", help="destination stop_id")
    route.add_argument("--at", default="08:00", help="ready at HH:MM[:SS] (default 08:00)")
    route.add_argument("--exact-stop", action="store_true", help="no final walk: alight at the destination")
    route.add_argument("--no-tiebreak", action="store_true", help="don't prefer fewer transfers")
    route.add_argument("--csa", action="store_true", help="also compute the arrival with CSA")
    check = commands.add_parser("check", help="graph invariants + CSA cross-check")
    check.add_argument("--n", type=int, default=200, help="number of random queries")
    check.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    overrides = {}
    if args.date:
        overrides["service_date"] = args.date
    if args.routes is not None:
        overrides["route_ids"] = tuple(route for route in args.routes.split(",") if route)
    cfg = dataclasses.replace(DEFAULT, **overrides)

    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    print(f"config {cfg.config_hash()}  date {cfg.service_date}  routes {','.join(cfg.route_ids) or 'all'}")
    handlers = {"build": run_build, "clean": run_clean, "find": run_find, "route": run_route, "check": run_check}
    handlers[args.command](cfg, args)


if __name__ == "__main__":
    main()
