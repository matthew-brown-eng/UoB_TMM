"""Visualisation helpers (folium maps + matplotlib timetable charts).

Drawing only: nothing here is used for routing. Colours: one fixed hue per
route in the order of the ``routes`` passed (categorical slots 1, 2, ... of a
colour-blind-checked palette), walking legs in neutral grey. Text is never
coloured by series.

    network_map(feed, ...)             any number of routes, coloured by operator/route
    route_map(feed, shapes, ...)       a few routes, their stops, shared stops ringed
    stringline(feed, route_id, ...)    time-distance diagram of every trip of one route
    journey_map(g, journey, routes)    a query result on the map
    te_diagram(g, stops, window, ...)  a window of the time-expanded graph
"""
from __future__ import annotations

from itertools import pairwise

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from branca.element import MacroElement, Template
from matplotlib.lines import Line2D

from build_graph import (KIND_A, KIND_D, KIND_W, TimeExpandedGraph, project_stops, stop_time_key,
                         walking_pairs)
from config import DEFAULT, Config
from gtfs_io import Feed, load_agencies, load_shapes
from query import parse_time, stop_index

# categorical slots (light mode) - fixed order, never cycled
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
WALK_COLOR = "#52514e"
OTHER_COLOR = "#a3a29d"   # neutral grey for everything folded into "Other"
INK, SECONDARY_INK, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TILES = "OpenStreetMap"   # CartoDB tiles need an API key in folium >= 0.20


def route_colors(routes) -> dict[str, str]:
    """One categorical slot per route, in order."""
    if len(routes) > len(SERIES):
        raise ValueError("more routes than categorical slots; facet instead")
    return dict(zip(routes, SERIES))


def format_hours_minutes(seconds) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}"


# ---------------------------------------------------------------- patterns
def patterns(feed: Feed) -> pd.DataFrame:
    """One row per (route, direction, stop pattern) with trip count and a representative trip."""
    calls = feed.stop_times.merge(feed.trips[["trip_id", "route_id", "direction_id", "shape_id"]],
                                  on="trip_id")
    per_trip = calls.groupby("trip_id", sort=False).agg(
        route_id=("route_id", "first"), direction_id=("direction_id", "first"),
        shape_id=("shape_id", "first"), stops=("stop_id", tuple))
    result = (per_trip.reset_index().groupby(["route_id", "direction_id", "stops"], sort=False)
              .agg(n_trips=("trip_id", "size"), trip_id=("trip_id", "first"), shape_id=("shape_id", "first"))
              .reset_index()
              .sort_values(["route_id", "direction_id", "n_trips"], ascending=[True, True, False]))
    result["n_stops"] = result["stops"].map(len)
    return result.reset_index(drop=True)


def main_patterns(feed: Feed) -> pd.DataFrame:
    """Most frequent stop pattern per (route, direction)."""
    return patterns(feed).groupby(["route_id", "direction_id"], sort=False).head(1).reset_index(drop=True)


# ---------------------------------------------------------------- maps
def _add_legend(folium_map: folium.Map, items: list[tuple[str, str, str]]) -> None:
    """items: (label, color, style) with style 'line' | 'dash' | 'ring'."""
    rows = []
    for label, color, style in items:
        if style == "ring":
            swatch = (f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
                      f'border:3px solid {color};background:#fff;margin-right:6px"></span>')
        else:
            dash = "border-top-style:dashed;" if style == "dash" else ""
            swatch = (f'<span style="display:inline-block;width:22px;border-top:4px solid {color};{dash}'
                      f'vertical-align:middle;margin-right:6px"></span>')
        rows.append(f"<div style='margin:2px 0'>{swatch}{label}</div>")
    html = ("{% macro html(this, kwargs) %}<div style='position:fixed;bottom:24px;left:24px;z-index:9999;"
            f"background:#fcfcfb;color:{INK};padding:8px 10px;border-radius:6px;font:12px system-ui,sans-serif;"
            "box-shadow:0 1px 4px rgba(0,0,0,.25)'>" + "".join(rows) + "</div>{% endmacro %}")
    legend = MacroElement()
    legend._template = Template(html)
    folium_map.get_root().add_child(legend)


def _stop_info(feed: Feed) -> pd.DataFrame:
    """Stops with the routes serving them and their number of calls; stops without
    coordinates are left out (not drawn)."""
    calls = feed.stop_times.merge(feed.trips[["trip_id", "route_id"]], on="trip_id")
    routes_served = calls.groupby("stop_id")["route_id"].agg(lambda routes: sorted(set(routes)))
    n_calls = calls.groupby("stop_id").size().rename("n_calls")
    info = feed.stops.set_index("stop_id").join(routes_served.rename("routes")).join(n_calls)
    return info.reset_index().dropna(subset=["stop_lat", "stop_lon"])


def _finite_points(points) -> list:
    """(lat, lon) rows as a list, skipping stops without coordinates (flagged by filtering.py)."""
    points = np.asarray(points, dtype=float)
    return points[np.isfinite(points).all(axis=1)].tolist()


def _pick_routes(feed: Feed, cfg: Config, routes) -> list[str]:
    routes = list(routes or cfg.route_ids or feed.routes["route_id"])
    if len(routes) > len(SERIES):
        raise ValueError(f"{len(routes)} routes: pass routes=[...] (at most {len(SERIES)}) to draw")
    return routes


def subset(feed: Feed, routes) -> Feed:
    """The feed restricted to ``routes`` (for drawing a few routes out of the full feed)."""
    trips = feed.trips[feed.trips["route_id"].isin(routes)]
    stop_times = feed.stop_times[feed.stop_times["trip_id"].isin(trips["trip_id"])]
    return Feed(stops=feed.stops[feed.stops["stop_id"].isin(stop_times["stop_id"])],
                routes=feed.routes[feed.routes["route_id"].isin(routes)],
                trips=trips, stop_times=stop_times, service_ids=feed.service_ids)


def route_map(feed: Feed, shapes: pd.DataFrame, cfg: Config = DEFAULT, routes=None,
              show_walk_links: bool = False) -> folium.Map:
    """A few routes (main pattern per direction, drawn along shapes.txt), all their stops,
    stops served by more than one of them ringed in dark ink."""
    routes = _pick_routes(feed, cfg, routes)
    colors = route_colors(routes)
    feed = subset(feed, routes)
    stops = _stop_info(feed)
    folium_map = folium.Map(location=[stops.stop_lat.mean(), stops.stop_lon.mean()], zoom_start=11, tiles=TILES)

    for _, pattern in main_patterns(feed).iterrows():            # one row per route x direction
        route, direction = pattern["route_id"], pattern["direction_id"]
        layer = folium.FeatureGroup(name=f"{route} direction {direction}", show=True)
        shape = shapes[shapes["shape_id"] == pattern["shape_id"]]
        if len(shape):
            points = shape[["shape_pt_lat", "shape_pt_lon"]].to_numpy().tolist()
        else:                                                    # no shape: draw stop to stop
            stop_points = feed.stops.set_index("stop_id").loc[list(pattern["stops"]), ["stop_lat", "stop_lon"]]
            points = _finite_points(stop_points)
        folium.PolyLine(points, color=colors[route], weight=4, opacity=0.85,
                        tooltip=(f"{route} direction {direction}: {pattern['n_stops']} stops, "
                                 f"{pattern['n_trips']} trips on this pattern")).add_to(layer)
        layer.add_to(folium_map)

    stop_layer = folium.FeatureGroup(name="stops")
    for _, stop in stops.iterrows():                             # ~250 markers, drawing only
        shared = len(stop["routes"]) > 1
        folium.CircleMarker(
            [stop.stop_lat, stop.stop_lon], radius=6 if shared else 4,
            color=INK if shared else colors[stop["routes"][0]],
            weight=3 if shared else 1.5, fill=True, fill_color="#ffffff", fill_opacity=1,
            tooltip=(f"<b>{stop.stop_name}</b><br>{stop.stop_id}<br>"
                     f"{', '.join(stop['routes'])} - {stop.n_calls} calls"),
        ).add_to(stop_layer)
    stop_layer.add_to(folium_map)

    if show_walk_links:
        x, y = project_stops(feed.stops)
        pairs = walking_pairs(x, y, cfg)
        pairs = pairs[pairs.from_stop < pairs.to_stop]            # each link once
        walk_layer = folium.FeatureGroup(name=f"walk links <= {cfg.walk_max_dist_m:.0f} m", show=False)
        latitude, longitude = feed.stops["stop_lat"].to_numpy(), feed.stops["stop_lon"].to_numpy()
        for a, b, distance in pairs[["from_stop", "to_stop", "distance_m"]].itertuples(index=False):
            folium.PolyLine([[latitude[a], longitude[a]], [latitude[b], longitude[b]]], color=WALK_COLOR,
                            weight=1.5, dash_array="4 4", tooltip=f"{distance:.0f} m").add_to(walk_layer)
        walk_layer.add_to(folium_map)

    folium.LayerControl(collapsed=False).add_to(folium_map)
    _add_legend(folium_map, [(route, color, "line") for route, color in colors.items()]
                + [("stop served by 2+ of these routes", INK, "ring")])
    folium_map.fit_bounds([[stops.stop_lat.min(), stops.stop_lon.min()],
                           [stops.stop_lat.max(), stops.stop_lon.max()]])
    return folium_map


def _leg_calls(g: TimeExpandedGraph, leg) -> np.ndarray:
    """Call numbers of a ride leg, from the boarding call to the alighting call."""
    trip_calls = np.flatnonzero(g.call_trip == leg.trip)
    board = trip_calls[(g.call_stop[trip_calls] == leg.from_stop)
                       & (g.call_departure[trip_calls] == leg.start_time)][0]
    alight = trip_calls[(g.call_stop[trip_calls] == leg.to_stop)
                        & (g.call_arrival[trip_calls] == leg.end_time) & (trip_calls > board)][0]
    return trip_calls[(trip_calls >= board) & (trip_calls <= alight)]


def journey_map(g: TimeExpandedGraph, journey, routes=None) -> folium.Map:
    """A query result: ride legs through the stops actually travelled, walk legs dashed grey.

    Pass the same ``routes`` list as route_map so a route keeps its colour across
    figures; routes the journey uses that are not in it get the next free slots.
    """
    order = list(routes or [])
    used = list(dict.fromkeys(leg.route for leg in journey.legs if leg.kind == "ride"))
    all_colors = route_colors(order + [route for route in used if route not in order])
    colors = {route: all_colors[route] for route in used}
    folium_map = folium.Map(tiles=TILES)
    all_points = []
    for leg in journey.legs:
        if leg.kind == "ride":
            calls = _leg_calls(g, leg)
            stops = g.call_stop[calls]
            points = _finite_points(np.column_stack([g.stop_lat[stops], g.stop_lon[stops]]))
            color = colors.get(leg.route, SERIES[0])
            folium.PolyLine(points, color=color, weight=5, opacity=0.9,
                            tooltip=(f"{leg.route} {format_hours_minutes(leg.start_time)} -> "
                                     f"{format_hours_minutes(leg.end_time)}, {leg.n_stops} stops")
                            ).add_to(folium_map)
            for call in calls[1:-1]:                              # intermediate stops
                stop = g.call_stop[call]
                if np.isfinite(g.stop_lat[stop]):
                    folium.CircleMarker(
                        [g.stop_lat[stop], g.stop_lon[stop]], radius=2.5, color=color, fill=True,
                        fill_opacity=1,
                        tooltip=f"{g.stop_name[stop]} {format_hours_minutes(g.call_arrival[call])}",
                    ).add_to(folium_map)
            all_points += points
        else:
            a, b = leg.from_stop, leg.to_stop
            points = _finite_points([[g.stop_lat[a], g.stop_lon[a]], [g.stop_lat[b], g.stop_lon[b]]])
            then = "arrive" if leg.kind == "walk" else "next departure"
            if len(points) == 2:
                folium.PolyLine(points, color=WALK_COLOR, weight=4, dash_array="6 6",
                                tooltip=(f"walk {leg.distance_m:.0f} m ({leg.walk_seconds}s), "
                                         f"{then} {format_hours_minutes(leg.end_time)}")).add_to(folium_map)
            all_points += points

    def add_pin(stop, label, color):
        if np.isfinite(g.stop_lat[stop]):
            folium.Marker([g.stop_lat[stop], g.stop_lon[stop]], tooltip=label,
                          icon=folium.Icon(color=color, icon="info-sign")).add_to(folium_map)

    rides = [leg for leg in journey.legs if leg.kind == "ride"]
    first, last = rides[0], rides[-1]
    add_pin(first.from_stop, f"<b>Start</b> {g.stop_name[first.from_stop]}<br>"
                             f"depart {format_hours_minutes(first.start_time)}", "green")
    for previous, following in pairwise(rides):
        add_pin(previous.to_stop, f"<b>Alight</b> {g.stop_name[previous.to_stop]} "
                                  f"{format_hours_minutes(previous.end_time)}", "gray")
        if following.from_stop != previous.to_stop:
            add_pin(following.from_stop, f"<b>Board</b> {g.stop_name[following.from_stop]} "
                                         f"{format_hours_minutes(following.start_time)}", "gray")
    if journey.destination != last.to_stop:                      # final walk
        add_pin(last.to_stop, f"<b>Alight</b> {g.stop_name[last.to_stop]} "
                              f"{format_hours_minutes(last.end_time)}", "gray")
    add_pin(journey.destination, f"<b>End</b> {g.stop_name[journey.destination]}<br>"
                                 f"arrive {format_hours_minutes(journey.arrival)}", "red")

    _add_legend(folium_map, [(route, colors[route], "line") for route in colors] + [("walk", WALK_COLOR, "dash")])
    all_points = np.array(all_points)
    folium_map.fit_bounds([all_points.min(axis=0).tolist(), all_points.max(axis=0).tolist()], padding=(20, 20))
    return folium_map


# ---------------------------------------------------------------- timetable charts
def _style(ax):
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=SECONDARY_INK, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def stringline(feed: Feed, route_id: str,
               window: tuple[str, str] | None = ("06:00", "10:00"),
               label_stops: int = 8, shared_with: str | None = None, axes=None,
               color: str | None = None):
    """Time-distance diagram: one line per trip, both directions side by side.

    y = straight-line distance (km) along the route's main stop pattern for that
    direction; trips on other patterns are drawn through the stops they share with it.
    Stops also served by ``shared_with`` are marked with a recessive band.
    """
    color = color or SERIES[0]
    feed = subset(feed, [route_id] + ([shared_with] if shared_with else []))
    route_patterns = main_patterns(feed)
    route_patterns = route_patterns[route_patterns.route_id == route_id]
    calls = feed.stop_times.merge(feed.trips[["trip_id", "route_id", "direction_id"]], on="trip_id")
    route_calls = calls[calls.route_id == route_id]
    if window:
        start, end = parse_time(window[0]), parse_time(window[1])
    else:
        start, end = int(route_calls.arrival_time.min()), int(route_calls.departure_time.max())
    x, y = project_stops(feed.stops)
    stop_xy = pd.DataFrame({"x": x, "y": y}, index=feed.stops["stop_id"])
    shared_stops = set(calls.loc[calls.route_id == shared_with, "stop_id"]) if shared_with else set()
    stop_names = feed.stops.set_index("stop_id")["stop_name"]

    if axes is None:
        figure, axes = plt.subplots(1, len(route_patterns), figsize=(7 * len(route_patterns), 7), squeeze=False)
        axes = axes[0]
    else:
        figure = axes[0].figure

    for ax, (_, pattern) in zip(axes, route_patterns.iterrows()):
        stops = list(pattern["stops"])
        step_lengths = np.hypot(*np.diff(stop_xy.loc[stops].to_numpy(), axis=0).T)
        km = np.r_[0, np.cumsum(step_lengths)] / 1000
        km_of_stop = pd.Series(km, index=stops)
        direction_calls = route_calls[(route_calls.direction_id == pattern["direction_id"])
                                      & route_calls.stop_id.isin(km_of_stop.index)].copy()
        direction_calls["km"] = direction_calls.stop_id.map(km_of_stop)
        # dwell shows as a vertical step: plot an arrival and a departure point per call
        points = pd.concat([direction_calls.assign(t=direction_calls.arrival_time, order=0),
                            direction_calls.assign(t=direction_calls.departure_time, order=1)])
        points = points.sort_values(["trip_id", "stop_sequence", "order"])
        for _, trip in points.groupby("trip_id", sort=False):    # one line per trip (~70), drawing only
            if trip.t.max() < start or trip.t.min() > end:
                continue
            ax.plot(trip.t / 3600, trip.km, color=color, linewidth=1.4, alpha=0.9, solid_capstyle="round")
        for stop in stops:
            if stop in shared_stops:
                ax.axhspan(km_of_stop[stop] - 0.06, km_of_stop[stop] + 0.06, color=GRID, zorder=0)
        # label a readable subset of stops: both ends + evenly spaced
        labelled = np.unique(np.r_[0, np.linspace(0, len(stops) - 1, label_stops).round().astype(int),
                                   len(stops) - 1])
        ax.set_yticks(km[labelled])
        ax.set_yticklabels([stop_names[stops[i]][:34] for i in labelled])
        ax.set_xlim(start / 3600, end / 3600)
        hour_ticks = np.arange(np.ceil(start / 3600), np.floor(end / 3600) + 1,
                               1 if end - start <= 8 * 3600 else 2)
        ax.set_xticks(hour_ticks)
        ax.set_xticklabels([f"{int(hour):02d}:00" for hour in hour_ticks])
        _style(ax)
        n_trips = direction_calls.trip_id.nunique()
        ax.set_title(f"{route_id} direction {pattern['direction_id']}: {n_trips} trips that day\n"
                     f"{stop_names[stops[0]][:30]} → {stop_names[stops[-1]][:30]}",
                     loc="left", fontsize=10, color=INK)
        ax.set_xlabel("time of day", color=SECONDARY_INK, fontsize=9)
    axes[0].set_ylabel("distance along route, km (straight line between stops)", color=SECONDARY_INK, fontsize=9)
    if shared_stops:
        figure.text(0.01, 0.005, f"grey bands: stops also served by {shared_with}",
                    color=SECONDARY_INK, fontsize=8)
    figure.tight_layout()
    return figure


def departures_per_hour(feed: Feed, cfg: Config = DEFAULT, routes=None):
    """Trips starting per hour, small multiples (one panel per route), shared y scale."""
    routes = _pick_routes(feed, cfg, routes)
    colors = route_colors(routes)
    feed = subset(feed, routes)
    first_calls = feed.stop_times[feed.stop_times.call_index == 0].merge(
        feed.trips[["trip_id", "route_id"]], on="trip_id")
    first_calls["hour"] = first_calls.departure_time // 3600
    counts = (first_calls.groupby(["route_id", "hour"]).size().unstack(fill_value=0)
              .reindex(columns=range(4, 25), fill_value=0))
    figure, axes = plt.subplots(1, len(routes), figsize=(6 * len(routes), 2.8), sharey=True, squeeze=False)
    for ax, route in zip(axes[0], routes):
        ax.bar(counts.columns, counts.loc[route], width=0.8, color=colors[route])
        ax.set_title(f"{route}: trips starting per hour (both directions)", loc="left", fontsize=10, color=INK)
        ax.set_xticks(range(4, 25, 2))
        ax.set_xticklabels([f"{hour:02d}" for hour in range(4, 25, 2)])
        _style(ax)
        ax.grid(axis="x", visible=False)
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------- whole network / many routes
def operators(feed: Feed) -> pd.DataFrame:
    """Operators in the (cleaned) feed with route and trip counts, busiest first."""
    trips = feed.trips.merge(feed.routes[["route_id", "agency_id"]], on="route_id")
    counts = trips.groupby("agency_id").agg(routes=("route_id", "nunique"), trips=("trip_id", "size"))
    agency_names = load_agencies().set_index("agency_id")["agency_name"]
    return (counts.join(agency_names).reset_index()
            .sort_values("trips", ascending=False).reset_index(drop=True))


def select_routes(feed: Feed, operators=None, routes=None) -> list[str]:
    """route_ids run by any of ``operators`` (agency_ids) or listed in ``routes``; all if both None."""
    all_routes = feed.routes
    if operators is None and routes is None:
        return sorted(all_routes["route_id"])
    operators, routes = set(operators or []), set(routes or [])
    unknown = (operators - set(all_routes["agency_id"])) | (routes - set(all_routes["route_id"]))
    if unknown:
        raise KeyError(f"not in this feed/date: {sorted(unknown)}")
    chosen = all_routes["agency_id"].isin(operators) | all_routes["route_id"].isin(routes)
    return sorted(all_routes.loc[chosen, "route_id"])


def thin_shapes(shapes: pd.DataFrame, step_m: float = 50.0) -> pd.DataFrame:
    """Keep about one point every ``step_m`` metres along each shape (+ both ends). Drawing only."""
    if step_m <= 0 or shapes.empty:
        return shapes
    x, y = project_stops(shapes.rename(columns={"shape_pt_lat": "stop_lat", "shape_pt_lon": "stop_lon"}))
    shape_id = shapes["shape_id"].to_numpy()
    is_first = np.r_[True, shape_id[1:] != shape_id[:-1]]
    is_last = np.r_[is_first[1:], True]
    step = np.r_[0.0, np.hypot(np.diff(x), np.diff(y))]
    step[is_first] = 0.0
    distance_along = pd.Series(step).groupby(pd.Series(shape_id)).cumsum().to_numpy()
    bucket = np.floor(distance_along / step_m)
    enters_bucket = np.r_[False, bucket[1:] != bucket[:-1]] & ~is_first   # first point past each step_m
    return shapes[is_first | is_last | enters_bucket].reset_index(drop=True)


def network_map(feed: Feed, shapes: pd.DataFrame | None = None, cfg: Config = DEFAULT,
                operators=None, routes=None, color_by: str = "operator", n_colors: int = 7,
                show_stops: bool = False, simplify_m: float = 50.0) -> folium.Map:
    """Any number of routes on one map, main stop pattern per direction along shapes.txt.

    Selection: ``operators`` (agency_ids) and/or ``routes`` (route_ids); neither = whole feed.
    Colour: ``color_by`` "operator" or "route". With more than 8 groups the busiest
    ``n_colors`` (by trips) get categorical slots and the rest fold into grey "Other".
    Line width encodes trips per day in that direction. Each colour group is a toggleable layer.
    """
    if color_by not in ("operator", "route"):
        raise ValueError("color_by must be 'operator' or 'route'")
    selected = subset(feed, select_routes(feed, operators, routes))
    agency_names = load_agencies().set_index("agency_id")["agency_name"]
    route_info = selected.routes.set_index("route_id")
    lines = main_patterns(selected)                            # one row per route x direction
    trips_per_day = selected.trips.groupby(["route_id", "direction_id"]).size().rename("trips_per_day")
    lines = lines.join(trips_per_day, on=["route_id", "direction_id"])
    lines["agency_id"] = lines["route_id"].map(route_info["agency_id"])
    lines["group"] = lines["agency_id"] if color_by == "operator" else lines["route_id"]

    # colour slots by trips per day; fold the tail into "Other"
    busiest = lines.groupby("group")["trips_per_day"].sum().sort_values(ascending=False).index.tolist()
    n_slots = len(busiest) if len(busiest) <= len(SERIES) else min(n_colors, len(SERIES) - 1)
    colored = busiest[:n_slots]
    colors = dict(zip(colored, SERIES))
    OTHER = "__other__"
    lines["layer"] = lines["group"].where(lines["group"].isin(colors), OTHER)

    if shapes is None:
        shapes = load_shapes(lines["shape_id"], cfg)
    thinned = thin_shapes(shapes[shapes["shape_id"].isin(lines["shape_id"])], simplify_m)
    shape_points = {shape_id: points[["shape_pt_lat", "shape_pt_lon"]].to_numpy().tolist()
                    for shape_id, points in thinned.groupby("shape_id", sort=False)}
    stop_points = selected.stops.set_index("stop_id")[["stop_lat", "stop_lon"]]

    def group_label(group):
        if color_by == "operator":
            return f"{agency_names.get(group, group)} ({group})"
        return f"{route_info.at[group, 'route_short_name']} ({group})"

    folium_map = folium.Map(tiles=TILES, prefer_canvas=True)
    max_trips_per_day = lines["trips_per_day"].max()
    layers = ([OTHER] if (lines["layer"] == OTHER).any() else []) + colored[::-1]   # busiest drawn on top
    legend = []
    for layer_name in layers:
        layer_lines = lines[lines["layer"] == layer_name]
        if layer_name == OTHER:
            kind = "operators" if color_by == "operator" else "routes"
            name, color = f"Other {kind} ({layer_lines['group'].nunique()})", OTHER_COLOR
        else:
            name, color = group_label(layer_name), colors[layer_name]
        n_routes = layer_lines["route_id"].nunique()
        layer = folium.FeatureGroup(name=f"{name} - {n_routes} route{'s' * (n_routes != 1)}")
        for line in layer_lines.itertuples(index=False):
            points = shape_points.get(line.shape_id) or _finite_points(stop_points.loc[list(line.stops)])
            route = route_info.loc[line.route_id]
            folium.PolyLine(
                points, color=color, opacity=0.85,
                weight=1.5 + 4.5 * np.sqrt(line.trips_per_day / max_trips_per_day),
                tooltip=(f"<b>{route.route_short_name}</b> ({line.route_id})<br>"
                         f"{agency_names.get(line.agency_id, line.agency_id)}<br>"
                         f"direction {line.direction_id}: {line.trips_per_day} trips/day"),
            ).add_to(layer)
        layer.add_to(folium_map)
        legend.append((name, color, "line"))

    if show_stops:
        stops = _stop_info(selected)
        stop_layer = folium.FeatureGroup(name=f"stops ({len(stops)})")
        for stop in stops.itertuples(index=False):
            folium.CircleMarker([stop.stop_lat, stop.stop_lon], radius=2.5, color=SECONDARY_INK, weight=1,
                                fill=True, fill_color="#ffffff", fill_opacity=1,
                                tooltip=f"<b>{stop.stop_name}</b><br>{stop.stop_id}<br>{', '.join(stop.routes)}"
                                ).add_to(stop_layer)
        stop_layer.add_to(folium_map)

    folium.LayerControl(collapsed=True).add_to(folium_map)
    _add_legend(folium_map, legend[::-1] + [("line width = trips per day", SECONDARY_INK, "line")])
    coordinates = selected.stops[["stop_lat", "stop_lon"]]
    folium_map.fit_bounds([coordinates.min().tolist(), coordinates.max().tolist()])
    return folium_map


def operator_summary(feed: Feed, top: int | None = None):
    """Trips per day by operator (horizontal bars, single series), route count as a label."""
    table = operators(feed)
    if top:
        table = table.head(top)
    table = table.iloc[::-1]                                   # busiest at the top of the chart
    figure, ax = plt.subplots(figsize=(8, 0.32 * len(table) + 1.2))
    ax.barh([f"{name} ({agency})" for agency, name in zip(table.agency_id, table.agency_name)],
            table.trips, color=SERIES[0], height=0.7)
    for row, (n_trips, n_routes) in enumerate(zip(table.trips, table.routes)):
        ax.text(n_trips, row, f"  {n_trips:,} trips, {n_routes} route{'s' * (n_routes != 1)}",
                va="center", fontsize=8, color=SECONDARY_INK)
    ax.set_xlim(0, table.trips.max() * 1.5)
    ax.set_title("Trips per day by operator", loc="left", fontsize=10, color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------- time-expanded graph diagram
EDGE_STYLE = {   # type: (color, linestyle, linewidth, label) - colour + line style, never colour alone
    "ride":      (SERIES[0],     "-",  2.0, "ride  D → A (next call, same trip)"),
    "transfer":  (SERIES[1],     "--", 1.6, "transfer  A → W (walk + min transfer)"),
    "board":     (SERIES[2],     "-",  1.2, "board  W → D (0 s)"),
    "dwell":     (SECONDARY_INK, "-",  1.0, "dwell  A → D (same call)"),
    "wait":      (OTHER_COLOR,   ":",  1.4, "wait  W → W (same stop)"),
    "ride_skip": (SERIES[0],     "-.", 1.6, "ride, stops in between not shown"),
}
NODE_STYLE = {KIND_A: ("o", "A arrival"), KIND_D: ("s", "D departure"), KIND_W: ("^", "W wait / boarding")}
LANE_OFFSET = {KIND_A: -0.25, KIND_D: 0.0, KIND_W: 0.25}   # x offset inside a stop column


def journey_focus(g: TimeExpandedGraph, journey, transfer: int = 0, n_before: int = 2, n_after: int = 2,
                  padding_minutes: int = 6) -> tuple[list[str], tuple[int, int]]:
    """Stops and time window around the ``transfer``-th change of a journey, for te_diagram.

    Stops: the last ``n_before`` stops + alighting stop of the incoming ride, then the
    boarding stop and ``n_after`` stops of the outgoing ride. Window: first shown
    departure - padding to last shown arrival + padding.
    """
    legs = journey.legs
    transfer_legs = [i for i, leg in enumerate(legs) if leg.kind == "transfer"]
    if not transfer_legs:
        raise ValueError("journey has no transfer; use journey_view")
    i = transfer_legs[transfer]
    incoming = _leg_calls(g, legs[i - 1])[-(n_before + 1):]
    outgoing = _leg_calls(g, legs[i + 1])[: n_after + 1]
    stops = list(dict.fromkeys(g.stop_id[g.call_stop[np.r_[incoming, outgoing]]].tolist()))
    padding = padding_minutes * 60
    return stops, (int(g.call_departure[incoming[0]]) - padding, int(g.call_arrival[outgoing[-1]]) + padding)


def journey_view(g: TimeExpandedGraph, journey, n_between: int = 4, padding_minutes: int = 6
                 ) -> tuple[list[str], tuple[int, int]]:
    """Stops and time window covering a whole journey, for te_diagram.

    Per ride: the boarding stop, ``n_between`` evenly spaced intermediate stops and the
    alighting stop; transfer and final-walk stops are included. Rides between shown
    stops are drawn as 'ride, stops in between not shown'. Window: departure - padding
    to arrival + padding.
    """
    stops: list[str] = []
    for leg in journey.legs:
        if leg.kind == "ride":
            calls = _leg_calls(g, leg)
            intermediate = calls[1:-1]
            if len(intermediate) > n_between:
                spaced = np.linspace(0, len(intermediate) - 1, n_between).round().astype(int)
                intermediate = intermediate[spaced]
            stops += g.stop_id[g.call_stop[np.r_[calls[0], intermediate, calls[-1]]]].tolist()
        else:
            stops += [str(g.stop_id[leg.from_stop]), str(g.stop_id[leg.to_stop])]
    padding = padding_minutes * 60
    return list(dict.fromkeys(stops)), (journey.departure - padding, journey.arrival + padding)


def _subgraph(g: TimeExpandedGraph, stop_ids, window, routes=None):
    """Nodes at ``stop_ids`` with time in ``window`` and the typed edges among them.

    Returns (stop_indices, nodes, from_node, to_node, weight, edge_type, redirected, redirect).
    With ``routes``, W nodes that board none of those trips are hidden; ``redirect``
    maps each hidden W to the next shown W at its stop and ``redirected`` marks the
    transfer edges that were moved that way.
    """
    stop_indices = np.array([stop_index(g, stop_id) for stop_id in stop_ids])
    start, end = window
    keep = np.isin(g.stop, stop_indices) & (g.time >= start) & (g.time <= end)
    if routes is not None:
        keep &= (g.call < 0) | np.isin(g.call_route[np.maximum(g.call, 0)], list(routes))
    nodes = np.flatnonzero(keep)
    edges = g.adjacency[nodes][:, nodes].tocoo()
    from_node, to_node, weight = nodes[edges.row], nodes[edges.col], edges.data
    redirect: dict[int, int] = {}
    if routes is not None:
        boarding_waits = np.unique(from_node[(g.kind[from_node] == KIND_W) & (g.kind[to_node] == KIND_D)])
        hidden = nodes[(g.kind[nodes] == KIND_W) & ~np.isin(nodes, boarding_waits)]
        nodes = nodes[~np.isin(nodes, hidden)]
        # a hidden W stands for "wait here": map it to the next shown W at the same stop
        shown_waits = nodes[g.kind[nodes] == KIND_W]
        shown_keys = stop_time_key(g.stop[shown_waits], g.time[shown_waits])
        order = np.argsort(shown_keys)
        shown_waits, shown_keys = shown_waits[order], shown_keys[order]
        position = np.searchsorted(shown_keys, stop_time_key(g.stop[hidden], g.time[hidden]))
        last = len(shown_waits) - 1
        found = (position <= last) & (g.stop[shown_waits[np.minimum(position, last)]] == g.stop[hidden])
        redirect = dict(zip(hidden[found].tolist(), shown_waits[position[found]].tolist()))
        # transfers into a hidden W are redirected (their weight then includes the wait)
        into_hidden = (g.kind[from_node] == KIND_A) & np.isin(to_node, hidden)
        to_node = to_node.copy()
        to_node[into_hidden] = [redirect.get(node, -1) for node in to_node[into_hidden].tolist()]
        keep_edge = ~np.isin(from_node, hidden) & (to_node >= 0) & ~np.isin(to_node, hidden)
        from_node, to_node, redirected = from_node[keep_edge], to_node[keep_edge], into_hidden[keep_edge]
        weight = (g.time[to_node] - g.time[from_node]).astype(float)
    else:
        redirected = np.zeros(len(from_node), bool)
    from_kind, to_kind = g.kind[from_node], g.kind[to_node]
    edge_type = np.select([(from_kind == KIND_D) & (to_kind == KIND_A), (from_kind == KIND_A) & (to_kind == KIND_W),
                           (from_kind == KIND_W) & (to_kind == KIND_D), (from_kind == KIND_A) & (to_kind == KIND_D),
                           (from_kind == KIND_W) & (to_kind == KIND_W)],
                          ["ride", "transfer", "board", "dwell", "wait"], "other")

    def add_edges(new_from, new_to, new_type):
        nonlocal from_node, to_node, weight, edge_type, redirected
        from_node, to_node = np.r_[from_node, new_from], np.r_[to_node, new_to]
        weight = np.r_[weight, (g.time[new_to] - g.time[new_from]).astype(float)]
        edge_type = np.r_[edge_type, [new_type] * len(new_from)]
        redirected = np.r_[redirected, np.zeros(len(new_from), bool)]

    # hidden W nodes break the wait chain: join consecutive shown W per stop for display
    waits = nodes[g.kind[nodes] == KIND_W]
    waits = waits[np.lexsort((g.time[waits], g.stop[waits]))]
    same_stop = g.stop[waits[1:]] == g.stop[waits[:-1]]
    existing = set(zip(from_node[edge_type == "wait"].tolist(), to_node[edge_type == "wait"].tolist()))
    missing = [(a, b) for a, b in zip(waits[:-1][same_stop].tolist(), waits[1:][same_stop].tolist())
               if (a, b) not in existing]
    if missing:
        add_edges(*np.array(missing).T, "wait")

    # rides whose next call is at a stop not shown: join D to the trip's next shown A
    arrival_calls = np.sort(g.call[nodes[g.kind[nodes] == KIND_A]])
    departure_calls = g.call[nodes[g.kind[nodes] == KIND_D]]
    if len(arrival_calls) and len(departure_calls):
        next_shown = np.searchsorted(arrival_calls, departure_calls, side="right")
        found = next_shown < len(arrival_calls)
        departure_calls, arrival_calls = departure_calls[found], arrival_calls[next_shown[found]]
        # consecutive calls already have a real ride edge
        skips = (g.call_trip[departure_calls] == g.call_trip[arrival_calls]) & (arrival_calls > departure_calls + 1)
        # node numbers: A node = call, D node = n_calls + call
        add_edges(g.n_calls + departure_calls[skips], arrival_calls[skips], "ride_skip")
    return stop_indices, nodes, from_node, to_node, weight, edge_type, redirected, redirect


def te_diagram(g: TimeExpandedGraph, stop_ids, window, routes=None, journey=None,
               label_weights: bool = True, ax=None, figsize=None):
    """Draw a window of the time-expanded graph: columns = stops, y = time (downwards).

    Inside each stop column the nodes sit in three lanes: A (left), D (centre), W (right).
    ``window`` = (start, end) as "HH:MM" or seconds. ``routes`` limits the trips shown
    (W nodes boarding none of them are hidden; the wait chain is drawn through the rest).
    ``journey`` (a query.Journey) is overlaid as a thick translucent band along its path.
    """
    start, end = parse_time(window[0]), parse_time(window[1])
    (stop_indices, nodes, from_node, to_node, weight, edge_type, redirected,
     redirect) = _subgraph(g, stop_ids, (start, end), routes)
    path = []
    if journey is not None and journey.nodes is not None:
        shown = set(nodes.tolist())
        path = [redirect.get(node, node) for node in journey.nodes.tolist()]   # hidden W -> shown W
        path = [node for node in path if node in shown]                        # skip hidden calls
        path = [node for i, node in enumerate(path) if i == 0 or node != path[i - 1]]
    # redirected transfers (into hidden W nodes) clutter the view: keep only the journey's
    path_edges = set(pairwise(path))
    on_path = np.array([edge in path_edges for edge in zip(from_node.tolist(), to_node.tolist())], bool)
    keep = ~redirected | on_path
    from_node, to_node, weight, edge_type = from_node[keep], to_node[keep], weight[keep], edge_type[keep]

    column_of_stop = {stop: column for column, stop in enumerate(stop_indices.tolist())}
    node_x = (np.array([column_of_stop[stop] for stop in g.stop[nodes].tolist()])
              + np.array([LANE_OFFSET[kind] for kind in g.kind[nodes].tolist()]))
    position = {node: (x, g.time[node] / 60) for node, x in zip(nodes.tolist(), node_x)}

    if ax is None:
        height = min(14.0, max(7.0, (end - start) / 60 * 0.22))
        figure, ax = plt.subplots(figsize=figsize or (2.1 * len(stop_indices) + 4, height))
    else:
        figure = ax.figure

    for a, b in pairwise(path):                            # journey band underneath
        (xa, ya), (xb, yb) = position[a], position[b]
        ax.plot([xa, xb], [ya, yb], color=INK, alpha=0.18, linewidth=9, solid_capstyle="round", zorder=1)

    final_walk = journey.legs[-1] if journey is not None and journey.legs[-1].kind == "walk" else None
    if final_walk is not None and path and final_walk.to_stop in column_of_stop:
        xa, ya = position[path[-1]]
        xb, yb = column_of_stop[final_walk.to_stop], journey.arrival / 60
        ax.plot([xa, xb], [ya, yb], color=WALK_COLOR, linestyle="--", linewidth=1.6, zorder=2)
        ax.scatter([xb], [yb], marker="*", s=140, color=INK, zorder=3)
        ax.text(xb + 0.08, yb, f"arrive {format_hours_minutes(journey.arrival)} (walk {final_walk.walk_seconds} s)",
                fontsize=7, color=INK, va="center", zorder=4)

    for kind in ("wait", "dwell", "board", "transfer", "ride_skip", "ride"):   # edges; ride on top
        color, linestyle, linewidth, _ = EDGE_STYLE[kind]
        chosen = edge_type == kind
        for a, b, seconds in zip(from_node[chosen].tolist(), to_node[chosen].tolist(), weight[chosen]):
            (xa, ya), (xb, yb) = position[a], position[b]
            ax.annotate("", xy=(xb, yb), xytext=(xa, ya), zorder=2,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=linewidth, linestyle=linestyle,
                                        shrinkA=4, shrinkB=4, mutation_scale=9))
            if label_weights and kind == "transfer":
                ax.text((xa + xb) / 2, (ya + yb) / 2, f" {int(seconds)} s", fontsize=7, color=SECONDARY_INK,
                        va="center", ha="left", zorder=4)

    for kind, (marker, _) in NODE_STYLE.items():                     # nodes
        of_kind = g.kind[nodes] == kind
        ax.scatter(node_x[of_kind], g.time[nodes[of_kind]] / 60, marker=marker, s=34, facecolor="#ffffff",
                   edgecolor=INK, linewidth=1.1, zorder=3)
    for node in nodes[g.kind[nodes] == KIND_D].tolist():             # route label at each D
        ax.text(position[node][0] + 0.06, position[node][1], g.call_route[g.call[node]], fontsize=6.5,
                color=SECONDARY_INK, va="bottom", ha="left", zorder=4)

    ax.set_xticks(range(len(stop_indices)))
    ax.set_xticklabels([f"{g.stop_name[stop][:24]}\n{g.stop_name[stop][24:48]}\n[{g.stop_id[stop]}]"
                        for stop in stop_indices.tolist()], fontsize=8)
    ax.xaxis.tick_top()
    ax.set_xlim(-0.6, len(stop_indices) - 0.4)
    ax.set_ylim(end / 60, start / 60)                                # time runs downwards
    tick_minutes = 5 if (end - start) <= 3600 else 10
    ticks = np.arange(np.ceil(start / 60 / tick_minutes) * tick_minutes, end / 60 + 1, tick_minutes)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{int(minute) // 60:02d}:{int(minute) % 60:02d}" for minute in ticks])
    _style(ax)
    ax.grid(axis="x", visible=False)
    for i in range(len(stop_indices) + 1):
        ax.axvline(i - 0.5, color=GRID, linewidth=0.8, zorder=0)

    handles = [Line2D([], [], color=color, linestyle=linestyle, linewidth=linewidth, label=label)
               for kind, (color, linestyle, linewidth, label) in EDGE_STYLE.items()
               if kind != "ride_skip" or (edge_type == kind).any()]
    handles += [Line2D([], [], marker=marker, linestyle="", markerfacecolor="#ffffff", markeredgecolor=INK,
                       label=label) for marker, label in NODE_STYLE.values()]
    if journey is not None:
        handles.append(Line2D([], [], color=INK, alpha=0.18, linewidth=8, label="journey path"))
    if final_walk is not None:
        handles.append(Line2D([], [], color=WALK_COLOR, linestyle="--", marker="*", markersize=9,
                              markerfacecolor=INK, markeredgecolor=INK, label="final walk, arrival"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    note = f"trips shown: {', '.join(routes)}" if routes is not None else "all trips at these stops"
    if routes is not None and redirect:
        note += ("\nW nodes of other trips are hidden: wait chains run through them; transfers into them "
                 "are omitted except the journey's, drawn to its next shown W (label includes the wait)")
    ax.set_title(f"Time-expanded graph {format_hours_minutes(start)}-{format_hours_minutes(end)}: "
                 f"{len(nodes)} nodes, {len(from_node)} edges\n{note}",
                 loc="left", fontsize=10, color=INK)
    figure.tight_layout()
    return figure
