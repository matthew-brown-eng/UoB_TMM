"""Visualisation helpers (folium maps + matplotlib timetable charts).

Drawing only: nothing here is used for routing. Colours: one fixed hue per
route in the order of cfg.route_ids (categorical slots 1, 2, ... of a CVD-checked
palette), walking legs in neutral grey. Text is never coloured by series.

    route_map(feed, shapes)          both routes on a map, stops, shared stops ringed
    stringline(feed, route_id, ...)  time-distance diagram of every trip of one route
    journey_map(g, journey, feed, shapes)  a query result on the map
"""
from __future__ import annotations

import folium
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from branca.element import MacroElement, Template

from build_graph import TEGraph, project_stops
from pyproj import Transformer
from config import DEFAULT, Config
from gtfs_io import Feed

# categorical slots (light mode) - fixed order, never cycled
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
WALK = "#52514e"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TILES = "OpenStreetMap"  # CartoDB tiles need an API key in folium >= 0.20


def route_colors(cfg: Config = DEFAULT, routes=None) -> dict[str, str]:
    routes = list(routes if routes is not None else cfg.route_ids)
    if len(routes) > len(SERIES):
        raise ValueError("more routes than categorical slots; facet instead")
    return {r: SERIES[i] for i, r in enumerate(routes)}


def hhmm(t) -> str:
    t = int(t)
    return f"{t // 3600:02d}:{t // 60 % 60:02d}"


# ---------------------------------------------------------------- patterns
def patterns(feed: Feed) -> pd.DataFrame:
    """One row per (route, direction, stop pattern) with trip count and a representative trip."""
    st = feed.stop_times.merge(feed.trips[["trip_id", "route_id", "direction_id", "shape_id"]], on="trip_id")
    seq = st.groupby("trip_id", sort=False).agg(
        route_id=("route_id", "first"), direction_id=("direction_id", "first"),
        shape_id=("shape_id", "first"), stops=("stop_id", tuple), first_dep=("departure_time", "first"))
    out = (seq.reset_index().groupby(["route_id", "direction_id", "stops"], sort=False)
           .agg(n_trips=("trip_id", "size"), trip_id=("trip_id", "first"), shape_id=("shape_id", "first"))
           .reset_index().sort_values(["route_id", "direction_id", "n_trips"], ascending=[True, True, False]))
    out["n_stops"] = out["stops"].map(len)
    return out.reset_index(drop=True)


def main_patterns(feed: Feed) -> pd.DataFrame:
    """Most frequent stop pattern per (route, direction)."""
    return patterns(feed).groupby(["route_id", "direction_id"], sort=False).head(1).reset_index(drop=True)


# ---------------------------------------------------------------- maps
def _legend(m: folium.Map, items: list[tuple[str, str, str]]) -> None:
    """items: (label, color, style) with style 'line' | 'dash' | 'ring'."""
    rows = []
    for label, color, style in items:
        if style == "ring":
            sw = f'<span style="display:inline-block;width:12px;height:12px;border-radius:50%;' \
                 f'border:3px solid {color};background:#fff;margin-right:6px"></span>'
        else:
            dash = "border-top-style:dashed;" if style == "dash" else ""
            sw = f'<span style="display:inline-block;width:22px;border-top:4px solid {color};{dash}' \
                 f'vertical-align:middle;margin-right:6px"></span>'
        rows.append(f"<div style='margin:2px 0'>{sw}{label}</div>")
    html = ("{% macro html(this, kwargs) %}<div style='position:fixed;bottom:24px;left:24px;z-index:9999;"
            f"background:#fcfcfb;color:{INK};padding:8px 10px;border-radius:6px;font:12px system-ui,sans-serif;"
            "box-shadow:0 1px 4px rgba(0,0,0,.25)'>" + "".join(rows) + "</div>{% endmacro %}")
    el = MacroElement()
    el._template = Template(html)
    m.get_root().add_child(el)


def _stop_info(feed: Feed) -> pd.DataFrame:
    st = feed.stop_times.merge(feed.trips[["trip_id", "route_id"]], on="trip_id")
    served = st.groupby("stop_id")["route_id"].agg(lambda r: sorted(set(r)))   # per stop, drawing only
    deps = st.groupby("stop_id").size().rename("n_calls")
    s = feed.stops.set_index("stop_id").join(served.rename("routes")).join(deps)
    return s.reset_index().dropna(subset=["stop_lat", "stop_lon"])   # bad coords: not drawn


def _ll(a) -> list:
    """Coordinate rows as a list, skipping non-finite ones (stops flagged by filtering.py)."""
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a).all(axis=1)].tolist()


def _pick_routes(feed: Feed, cfg: Config, routes) -> list[str]:
    routes = list(routes or cfg.route_ids or feed.routes["route_id"])
    if len(routes) > len(SERIES):
        raise ValueError(f"{len(routes)} routes: pass routes=[...] (at most {len(SERIES)}) to draw")
    return routes


def subset(feed: Feed, routes) -> Feed:
    """The feed restricted to ``routes`` (for drawing a few routes out of the full feed)."""
    trips = feed.trips[feed.trips["route_id"].isin(routes)]
    st = feed.stop_times[feed.stop_times["trip_id"].isin(trips["trip_id"])]
    return Feed(stops=feed.stops[feed.stops["stop_id"].isin(st["stop_id"])],
                routes=feed.routes[feed.routes["route_id"].isin(routes)],
                trips=trips, stop_times=st, service_ids=feed.service_ids)


def route_map(feed: Feed, shapes: pd.DataFrame, cfg: Config = DEFAULT, routes=None,
              show_walk_links: bool = False) -> folium.Map:
    """A few routes (main pattern per direction, drawn along shapes.txt), all their stops,
    stops served by more than one of them ringed in dark ink."""
    routes = _pick_routes(feed, cfg, routes)
    colors = route_colors(cfg, routes)
    feed = subset(feed, routes)
    info = _stop_info(feed)
    m = folium.Map(location=[info.stop_lat.mean(), info.stop_lon.mean()], zoom_start=11, tiles=TILES)

    for _, p in main_patterns(feed).iterrows():                 # one row per route x direction
        r, d = p["route_id"], p["direction_id"]
        fg = folium.FeatureGroup(name=f"{r} direction {d}", show=True)
        shp = shapes[shapes["shape_id"] == p["shape_id"]]
        if len(shp):
            coords = shp[["shape_pt_lat", "shape_pt_lon"]].to_numpy().tolist()
        else:                                                    # fall back to stop-to-stop
            coords = _ll(feed.stops.set_index("stop_id").loc[list(p["stops"]), ["stop_lat", "stop_lon"]])
        folium.PolyLine(coords, color=colors[r], weight=4, opacity=0.85,
                        tooltip=f"{r} dir {d}: {p['n_stops']} stops, {p['n_trips']} trips on this pattern"
                        ).add_to(fg)
        fg.add_to(m)

    stops_fg = folium.FeatureGroup(name="stops")
    for _, s in info.iterrows():                                 # ~250 markers, drawing only
        shared = len(s["routes"]) > 1
        color = INK if shared else colors[s["routes"][0]]
        folium.CircleMarker(
            [s.stop_lat, s.stop_lon], radius=6 if shared else 4, color=color,
            weight=3 if shared else 1.5, fill=True, fill_color="#ffffff", fill_opacity=1,
            tooltip=f"<b>{s.stop_name}</b><br>{s.stop_id}<br>{', '.join(s['routes'])} - {s.n_calls} calls",
        ).add_to(stops_fg)
    stops_fg.add_to(m)

    if show_walk_links:
        from build_graph import walking_pairs
        x, y = project_stops(feed.stops)
        wp = walking_pairs(x, y, cfg)
        wp = wp[wp.src < wp.dst]
        links = folium.FeatureGroup(name=f"walk links <= {cfg.walk_max_dist_m:.0f} m", show=False)
        lat, lon = feed.stops["stop_lat"].to_numpy(), feed.stops["stop_lon"].to_numpy()
        for a, b, dm in wp[["src", "dst", "dist_m"]].itertuples(index=False):
            folium.PolyLine([[lat[a], lon[a]], [lat[b], lon[b]]], color=WALK, weight=1.5,
                            dash_array="4 4", tooltip=f"{dm:.0f} m").add_to(links)
        links.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    _legend(m, [(r, c, "line") for r, c in colors.items()] + [("stop served by 2+ of these routes", INK, "ring")])
    m.fit_bounds([[info.stop_lat.min(), info.stop_lon.min()], [info.stop_lat.max(), info.stop_lon.max()]])
    return m


def journey_map(g: TEGraph, journey, feed: Feed, shapes: pd.DataFrame | None = None,
                cfg: Config = DEFAULT, routes=None) -> folium.Map:
    """A query result: ride legs through the stops actually travelled, walk legs dashed grey.

    Pass the same ``routes`` list as route_map so a route keeps its colour across
    figures; routes the journey uses that are not in it get the next free slots.
    """
    order = list(routes or cfg.route_ids or [])
    used = list(dict.fromkeys(l.route for l in journey.legs if l.kind == "ride"))
    all_colors = route_colors(cfg, order + [r for r in used if r not in order])
    colors = {r: all_colors[r] for r in used}
    m = folium.Map(tiles=TILES)
    pts = []
    for leg in journey.legs:
        if leg.kind == "ride":
            calls = np.flatnonzero(g.call_trip == leg.trip)
            c0 = calls[(g.call_stop[calls] == leg.from_stop) & (g.call_dep[calls] == leg.t_from)][0]
            c1 = calls[(g.call_stop[calls] == leg.to_stop) & (g.call_arr[calls] == leg.t_to) & (calls > c0)][0]
            sel = calls[(calls >= c0) & (calls <= c1)]
            coords = _ll(np.column_stack([g.stop_lat[g.call_stop[sel]], g.stop_lon[g.call_stop[sel]]]))
            folium.PolyLine(coords, color=colors.get(leg.route, SERIES[0]), weight=5, opacity=0.9,
                            tooltip=f"{leg.route} {hhmm(leg.t_from)} -> {hhmm(leg.t_to)}, {leg.n_stops} stops"
                            ).add_to(m)
            for c in sel[1:-1]:
                if not np.isfinite(g.stop_lat[g.call_stop[c]]):
                    continue
                folium.CircleMarker([g.stop_lat[g.call_stop[c]], g.stop_lon[g.call_stop[c]]], radius=2.5,
                                    color=colors.get(leg.route, SERIES[0]), fill=True, fill_opacity=1,
                                    tooltip=f"{g.stop_name[g.call_stop[c]]} {hhmm(g.call_arr[c])}").add_to(m)
            pts += coords
        else:
            a, b = leg.from_stop, leg.to_stop
            coords = _ll([[g.stop_lat[a], g.stop_lon[a]], [g.stop_lat[b], g.stop_lon[b]]])
            then = "arrive" if leg.kind == "walk" else "next departure"
            if len(coords) == 2:
                folium.PolyLine(coords, color=WALK, weight=4, dash_array="6 6",
                                tooltip=f"walk {leg.dist_m:.0f} m ({leg.walk_s}s), {then} {hhmm(leg.t_to)}"
                                ).add_to(m)
            pts += coords

    def pin(stop, label, color):
        if not np.isfinite(g.stop_lat[stop]):
            return
        folium.Marker([g.stop_lat[stop], g.stop_lon[stop]], tooltip=label,
                      icon=folium.Icon(color=color, icon="info-sign")).add_to(m)

    rides = [l for l in journey.legs if l.kind == "ride"]
    pin(rides[0].from_stop, f"<b>Start</b> {g.stop_name[rides[0].from_stop]}<br>depart {hhmm(rides[0].t_from)}", "green")
    for prev, nxt in zip(rides, rides[1:]):
        pin(prev.to_stop, f"<b>Alight</b> {g.stop_name[prev.to_stop]} {hhmm(prev.t_to)}", "gray")
        if nxt.from_stop != prev.to_stop:
            pin(nxt.from_stop, f"<b>Board</b> {g.stop_name[nxt.from_stop]} {hhmm(nxt.t_from)}", "gray")
    if journey.destination != rides[-1].to_stop:                  # final walk
        pin(rides[-1].to_stop, f"<b>Alight</b> {g.stop_name[rides[-1].to_stop]} {hhmm(rides[-1].t_to)}", "gray")
    pin(journey.destination,
        f"<b>End</b> {g.stop_name[journey.destination]}<br>arrive {hhmm(journey.arrival)}", "red")

    _legend(m, [(r, colors[r], "line") for r in colors] + [("walk", WALK, "dash")])
    pts = np.array(pts)
    m.fit_bounds([pts.min(0).tolist(), pts.max(0).tolist()], padding=(20, 20))
    return m


# ---------------------------------------------------------------- timetable charts
def _style(ax):
    ax.set_facecolor("#fcfcfb")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def stringline(feed: Feed, route_id: str, cfg: Config = DEFAULT,
               window: tuple[str, str] | None = ("06:00", "10:00"),
               label_stops: int = 8, shared_with: str | None = None, ax_pair=None,
               color: str | None = None):
    """Time-distance diagram: one line per trip, both directions side by side.

    y = straight-line distance (km) along the route's main stop pattern for that
    direction; trips on other patterns are drawn through the stops they share with it.
    Stops also served by ``shared_with`` are marked with a recessive band.
    """
    color = color or route_colors(cfg).get(route_id, SERIES[0])
    feed = subset(feed, [route_id] + ([shared_with] if shared_with else []))
    mp = main_patterns(feed)
    mp = mp[mp.route_id == route_id]
    st = feed.stop_times.merge(feed.trips[["trip_id", "route_id", "direction_id"]], on="trip_id")
    st = st[st.route_id == route_id]
    if window:
        lo, hi = (int(t.split(":")[0]) * 3600 + int(t.split(":")[1]) * 60 for t in window)
    else:
        lo, hi = int(st.arrival_time.min()), int(st.departure_time.max())
    x, y = project_stops(feed.stops)
    xy = pd.DataFrame({"x": x, "y": y}, index=feed.stops["stop_id"])
    shared = set()
    if shared_with:
        other = feed.stop_times.merge(feed.trips[["trip_id", "route_id"]], on="trip_id")
        shared = set(other.loc[other.route_id == shared_with, "stop_id"])

    if ax_pair is None:
        fig, ax_pair = plt.subplots(1, len(mp), figsize=(7 * len(mp), 7), squeeze=False)
        ax_pair = ax_pair[0]
    else:
        fig = ax_pair[0].figure
    names = feed.stops.set_index("stop_id")["stop_name"]

    for ax, (_, p) in zip(ax_pair, mp.iterrows()):
        stops = list(p["stops"])
        c = xy.loc[stops].to_numpy()
        km = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))] / 1000
        pos = pd.Series(km, index=stops)
        sd = st[st.direction_id == p["direction_id"]]
        sd = sd[sd.stop_id.isin(pos.index)].copy()
        sd["km"] = sd.stop_id.map(pos)
        # dwell shows as a vertical step: plot arrival and departure points per call
        pts = pd.concat([sd.assign(t=sd.arrival_time, o=0), sd.assign(t=sd.departure_time, o=1)])
        pts = pts.sort_values(["trip_id", "stop_sequence", "o"])
        for _, tr in pts.groupby("trip_id", sort=False):        # one line per trip (~70), drawing only
            if tr.t.max() < lo or tr.t.min() > hi:
                continue
            ax.plot(tr.t / 3600, tr.km, color=color, linewidth=1.4, alpha=0.9, solid_capstyle="round")
        for s in stops:
            if s in shared:
                ax.axhspan(pos[s] - 0.06, pos[s] + 0.06, color=GRID, zorder=0)
        # label a readable subset of stops: ends + evenly spaced
        idx = np.unique(np.r_[0, np.linspace(0, len(stops) - 1, label_stops).round().astype(int), len(stops) - 1])
        ax.set_yticks(km[idx])
        ax.set_yticklabels([names[stops[i]][:34] for i in idx])
        ax.set_xlim(lo / 3600, hi / 3600)
        ticks = np.arange(np.ceil(lo / 3600), np.floor(hi / 3600) + 1, 1 if hi - lo <= 8 * 3600 else 2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{int(h):02d}:00" for h in ticks])
        _style(ax)
        n = sd.trip_id.nunique()
        ax.set_title(f"{route_id} direction {p['direction_id']}: {n} trips that day\n"
                     f"{names[stops[0]][:30]} → {names[stops[-1]][:30]}",
                     loc="left", fontsize=10, color=INK)
        ax.set_xlabel("time of day", color=INK_2, fontsize=9)
    ax_pair[0].set_ylabel("distance along route, km (straight line between stops)", color=INK_2, fontsize=9)
    if shared:
        fig.text(0.01, 0.005, f"grey bands: stops also served by {shared_with}", color=INK_2, fontsize=8)
    fig.tight_layout()
    return fig


def departures_per_hour(feed: Feed, cfg: Config = DEFAULT, routes=None):
    """Trips starting per hour, small multiples (one panel per route), shared y scale."""
    routes = _pick_routes(feed, cfg, routes)
    colors = route_colors(cfg, routes)
    feed = subset(feed, routes)
    st = feed.stop_times[feed.stop_times.call_idx == 0].merge(feed.trips[["trip_id", "route_id"]], on="trip_id")
    st["hour"] = st.departure_time // 3600
    counts = st.groupby(["route_id", "hour"]).size().unstack(fill_value=0).reindex(columns=range(4, 25), fill_value=0)
    fig, axes = plt.subplots(1, len(routes), figsize=(6 * len(routes), 2.8), sharey=True, squeeze=False)
    for ax, r in zip(axes[0], routes):
        ax.bar(counts.columns, counts.loc[r], width=0.8, color=colors[r])
        ax.set_title(f"{r}: trips starting per hour (both directions)", loc="left", fontsize=10, color=INK)
        ax.set_xticks(range(4, 25, 2))
        ax.set_xticklabels([f"{h:02d}" for h in range(4, 25, 2)])
        _style(ax)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- whole network / many routes
OTHER = "#a3a29d"   # neutral grey for everything folded into "Other"


def operators(feed: Feed) -> pd.DataFrame:
    """Operators in the (cleaned) feed with route and trip counts, busiest first."""
    from gtfs_io import load_agencies
    n = feed.trips.merge(feed.routes[["route_id", "agency_id"]], on="route_id")
    t = n.groupby("agency_id").agg(routes=("route_id", "nunique"), trips=("trip_id", "size"))
    return (t.join(load_agencies().set_index("agency_id")["agency_name"]).reset_index()
            .sort_values("trips", ascending=False).reset_index(drop=True))


def select_routes(feed: Feed, operators=None, routes=None) -> list[str]:
    """route_ids run by any of ``operators`` (agency_ids) or listed in ``routes``; all if both None."""
    r = feed.routes
    if operators is None and routes is None:
        return sorted(r["route_id"])
    ops, rts = set(operators or []), set(routes or [])
    unknown = (ops - set(r["agency_id"])) | (rts - set(r["route_id"]))
    if unknown:
        raise KeyError(f"not in this feed/date: {sorted(unknown)}")
    return sorted(r.loc[r["agency_id"].isin(ops) | r["route_id"].isin(rts), "route_id"])


def thin_shapes(shapes: pd.DataFrame, step_m: float = 50.0) -> pd.DataFrame:
    """Keep about one point every ``step_m`` metres along each shape (+ both ends). Drawing only."""
    if step_m <= 0 or shapes.empty:
        return shapes
    tf = Transformer.from_crs(4326, 27700, always_xy=True)
    x, y = tf.transform(shapes["shape_pt_lon"].to_numpy(), shapes["shape_pt_lat"].to_numpy())
    sid = shapes["shape_id"].to_numpy()
    new = np.r_[True, sid[1:] != sid[:-1]]
    step = np.r_[0.0, np.hypot(np.diff(x), np.diff(y))]
    step[new] = 0.0
    cum = pd.Series(step).groupby(pd.Series(sid)).cumsum().to_numpy()
    bucket = np.floor(cum / step_m)
    last = np.r_[new[1:], True]
    enters_bucket = np.r_[False, bucket[1:] != bucket[:-1]] & ~new   # first point past each step_m
    return shapes[new | last | enters_bucket].reset_index(drop=True)


def network_map(feed: Feed, shapes: pd.DataFrame | None = None, cfg: Config = DEFAULT,
                operators=None, routes=None, color_by: str = "operator", n_colors: int = 7,
                show_stops: bool = False, simplify_m: float = 50.0) -> folium.Map:
    """Any number of routes on one map, main stop pattern per direction along shapes.txt.

    Selection: ``operators`` (agency_ids) and/or ``routes`` (route_ids); neither = whole feed.
    Colour: ``color_by`` "operator" or "route". With more than 8 groups the busiest
    ``n_colors`` (by trips) get categorical slots and the rest fold into grey "Other".
    Line width encodes trips per day in that direction. Each colour group is a toggleable layer.
    """
    from gtfs_io import load_agencies, load_shapes
    if color_by not in ("operator", "route"):
        raise ValueError("color_by must be 'operator' or 'route'")
    sel = select_routes(feed, operators, routes)
    sub = subset(feed, sel)
    names = load_agencies().set_index("agency_id")["agency_name"]
    rinfo = sub.routes.set_index("route_id")
    pats = main_patterns(sub)
    tpd = sub.trips.groupby(["route_id", "direction_id"]).size().rename("tpd")
    pats = pats.join(tpd, on=["route_id", "direction_id"])
    pats["agency_id"] = pats["route_id"].map(rinfo["agency_id"])
    pats["group"] = pats["agency_id"] if color_by == "operator" else pats["route_id"]

    # colour slots by trips/day; fold the tail into Other
    order = pats.groupby("group")["tpd"].sum().sort_values(ascending=False).index.tolist()
    n_slots = len(order) if len(order) <= len(SERIES) else min(n_colors, len(SERIES) - 1)
    colors = {k: SERIES[i] for i, k in enumerate(order[:n_slots])}
    pats["layer"] = pats["group"].where(pats["group"].isin(colors), "__other__")

    if shapes is None:
        shapes = load_shapes(pats["shape_id"], cfg)
    shp = thin_shapes(shapes[shapes["shape_id"].isin(pats["shape_id"])], simplify_m)
    shp_coords = {k: v[["shape_pt_lat", "shape_pt_lon"]].to_numpy().tolist()
                  for k, v in shp.groupby("shape_id", sort=False)}
    stop_ll = sub.stops.set_index("stop_id")[["stop_lat", "stop_lon"]]

    def label(k):
        if color_by == "operator":
            return f"{names.get(k, k)} ({k})"
        return f"{rinfo.at[k, 'route_short_name']} ({k})"

    m = folium.Map(tiles=TILES, prefer_canvas=True)
    max_tpd = pats["tpd"].max()
    layers = (["__other__"] if (pats["layer"] == "__other__").any() else []) + order[:n_slots][::-1]
    legend = []
    for layer in layers:                                   # Other underneath, busiest on top
        rows = pats[pats["layer"] == layer]
        if layer == "__other__":
            n_other = rows["group"].nunique()
            name = f"Other {'operators' if color_by == 'operator' else 'routes'} ({n_other})"
            color = OTHER
        else:
            name, color = label(layer), colors[layer]
        n_routes = rows["route_id"].nunique()
        fg = folium.FeatureGroup(name=f"{name} - {n_routes} route{'s' * (n_routes != 1)}")
        for p in rows.itertuples(index=False):             # one polyline per route x direction
            coords = shp_coords.get(p.shape_id) or _ll(stop_ll.loc[list(p.stops)])
            rs = rinfo.loc[p.route_id]
            folium.PolyLine(
                coords, color=color, opacity=0.85, weight=1.5 + 4.5 * np.sqrt(p.tpd / max_tpd),
                tooltip=(f"<b>{rs.route_short_name}</b> ({p.route_id})<br>{names.get(p.agency_id, p.agency_id)}"
                         f"<br>direction {p.direction_id}: {p.tpd} trips/day"),
            ).add_to(fg)
        fg.add_to(m)
        legend.append((name, color, "line"))

    if show_stops:
        info = _stop_info(sub)
        sfg = folium.FeatureGroup(name=f"stops ({len(info)})")
        for s in info.itertuples(index=False):
            folium.CircleMarker([s.stop_lat, s.stop_lon], radius=2.5, color=INK_2, weight=1,
                                fill=True, fill_color="#ffffff", fill_opacity=1,
                                tooltip=f"<b>{s.stop_name}</b><br>{s.stop_id}<br>{', '.join(s.routes)}"
                                ).add_to(sfg)
        sfg.add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    _legend(m, legend[::-1] + [("line width = trips per day", INK_2, "line")])
    ll = sub.stops[["stop_lat", "stop_lon"]]
    m.fit_bounds([ll.min().tolist(), ll.max().tolist()])
    return m


def operator_summary(feed: Feed, top: int | None = None):
    """Trips per day by operator (horizontal bars, single series), route count as a label."""
    ops = operators(feed)
    if top:
        ops = ops.head(top)
    ops = ops.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(ops) + 1.2))
    ax.barh([f"{n} ({a})" for a, n in zip(ops.agency_id, ops.agency_name)], ops.trips,
            color=SERIES[0], height=0.7)
    for i, (t, r) in enumerate(zip(ops.trips, ops.routes)):
        ax.text(t, i, f"  {t:,} trips, {r} route{'s' * (r != 1)}", va="center", fontsize=8, color=INK_2)
    ax.set_xlim(0, ops.trips.max() * 1.5)
    ax.set_title("Trips per day by operator", loc="left", fontsize=10, color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- time-expanded graph diagram
EDGE_STYLE = {   # type: (color, linestyle, linewidth, label) - colour + line style, never colour alone
    "ride":     (SERIES[0], "-",  2.0, "ride  D → A (next call, same trip)"),
    "transfer": (SERIES[1], "--", 1.6, "transfer  A → W (walk + min transfer)"),
    "board":    (SERIES[2], "-",  1.2, "board  W → D (0 s)"),
    "dwell":    (INK_2,     "-",  1.0, "dwell  A → D (same call)"),
    "wait":     (OTHER,     ":",  1.4, "wait  W → W (same stop)"),
    "ride_skip": (SERIES[0], "-.", 1.6, "ride, stops in between not shown"),
}
NODE_STYLE = {0: ("o", "A arrival"), 1: ("s", "D departure"), 2: ("^", "W wait / boarding")}
LANE = {0: -0.25, 1: 0.0, 2: 0.25}   # x offset inside a stop column, by node kind


def _hm(s) -> int:
    if isinstance(s, (int, np.integer)):
        return int(s)
    h, m = str(s).split(":")[:2]
    return int(h) * 3600 + int(m) * 60


def journey_focus(g: TEGraph, journey, transfer: int = 0, n_before: int = 2, n_after: int = 2,
                  pad_min: int = 6) -> tuple[list[str], tuple[int, int]]:
    """Stops and time window around the ``transfer``-th change of a journey, for te_diagram.

    Stops: the last ``n_before`` stops + alighting stop of the incoming ride, then the
    boarding stop and ``n_after`` stops of the outgoing ride. Window: first shown
    departure - pad to last shown arrival + pad.
    """
    legs = journey.legs
    tr_idx = [i for i, l in enumerate(legs) if l.kind == "transfer"]
    if not tr_idx:
        raise ValueError("journey has no transfer; use journey_view")
    i = tr_idx[transfer]
    ci, co = _leg_calls(g, legs[i - 1])[-(n_before + 1):], _leg_calls(g, legs[i + 1])[: n_after + 1]
    stops = list(dict.fromkeys(g.stop_id[g.call_stop[np.r_[ci, co]]].tolist()))
    return stops, (int(g.call_dep[ci[0]]) - pad_min * 60, int(g.call_arr[co[-1]]) + pad_min * 60)


def _leg_calls(g: TEGraph, leg) -> np.ndarray:
    """Call indices of a ride leg, boarding call to alighting call."""
    c = np.flatnonzero(g.call_trip == leg.trip)
    c0 = c[(g.call_stop[c] == leg.from_stop) & (g.call_dep[c] == leg.t_from)][0]
    c1 = c[(g.call_stop[c] == leg.to_stop) & (g.call_arr[c] == leg.t_to) & (c > c0)][0]
    return c[(c >= c0) & (c <= c1)]


def journey_view(g: TEGraph, journey, n_between: int = 4, pad_min: int = 6
                 ) -> tuple[list[str], tuple[int, int]]:
    """Stops and time window covering a whole journey, for te_diagram.

    Per ride: the boarding stop, ``n_between`` evenly spaced intermediate stops and the
    alighting stop; transfer and final-walk stops are included. Rides between shown
    stops are drawn as 'ride, stops in between not shown'. Window: departure - pad to
    arrival + pad.
    """
    stops: list[str] = []
    for leg in journey.legs:
        if leg.kind == "ride":
            c = _leg_calls(g, leg)
            inner = c[1:-1]
            if len(inner) > n_between:
                inner = inner[np.linspace(0, len(inner) - 1, n_between).round().astype(int)] if n_between else inner[:0]
            stops += g.stop_id[g.call_stop[np.r_[c[0], inner, c[-1]]]].tolist()
        else:
            stops += [str(g.stop_id[leg.from_stop]), str(g.stop_id[leg.to_stop])]
    return list(dict.fromkeys(stops)), (journey.departure - pad_min * 60, journey.arrival + pad_min * 60)


def _subgraph(g: TEGraph, stop_ids, window, routes=None):
    """Nodes at ``stop_ids`` with time in ``window`` and the typed edges among them."""
    from build_graph import KIND_A, KIND_D, KIND_W
    sidx = np.array([stop_index_of(g, s) for s in stop_ids])
    t0, t1 = window
    keep = np.isin(g.stop, sidx) & (g.time >= t0) & (g.time <= t1)
    if routes is not None:
        keep &= (g.call < 0) | np.isin(g.call_route[np.maximum(g.call, 0)], list(routes))
    nodes = np.flatnonzero(keep)
    sub = g.adj[nodes][:, nodes].tocoo()
    u, v, w = nodes[sub.row], nodes[sub.col], sub.data
    redirect: dict[int, int] = {}
    if routes is not None:   # hide W nodes that board none of the shown trips
        boarding_w = np.unique(u[(g.kind[u] == KIND_W) & (g.kind[v] == KIND_D)])
        drop = nodes[(g.kind[nodes] == KIND_W) & ~np.isin(nodes, boarding_w)]
        nodes = nodes[~np.isin(nodes, drop)]
        # a hidden W stands for "wait here": map it to the next shown W at the same stop
        kw = nodes[g.kind[nodes] == KIND_W]
        key = g.stop[kw].astype(np.int64) * 200_000 + g.time[kw]
        order = np.argsort(key)
        kw, key = kw[order], key[order]
        pos = np.searchsorted(key, g.stop[drop].astype(np.int64) * 200_000 + g.time[drop])
        ok = (pos < len(kw)) & (g.stop[kw[np.minimum(pos, len(kw) - 1)]] == g.stop[drop])
        redirect = dict(zip(drop[ok].tolist(), kw[pos[ok]].tolist()))
        # transfers into a hidden W are redirected (weight then includes the wait)
        tr = (g.kind[u] == KIND_A) & np.isin(v, drop)
        tgt = np.array([redirect.get(t, -1) for t in v[tr].tolist()], dtype=np.int64)
        v = v.copy()
        v[np.flatnonzero(tr)] = tgt
        m = ~np.isin(u, drop) & (v >= 0) & ~np.isin(v, drop)
        u, v, redirected = u[m], v[m], tr[m]
        w = (g.time[v] - g.time[u]).astype(float)
    else:
        redirected = np.zeros(len(u), bool)
    ku, kv = g.kind[u], g.kind[v]
    etype = np.select([(ku == KIND_D) & (kv == KIND_A), (ku == KIND_A) & (kv == KIND_W),
                       (ku == KIND_W) & (kv == KIND_D), (ku == KIND_A) & (kv == KIND_D),
                       (ku == KIND_W) & (kv == KIND_W)],
                      ["ride", "transfer", "board", "dwell", "wait"], "other")
    # hidden W nodes break the wait chain: join consecutive shown W per stop for display
    W = nodes[g.kind[nodes] == KIND_W]
    W = W[np.lexsort((g.time[W], g.stop[W]))]
    same = g.stop[W[1:]] == g.stop[W[:-1]]
    have = set(zip(u[etype == "wait"].tolist(), v[etype == "wait"].tolist()))
    extra = [(a, b) for a, b in zip(W[:-1][same].tolist(), W[1:][same].tolist()) if (a, b) not in have]
    if extra:
        eu, ev = np.array(extra).T
        u, v = np.r_[u, eu], np.r_[v, ev]
        w = np.r_[w, (g.time[ev] - g.time[eu]).astype(float)]
        etype = np.r_[etype, ["wait"] * len(eu)]
        redirected = np.r_[redirected, np.zeros(len(eu), bool)]
    # rides whose next call is at a stop not shown: join D to the trip's next shown A
    a_calls = np.sort(g.call[nodes[g.kind[nodes] == KIND_A]])
    d_calls = g.call[nodes[g.kind[nodes] == KIND_D]]
    if len(a_calls) and len(d_calls):
        k = np.searchsorted(a_calls, d_calls, side="right")
        ok = k < len(a_calls)
        dc, ac = d_calls[ok], a_calls[k[ok]]
        ok = (g.call_trip[dc] == g.call_trip[ac]) & (ac > dc + 1)   # adjacent = a real ride edge
        dc, ac = dc[ok], ac[ok]
        u = np.r_[u, g.n_calls + dc]                                 # D node = n_calls + call
        v = np.r_[v, ac]                                             # A node = call
        w = np.r_[w, (g.call_arr[ac] - g.call_dep[dc]).astype(float)]
        etype = np.r_[etype, ["ride_skip"] * len(dc)]
        redirected = np.r_[redirected, np.zeros(len(dc), bool)]
    return sidx, nodes, u, v, w, etype, redirected, redirect


def stop_index_of(g: TEGraph, stop_id: str) -> int:
    hit = np.flatnonzero(g.stop_id == str(stop_id))
    if len(hit) == 0:
        raise KeyError(stop_id)
    return int(hit[0])


def te_diagram(g: TEGraph, stop_ids, window, routes=None, journey=None,
               label_weights: bool = True, ax=None, figsize=None):
    """Draw a window of the time-expanded graph: columns = stops, y = time (downwards).

    Inside each stop column the nodes sit in three lanes: A (left), D (centre), W (right).
    ``window`` = (start, end) as "HH:MM" or seconds. ``routes`` limits the trips shown
    (W nodes boarding none of them are hidden; the wait chain is drawn through the rest).
    ``journey`` (a query.Journey) is overlaid as a thick translucent band along its path.
    """
    from matplotlib.lines import Line2D

    from build_graph import KIND_D
    t0, t1 = _hm(window[0]), _hm(window[1])
    sidx, nodes, u, v, w, etype, redirected, redirect = _subgraph(g, stop_ids, (t0, t1), routes)
    path = []
    if journey is not None and journey.nodes is not None:
        shown = set(nodes.tolist())
        path = [redirect.get(n, n) for n in journey.nodes.tolist()]    # hidden W -> shown W
        path = [n for n in path if n in shown]                          # skip hidden calls
        path = [n for i, n in enumerate(path) if i == 0 or n != path[i - 1]]
    # redirected transfers (into hidden W nodes) clutter the view: keep only the journey's
    on_path = set(zip(path[:-1], path[1:]))
    keep_e = ~redirected | np.array([(a, b) in on_path for a, b in zip(u.tolist(), v.tolist())], bool)
    u, v, w, etype = u[keep_e], v[keep_e], w[keep_e], etype[keep_e]
    col = {s: i for i, s in enumerate(sidx.tolist())}
    x = np.array([col[s] for s in g.stop[nodes].tolist()]) + np.array([LANE[k] for k in g.kind[nodes].tolist()])
    pos = {n: (xx, g.time[n] / 60) for n, xx in zip(nodes.tolist(), x)}

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (2.1 * len(sidx) + 4,
                                                   min(14.0, max(7.0, (t1 - t0) / 60 * 0.22))))
    else:
        fig = ax.figure

    if path:                                                      # journey band underneath
        for a, b in zip(path[:-1], path[1:]):
            if a in pos and b in pos:
                (xa, ya), (xb, yb) = pos[a], pos[b]
                ax.plot([xa, xb], [ya, yb], color=INK, alpha=0.18, linewidth=9,
                        solid_capstyle="round", zorder=1)

    walk = journey.legs[-1] if journey is not None and journey.legs[-1].kind == "walk" else None
    if walk is not None and path and walk.to_stop in col and path[-1] in pos:   # final walk
        xa, ya = pos[path[-1]]
        xb, yb = col[walk.to_stop], journey.arrival / 60
        ax.plot([xa, xb], [ya, yb], color=WALK, linestyle="--", linewidth=1.6, zorder=2)
        ax.scatter([xb], [yb], marker="*", s=140, color=INK, zorder=3)
        ax.text(xb + 0.08, yb, f"arrive {hhmm(journey.arrival)} (walk {walk.walk_s} s)",
                fontsize=7, color=INK, va="center", zorder=4)

    for t in ("wait", "dwell", "board", "transfer", "ride_skip", "ride"):   # edges; ride last
        color, ls, lw, _ = EDGE_STYLE[t]
        sel = etype == t
        for a, b, ww in zip(u[sel].tolist(), v[sel].tolist(), w[sel]):
            (xa, ya), (xb, yb) = pos[a], pos[b]
            ax.annotate("", xy=(xb, yb), xytext=(xa, ya), zorder=2,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                        shrinkA=4, shrinkB=4, mutation_scale=9))
            if label_weights and t == "transfer":
                ax.text((xa + xb) / 2, (ya + yb) / 2, f" {int(ww)} s", fontsize=7, color=INK_2,
                        va="center", ha="left", zorder=4)

    for k, (marker, _) in NODE_STYLE.items():                     # nodes
        m = g.kind[nodes] == k
        ax.scatter(x[m], g.time[nodes[m]] / 60, marker=marker, s=34, facecolor="#ffffff",
                   edgecolor=INK, linewidth=1.1, zorder=3)
    dn = nodes[g.kind[nodes] == KIND_D]                           # route label at each D
    for n in dn.tolist():
        ax.text(pos[n][0] + 0.06, pos[n][1], g.call_route[g.call[n]], fontsize=6.5, color=INK_2,
                va="bottom", ha="left", zorder=4)

    ax.set_xticks(range(len(sidx)))
    ax.set_xticklabels([f"{g.stop_name[s][:24]}\n{g.stop_name[s][24:48]}\n[{g.stop_id[s]}]"
                        for s in sidx.tolist()], fontsize=8)
    ax.xaxis.tick_top()
    ax.set_xlim(-0.6, len(sidx) - 0.4)
    ax.set_ylim(t1 / 60, t0 / 60)                                 # time runs downwards
    step = 5 if (t1 - t0) <= 3600 else 10
    ticks = np.arange(np.ceil(t0 / 60 / step) * step, t1 / 60 + 1, step)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{int(mm) // 60:02d}:{int(mm) % 60:02d}" for mm in ticks])
    _style(ax)
    ax.grid(axis="x", visible=False)
    for i in range(len(sidx) + 1):
        ax.axvline(i - 0.5, color=GRID, linewidth=0.8, zorder=0)

    handles = [Line2D([], [], color=c, linestyle=ls, linewidth=lw, label=lab)
               for t, (c, ls, lw, lab) in EDGE_STYLE.items() if t != "ride_skip" or (etype == t).any()]
    handles += [Line2D([], [], marker=mk, linestyle="", markerfacecolor="#ffffff", markeredgecolor=INK,
                       label=lab) for mk, lab in NODE_STYLE.values()]
    if journey is not None:
        handles.append(Line2D([], [], color=INK, alpha=0.18, linewidth=8, label="journey path"))
    if walk is not None:
        handles.append(Line2D([], [], color=WALK, linestyle="--", marker="*", markersize=9,
                              markerfacecolor=INK, markeredgecolor=INK, label="final walk, arrival"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    note = f"trips shown: {', '.join(routes)}" if routes is not None else "all trips at these stops"
    if routes is not None and redirect:
        note += ("\nW nodes of other trips are hidden: wait chains run through them; transfers into them "
                 "are omitted except the journey's, drawn to its next shown W (label includes the wait)")
    ax.set_title(f"Time-expanded graph {hhmm(t0)}-{hhmm(t1)}: {len(nodes)} nodes, {len(u)} edges\n{note}",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    return fig
