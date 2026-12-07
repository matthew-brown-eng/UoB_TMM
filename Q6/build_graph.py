"""Build a directed evacuation graph from the traced QGIS geopackage.

Usage (from a notebook in Q6/):
    from build_graph import build_graph
    G = build_graph("evac_network_bng.gpkg")

Graph conventions
-----------------
Nodes
    F{floor}_D{door}_{room_id}   room-side node of a door (one per side)
    F{floor}_D{door}_OUT         outside node of a final-exit door  -> final_exit=True
    F{floor}_J{n}                route junction / T-junction
  Every node carries floor, x, y (and pos=(x, y) for nx.draw).
  Room-side door nodes of office/seminar rooms carry 'occupants'.
Edges (nx.DiGraph)
    length   door edges = 1, stair link = STAIR_LENGTH, routes = geometry length
    prob     1 / out-degree of the source node
    width_m  door edges (from door geometry) and constrained route segments
    kind     'door' | 'route' | 'stairs'
  Each edge points from the endpoint further (shortest-path length) from any
  final exit to the endpoint nearer to one.
"""

from __future__ import annotations

import math
import warnings

import geopandas as gpd
import networkx as nx
import numpy as np
from shapely.geometry import Point
from shapely.ops import substring

FLOORS = (0, 1)
SEMINAR_ROOMS = ("SM1", "SM2", "SM3", "SM4")
STAIR_LENGTH = 10.0  # m, between the stairs rooms of adjacent floors
DOOR_EDGE_LENGTH = 1.0

# Multiply geometry lengths by this (areas by its square). The _bng geometry
# is ~1/1.6 the size of the previous trace, whose door lengths matched the
# width_m field; set to 1.6 to restore that scale.
GEOM_SCALE = 1.0

# If True, room occupancy is rounded to whole people and split across its
# doors by largest remainder; if False, fractional occupants are kept.
INTEGER_OCCUPANTS = False
OCCUPANCY_FACTOR = 0.7 # ratio of office to seminar rooms

SNAP_TOL = 0.01   # m: point-on-line / point-coincidence tolerance
DOOR_TOL = 0.10   # m: how far a room wall may sit from a door line


# --------------------------------------------------------------------------- #
def _door_side_rooms(door_geom, rooms):
    """Rooms whose boundary runs along at least half of the door line."""
    buf = door_geom.buffer(DOOR_TOL, cap_style="flat")
    sides = []
    for _, r in rooms.iterrows():
        if r["use"] == "dead" or not r["room_id"]:
            continue
        if r.geometry.boundary.intersection(buf).length >= 0.5 * door_geom.length:
            sides.append(r["room_id"])
    return sides


def _split_at_points(line, points):
    """Cut `line` at every point lying on it (within SNAP_TOL)."""
    cuts = {0.0, line.length}
    for p in points:
        if line.distance(p) < SNAP_TOL:
            d = line.project(p)
            if SNAP_TOL < d < line.length - SNAP_TOL:
                cuts.add(d)
    cuts = sorted(cuts)
    return [substring(line, a, b) for a, b in zip(cuts[:-1], cuts[1:])]


def _room_of(piece, rooms):
    """Room containing most of a route piece."""
    overlap = rooms.geometry.intersection(piece).length
    i = int(np.argmax(overlap.values))
    return rooms.iloc[i]["room_id"] if overlap.iloc[i] > 0 else None


def _split_integer(total, n):
    """Split integer `total` into n near-equal integer parts."""
    base, rem = divmod(int(total), n)
    return [base + (1 if k < rem else 0) for k in range(n)]


# --------------------------------------------------------------------------- #
def build_graph(gpkg: str, *, geom_scale: float = GEOM_SCALE,
                integer_occupants: bool = INTEGER_OCCUPANTS,
                verbose: bool = True) -> nx.DiGraph:
    U = nx.Graph()                      # undirected first, direct at the end
    door_nodes = {}                     # (floor, room_id) -> [door-side nodes]
    room_tables = {}

    for f in FLOORS:
        rooms = gpd.read_file(gpkg, layer=f"rooms_f{f}")
        doors = gpd.read_file(gpkg, layer=f"doors_f{f}")
        routes = gpd.read_file(gpkg, layer=f"routes_f{f}")
        room_tables[f] = rooms

        # ---- doors: two nodes + one edge each ---------------------------- #
        door_mid = {}                   # door_id -> midpoint
        door_side = {}                  # door_id -> {room_id: node}
        for _, d in doors.iterrows():
            did = int(d["door_id"])
            g = d.geometry
            mid = g.interpolate(0.5, normalized=True)
            door_mid[did] = mid
            sides = _door_side_rooms(g, rooms)
            exit_ = bool(d["final_exit"])
            expected = 1 if exit_ else 2
            if len(sides) != expected:
                raise ValueError(f"floor {f} door {did}: expected {expected} "
                                 f"side room(s), found {sides}")
            nodes = {}
            for rid in sides:
                n = f"F{f}_D{did}_{rid}"
                U.add_node(n, floor=f, x=mid.x, y=mid.y, door=did, room=rid)
                nodes[rid] = n
                door_nodes.setdefault((f, rid), []).append(n)
            if exit_:
                n = f"F{f}_D{did}_OUT"
                U.add_node(n, floor=f, x=mid.x, y=mid.y, door=did,
                           room=None, final_exit=True)
                nodes[None] = n
            a, b = nodes.values()
            U.add_edge(a, b, length=DOOR_EDGE_LENGTH,
                       width_m=g.length * geom_scale, kind="door")
            door_side[did] = nodes

        # ---- routes: node at door midpoints, ends and T-junctions -------- #
        split_pts = list(door_mid.values())
        geoms = list(routes.geometry)
        for k, g in enumerate(geoms):
            split_pts += [Point(g.coords[0]), Point(g.coords[-1])]
            for h in geoms[k + 1:]:     # crossings between routes
                x = g.intersection(h)
                if not x.is_empty:
                    split_pts += [p for p in getattr(x, "geoms", [x])
                                  if p.geom_type == "Point"]

        junctions = []                  # [(Point, node)]

        def node_at(pt, room):
            for did, m in door_mid.items():
                if pt.distance(m) < SNAP_TOL:
                    if room not in door_side[did]:
                        raise ValueError(f"floor {f}: route in {room} ends at "
                                         f"door {did}, whose sides are "
                                         f"{list(door_side[did])}")
                    return door_side[did][room]
            for jp, jn in junctions:
                if pt.distance(jp) < SNAP_TOL:
                    return jn
            jn = f"F{f}_J{len(junctions)}"
            U.add_node(jn, floor=f, x=pt.x, y=pt.y)
            junctions.append((pt, jn))
            return jn

        for i, r in routes.iterrows():
            width = r["width_m"]
            for piece in _split_at_points(r.geometry, split_pts):
                room = _room_of(piece, rooms)
                a = node_at(Point(piece.coords[0]), room)
                b = node_at(Point(piece.coords[-1]), room)
                if a == b:
                    continue
                attrs = dict(length=piece.length * geom_scale, kind="route")
                if width is not None and not (isinstance(width, float) and math.isnan(width)):
                    attrs["width_m"] = float(width)
                if U.has_edge(a, b):
                    warnings.warn(f"duplicate route edge {a}-{b}; keeping shorter")
                    if U.edges[a, b]["length"] <= attrs["length"]:
                        continue
                U.add_edge(a, b, **attrs)

    # ---- stairs link between floors -------------------------------------- #
    stair_nodes = []
    for f in FLOORS:
        rooms = room_tables[f]
        sids = rooms.loc[rooms["use"] == "stairs", "room_id"].tolist()
        if len(sids) != 1:
            raise ValueError(f"floor {f}: expected one stairs room, got {sids}")
        ns = door_nodes.get((f, sids[0]), [])
        if len(ns) != 1:
            raise ValueError(f"floor {f}: stairs room should have one door, got {ns}")
        stair_nodes.append(ns[0])
    for a, b in zip(stair_nodes[:-1], stair_nodes[1:]):
        U.add_edge(a, b, length=STAIR_LENGTH, kind="stairs")

    # ---- occupancy ------------------------------------------------------- #
    room_occ = {}
    sem_density = []
    for f, rooms in room_tables.items():
        for _, r in rooms.iterrows():
            area = r.geometry.area * geom_scale ** 2
            if r["use"] == "seminar" and r["room_id"] in SEMINAR_ROOMS:
                room_occ[(f, r["room_id"])] = float(r["occupants"])
                sem_density.append(float(r["occupants"]) / area)
    density = float(np.mean(sem_density))
    for f, rooms in room_tables.items():
        for _, r in rooms.iterrows():
            if r["use"] == "office":
                room_occ[(f, r["room_id"])] = density * OCCUPANCY_FACTOR * r.geometry.area * geom_scale ** 2

    for key, occ in room_occ.items():
        ns = door_nodes.get(key)
        if not ns:
            raise ValueError(f"room {key} has occupants but no doors")
        parts = (_split_integer(round(occ), len(ns)) if integer_occupants
                 else [occ / len(ns)] * len(ns))
        for n, p in zip(ns, parts):
            U.nodes[n]["occupants"] = p

    # ---- direction: towards the endpoint nearer a final exit ------------- #
    exits = [n for n, d in U.nodes(data=True) if d.get("final_exit")]
    dist = nx.multi_source_dijkstra_path_length(U, exits, weight="length")
    unreachable = set(U) - set(dist)
    if unreachable:
        raise ValueError(f"nodes with no path to an exit: {sorted(unreachable)}")

    G = nx.DiGraph()
    G.add_nodes_from(U.nodes(data=True))
    for n, d in G.nodes(data=True):
        d["pos"] = (d["x"], d["y"])
        d["dist_to_exit"] = dist[n]
    for a, b, d in U.edges(data=True):
        if math.isclose(dist[a], dist[b], abs_tol=1e-9):
            warnings.warn(f"edge {a}-{b}: both ends equidistant from an exit "
                          f"({dist[a]:.2f} m); directing by name")
            a, b = sorted((a, b))
        elif dist[a] < dist[b]:
            a, b = b, a
        G.add_edge(a, b, **d)

    for n in G:
        out = list(G.out_edges(n))
        for e in out:
            G.edges[e]["prob"] = 1.0 / len(out)

    # ---- sanity checks --------------------------------------------------- #
    assert nx.is_directed_acyclic_graph(G)
    sinks = {n for n in G if G.out_degree(n) == 0}
    assert sinks == set(exits), f"non-exit sinks: {sinks - set(exits)}"

    if verbose:
        total = sum(d.get("occupants", 0) for _, d in G.nodes(data=True))
        print(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
              f"{len(exits)} final exits")
        print(f"seminar density {density:.3f} p/m^2 (geom_scale={geom_scale}); "
              f"total occupants {total:g}")
    return G


if __name__ == "__main__":
    import sys
    G = build_graph(sys.argv[1] if len(sys.argv) > 1 else "evac_network_bng.gpkg")
