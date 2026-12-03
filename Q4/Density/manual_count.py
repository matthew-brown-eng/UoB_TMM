"""
manual_count.py - manual head counting on a perspective grid for one deck/ramp.

THE PROBLEM IT SOLVES
    In an oblique photo, a line that is perpendicular on the ground is not
    perpendicular in the image, so you can't draw it by eye. This tool fits
    the perspective (a homography) and draws the true across-deck lines.

    WHAT IT NEEDS (measure the distances in Google Earth, from one zero point
    and in the same direction along the deck):
      - 2+ points on the NEAR edge at known distances along (your markers)
      - 2+ points on the FAR edge at known distances along
      - the deck width
    Markers on one edge alone are NOT enough. Even if you also know the far
    edge's line, the across-lines could lean either way and still fit. Two
    known far-edge points settle it. Anything on the far edge you can find
    in Google Earth works: a post, a barrier joint, the end of a gantry. A
    feature known to run straight across the deck also works: its far end
    is at the same distance as its near end.
    More points than the minimum (2 + 2) gives a check on your clicks.

    NO GOOD FAR-EDGE POINTS? Leave FAR empty. Then you click a few points
    anywhere along the far edge, with no distances needed. The across-lines are
    drawn square to the near edge in the image instead of truly
    perpendicular. That's fine for density: a slanted cell has the same area as
    a square one. The remaining error is the slight shrinking of the far side,
    which this mode ignores: ~2-4% for a camera 200-400 m away, ~7% at 100 m.
    Use full-width strips (ACROSS = 1) to keep it at that level.

STEP 1 - calibrate
    python manual_count.py calibrate image.png deck1.json --near 0,12,24,36 --far 6,42 --width 18
      (equal near spacing: --spacing 12 instead of --near)
    Optional:  --step 3     grid lines every 3 m along (default: at near markers)
               --across 3   split the width into 3 strips (default 2)
    In the window:
      1. Click the near-edge markers, in the order of --near.        Enter.
      2. Click the far-edge points, in the order of --far.           Enter.
      3. Optional: click extra points anywhere on the far edge.      Enter.
    The grid is then drawn. Check it follows the deck edges and that the
    across-lines converge sensibly. Close the window to save.

STEP 2 - count
    python manual_count.py count image.png deck1.json
      Left-click   add head            Right-click  remove nearest head
      d            mark/unmark the cell under the mouse as FULLY COUNTED
      g            show/hide grid      s  save (also saves on close)
      Zoom with the toolbar magnifier; switch it off before clicking.
    Only cells marked 'd' are used for density, so you can sample a few cells
    instead of counting the whole deck. Re-running continues where you left off.

OUTPUT (on save)
    deck1_heads.csv    every head: pixel x,y, ground x,y (m), cell
    deck1_cells.csv    each counted cell: count, area, density
    The terminal prints the mean density, its spread, and an estimate for
    the whole gridded area.
"""
# =============================================================================
# SETTINGS - edit these and press Run (the play button) in VS Code.
# File names are relative to the folder this script is in.
# =============================================================================
MODE = "count"          # "calibrate" first, then change to "count"

IMAGE = "image.png"
CONFIG = "deck1.json"       # calibration file to save/load; use one per deck

# --- calibrate only (distances in metres, measured in Google Earth) ---
NEAR = [0, 15, 30]      # near-edge markers: distance along the deck from your zero
FAR = []                    # far-edge points at known distances along, if you have any.
                            # Leave empty [] if not: you then just click a few points
                            # anywhere along the far edge (see notes below).
WIDTH = 21                  # deck width, edge to edge
STEP = 3                    # grid line every STEP m along (None = only at NEAR markers)
ACROSS = 1                  # strips across the width (keep 1 if FAR is empty)
# =============================================================================
import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy.optimize import least_squares


# ------------------------------------------------------------------ geometry
def fit_homography(src, dst):
    """Normalised DLT, src (N,2) -> dst (N,2), N >= 4."""
    def norm(p):
        c = p.mean(0)
        s = np.sqrt(2) / max(np.mean(np.linalg.norm(p - c, axis=1)), 1e-9)
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
        return (np.c_[p, np.ones(len(p))] @ T.T)[:, :2], T
    s, Ts = norm(np.asarray(src, float))
    d, Td = norm(np.asarray(dst, float))
    A = []
    for (x, y), (u, v) in zip(s, d):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H @ Ts
    return H / H[2, 2]


def apply_h(H, pts):
    pts = np.atleast_2d(pts)
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def solve_ground_to_image(near_px, near_pos, far_px, far_pos, width, extra_far_px=()):
    """Homography ground(x along, y across) -> image.
    near edge: y = 0, points at along-distances near_pos
    far edge:  y = width, points at along-distances far_pos
    extra_far_px: optional far-edge points with unknown along-distance."""
    near_px, far_px = np.asarray(near_px, float), np.asarray(far_px, float)
    extra = np.asarray(extra_far_px, float).reshape(-1, 2)
    g = np.r_[np.c_[near_pos, np.zeros(len(near_pos))],
              np.c_[far_pos, np.full(len(far_pos), width)]]
    img = np.r_[near_px, far_px]
    H0 = fit_homography(g, img)

    def resid(h):
        H = np.append(h, 1).reshape(3, 3)
        r = (apply_h(H, g) - img).ravel()
        if len(extra):
            line = np.linalg.inv(H).T @ np.array([0, 1, -width])
            r = np.r_[r, (np.c_[extra, np.ones(len(extra))] @ line) / np.hypot(*line[:2])]
        return r

    sol = least_squares(resid, (H0 / H0[2, 2]).ravel()[:8], x_scale="jac")
    r = resid(sol.x)
    n = 2 * len(g)
    err = np.hypot(r[:n:2], r[1:n:2])
    return np.append(sol.x, 1).reshape(3, 3), err[:len(near_px)], err[len(near_px):], np.abs(r[n:])


def solve_near_only(near_px, near_pos, far_px, width, across_px=()):
    """No known far-edge points: use near-edge markers at known distances,
    plus 2+ clicks anywhere along the far edge.

    The lean of the across-lines can't be recovered from this, but it doesn't
    change cell areas (a parallelogram has the same area as the rectangle).
    So the across-lines are drawn square to the near edge in the image.
    Assumes the depth across the deck is small compared with the camera's
    distance, so no extra shrinking across the deck (exact for a distant,
    zoomed-in camera). Perspective ALONG the deck is still fitted from the markers.
    """
    near_px, far_px = np.asarray(near_px, float), np.asarray(far_px, float)
    near_pos = np.asarray(near_pos, float)
    # image direction of near edge, and normal d pointing to the far edge
    c = near_px.mean(0)
    t = np.linalg.svd(near_px - c)[2][0]
    d = np.array([-t[1], t[0]])
    across_px = np.asarray(across_px, float).reshape(-1, 2)
    if len(across_px) >= 2:                     # user-chosen across direction
        v = across_px[-1] - across_px[0]
        if abs(v @ d) > 0.2 * np.linalg.norm(v):   # not (nearly) parallel to the edge
            d = v / np.linalg.norm(v)
    if (far_px.mean(0) - c) @ d < 0:
        d = -d
    # initial guess: affine along the near edge, far edge at mean offset
    i0, i1 = np.argmin(near_pos), np.argmax(near_pos)
    h1 = (near_px[i1] - near_px[i0]) / (near_pos[i1] - near_pos[i0])
    h3 = near_px[i0] - h1 * near_pos[i0]
    s0 = np.mean((far_px - c) @ d) / width
    p0 = np.r_[h1, 0.0, s0, h3]

    def unpack(p):
        return np.array([[p[0], p[3] * d[0], p[4]],
                         [p[1], p[3] * d[1], p[5]],
                         [p[2], 0.0, 1.0]])

    g = np.c_[near_pos, np.zeros(len(near_pos))]

    def resid(p):
        H = unpack(p)
        r1 = (apply_h(H, g) - near_px).ravel()
        line = np.linalg.inv(H).T @ np.array([0, 1, -width])
        r2 = (np.c_[far_px, np.ones(len(far_px))] @ line) / np.hypot(*line[:2])
        return np.r_[r1, r2]

    sol = least_squares(resid, p0, x_scale="jac")
    r = resid(sol.x)
    n = 2 * len(g)
    return unpack(sol.x), np.hypot(r[:n:2], r[1:n:2]), np.abs(r[n:])


# --------------------------------------------------------------- calibrate
def collect_clicks(ax, fig, prompt, colour):
    pts, arts = [], []
    done = {"v": False}
    ax.set_title(prompt + "   [Enter = done, right-click = undo]")

    def on_click(ev):
        if ev.inaxes != ax or getattr(fig.canvas.toolbar, "mode", ""):
            return
        if ev.button == 1:
            pts.append((ev.xdata, ev.ydata))
            arts.append(ax.plot(ev.xdata, ev.ydata, "+", c=colour, ms=14, mew=2)[0])
            arts.append(ax.annotate(str(len(pts)), (ev.xdata, ev.ydata), color=colour,
                                    xytext=(5, 5), textcoords="offset points"))
        elif ev.button == 3 and pts:
            pts.pop()
            for _ in range(2):
                arts.pop().remove()
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key == "enter":
            done["v"] = True

    c1 = fig.canvas.mpl_connect("button_press_event", on_click)
    c2 = fig.canvas.mpl_connect("key_press_event", on_key)
    while not done["v"] and plt.fignum_exists(fig.number):
        plt.pause(0.1)
    fig.canvas.mpl_disconnect(c1)
    fig.canvas.mpl_disconnect(c2)
    return pts


def grid_lines(cfg):
    xs = np.array(cfg["grid_x"])
    ys = np.linspace(0, cfg["width"], cfg["across"] + 1)
    return xs, ys


def draw_grid(ax, H, cfg, colour="cyan"):
    xs, ys = grid_lines(cfg)
    arts = []
    for x in xs:
        p = apply_h(H, [[x, 0], [x, cfg["width"]]])
        arts += ax.plot(p[:, 0], p[:, 1], c=colour, lw=1)
    for y in ys:
        p = apply_h(H, [[xs[0], y], [xs[-1], y]])
        arts += ax.plot(p[:, 0], p[:, 1], c=colour, lw=1, ls="--" if 0 < y < cfg["width"] else "-")
    return arts


def parse_positions(text, spacing, n_clicked):
    if text:
        return [float(v) for v in text.split(",")]
    if spacing:
        return [i * spacing for i in range(n_clicked)]
    return None


def calibrate(a):
    img = plt.imread(a.image)
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(img)
    plt.ion()
    plt.show()

    near = collect_clicks(ax, fig, "1) Click NEAR-edge markers, in order of distance", "yellow")
    near_pos = parse_positions(a.near, a.spacing, len(near))
    if not near_pos or len(near) != len(near_pos) or len(near) < 2:
        raise SystemExit(f"Need >= 2 near markers with one distance each "
                         f"(clicked {len(near)}, distances {near_pos})")
    far_pos = [float(v) for v in a.far.split(",")] if a.far else []
    if far_pos:
        far = collect_clicks(ax, fig, "2) Click the FAR-edge points with known distances, "
                                      "in the order given", "magenta")
        if len(far) != len(far_pos) or len(far) < 2:
            raise SystemExit(f"Need >= 2 far points matching FAR (clicked {len(far)}, "
                             f"distances {far_pos})")
        extra = collect_clicks(ax, fig, "3) OPTIONAL: extra points anywhere on the far edge "
                                        "(improves the fit) - Enter to skip", "orange")
        H, nerr, ferr, xerr = solve_ground_to_image(near, near_pos, far, far_pos,
                                                    a.width, extra)
    else:
        extra = collect_clicks(ax, fig, "2) Click 2+ points anywhere along the FAR edge "
                                        "(spread out, more is better)", "orange")
        if len(extra) < 2:
            raise SystemExit("Need >= 2 points along the far edge")
        if len(near) < 3:
            print("Tip: 3+ near markers lets it measure perspective along the deck "
                  "properly; with 2 it relies on the far-edge line.")
        across = collect_clicks(ax, fig, "3) OPTIONAL: click 2 points along something that "
                                         "runs straight ACROSS the deck - Enter to skip", "cyan")
        far = []
        H, nerr, xerr = solve_near_only(near, near_pos, extra, a.width, across)
        ferr = np.array([])
        print("Near-edge-only mode: across-lines follow your step-3 line if given, "
              "otherwise they are drawn square to the near edge in the image. Cell AREAS are still right (a slanted "
              "cell has the same area); expect a few % area error for a distant camera.")
        if a.across > 1:
            print("Note: ACROSS > 1 is less accurate in this mode; full-width strips "
                  "(ACROSS = 1) average out the depth error across the deck.")
    lo, hi = min(near_pos + far_pos), max(near_pos + far_pos)
    if a.step:
        grid_x = list(np.arange(lo, hi + 1e-9, a.step))
        if grid_x[-1] < hi - 1e-6:
            grid_x.append(hi)
    else:
        grid_x = sorted(set(near_pos))

    cfg = {"image": os.path.basename(a.image), "H": H.tolist(), "width": a.width,
           "grid_x": [float(v) for v in grid_x], "across": a.across,
           "near_px": near, "near_pos": near_pos, "far_px": far, "far_pos": far_pos,
           "extra_far_px": extra}
    draw_grid(ax, H, cfg)
    allerr = np.r_[nerr, ferr, xerr]
    ax.set_title(f"Fit error: max {allerr.max():.1f}px. Check lines follow the deck, "
                 f"then close to save.")
    print(f"Near marker error (px): {np.round(nerr, 1)}")
    print(f"Far point error (px):   {np.round(ferr, 1)}")
    if len(xerr):
        print(f"Extra far-edge error:   {np.round(xerr, 1)}")
    if far_pos and len(near) + len(far) + len(extra) <= 4:
        print("Note: with only 4 points the fit is exact, so the errors are 0 and tell "
              "you nothing. Add points to get a real check.")
    elif allerr.max() > 5:
        print("Some points are > 5 px off: check for a wrong click or wrong distance.")
    fig.canvas.draw_idle()
    plt.ioff()
    plt.show()

    with open(a.config, "w") as f:
        json.dump(cfg, f, indent=1)
    print(f"Saved {a.config}")


# ------------------------------------------------------------------- count
def count(a):
    with open(a.config) as f:
        cfg = json.load(f)
    H = np.array(cfg["H"])
    Hinv = np.linalg.inv(H)
    xs, ys = grid_lines(cfg)
    stem = os.path.splitext(a.config)[0]
    heads_csv, cells_csv = stem + "_heads.csv", stem + "_cells.csv"

    def cell_of(px):
        g = apply_h(Hinv, px)
        gx, gy = g[:, 0], g[:, 1]
        i = np.searchsorted(xs, gx, side="right") - 1
        j = np.searchsorted(ys, gy, side="right") - 1
        ok = (i >= 0) & (i < len(xs) - 1) & (j >= 0) & (j < len(ys) - 1)
        return g, np.where(ok, i, -1), np.where(ok, j, -1)

    pts, done = [], set()
    if os.path.exists(heads_csv):
        with open(heads_csv) as f:
            pts = [[float(r["px_x"]), float(r["px_y"])] for r in csv.DictReader(f)]
    if os.path.exists(stem + "_done.json"):
        with open(stem + "_done.json") as f:
            done = {tuple(c) for c in json.load(f)}

    img = plt.imread(a.image)
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(img)
    grid_arts = draw_grid(ax, H, cfg)
    scat = ax.scatter([], [], s=14, facecolors="none", edgecolors="red", lw=1)
    shade = {}

    def cell_poly(i, j):
        return apply_h(H, [[xs[i], ys[j]], [xs[i + 1], ys[j]],
                           [xs[i + 1], ys[j + 1]], [xs[i], ys[j + 1]]])

    def redraw():
        scat.set_offsets(np.array(pts) if pts else np.empty((0, 2)))
        for c in list(shade):
            if c not in done:
                shade.pop(c).remove()
        for c in done:
            if c not in shade:
                shade[c] = ax.add_patch(plt.Polygon(cell_poly(*c), fc="lime",
                                                    alpha=0.15, ec="lime", lw=2))
        n_done = 0
        if pts:
            _, ii, jj = cell_of(np.array(pts))
            n_done = sum((i, j) in done for i, j in zip(ii, jj))
        ax.set_title(f"heads clicked {len(pts)} | cells done {len(done)} "
                     f"({n_done} heads in them)   d = toggle cell, s = save")
        fig.canvas.draw_idle()

    def save():
        arr = np.array(pts) if pts else np.empty((0, 2))
        g, ii, jj = cell_of(arr) if len(arr) else (arr, np.array([]), np.array([]))
        with open(heads_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["px_x", "px_y", "ground_x_m", "ground_y_m", "cell_i", "cell_j"])
            for p, q, i, j in zip(arr, g, ii, jj):
                w.writerow([round(p[0], 1), round(p[1], 1), round(q[0], 2),
                            round(q[1], 2), int(i), int(j)])
        with open(stem + "_done.json", "w") as f:
            json.dump(sorted(done), f)

        rows = []
        for (i, j) in sorted(done):
            n = int(np.sum((ii == i) & (jj == j)))
            area = (xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j])
            rows.append([i, j, xs[i], xs[i + 1], ys[j], ys[j + 1], n, area, n / area])
        with open(cells_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cell_i", "cell_j", "x0_m", "x1_m", "y0_m", "y1_m",
                        "heads", "area_m2", "density_per_m2"])
            w.writerows([[r[0], r[1]] + [round(v, 2) for v in r[2:6]] + [r[6],
                         round(r[7], 2), round(r[8], 3)] for r in rows])

        print(f"\nSaved {heads_csv}, {cells_csv}")
        if rows:
            d = np.array([r[8] for r in rows])
            tot_area = (xs[-1] - xs[0]) * cfg["width"]
            pooled = sum(r[6] for r in rows) / sum(r[7] for r in rows)
            print(f"  counted cells : {len(rows)}  ({sum(r[6] for r in rows)} heads, "
                  f"{sum(r[7] for r in rows):.1f} m^2)")
            print(f"  density       : pooled {pooled:.2f} /m^2 | per-cell mean "
                  f"{d.mean():.2f}, sd {d.std(ddof=1) if len(d) > 1 else 0:.2f}, "
                  f"range {d.min():.2f}-{d.max():.2f}")
            print(f"  whole grid    : {tot_area:.0f} m^2 -> est. {pooled * tot_area:.0f} people"
                  + (f" (range {d.min() * tot_area:.0f}-{d.max() * tot_area:.0f})"
                     if len(d) > 1 else ""))

    def on_click(ev):
        if ev.inaxes != ax or getattr(fig.canvas.toolbar, "mode", ""):
            return
        if ev.button == 1:
            pts.append([ev.xdata, ev.ydata])
        elif ev.button == 3 and pts:
            arr = np.array(pts)
            pts.pop(int(np.argmin(((arr - [ev.xdata, ev.ydata]) ** 2).sum(1))))
        redraw()

    def on_key(ev):
        if ev.key == "d" and ev.inaxes == ax:
            _, i, j = cell_of([[ev.xdata, ev.ydata]])
            if i[0] >= 0:
                c = (int(i[0]), int(j[0]))
                done.symmetric_difference_update({c})
                redraw()
        elif ev.key == "g":
            for art in grid_arts:
                art.set_visible(not art.get_visible())
            fig.canvas.draw_idle()
        elif ev.key == "s":
            save()

    # stop matplotlib's own shortcuts clashing with ours (s = save figure, g = grid)
    for k in ("keymap.save", "keymap.grid"):
        plt.rcParams[k] = [v for v in plt.rcParams[k] if v not in ("s", "g")]
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda ev: save())
    redraw()
    plt.show()


# -------------------------------------------------------------------- main
def run_from_settings():
    here = os.path.dirname(os.path.abspath(__file__))
    a = argparse.Namespace(
        image=os.path.join(here, IMAGE), config=os.path.join(here, CONFIG),
        near=",".join(str(v) for v in NEAR), spacing=None,
        far=",".join(str(v) for v in FAR), width=float(WIDTH),
        step=STEP, across=int(ACROSS))
    if MODE == "calibrate":
        calibrate(a)
    elif MODE == "count":
        count(a)
    else:
        raise SystemExit('MODE must be "calibrate" or "count"')


if __name__ == "__main__":
    if len(sys.argv) == 1:          # pressed Run with no arguments: use SETTINGS
        run_from_settings()
        raise SystemExit
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("image"); c.add_argument("config")
    c.add_argument("--near", help="near-edge marker distances along, m, e.g. 0,12,24,36")
    c.add_argument("--spacing", type=float, help="OR equal near-marker spacing, m")
    c.add_argument("--far", help="far-edge point distances along, m (omit if none)")
    c.add_argument("--width", type=float, required=True, help="deck width, m")
    c.add_argument("--step", type=float, help="grid spacing along, m (default: at near markers)")
    c.add_argument("--across", type=int, default=2, help="strips across the width")
    k = sub.add_parser("count")
    k.add_argument("image"); k.add_argument("config")
    a = ap.parse_args()
    calibrate(a) if a.cmd == "calibrate" else count(a)