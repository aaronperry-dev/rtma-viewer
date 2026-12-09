"""Draw a surface analysis (fronts, troughs, highs, lows) on a map axes with the standard NWS / WPC symbols.

* cold front: blue line with triangles; warm front: red line with semicircles; stationary: alternating blue triangles and red
  semicircles on opposite sides; occluded: purple line with alternating triangles and semicircles on the same side; trough:
  dashed brown line (WPC's "TROF" also covers outflow boundaries, squall lines and dry lines).
* The side comes from the bulletin itself: WPC lists each front's points in the order that puts its symbols on the LEFT of the
  direction of travel along the list (the side the front is moving toward).  For a stationary front the blue triangles are on
  the left (the warm side) and the red semicircles on the right.
* The lines pass through the bulletin's points as a smooth Catmull-Rom curve: nothing is moved, only joined.
"""
from __future__ import annotations

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.collections import PolyCollection

from .fronts import Analysis, Front

COLORS = {"cold": "#1f4fe0", "warm": "#e01f1f", "occluded": "#8a2be2", "stationary": "#1f4fe0", "trough": "#9a5b1f"}
WARM_RED = "#e01f1f"
H_COLOR, L_COLOR = "#1f3fd6", "#d11f1f"

BASE_M = 24e3             # symbol width along the line
HEIGHT_M = 15e3           # triangle height / semicircle radius is BASE / 2
SPACING_M = 64e3          # start-to-start distance of symbols
DENSE_STEP_M = 3e3
LINE_W = 2.3


def catmull_rom(xy: np.ndarray, step: float = DENSE_STEP_M) -> np.ndarray:
    """Smooth curve through ``xy`` (n x 2, metres), sampled about every ``step`` metres."""
    xy = np.asarray(xy, float)
    if len(xy) < 3:
        n = max(2, int(np.hypot(*(xy[-1] - xy[0])) / step) + 1)
        return np.column_stack([np.linspace(xy[0, 0], xy[-1, 0], n), np.linspace(xy[0, 1], xy[-1, 1], n)])
    p = np.vstack([2 * xy[0] - xy[1], xy, 2 * xy[-1] - xy[-2]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        n = max(2, int(np.hypot(*(p2 - p1)) / step))
        u = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    out.append(xy[-1:])
    return np.vstack(out)


def _frame(dense: np.ndarray):
    """Cumulative distance, unit tangents and left-hand unit normals along a dense polyline."""
    d = np.diff(dense, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.gradient(dense, axis=0)
    t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-9)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    return s, t, n


def _triangle(p, t, n, side, height=HEIGHT_M):
    a, b = p[0], p[1]
    return np.array([a, b, (a + b) / 2 + side * n * height])


def _semicircle(p, t, n, side):
    a, b = p[0], p[1]
    mid, r = (a + b) / 2, np.hypot(*(b - a)) / 2
    ang = np.linspace(0, np.pi, 14)
    arc = mid + r * np.cos(ang)[:, None] * (t) + side * r * np.sin(ang)[:, None] * n
    return arc                                                        # from b round to a; the polygon closes along the base


def _along(dense, s, dist):
    return np.array([np.interp(dist, s, dense[:, 0]), np.interp(dist, s, dense[:, 1])])


def front_symbols(front: Front, to_xy, scale: float = 1.0):
    """(dense line xy, [(polygon, colour), ...]) of one front in map coordinates."""
    ll = np.array(front.points)
    xy = np.asarray(to_xy(ll[:, 1], ll[:, 0]), float)[:, :2]
    dense = catmull_rom(xy)
    polys: list = []
    if front.kind == "trough" or len(dense) < 3:
        return dense, polys
    s, t, n = _frame(dense)                                           # n points to the left; side +1 = left, -1 = right
    base, spacing = BASE_M * scale, SPACING_M * scale
    tri = lambda p, tt, nn, side: _triangle(p, tt, nn, side, HEIGHT_M * scale)
    k, dist = 0, spacing / 2
    while dist + base < s[-1]:
        p = np.array([_along(dense, s, dist), _along(dense, s, dist + base)])
        i = int(np.searchsorted(s, dist + base / 2))
        i = min(i, len(s) - 1)
        tt, nn = t[i], n[i]
        if front.kind == "cold":
            polys.append((tri(p, tt, nn, 1), COLORS["cold"]))
        elif front.kind == "warm":
            polys.append((_semicircle(p, tt, nn, 1), COLORS["warm"]))
        elif front.kind == "occluded":
            shape = tri if k % 2 == 0 else _semicircle
            polys.append((shape(p, tt, nn, 1), COLORS["occluded"]))
        elif front.kind == "stationary":
            if k % 2 == 0:
                polys.append((tri(p, tt, nn, 1), COLORS["cold"]))
            else:
                polys.append((_semicircle(p, tt, nn, -1), COLORS["warm"]))
        k += 1
        dist += spacing
    return dense, polys


def _near(xy: np.ndarray, extent, pad: float) -> bool:
    x0, x1, y0, y1 = extent
    return bool((xy[:, 0] > x0 - pad).any() and (xy[:, 0] < x1 + pad).any() and (xy[:, 1] > y0 - pad).any()
                and (xy[:, 1] < y1 + pad).any() and
                ((xy[:, 0] > x0 - pad) & (xy[:, 0] < x1 + pad) & (xy[:, 1] > y0 - pad) & (xy[:, 1] < y1 + pad)).any())


def draw_analysis(ax, analysis: Analysis, to_xy, extent, label: str = "", zorder: float = 6.0, scale: float = 1.0,
                  two_tone: bool = False, center_size: float = 26, trough_width: float = 2.0):
    """Draw fronts, troughs and pressure centres of ``analysis`` that fall in ``extent`` = (x0, x1, y0, y1) map metres."""
    halo = [pe.withStroke(linewidth=LINE_W + 1.3, foreground="white")]
    for front in analysis.fronts:
        ll = np.array(front.points)
        xy = np.asarray(to_xy(ll[:, 1], ll[:, 0]), float)[:, :2]
        if not _near(xy, extent, 150e3):
            continue
        dense, polys = front_symbols(front, to_xy, scale)
        if front.kind == "trough":
            ax.plot(dense[:, 0], dense[:, 1], color="white", lw=trough_width + 1.4, zorder=zorder, alpha=0.9, solid_capstyle="butt",
                    ls=(0, (5, 3)) if two_tone else "-")
            ax.plot(dense[:, 0], dense[:, 1], color=COLORS["trough"], lw=trough_width, ls=(0, (5, 3)), zorder=zorder + 0.05,
                    dash_capstyle="butt")
            continue
        ax.plot(dense[:, 0], dense[:, 1], color=COLORS[front.kind if front.kind != "stationary" else "cold"], lw=LINE_W,
                zorder=zorder, path_effects=halo, solid_capstyle="butt")
        if two_tone and front.kind == "stationary" and len(dense) > 2:       # red under the semicircle stretches of the line
            s = _frame(dense)[0]
            step = SPACING_M * scale
            for a in np.arange(step, s[-1], 2 * step):
                m = (s >= a) & (s <= a + step)
                if m.sum() > 1:
                    ax.plot(dense[m, 0], dense[m, 1], color=COLORS["warm"], lw=LINE_W, zorder=zorder + 0.05, solid_capstyle="butt")
        if polys:
            ax.add_collection(PolyCollection([p for p, _ in polys], facecolors=[c for _, c in polys], edgecolors="white",
                                             linewidths=0.6, zorder=zorder + 0.1))
    x0, x1, y0, y1 = extent
    keep = 30e3 * center_size / 26
    below = keep if center_size <= 26 else keep * 2.3          # large letters: leave room for the pressure underneath
    for c in analysis.centers:
        px, py = np.asarray(to_xy(np.array([c.lon]), np.array([c.lat])), float)[0, :2]
        if not (x0 + keep < px < x1 - keep and y0 + below < py < y1 - keep):
            continue
        colour = H_COLOR if c.kind == "H" else L_COLOR
        ax.annotate(c.kind, (px, py), ha="center", va="center", fontsize=center_size, fontweight="bold", color=colour, zorder=zorder + 0.3,
                    path_effects=[pe.withStroke(linewidth=2.0, foreground="white")], annotation_clip=False)
        ax.annotate(f"{c.pressure:.0f}", (px, py), xytext=(0, -19 * center_size / 26), textcoords="offset points", ha="center", va="center", fontsize=10,
                    fontweight="bold", color=colour, zorder=zorder + 0.3,
                    path_effects=[pe.withStroke(linewidth=1.7, foreground="white")], annotation_clip=False)
    if label:
        ax.text(0.008, 0.012, label, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom",
                zorder=zorder + 0.5, path_effects=[pe.withStroke(linewidth=1.9, foreground="white")])
