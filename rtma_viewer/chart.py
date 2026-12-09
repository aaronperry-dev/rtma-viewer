"""The surface chart: WPC's hand-drawn fronts, troughs and pressure centres over isobars and METAR station plots.

One chart per WPC analysis time (every 3 hours, the newest and 18 hours back), everything on a chart valid at that same hour:

* fronts, troughs, H / L: WPC high-resolution coded surface bulletin (fronts.py);
* isobars every 4 mb: mean-sea-level pressure of the RAP analysis (32 km North American grid, s3://noaa-rap-pds);
* station plots: raw METARs from NOAA's hourly cycle files (metar.py).

Station model (as on the usual US charts): temperature and dew point (°F) upper and lower left, visibility (miles) and present
weather between them; altimeter setting upper right (inHg, last three digits: 984 = 29.84), ceiling below it (hundreds of feet);
wind barb (knots) and gust; the circle shows sky cover, filled with the flight-category colour.
"""
from __future__ import annotations

import csv
import logging
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from cartopy.feature import ShapelyFeature
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon, Wedge
from matplotlib.transforms import ScaledTranslation
from PIL import Image
from shapely.geometry import box

from . import boundaries, fronts, grib, metar, render, symbols
from .s3 import find_entry, parse_idx

log = logging.getLogger(__name__)

LABEL = "Surface Chart"
LONG_NAME = "WPC surface analysis with station observations"
BLURB = ("WPC's hand-drawn fronts, troughs, highs and lows, isobars from the RAP analysis and METAR observations, all valid at "
         "the same hour. One chart for each 3-hourly analysis; the newest appears about 1.5-2 hours after its time.")
KEY_NOTE = ("Station: temperature and dew point (°F) top and bottom left, visibility (mi) and weather between them. Altimeter "
            "setting top right (inHg, last three digits: 984 = 29.84), ceiling below it (hundreds of feet). Barbs: half 5 kt, "
            "full 10 kt, flag 50 kt; a double circle is calm. The circle shows sky cover; its color is the flight category. "
            "Isobars every 4 mb. Brown dashes are troughs.")
GROUP = "Analysis time (UTC)"
# Charts kept: the newest analysis and 18 hours back.  Not a full day: NOAA overwrites each METAR cycle file 24 h later, so
# the observations of a 21 h old chart would often be gone already.
COUNT = 7

# ---------------------------------------------------------------- frame: Great Lakes to Newfoundland, James Bay to Virginia
PROJ = ccrs.LambertConformal(central_longitude=-75.0, central_latitude=45.0, standard_parallels=(33.0, 60.0))
PC = ccrs.PlateCarree()
_CX, _CY, _HALF_W = 60e3, 0.0, 1290e3
EXTENT = (_CX - _HALF_W, _CX + _HALF_W, _CY - _HALF_W * render.MAP_H / render.MAP_W, _CY + _HALF_W * render.MAP_H / render.MAP_W)
M_PER_IN = (EXTENT[1] - EXTENT[0]) / render.MAP_W

STATIONS_CSV = Path(__file__).parent / "data" / "chart_stations.csv"
SEP_IN = (0.80, 0.50)                      # minimum east-west / north-south room between station plots, inches on the page
EDGE_IN = (0.42, 0.30)

FONT, ID_FONT = 8.6, 7.4
RADIUS = 0.058                             # sky-cover circle, inches
STAFF = 0.36
CATEGORY_COLORS = {"VFR": "#009933", "MVFR": "#0033dd", "IFR": "#e00000", "LIFR": "#d000d0"}
NO_CATEGORY = "#555555"
OKTAS = {"CLR": 0, "FEW": 2, "SCT": 4, "BKN": 6, "OVC": 8}
INK, GRAY = "#000000", "#505050"
ISOBAR_COLOR, BORDER_COLOR, LAKE_COLOR = "#6b6b6b", "#8d8d8d", "#6c6cb4"
ISOBAR_STEP = 4
_HALO = [pe.withStroke(linewidth=1.6, foreground="white")]


# ------------------------------------------------------------------------------------------------------------ inputs
def stations() -> list[tuple[str, float, float]]:
    """(icao, lat, lon) in priority order: where two plots would collide, the one listed first is drawn."""
    with open(STATIONS_CSV, newline="") as f:
        return [(r["icao"], float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)]


def fetch_text(url: str, timeout: float = 45.0) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rtma-viewer (github pages)"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception as exc:
        log.warning("%s: %s", url, exc)
        return None


def observations(valid: datetime, fetch: Callable[[str], bytes | None]) -> dict[str, metar.Ob]:
    data = fetch(metar.CYCLE_URL.format(hour=valid.hour))
    if not data:
        return {}
    return metar.parse_cycle(data.decode("latin1"), valid, [s[0] for s in stations()])


RAP_BUCKET = "noaa-rap-pds"


def rap_key(valid: datetime) -> str:
    return f"rap.{valid:%Y%m%d}/rap.t{valid:%H}z.awip32f00.grib2"


def pressure_analysis(client, valid: datetime):
    """(lat, lon, mslp mb) of the RAP analysis at ``valid``, or None.  Only the one GRIB message is downloaded."""
    key = rap_key(valid)
    try:
        idx = client.get_object(Bucket=RAP_BUCKET, Key=key + ".idx")["Body"].read().decode()
        e = find_entry(parse_idx(idx), "MSLMA", "mean sea level")
        if e is None:
            log.warning("RAP %s: no MSLMA field", key)
            return None
        msg = client.get_object(Bucket=RAP_BUCKET, Key=key, Range=f"bytes={e.start}-{'' if e.end is None else e.end}")["Body"].read()
        vals, geo = grib.decode(msg, want_geometry=True)
    except Exception as exc:
        log.warning("RAP pressure for %s unavailable: %s", f"{valid:%Y-%m-%d %HZ}", exc)
        return None
    return geo[0], geo[1], vals / 100.0


_BASE = None


def base_layers():
    """States / provinces, coast and lakes of the chart area, projected once."""
    global _BASE
    if _BASE is None:
        clip = box(-105.0, 30.0, -40.0, 62.0)

        def recs(category, name):
            return list(shpreader.Reader(boundaries.natural_earth_path(category, name)).records())

        lakes = boundaries._clip(recs("physical", "lakes"), clip, keep=lambda r: r.geometry is not None and r.geometry.area > 0.08)
        _BASE = tuple(boundaries._project(g, PROJ) for g in (
            boundaries._clip(recs("cultural", "admin_1_states_provinces_lakes"), clip,
                             keep=lambda r: r.attributes.get("adm0_a3") in ("USA", "CAN")),
            boundaries._clip(recs("physical", "coastline"), clip), lakes))
    return _BASE


# ------------------------------------------------------------------------------------------------------------ drawing
def north_east(lat: float, lon: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors of true north and east on the page at a point (they tilt away from the central meridian)."""
    p = PROJ.transform_points(PC, np.array([lon, lon]), np.array([lat, lat + 0.2]))[:, :2]
    n = (p[1] - p[0]) / np.hypot(*(p[1] - p[0]))
    return n, np.array([n[1], -n[0]])


def barb_segments(speed_kt: float, u: np.ndarray):
    """(line segments, flag triangles) in inches about the station for a staff pointing along ``u`` (where the wind is from).
    Barbs sit clockwise of the staff (toward low pressure in the Northern Hemisphere)."""
    side = np.array([u[1], -u[0]])
    barb = 0.88 * side + 0.45 * u
    barb /= np.hypot(*barb)
    lines, flags = [np.array([u * RADIUS, u * STAFF])], []
    n = int(5 * round(speed_kt / 5.0))
    flags_n, n = divmod(n, 50)
    full, n = divmod(n, 10)
    half = n // 5
    pos, step, length = STAFF, 0.048, 0.125
    for _ in range(flags_n):
        flags.append(np.array([u * pos, u * (pos - step) + side * length, u * (pos - step)]))
        pos -= step * 1.25
    for _ in range(full):
        lines.append(np.array([u * pos, u * pos + barb * length]))
        pos -= step
    if half:
        if not full and not flags_n:                    # a lone half barb stands back from the tip
            pos -= step
        lines.append(np.array([u * pos, u * pos + barb * length / 2]))
    return lines, flags


def weather_symbols(groups) -> str:
    """Compact station-plot glyphs for METAR present weather (light / moderate / heavy = 2 / 3 / 4 for rain, snow, drizzle)."""
    precip, obscure, shown = "", "", set()
    for g in groups:
        if g.startswith("VC") or g.lstrip("+-")[:2] in ("DR", "BL"):       # nearby, drifting or blowing: not falling here
            continue
        n = 2 if g.startswith("-") else 4 if g.startswith("+") else 3
        code = g.lstrip("+-")
        s = ""
        if code.startswith("TS"):
            s, code = "☈", code[2:]
        elif code.startswith("FZ") and ("RA" in code or "DZ" in code):
            s, n = "∾", 1
        elif code.startswith("SH"):
            s, n, code = "▽", 1, code[2:]
        for glyph, kinds, times in (("•", ("RA",), min(n, 3)), (",", ("DZ",), n), ("∗", ("SN", "SG"), n),
                                    ("△", ("PL", "GR", "GS"), 1)):
            if glyph not in shown and any(k in code for k in kinds):          # each kind of precipitation once
                s += glyph * times
                shown.add(glyph)
        if "UP" in code:
            s += "?"
        if s:
            precip += s
        elif "FG" in code:
            obscure = "≡"
        elif "BR" in code:
            obscure = obscure or "="
        elif "HZ" in code or "FU" in code:
            obscure = obscure or "∞"
    return precip[:5] or obscure


def draw_sky(add, transform, center, cover: str | None, colour: str, calm: bool = False, r: float = RADIUS, z: float = 7.4):
    """The station circle.  ``add(patch)`` places it; ``center`` and ``r`` are inches in ``transform``."""
    cx, cy = center
    kw = dict(transform=transform, clip_on=False)
    add(Circle((cx, cy), r, facecolor="white", edgecolor="none", zorder=z, **kw))
    if cover is not None and cover != "VV":
        n = OKTAS[cover]
        if n >= 8:
            add(Circle((cx, cy), r, facecolor=colour, edgecolor="none", zorder=z + 0.01, **kw))
        elif n:
            add(Wedge((cx, cy), r, 90 - 45 * n, 90, facecolor=colour, edgecolor="none", zorder=z + 0.01, **kw))
    add(Circle((cx, cy), r, facecolor="none", edgecolor=INK, linewidth=0.9, zorder=z + 0.02, **kw))
    if calm:
        add(Circle((cx, cy), r * 1.62, facecolor="none", edgecolor=INK, linewidth=0.9, zorder=z + 0.02, **kw))


def draw_station(ax, ob: metar.Ob, x: float, y: float, lat: float, lon: float):
    fig = ax.figure
    tr = fig.dpi_scale_trans + ScaledTranslation(x, y, ax.transData)          # inches about the station

    def text(dx, dy, s, ha, size=FONT, colour=INK, **kw):
        return ax.text(dx, dy, s, transform=tr, ha=ha, va="center", fontsize=size, color=colour, zorder=7.6, path_effects=_HALO,
                       clip_on=False, **kw)

    calm = ob.wind_kt == 0
    if ob.wind_dir is not None and ob.wind_kt:
        north, east = north_east(lat, lon)
        a = np.radians(ob.wind_dir)
        u = np.cos(a) * north + np.sin(a) * east
        lines, flags = barb_segments(ob.wind_kt, u)
        ax.add_collection(LineCollection(lines, transform=tr, colors=INK, linewidths=0.95, zorder=7.2, clip_on=False), autolim=False)
        for f in flags:
            ax.add_patch(Polygon(f, transform=tr, facecolor=INK, edgecolor=INK, linewidth=0.5, zorder=7.2, clip_on=False))
        if ob.gust_kt:
            reach = STAFF + 0.045
            if u[0] < 0 and abs(u[1]) < 0.45:          # a westerly staff runs along the visibility: label beyond that text
                reach = max(reach, 0.27 + 0.05 * len(weather_symbols(ob.weather)) + 0.04)
            tip = u * reach
            angle = np.degrees(np.arctan2(u[1], u[0]))
            flip = angle > 90 or angle < -90
            text(tip[0], tip[1], f"G{ob.gust_kt:.0f}", "right" if flip else "left", size=ID_FONT,
                 rotation=angle + 180 if flip else angle, rotation_mode="anchor")
    category = ob.flight_category
    draw_sky(ax.add_patch, tr, (0.0, 0.0), ob.cover, CATEGORY_COLORS.get(category, NO_CATEGORY), calm)
    if ob.cover is None:
        text(0, 0, "M", "center", size=5.6)
    elif ob.cover == "VV":
        text(0, 0, "×", "center", size=8.5, colour=CATEGORY_COLORS.get(category, INK), fontweight="bold")

    left, dy = RADIUS + (0.045 if calm else 0.012), 0.112
    f = lambda c: f"{c * 9 / 5 + 32:.0f}"
    if ob.temp_c is not None:
        text(-left, dy, f(ob.temp_c), "right")
    if ob.dewpoint_c is not None:
        text(-left, -dy, f(ob.dewpoint_c), "right")
    wx = weather_symbols(ob.weather)
    wx_width = 0.0
    if wx:
        drawn = text(-left - 0.005, 0, wx, "right", size=FONT, colour="#d40000")
        wx_width = drawn.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi + 0.025
    if ob.visibility_mi is not None:
        text(-left - 0.015 - wx_width, 0, visibility_text(ob), "right", colour=GRAY)
    if ob.altimeter_inhg is not None:
        text(left, dy, f"{round(ob.altimeter_inhg * 100) % 1000:03d}", "left")
    if ob.ceiling_ft is not None:
        text(left + 0.04, 0, f"{ob.ceiling_ft // 100}", "left")
    text(left, -dy, ob.icao, "left", size=ID_FONT, colour=GRAY)


def visibility_text(ob: metar.Ob) -> str:
    v = ob.visibility_mi
    if v >= 10:
        return "10+" if v == 10 else f"{v:.0f}"
    whole, frac = int(v), v - int(v)
    if frac < 0.01:
        s = f"{whole}"
    else:
        num = round(frac * 16)
        den = 16
        while num % 2 == 0 and den > 1:
            num, den = num // 2, den // 2
        s = f"{whole} {num}/{den}" if whole else f"{num}/{den}"
    return ("<" if ob.visibility_below else "") + s


def select(obs: dict[str, metar.Ob], extent=EXTENT, centers=()) -> list[tuple[str, float, float, float, float]]:
    """(icao, lat, lon, x, y) of the reporting stations that get a plot: priority order, skipping any that would collide with
    one already chosen or sit on top of an H / L letter or its pressure."""
    x0, x1, y0, y1 = extent
    sx, sy = SEP_IN[0] * M_PER_IN, SEP_IN[1] * M_PER_IN
    ex, ey = EDGE_IN[0] * M_PER_IN, EDGE_IN[1] * M_PER_IN
    chosen = []
    marks = [PROJ.transform_point(c.lon, c.lat, PC) for c in centers]
    for icao, lat, lon in stations():
        ob = obs.get(icao)
        if ob is None or (ob.temp_c is None and ob.wind_kt is None):
            continue
        x, y = PROJ.transform_point(lon, lat, PC)
        if not (x0 + ex < x < x1 - ex and y0 + ey < y < y1 - ey):
            continue
        if any(((x - c[3]) / sx) ** 2 + ((y - c[4]) / sy) ** 2 < 1.0 for c in chosen):
            continue
        if any(abs(x - mx) < 0.33 * M_PER_IN and -0.60 * M_PER_IN < y - my < 0.36 * M_PER_IN for mx, my in marks):
            continue
        chosen.append((icao, lat, lon, x, y))
    return chosen


def draw_isobars(ax, pressure):
    lat, lon, mslp = pressure
    xy = PROJ.transform_points(PC, lon, lat)
    sm = render.smooth(mslp, 1.2)
    x, y = xy[..., 0], xy[..., 1]
    pad = 20e3                                                  # under one 32 km cell: lines end just outside the frame
    inside = (x > EXTENT[0] - pad) & (x < EXTENT[1] + pad) & (y > EXTENT[2] - pad) & (y < EXTENT[3] + pad)
    if not inside.any():
        return
    rows, cols = np.nonzero(inside)
    win = (slice(max(rows.min() - 1, 0), rows.max() + 2), slice(max(cols.min() - 1, 0), cols.max() + 2))
    x, y, sm, inside = x[win], y[win], sm[win], inside[win]
    levels = np.arange(np.floor(np.nanmin(sm[inside]) / ISOBAR_STEP) * ISOBAR_STEP, np.nanmax(sm[inside]) + ISOBAR_STEP, ISOBAR_STEP)
    grown = inside.copy()                                       # one ring beyond the frame, so lines reach it
    for ax_, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
        grown |= np.roll(inside, step, axis=ax_)
    cs = ax.contour(x, y, np.where(grown, sm, np.nan), levels=levels, colors=ISOBAR_COLOR, linewidths=0.85, zorder=4)
    try:
        for t in ax.clabel(cs, fmt="%d", fontsize=8, inline=True, inline_spacing=5):
            t.set_path_effects(_HALO)
    except Exception as exc:
        log.debug("isobar labels skipped: %s", exc)


def _footer(fig):
    """Key to the circles (flight category, sky cover) and the credit, where the other maps have their colour bar."""
    tr = fig.dpi_scale_trans
    H = render.FOOTER_H

    def txt(x, y, s, **kw):
        fig.text(x, y, s, transform=tr, va="center", fontsize=kw.pop("size", 9.5), zorder=kw.pop("zorder", 8), **kw)

    y1, y2 = H - 0.24, H - 0.55
    txt(render.MARGIN, y1, "Flight category", fontweight="bold")
    x = 1.62
    for name, colour in CATEGORY_COLORS.items():
        draw_sky(fig.add_artist, tr, (x, y1), "OVC", colour, r=0.07)
        txt(x + 0.12, y1, name)
        x += 0.78
    txt(render.MARGIN, y2, "Sky cover", fontweight="bold")
    x = 1.62
    for cover, name in (("CLR", "clear"), ("FEW", "few"), ("SCT", "scattered"), ("BKN", "broken"), ("OVC", "overcast")):
        draw_sky(fig.add_artist, tr, (x, y2), cover, "#333333", r=0.07)
        txt(x + 0.12, y2, name)
        x += 0.52 + 0.062 * len(name)
    draw_sky(fig.add_artist, tr, (x, y2), None, INK, r=0.07)
    txt(x, y2, "M", ha="center", size=5.8)
    txt(x + 0.12, y2, "missing")
    render._bold_regular(fig, 1 - render.MARGIN / render.FIG_W, y1 / render.FIG_H - 0.006, render.BRANDING[0], render.BRANDING[1], 10.5, right=True)
    txt(render.FIG_W - render.MARGIN, y2, "°F · miles · knots · altimeter inHg · ceiling 100s ft", ha="right", color=GRAY)


def render_chart(analysis: fronts.Analysis, obs: dict[str, metar.Ob], pressure, out: Path, dpi: int, colors: int = 256) -> tuple[int, int]:
    """Draw one chart; (PNG bytes, number of stations plotted)."""
    valid = analysis.valid
    fig = plt.figure(figsize=(render.FIG_W, render.FIG_H), dpi=dpi, facecolor="white")
    ax = fig.add_axes([render.MARGIN / render.FIG_W, render.FOOTER_H / render.FIG_H, render.MAP_W / render.FIG_W,
                       render.MAP_H / render.FIG_H], projection=PROJ)
    ax.set_extent(list(EXTENT), crs=PROJ)
    ax.spines["geo"].set_linewidth(1.0)
    states, coast, lakes = base_layers()
    for geoms, colour, width, z in ((states, BORDER_COLOR, 0.7, 2), (coast, BORDER_COLOR, 0.8, 2.1), (lakes, LAKE_COLOR, 0.8, 2.2)):
        if geoms:
            ax.add_feature(ShapelyFeature(geoms, PROJ, facecolor="none", edgecolor=colour), linewidth=width, zorder=z)
    if pressure is not None:
        draw_isobars(ax, pressure)
    to_xy = lambda lon, lat: PROJ.transform_points(PC, np.asarray(lon, float), np.asarray(lat, float))
    symbols.draw_analysis(ax, analysis, to_xy, EXTENT, scale=1.35, two_tone=True, center_size=40, trough_width=3.0)
    chosen = select(obs, centers=analysis.centers)
    for icao, lat, lon, x, y in chosen:
        draw_station(ax, obs[icao], x, y, lat, lon)
    ax.set_extent(list(EXTENT), crs=PROJ)

    missing = [n for n, bad in (("observations", not chosen), ("isobars", pressure is None)) if bad]
    line1, line2 = 1 - 0.33 / render.FIG_H, 1 - 0.62 / render.FIG_H
    left, right = render.MARGIN / render.FIG_W, 1 - render.MARGIN / render.FIG_W
    render._bold_regular(fig, left, line1, "WPC Surface Analysis and Observations", "", render.HEADER_SIZE)
    render._bold_regular(fig, right, line1, "Valid", f": {render._z(valid)} {valid.year}", render.HEADER_SIZE, right=True)
    render._bold_regular(fig, left, line2, "Fronts (WPC) · Isobars (RAP, mb) · METAR stations", "", render.HEADER_SIZE)
    if missing:
        render._bold_regular(fig, right, line2, "", f"({' and '.join(missing)} unavailable)", render.HEADER_SIZE, right=True)
    _footer(fig)

    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    hexes = list(CATEGORY_COLORS.values()) + list(symbols.COLORS.values()) + ["#ffffff", "#000000", BORDER_COLOR, ISOBAR_COLOR]
    exact = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes], np.uint8)
    size = render.save_png(rgb, out, colors, exact, dpi)
    small = Image.fromarray(rgb).reduce(max(1, round(rgb.shape[1] / render.THUMB_W)))
    render.save_png(np.asarray(small), render.thumb_path(out), colors, exact, dpi)
    return size, len(chosen)


def variable_entries(analyses) -> list[dict]:
    """The page's menu: one entry per chart, newest first, keyed by hours before the newest ("t0", "t3" ...)."""
    return [{"key": key_for(analyses[0], a), "label": f"{a.valid:%H}Z {a.valid:%a %b} {a.valid.day}", "long_name": "How to read the chart",
             "unit": "", "group": GROUP, "note": KEY_NOTE, "circular": False, "diverging": False, "categories": [], "digits": 0,
             "lines": []} for a in analyses]


def key_for(newest: fronts.Analysis, a: fronts.Analysis) -> str:
    return f"t{int((newest.valid - a.valid).total_seconds() // 3600)}"


def analysis_times(archive: fronts.Archive, newest: datetime) -> list[fronts.Analysis]:
    """Saved WPC analyses at ``newest``, 3 h before it, ... newest first."""
    out = []
    for k in range(COUNT):
        t = newest - timedelta(hours=3 * k)
        an = archive.nearest(t, max_gap=timedelta(0))
        if an is not None:
            out.append(an)
    return out
