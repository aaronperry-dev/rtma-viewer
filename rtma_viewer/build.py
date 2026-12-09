"""Build the static site: fetch -> render -> data.json + index.html.

    python -m rtma_viewer.build --out public --cache .cache/fields
    python -m rtma_viewer.build --demo            # offline, synthetic data
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import boundaries, chart, fronts, qpe, render, symbols
from .config import FT_PER_M, INTERVALS, PANEL_VARIABLES, PRODUCTS, SOURCE_VARIABLES, VARIABLES, hours_needed, panel_hours
from .fields import FieldStore
from . import kinematics as kin
from .kinematics import Geometry

log = logging.getLogger("rtma_viewer")
SITE_DIR = Path(__file__).resolve().parent.parent / "site"
iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
MIN_SERIES_FRACTION = 0.75       # a 24-hour summary needs at least this share of its hourly analyses (19 of 25)


def series_inputs(fields: dict, var, valid: datetime):
    """Stacks (hours + 1, ny, nx) of each input over the ``var.series`` hours up to ``valid`` (index 0 = valid time), with NaN
    planes for hours that are missing.  None if there is too little to work with.

    Ordinary summaries (24-hour temperature ...) blank an hour for *all* inputs when any input lacks it, and need 75 % of the
    hours.  ``partial_series`` products (precipitation totals) use whatever exists: each input's missing hours are blanked on their
    own, and one usable accumulation hour is enough (``available_hours`` counts them, and the map says how many there were)."""
    n = var.series + 1
    cols = [[fields.get((valid - timedelta(hours=i), k)) for i in range(n)] for k in var.requires]
    if var.partial_series:
        if available_hours(fields, var, valid) == 0:
            return None
        blank = np.full(next(p for c in cols for p in c if p is not None).shape, np.nan, np.float32)
        return [np.stack([p if p is not None else blank for p in c]) for c in cols]
    ok = [all(c[i] is not None for c in cols) for i in range(n)]
    if sum(ok) < MIN_SERIES_FRACTION * n or not ok[0]:
        return None
    blank = np.full(next(c[0] for c in cols).shape, np.nan, np.float32)
    return [np.stack([c[i] if ok[i] else blank for i in range(len(ok))]) for c in cols]


def available_hours(fields: dict, var, valid: datetime) -> int:
    """How many of a precipitation total's ``var.period_hours`` hourly accumulations can actually be used: the hour needs its
    precipitation analysis and, for frozen precipitation, a wet bulb at one end of the hour at least."""
    got = lambda key, i: fields.get((valid - timedelta(hours=i), key)) is not None
    wet = [k for k in var.requires if k != "pcp1"]
    count = 0
    for i in range(var.period_hours):
        if got("pcp1", i) and (not wet or all(got(k, i) for k in wet) or all(got(k, i + 1) for k in wet)):
            count += 1
    return count


def surface_overlay(var, product, cycle: datetime, archive) -> tuple | None:
    """(callable for render_panel's ``overlay``, analysis) drawing WPC's fronts and pressure centres for ``cycle``, or None
    when no bulletin near that time has been saved."""
    to_xy = lambda lon, lat: render.PROJ.transform_points(render.PC, np.asarray(lon, float), np.asarray(lat, float))
    an = archive.nearest(cycle, max_back=fronts.MAX_BACK)
    if an is None:
        log.warning("%s %s: no WPC analysis for %s", product.key, var.key, cycle)
        return None
    label = f"WPC analysis valid {an.valid:%H}Z" + ("" if an.valid == cycle else f" - {abs((cycle - an.valid).total_seconds()) / 3600:.0f} h {'before' if an.valid < cycle else 'after'} this map")
    log.info("%s %s: %d fronts, %d pressure centres (%s)", product.key, var.key, len(an.fronts), len(an.centers), label)
    return (lambda ax, extent: symbols.draw_analysis(ax, an, to_xy, extent, label)), an


def build_product(product, client, now, out: Path, cache: Path, layers, dpi: int, colors: int) -> dict:
    t0 = time.time()
    store = FieldStore(product, client, cache)
    cycle = store.latest_cycle(now)
    rec = {"label": product.label, "long_name": product.long_name, "blurb": product.blurb,
           "status": "unavailable", "cycle": None, "panels": {}}
    if cycle is None:
        log.error("%s: no cycle found in the last %d h", product.key, product.lookback_hours)
        return rec
    log.info("%s: newest cycle %s", product.key, cycle)

    need = hours_needed()                                 # only the cycles each variable's panels (and derived inputs) use
    jobs = sorted(((cycle - timedelta(hours=h), SOURCE_VARIABLES[k]) for k, hrs in need.items() for h in hrs),
                  key=lambda j: j[0], reverse=True)       # newest cycle first: one GRIB inventory read serves all its variables
    fields = store.load(jobs, now)
    for var in SOURCE_VARIABLES.values():                 # static fields (terrain) are valid at every time
        if var.static:
            for h in INTERVALS:
                fields[(cycle - timedelta(hours=h), var.key)] = fields.get((cycle, var.key))
    hours: dict[tuple[datetime, str], int] = {}               # usable hourly inputs of each precipitation total
    geom = Geometry.from_latlon(store.grid.lat, store.grid.lon) if store.grid is not None else None
    for var in VARIABLES.values():                        # derived variables (in dependency order), from the cached fields
        if var.derive is None:
            continue
        for h in panel_hours(var):
            t = cycle - timedelta(hours=h)
            parts = series_inputs(fields, var, t) if var.series else [fields.get((t, k)) for k in var.requires]
            if parts is None or any(a is None for a in parts):
                fields[(t, var.key)] = None
                continue
            res = var.derive(*parts, geom=geom) if var.needs_geom else var.derive(*parts)
            if var.partial_series:
                hours[(t, var.key)] = available_hours(fields, var, t)
                if not np.isfinite(res).any():            # nothing usable anywhere (e.g. no wet bulb for any hour)
                    res = None
            fields[(t, var.key)] = res
    ctx = render.MapContext.build(store.grid, layers)
    archive = fronts.Archive(cache / "wpc")

    total_png = 0
    terrain_ft = fields.get((cycle, "terrain"))
    for var in PANEL_VARIABLES.values():
        rec["panels"][var.key] = {}
        skip = None                                       # stations where a value would be misleading (MSLP on summits)
        if var.label_max_terrain_m and terrain_ft is not None:
            skip = terrain_ft > var.label_max_terrain_m * FT_PER_M
        cur = fields.get((cycle, var.key))
        for h in INTERVALS:
            ref_t = cycle - timedelta(hours=h)
            if h not in panel_hours(var):                 # e.g. visibility / ceiling / wind direction: current field only
                rec["panels"][var.key][str(h)] = None
                continue
            prev = fields.get((ref_t, var.key))
            if cur is None or prev is None:
                rec["panels"][var.key][str(h)] = None
                log.warning("%s %s +%dh unavailable", product.key, var.key, h)
                continue
            data = cur if h == 0 else cur - prev
            style, signed = render.style_and_flags(var, h)
            have = hours.get((cycle - timedelta(hours=h), var.key)) if var.period_hours else None
            ov = None
            if var.overlay:
                got = surface_overlay(var, product, cycle, archive)
                if got is None:
                    rec["panels"][var.key][str(h)] = None
                    continue
                ov = got[0]
            texts = render.panel_text(product, var, h, cycle, ref_t if h else None, hours=have)
            rel = f"img/{product.key}_{var.key}_{h}h.png"
            stats = render.region_stats(ctx, data, circular=var.circular, categories=var.categories,
                                        decimals=max(1, var.stat_decimals))
            size = render.render_panel(ctx, data, style, texts=texts, signed=signed, out=out / rel,
                                       dpi=dpi, colors=colors, var=var, skip_labels=skip, overlay=ov)
            total_png += size
            rec["panels"][var.key][str(h)] = {"file": rel, "thumb": thumb_rel(rel), "ref": iso(ref_t) if h else None, **stats,
                                              "stations": render.station_values(ctx, data, skip, max(1, var.stat_decimals))}
            if have is not None:                          # incomplete totals say so, on the map and on the page
                rec["panels"][var.key][str(h)].update(hours=have, period=var.period_hours)
                if have < var.period_hours:
                    log.warning("%s %s: only %d of %d hourly analyses available", product.key, var.key, have, var.period_hours)
    rec.update(status="ok", cycle=iso(cycle), lag_minutes=int((now - cycle).total_seconds() // 60))
    rec["bytes"] = {"png": total_png, "downloaded": store.src.bytes_downloaded,
                    "s3_requests": store.src.requests, **dict(store.stats)}
    keep = {k: (max(hrs) + 4 if max(hrs) else 0) for k, hrs in need.items()}   # current-only variables keep just the newest cycle
    store.prune(keep_hours=max(INTERVALS) + 4, now=cycle, keep_by_var=keep)
    log.info("%s: %d PNG, %.2f MB; downloaded %.2f MB in %d requests; %s; %.0fs", product.key,
             sum(1 for v in rec["panels"].values() for p in v.values() if p), total_png / 1e6,
             store.src.bytes_downloaded / 1e6, store.src.requests, dict(store.stats), time.time() - t0)
    return rec


def build_qpe(product: qpe.QpeProduct, client, fetch, now, out: Path, cache: Path, layers, dpi: int, colors: int) -> dict:
    """Maps of every accumulation period of one observed-precipitation product (MRMS Pass 2 or Stage IV)."""
    t0 = time.time()
    variables = qpe.variables(product)
    rec = {"label": product.label, "long_name": product.long_name, "blurb": product.blurb, "kind": "qpe",
           "variables": [variable_entry(v) for v in variables.values()], "status": "unavailable", "cycle": None, "panels": {}}
    if product.key == "mrms":
        got = qpe.load_mrms(client, now, product.lookback_hours)
    else:
        got = qpe.load_stage4(cache / product.key, layers.ne_land, now, fetch, product.lookback_hours)
    if got is None:
        log.error("%s: nothing published in the last %d h", product.key, product.lookback_hours)
        return rec
    log.info("%s: totals end %s", product.key, got.end)
    ctx = render.MapContext.build(got.grid, layers)
    total_png = 0
    for var in variables.values():
        total = got.totals.get(var.period_hours)
        if total is None:
            rec["panels"][var.key] = {"0": None}
            log.warning("%s %s unavailable", product.key, var.key)
            continue
        data, have = total
        start = got.end - timedelta(hours=var.period_hours)
        texts = render.panel_text(product, var, 0, got.end, None, hours=have)
        gaps = "gray: no data" if np.isfinite(data).mean() < 0.999 else ""
        texts = texts._replace(note="  ".join(n for n in (f"(from {render._z(start)})", texts.note, gaps) if n))
        rel = f"img/{product.key}_{var.key}_0h.png"
        stats = render.region_stats(ctx, data, decimals=var.stat_decimals)
        style, signed = render.style_and_flags(var, 0)
        total_png += render.render_panel(ctx, data, style, texts=texts, signed=signed, out=out / rel, dpi=dpi,
                                         colors=colors, var=var)
        rec["panels"][var.key] = {"0": {"file": rel, "thumb": thumb_rel(rel), "ref": iso(start), "hours": have, "period": var.period_hours, **stats,
                                        "stations": render.station_values(ctx, data, decimals=var.stat_decimals)}}
        if have < var.period_hours:
            log.warning("%s %s: only %d of %d hours available", product.key, var.key, have, var.period_hours)
    if any(p["0"] for p in rec["panels"].values()):
        rec.update(status="ok", cycle=iso(got.end), lag_minutes=int((now - got.end).total_seconds() // 60))
    rec["bytes"] = {"png": total_png, "downloaded": got.bytes_downloaded}
    log.info("%s: %.2f MB of PNG; downloaded %.2f MB; %.0fs", product.key, total_png / 1e6, got.bytes_downloaded / 1e6,
             time.time() - t0)
    return rec


def build_chart(client, fetch, now, out: Path, cache: Path, dpi: int, colors: int) -> dict:
    """The surface chart (WPC fronts, isobars, station plots) for each of the last few analysis times."""
    t0 = time.time()
    rec = chart_record()
    archive = fronts.Archive(cache / "wpc")
    if hasattr(client, "wpc_texts"):                      # offline demo / tests: synthetic bulletins
        archive.update(client.wpc_texts)
    newest = archive.nearest(now, max_gap=timedelta(0), max_back=timedelta(hours=12))
    if newest is None:
        log.error("sfc: no WPC analysis in the last 12 h")
        return rec
    analyses = chart.analysis_times(archive, newest.valid)
    rec["variables"] = chart.variable_entries(analyses)
    total = 0
    for an in analyses:
        key = chart.key_for(analyses[0], an)
        obs = chart.observations(an.valid, fetch)
        pressure = chart.pressure_analysis(client, an.valid)
        rel = f"img/sfc_{key}_0h.png"
        size, plotted = chart.render_chart(an, obs, pressure, out / rel, dpi, colors)
        total += size
        rec["panels"][key] = {"0": {"file": rel, "thumb": thumb_rel(rel), "ref": iso(an.valid), "plotted": plotted}}
        log.info("sfc %s: %d fronts, %d centres, %d stations%s", f"{an.valid:%HZ}", len(an.fronts), len(an.centers), plotted,
                 "" if pressure is not None else ", no isobars")
    rec.update(status="ok", cycle=iso(newest.valid), lag_minutes=int((now - newest.valid).total_seconds() // 60),
               bytes={"png": total})
    log.info("sfc: %d charts, %.2f MB of PNG; %.0fs", len(analyses), total / 1e6, time.time() - t0)
    return rec


def chart_record() -> dict:
    return {"label": chart.LABEL, "long_name": chart.LONG_NAME, "blurb": chart.BLURB, "kind": "chart", "variables": [],
            "status": "unavailable", "cycle": None, "panels": {}}


def thumb_rel(rel: str) -> str:
    return render.thumb_path(Path(rel)).as_posix()


def variable_entry(v) -> dict:
    """What the page needs to know about one variable."""
    return {"key": v.key, "label": v.label, "long_name": v.long_name, "unit": v.unit,
            "group": v.group, "note": v.note, "circular": v.circular, "diverging": v.diverging,
            "categories": list(v.categories), "digits": v.stat_decimals,
            "lines": [{"value": lv, "color": col} for lv, col in v.lines]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="public")
    ap.add_argument("--cache", default=".cache/fields", help="small float16 field cache (never committed)")
    ap.add_argument("--products", default="rtma,urma,mrms,st4,sfc")
    ap.add_argument("--demo", action="store_true", help="offline synthetic data via a fake S3")
    ap.add_argument("--now", help="override 'now' (ISO UTC), mostly for demos/tests")
    ap.add_argument("--dpi", type=int, default=render.EXPORT_DPI, help="resolution of the map PNGs")
    ap.add_argument("--colors", type=int, default=256, help="PNG palette size (exact colour bins + anti-aliasing colours)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("botocore").setLevel(logging.WARNING)

    now = datetime.fromisoformat(args.now.replace("Z", "+00:00")) if args.now else datetime.now(timezone.utc)
    now = now.astimezone(timezone.utc)
    if args.demo:
        from .testing import FakeS3
        client = FakeS3(now)
        fetch, cache = client.fetch_url, Path(args.cache) / "demo"
    else:
        from .s3 import make_client
        client, fetch, cache = make_client(), qpe.fetch_url, Path(args.cache)

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "img").mkdir(parents=True)

    layers = boundaries.load(render.PROJ)
    manifest = {"generated": iso(now), "version": int(now.timestamp()), "demo": args.demo,
                "intervals": list(INTERVALS),
                "variables": [variable_entry(v) for v in PANEL_VARIABLES.values()],
                "products": {}}
    if not args.demo:
        fronts.Archive(cache / "wpc").update()            # once per run: both products read the same saved bulletins
    for key in args.products.split(","):
        if key == "sfc":
            try:                                          # the chart's feeds being down must not stop the rest of the site
                text_fetch = fetch if args.demo else chart.fetch_text
                manifest["products"][key] = build_chart(client, text_fetch, now, out, cache, args.dpi, args.colors)
            except Exception:
                log.exception("sfc failed")
                manifest["products"][key] = chart_record()
            continue
        if key not in qpe.QPE_PRODUCTS:
            manifest["products"][key] = build_product(PRODUCTS[key], client, now, out, cache, layers, args.dpi, args.colors)
            continue
        product = qpe.QPE_PRODUCTS[key]
        try:                                              # a precipitation feed being down must not stop the rest of the site
            manifest["products"][key] = build_qpe(product, client, fetch, now, out, cache, layers, args.dpi, args.colors)
        except Exception:
            log.exception("%s failed", key)
            manifest["products"][key] = {"label": product.label, "long_name": product.long_name, "blurb": product.blurb,
                                         "kind": "qpe", "variables": [variable_entry(v) for v in qpe.variables(product).values()],
                                         "status": "unavailable", "cycle": None, "panels": {}}

    (out / "data.json").write_text(json.dumps(manifest, separators=(",", ":")))
    shutil.copy(SITE_DIR / "index.html", out / "index.html")
    (out / ".nojekyll").touch()

    ok = [k for k, v in manifest["products"].items() if v["status"] == "ok"]
    if not ok:
        log.error("no product produced data")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
