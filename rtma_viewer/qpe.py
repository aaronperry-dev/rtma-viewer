"""Observed precipitation totals (QPE, not a forecast) from two national analyses.

* **MRMS Multi-Sensor QPE, Pass 2** (0.01 deg, about 1 km): GRIB2 files in the public ``noaa-mrms-pds`` S3 bucket.  NOAA publishes
  1, 3, 6, 12, 24, 48 and 72 h accumulations; the 2 h total here is two 1 h files and the 36 h total is a 24 h plus the 12 h
  before it, so every total is built from NOAA's own accumulations.
* **NCEP Stage IV** (HRAP grid, about 4.8 km): GRIB2 files on NOMADS.  There are 1 h and 6 h files (plus a 24 h one ending at 12Z,
  not needed here); a rolling total uses the 6 h files wherever they fit and 1 h files at the ends.

All periods of one product end at the same hour, the newest one published.  Each is kept on its own native grid (cut to the
New England window): nothing is resampled.
"""
from __future__ import annotations

import gzip
import logging
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import shapely

from . import grib
from .config import Variable, _mm_to_in, _pcp_label

log = logging.getLogger(__name__)

PERIODS = (1, 2, 6, 12, 24, 36, 48, 72)
GROUP = "Precipitation total over the past"
NODATA_COLOR = "#bdbdbd"


@dataclass(frozen=True)
class QpeProduct:
    key: str
    label: str
    long_name: str
    map_title: str
    blurb: str
    note: str                  # "how to read this", under every map of the product
    lookback_hours: int        # how far back to search for the newest published hour


QPE_PRODUCTS: dict[str, QpeProduct] = {
    "mrms": QpeProduct(
        "mrms", "MRMS Pass 2", "Multi-Radar Multi-Sensor QPE, Pass 2", "NOAA MRMS Multi-Sensor QPE 1km (Pass 2)",
        "NOAA/NSSL radar, gauge and model blend on a 1 km grid. Pass 2 is the later run with more gauges, about 1 h after the hour.",
        "Observed liquid-equivalent precipitation (not a forecast): radar corrected with rain gauges and filled with model data "
        "where radar coverage is poor. It is water, not snow depth. Snow, mountains and the edges of radar and gauge coverage "
        "(offshore, Canada) are the least certain. NOAA publishes no 2 h or 36 h total, so those are added up from its 1 h, "
        "12 h and 24 h totals.",
        lookback_hours=12),
    "st4": QpeProduct(
        "st4", "Stage IV", "NCEP Stage IV QPE", "NCEP Stage IV QPE 4.8km (HRAP)",
        "River Forecast Center radar and gauge analyses, mosaicked by NCEP on the 4.8 km HRAP grid. Recent hours get revised.",
        "Observed liquid-equivalent precipitation (not a forecast), analysed and quality-controlled by the River Forecast "
        "Centers. It is water, not snow depth. The newest hours are early versions that can change as the centers send "
        "updates. Gray areas have no analysis (not zero). Totals are added up from the 6 h files, with 1 h files at the ends.",
        lookback_hours=24),
}


def variables(product: QpeProduct) -> dict[str, Variable]:
    """One map variable per accumulation period (the same keys for both products, so the page can switch between them)."""
    return {f"qpe{h}": Variable(f"qpe{h}", f"{h} h", f"{h}-Hour Precipitation", "in", "", "", group=GROUP, changes=False,
                                decimals=2, stat_decimals=2, labeler=_pcp_label, show_period=False, period_hours=h,
                                note=product.note, nodata_color=NODATA_COLOR)
            for h in PERIODS}


@dataclass
class Totals:
    grid: grib.Grid
    end: datetime                                          # every period ends here
    totals: dict[int, tuple[np.ndarray, int] | None]       # period -> (inches, hours actually included), None: unavailable
    bytes_downloaded: int = 0


def _hour(t: datetime) -> datetime:
    return t.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)


# ------------------------------------------------------------------------------------------------------------------ MRMS
MRMS_BUCKET = "noaa-mrms-pds"
MRMS_NATIVE = (1, 6, 12, 24, 48, 72)
# period -> the published files that add up to it, as (accumulation hours, hours before the end time that the file ends)
MRMS_PARTS = {1: ((1, 0),), 2: ((1, 0), (1, 1)), 6: ((6, 0),), 12: ((12, 0),), 24: ((24, 0),), 36: ((24, 0), (12, 24)),
              48: ((48, 0),), 72: ((72, 0),)}


def mrms_key(acc: int, end: datetime) -> str:
    name = f"MultiSensor_QPE_{acc:02d}H_Pass2_00.00"
    return f"CONUS/{name}/{end:%Y%m%d}/MRMS_{name}_{end:%Y%m%d-%H}0000.grib2.gz"


def mrms_latest(client, now: datetime, lookback: int) -> datetime | None:
    """The newest hour with every published accumulation present; failing that, the newest with at least the 1 h file."""
    def has(acc, t):
        return bool(client.list_objects_v2(Bucket=MRMS_BUCKET, Prefix=mrms_key(acc, t), MaxKeys=1).get("Contents"))

    partial = None
    for back in range(lookback + 1):
        t = _hour(now) - timedelta(hours=back)
        if not has(1, t):
            continue
        partial = partial or t
        if all(has(acc, t) for acc in MRMS_NATIVE[1:]):
            return t
    return partial


def load_mrms(client, now: datetime, lookback: int = 12) -> Totals | None:
    end = mrms_latest(client, now, lookback)
    if end is None:
        return None
    files = sorted({(acc, end - timedelta(hours=back)) for parts in MRMS_PARTS.values() for acc, back in parts})

    def fetch(item):
        try:
            return client.get_object(Bucket=MRMS_BUCKET, Key=mrms_key(*item))["Body"].read()
        except Exception as exc:
            log.warning("mrms: %s: %s", mrms_key(*item), exc)
            return None

    with ThreadPoolExecutor(4) as pool:
        blobs = dict(zip(files, pool.map(fetch, files)))
    downloaded = sum(len(b) for b in blobs.values() if b)

    grid, full_shape, arrays = None, None, {}
    for item in files:                                     # decode one at a time: each national grid is 24.5 million points
        blob = blobs.pop(item)
        if blob is None:
            continue
        vals, geo = grib.decode(gzip.decompress(blob), want_geometry=grid is None)
        if grid is None:
            grid, full_shape = grib.make_window(*geo), vals.shape
        if vals.shape != full_shape:
            log.warning("mrms: %s is on a different grid; skipped", mrms_key(*item))
            continue
        win = vals[grid.slices].astype(np.float32)         # a copy, so the national array can be freed
        win[win < 0] = np.nan                              # -1 / -3: missing / outside radar and gauge coverage
        arrays[item] = win
    if grid is None:
        return None

    totals = {}
    for hours, parts in MRMS_PARTS.items():
        got = [arrays.get((acc, end - timedelta(hours=back))) for acc, back in parts]
        totals[hours] = None if any(a is None for a in got) else (_mm_to_in(sum(got)).astype(np.float32), hours)
    return Totals(grid, end, totals, downloaded)


# -------------------------------------------------------------------------------------------------------------- Stage IV
ST4_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/pcpanl/prod/"
ST4_MIN_COVERAGE = 0.95        # a file counts only if it analyses at least this share of New England's land
ST4_SETTLED = timedelta(hours=48)      # older cached files are not downloaded again (revisions have long since arrived)


def st4_url(acc: int, end: datetime) -> str:
    return f"{ST4_BASE}pcpanl.{end:%Y%m%d}/st4_conus.{end:%Y%m%d%H}.{acc:02d}h.grb2"


def fetch_url(url: str, timeout: float = 30.0) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "rtma-viewer (github pages)"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
    except urllib.error.HTTPError as exc:
        if exc.code != 404:                                # 404 is just "not published (yet)"
            log.warning("stage IV %s: %s", url, exc)
        return None
    except Exception as exc:
        log.warning("stage IV %s: %s", url, exc)
        return None
    if data[:4] != b"GRIB":
        log.warning("stage IV %s: not a GRIB file", url)
        return None
    return data


class Stage4:
    """Stage IV files cut to the New England window, kept in memory for this run and on disk between runs."""

    def __init__(self, cache: Path, land, now: datetime, fetch: Callable[[str], bytes | None] = fetch_url):
        self.dir, self.land_shape, self.now, self.fetch = Path(cache), land, now, fetch
        self.grid = grib.Grid.load(self.dir / "grid.npz")
        self._land = None
        self._memo: dict = {}
        self.bytes_downloaded = 0

    def _path(self, acc: int, end: datetime) -> Path:
        return self.dir / f"{end:%Y%m%d%H}_{acc:02d}h.npy"

    def _cached(self, path: Path) -> np.ndarray | None:
        if self.grid is None or not path.exists():
            return None
        try:
            a = np.load(path)
        except Exception:
            return None
        return a if a.shape == self.grid.lat.shape else None

    def get(self, acc: int, end: datetime) -> np.ndarray | None:
        """Millimetres on the window grid, or None if the file is not there or does not cover New England."""
        key = (acc, end)
        if key not in self._memo:
            path = self._path(acc, end)
            old = self._cached(path)
            if old is not None and self.now - end > ST4_SETTLED:
                self._memo[key] = old
            else:
                new = self._download(acc, end)
                if new is not None:
                    self.dir.mkdir(parents=True, exist_ok=True)
                    np.save(path, new)
                self._memo[key] = new if new is not None else old
        return self._memo[key]

    def _download(self, acc: int, end: datetime) -> np.ndarray | None:
        blob = self.fetch(st4_url(acc, end))
        if blob is None:
            return None
        self.bytes_downloaded += len(blob)
        try:
            vals, geo = grib.decode(blob, want_geometry=True)
        except Exception as exc:
            log.warning("stage IV %s: cannot decode: %s", st4_url(acc, end), exc)
            return None
        grid = grib.make_window(*geo)
        if self.grid is None or self.grid.window != grid.window or self.grid.lat.shape != grid.lat.shape:
            self.grid, self._land = grid, None
            grid.save(self.dir / "grid.npz")
        win = vals[grid.slices].astype(np.float32)
        if self._land is None:
            self._land = shapely.contains_xy(self.land_shape, self.grid.lon, self.grid.lat)
        covered = float(np.isfinite(win[self._land]).mean()) if self._land.any() else 0.0
        if covered < ST4_MIN_COVERAGE:
            log.warning("stage IV %s %02d h: only %.0f%% of New England analysed; not used", f"{end:%Y-%m-%d %HZ}", acc, 100 * covered)
            return None
        return win

    def total(self, end: datetime, hours: int) -> tuple[np.ndarray, int] | None:
        """(millimetres, hours included) for the ``hours`` ending at ``end``: 6 h files wherever one fits, else 1 h files."""
        parts, got, t, left = [], 0, end, hours
        while left > 0:
            if t.hour % 6 == 0 and left >= 6 and (six := self.get(6, t)) is not None:
                parts.append(six)
                got, t, left = got + 6, t - timedelta(hours=6), left - 6
                continue
            one = self.get(1, t)
            if one is not None:
                parts.append(one)
                got += 1
            t, left = t - timedelta(hours=1), left - 1
        return (sum(parts), got) if parts else None

    def prune(self, end: datetime, keep_hours: int):
        for p in self.dir.glob("??????????_??h.npy"):
            try:
                if datetime.strptime(p.name[:10], "%Y%m%d%H").replace(tzinfo=timezone.utc) < end - timedelta(hours=keep_hours):
                    p.unlink()
            except ValueError:
                pass


def load_stage4(cache: Path, land, now: datetime, fetch: Callable[[str], bytes | None] = fetch_url,
                lookback: int = 24) -> Totals | None:
    src = Stage4(cache, land, now, fetch)
    end = next((t for back in range(lookback + 1) if src.get(1, t := _hour(now) - timedelta(hours=back)) is not None), None)
    if end is None:
        return None
    totals = {}
    for hours in PERIODS:
        got = src.total(end, hours)
        totals[hours] = None if got is None else (_mm_to_in(got[0]).astype(np.float32), got[1])
    src.prune(end, max(PERIODS) + 24)
    return Totals(src.grid, end, totals, src.bytes_downloaded)
