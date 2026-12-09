"""Offline stand-in for the NOAA S3 buckets (``--demo`` mode and the test-suite).

It serves *real* GRIB2 messages on a Lambert-conformal grid with the same projection and
2.5 km spacing as the NDFD CONUS grid (but a smaller extent), a correct ``.idx`` sidecar, and
honours ``Range:`` requests - so the production fetch/decode/render code runs unchanged.
The meteorology is synthetic (a moving cold front + noise): it exists to exercise the pipeline.
"""
from __future__ import annotations

import gzip
import io
import re
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone

import numpy as np

from . import derived as _d

R_EARTH = 6371229.0
DX = 2539.703
EPOCH = datetime(2026, 11, 5, tzinfo=timezone.utc)

# the real 2dvaranl_ndfd inventory (order and level strings as published by NCEP)
MESSAGES = [("HGT", "surface"), ("PRES", "surface"), ("TMP", "2 m above ground"), ("DPT", "2 m above ground"),
            ("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"), ("SPFH", "2 m above ground"),
            ("WDIR", "10 m above ground"), ("WIND", "10 m above ground"), ("GUST", "10 m above ground"),
            ("VIS", "surface"), ("CEIL", "cloud ceiling"), ("TCDC", "entire atmosphere (considered as a single layer)")]


def _noise(shape, seed, sigma):
    n = np.random.default_rng(seed).standard_normal(shape)
    f = np.fft.rfft2(n)
    ky, kx = np.fft.fftfreq(shape[0])[:, None], np.fft.rfftfreq(shape[1])[None, :]
    out = np.fft.irfft2(f * np.exp(-2 * (np.pi * sigma) ** 2 * (kx ** 2 + ky ** 2)), s=shape)
    return out / out.std()


class DemoGrid:
    def __init__(self, nx=820, ny=660, centre=(-71.4, 44.2)):
        import pyproj
        self.nx, self.ny = nx, ny
        self.proj = pyproj.Proj(proj="lcc", lat_1=25, lat_2=25, lat_0=25, lon_0=-95, a=R_EARTH, b=R_EARTH)
        xc, yc = self.proj(*centre)
        self.x0, self.y0 = xc - nx / 2 * DX, yc - ny / 2 * DX
        xs, ys = self.x0 + np.arange(nx) * DX, self.y0 + np.arange(ny) * DX
        X, Y = np.meshgrid(xs, ys)
        self.lon, self.lat = self.proj(X, Y, inverse=True)
        self.xkm, self.ykm = (X - xc) / 1000, (Y - yc) / 1000
        shape = (ny, nx)
        self.n = [_noise(shape, s, sg) for s, sg in ((1, 6), (2, 10), (3, 5), (4, 4))]
        self.first = self.proj(self.x0, self.y0, inverse=True)   # lon, lat of grid point (0, 0)

    def terrain_m(self) -> np.ndarray:
        """Two synthetic massifs (one ~1100 m, one ~600 m); the sea east of 220 km is at 0 m."""
        z = (1100 * np.exp(-((self.xkm + 60) ** 2 + (self.ykm - 40) ** 2) / (2 * 45 ** 2))
             + 600 * np.exp(-((self.xkm - 80) ** 2 + (self.ykm + 60) ** 2) / (2 * 60 ** 2))
             + 25 * self.n[0])
        return np.where(self.xkm > 220, 0.0, np.clip(z, 0, None))

    def slp_mb(self, cycle: datetime) -> np.ndarray:
        """Synthetic sea-level pressure: a trough on the moving front, higher pressure behind it."""
        th = (cycle - EPOCH).total_seconds() / 3600
        s = (self.xkm - (-250 + 40 * (th - 12))) / 90.0
        warm = (1 + np.tanh(s)) / 2
        return 1006 + 14 * (1 - warm) - 3 * np.exp(-s ** 2 / 2) + 0.8 * self.n[1] + 0.004 * self.ykm

    def to_grid_relative(self, u_east, v_north):
        """Rotate east / north components into the components along the grid's x / y axes."""
        phi, lam = np.radians(self.lat), np.radians(self.lon)
        a = np.arctan2(np.gradient(phi, axis=1), np.cos(phi) * np.gradient(lam, axis=1))   # angle of +x ccw from east
        return u_east * np.cos(a) + v_north * np.sin(a), -u_east * np.sin(a) + v_north * np.cos(a)

    def fields_si(self, cycle: datetime) -> dict[str, np.ndarray]:
        th = (cycle - EPOCH).total_seconds() / 3600
        local = (cycle.hour - 5) % 24
        diurnal = np.cos(2 * np.pi * (local - 15) / 24)
        s = (self.xkm - (-250 + 40 * (th - 12))) / 90.0           # front moving east at 40 km/h
        warm = (1 + np.tanh(s)) / 2
        t_f = 46 + 6 * diurnal - 2.0 * (self.lat - 44.2) + 2.5 * self.n[0] - 11 * (1 - warm)
        td_f = np.minimum(36 + 9 * warm + 2.5 * self.n[1] - 0.12 * (self.lat - 44.2) * 5, t_f - 0.8)
        wind = np.clip(7 + 13 * np.exp(-s ** 2 / 1.5) + 3 * self.n[2] + 2 * warm, 0.3, None)
        gust = wind * (1.3 + 0.1 * np.abs(self.n[3])) + 3
        dirn = np.radians(215 + 85 * (1 - warm) + 6 * self.n[3])   # south-westerly ahead of the front, west-north-westerly behind
        # station pressure consistent with the sea-level field and terrain (fixed point on the MSLP reduction)
        z, slp = self.terrain_m(), self.slp_mb(cycle)
        p = slp.copy()
        for _ in range(4):
            tv = _d.virtual_temperature_k(t_f, td_f, p) + 0.5 * _d.STD_LAPSE * z
            p = slp * np.exp(-_d.G0 * z / (_d.RD * tv))
        e = _d.sat_vapor_pressure((td_f - 32) / 1.8)
        # fog / low cloud / reduced visibility hugging the front
        cloudy = np.exp(-s ** 2 / 2.5)
        vis = np.clip(16000 * (1 - 0.93 * np.exp(-s ** 2 / 1.2)) + 400 * self.n[2], 250, 16000)
        ceil = np.where(cloudy > 0.2, 150 + 2500 * (1 - cloudy) + 60 * self.n[3], 16000.0).clip(30, 16000)
        return {
            "HGT": z, "PRES": p * 100.0,
            "TMP": (t_f - 32) / 1.8 + 273.15, "DPT": (td_f - 32) / 1.8 + 273.15,
            "SPFH": 0.622 * e / (p - 0.378 * e),
            "WDIR": np.degrees(dirn) % 360.0,
            "WIND": wind / 2.2369362921, "GUST": gust / 2.2369362921,
            # like the real RTMA / URMA the components are relative to the *grid* (uvRelativeToGrid = 1), not east / north
            **dict(zip(("UGRD", "VGRD"), self.to_grid_relative(-wind / 2.2369362921 * np.sin(dirn),
                                                               -wind / 2.2369362921 * np.cos(dirn)))),
            "VIS": vis, "CEIL": ceil, "TCDC": np.clip(20 + 80 * cloudy + 10 * self.n[2], 0, 100),
        }

    def precip_mm(self, cycle: datetime, urma: bool = False) -> np.ndarray:
        """Synthetic hourly precipitation (mm) in a band ahead of the front, dry elsewhere; URMA-like NaN offshore."""
        th = (cycle - EPOCH).total_seconds() / 3600
        s = (self.xkm - (-500 + 30 * (th % 34))) / 110.0         # a band that sweeps across the grid every ~34 h, whatever the date
        mm = 3.0 * np.exp(-(s - 0.4) ** 2 / 1.4) * np.clip(1 + 0.7 * self.n[1], 0, None) * (self.n[2] > -0.4)
        mm = np.where(mm < 0.06, 0.0, mm)
        return np.where(self.xkm > 450, np.nan, mm) if urma else mm

    def message(self, values: np.ndarray, cycle: datetime, crop: tuple[int, int] | None = None) -> bytes:
        """One GRIB2 message; ``crop=(j0, i0)`` writes the sub-grid starting at that row / column (NOAA's precipitation files are
        the same lattice as the analysis files but cropped differently).  NaN values are written as a bitmap."""
        import eccodes as ec
        j0, i0 = crop or (0, 0)
        values = values[j0:, i0:]
        ny, nx = values.shape
        first = self.proj(self.x0 + i0 * DX, self.y0 + j0 * DX, inverse=True)
        g = ec.codes_grib_new_from_samples("GRIB2")
        ec.codes_set(g, "gridDefinitionTemplateNumber", 30)
        keys = dict(shapeOfTheEarth=6, Nx=nx, Ny=ny,
                    latitudeOfFirstGridPointInDegrees=first[1],
                    longitudeOfFirstGridPointInDegrees=first[0] % 360,
                    LoVInDegrees=265.0, LaDInDegrees=25.0, Latin1InDegrees=25.0, Latin2InDegrees=25.0,
                    DxInMetres=DX, DyInMetres=DX, resolutionAndComponentFlags=8, latitudeOfSouthernPoleInDegrees=-90.0,
                    longitudeOfSouthernPoleInDegrees=0.0, iScansNegatively=0, jScansPositively=1,
                    dataDate=int(f"{cycle:%Y%m%d}"), dataTime=cycle.hour * 100,
                    packingType="grid_simple", bitsPerValue=14)
        for k, v in keys.items():
            ec.codes_set(g, k, v)
        flat = values.ravel().astype(np.float64)
        if np.isnan(flat).any():
            ec.codes_set(g, "bitmapPresent", 1)
            ec.codes_set(g, "missingValue", 9999.0)
            flat = np.where(np.isnan(flat), 9999.0, flat)
        ec.codes_set_values(g, flat)
        try:
            return ec.codes_get_message(g)
        finally:
            ec.codes_release(g)


QPE_LAT = np.arange(49.475, 39.0, -0.05)          # north to south, like MRMS
QPE_LON = np.arange(-81.475, -61.5, 0.05)


def qpe_hour_mm(end: datetime) -> np.ndarray:
    """Synthetic precipitation (mm) of the hour ending at ``end``: a band that sweeps east every 30 h."""
    th = (end - EPOCH).total_seconds() / 3600
    lon, lat = np.meshgrid(QPE_LON, QPE_LAT)
    s = (lon - (-82 + (th % 30) * 0.8)) / 1.6
    return np.round(2.5 * np.exp(-s ** 2) * (1 + 0.5 * np.sin(lat * 3.0)), 1)


RAP_LAT = np.arange(60.0, 29.9, -0.5)            # the demo's stand-in for the RAP grid: the surface chart's area
RAP_LON = np.arange(-102.0, -41.9, 0.5)


def mslp_pa(valid: datetime) -> np.ndarray:
    lon, lat = np.meshgrid(RAP_LON, RAP_LAT)
    shift = ((valid - EPOCH).total_seconds() / 3600) % 48 * 0.2
    low = 22e2 * np.exp(-(((lon + 82 - shift) / 7) ** 2 + ((lat - 47) / 5) ** 2))
    return 101800.0 - low - (lat - 40) * 40


def demo_bulletin(valid: datetime) -> str:
    return (f"CODSUS\n{valid:%b %d %Y}".upper() + f"\nVALID {valid:%m%d%H}Z\nHIGHS 1030 5300800 1025 3900790\nLOWS 998 4650830\n"
            "STNRY 5500900 5000860 4700830 4600780 4550750\nCOLD 4650830 4300850 4000880\nTROF 5400620 5000660 4700690\n$$\n")


def demo_metars(valid: datetime) -> str:
    """A NOAA-style cycle file with one report per chart station at ``valid``."""
    from .chart import stations
    out = []
    for i, (icao, lat, lon) in enumerate(stations()):
        t = int(round(30 - (lat - 38) * 1.5))
        temp = f"{'M' if t < 0 else ''}{abs(t):02d}/{'M' if t < 4 else ''}{abs(t - 4):02d}"
        sky = ("CLR", "FEW040", "SCT040", "BKN025", "OVC008")[i % 5]
        wind = "00000KT" if i % 11 == 0 else f"{(i * 37) % 36 * 10:03d}{5 + i % 30:02d}{'G35' if i % 30 > 22 else ''}KT"
        wx = " -SN" if i % 5 == 4 else ""
        out.append(f"{valid:%Y/%m/%d %H:%M}\n{icao} {valid:%d%H%M}Z AUTO {wind} {'2SM' if wx else '10SM'}{wx} {sky} {temp} A{2980 + i % 40}")
    return "\n\n".join(out) + "\n"


def latlon_message(values: np.ndarray, end: datetime, lats: np.ndarray = QPE_LAT, lons: np.ndarray = QPE_LON,
                   bits: int = 16) -> bytes:
    """One regular lat-lon GRIB2 message (by default on the demo QPE grid); NaN values are written as a bitmap."""
    import eccodes as ec
    g = ec.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    ny, nx = values.shape
    keys = dict(Ni=nx, Nj=ny, latitudeOfFirstGridPointInDegrees=float(lats[0]), latitudeOfLastGridPointInDegrees=float(lats[-1]),
                longitudeOfFirstGridPointInDegrees=float(lons[0]) % 360, longitudeOfLastGridPointInDegrees=float(lons[-1]) % 360,
                iDirectionIncrementInDegrees=round(float(lons[1] - lons[0]), 4), jDirectionIncrementInDegrees=round(float(lats[0] - lats[1]), 4), jScansPositively=0,
                dataDate=int(f"{end:%Y%m%d}"), dataTime=end.hour * 100, bitsPerValue=bits)
    for k, v in keys.items():
        ec.codes_set(g, k, v)
    flat = values.ravel().astype(np.float64)
    if np.isnan(flat).any():
        ec.codes_set(g, "bitmapPresent", 1)
        ec.codes_set(g, "missingValue", 9999.0)
        flat = np.where(np.isnan(flat), 9999.0, flat)
    ec.codes_set_values(g, flat)
    try:
        return ec.codes_get_message(g)
    finally:
        ec.codes_release(g)


class FakeS3:
    """Implements the three boto3 calls the pipeline uses, and stands in for the Stage IV web server (``fetch_url``)."""
    _MRMS_KEY = re.compile(r"^CONUS/MultiSensor_QPE_(?P<acc>\d{2})H_Pass2_00\.00/\d{8}/MRMS_.*_(?P<t>\d{8}-\d{2})0000\.grib2\.gz$")
    _ST4_URL = re.compile(r"/st4_conus\.(?P<t>\d{10})\.(?P<acc>\d{2})h\.grb2$")
    _KEY = re.compile(r"^(?P<p>[a-z0-9]+)\.(?P<d>\d{8})/(?P=p)\.t(?P<h>\d{2})z\.2dvaranl_ndfd\.grb2_wexp(?P<idx>\.idx)?$")
    _PCP_KEY = re.compile(r"^(?P<p>[a-z0-9]+)\.(?P<d>\d{8})/(?P=p)\.(?P<dh>\d{10})\.(?:pcp\.184\.grb2|pcp_01h\.wexp\.grb2)$")
    PCP_CROP = (10, 15)      # (rows, columns) cut off the demo grid's south-west corner, like NOAA's cropped precipitation grid

    def __init__(self, now: datetime, urma_lag_hours: int = 3, missing: set[tuple[str, int]] | None = None):
        self.now = now.replace(minute=0, second=0, microsecond=0)
        self.lag = urma_lag_hours
        self.missing = missing or set()     # {(product_prefix, hours_before_now)} that were "never published"
        self.grid = DemoGrid()
        self._files: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.range_requests: list[tuple[str, str | None]] = []
        self.pcp_requests: list[str] = []

    def _qpe_total(self, acc: int, end: datetime) -> np.ndarray:
        return sum(qpe_hour_mm(end - timedelta(hours=i)) for i in range(acc))

    def _mrms(self, key: str):
        """(accumulation hours, end time) if this MRMS file has been "published", else None."""
        m = self._MRMS_KEY.match(key)
        if not m:
            return None
        end = datetime.strptime(m["t"], "%Y%m%d-%H").replace(tzinfo=timezone.utc)
        hrs_before = int((self.now - end).total_seconds() // 3600)
        if hrs_before < 1 or (f"mrms{int(m['acc'])}", hrs_before) in self.missing:
            return None
        return int(m["acc"]), end

    def wpc_texts(self) -> list[str]:
        """The last eight 3-hourly bulletins, published 1.5 h after their time."""
        newest = (self.now - timedelta(minutes=90)).replace(minute=0, second=0, microsecond=0)
        newest -= timedelta(hours=newest.hour % 3)
        return [demo_bulletin(newest - timedelta(hours=3 * k)) for k in range(8)]

    def _rap(self, key: str):
        m = re.match(r"^rap\.(\d{8})/rap\.t(\d{2})z\.awip32f00\.grib2(\.idx)?$", key)
        if not m:
            raise KeyError(key)
        valid = datetime.strptime(m[1] + m[2], "%Y%m%d%H").replace(tzinfo=timezone.utc)
        if valid > self.now or ("rap", int((self.now - valid).total_seconds() // 3600)) in self.missing:
            raise KeyError(key)
        if m[3]:
            return f"1:0:d={valid:%Y%m%d%H}:MSLMA:mean sea level:anl:\n".encode()
        return latlon_message(mslp_pa(valid), valid, RAP_LAT, RAP_LON)

    def fetch_url(self, url: str) -> bytes | None:
        """Stage IV: 1 h files every hour and 6 h files at 00 / 06 / 12 / 18Z, two hours behind.  Also the METAR cycle files."""
        if c := re.search(r"/metar/cycles/(\d{2})Z\.TXT$", url):
            valid = self.now.replace(hour=int(c[1]), minute=0, second=0, microsecond=0)
            valid -= timedelta(days=1) if valid > self.now else timedelta(0)
            return demo_metars(valid).encode()
        m = self._ST4_URL.search(url)
        if not m:
            return None
        acc, end = int(m["acc"]), datetime.strptime(m["t"], "%Y%m%d%H").replace(tzinfo=timezone.utc)
        hrs_before = int((self.now - end).total_seconds() // 3600)
        if hrs_before < 2 or (acc == 6 and end.hour % 6) or (f"st4_{acc}", hrs_before) in self.missing:
            return None
        return latlon_message(self._qpe_total(acc, end), end)

    def _cycle_ok(self, prefix: str, cycle: datetime) -> bool:
        lag = self.lag if prefix.startswith("urma") else 0
        hrs_before = int((self.now - cycle).total_seconds() // 3600)
        return hrs_before >= lag and (prefix, hrs_before) not in self.missing

    def _file(self, prefix: str, cycle: datetime):
        key = (prefix, cycle)
        with self._lock:                                   # the pipeline fetches from several threads
            if key not in self._files:
                si = self.grid.fields_si(cycle)
                blob, idx, off = b"", [], 0
                for i, (var, level) in enumerate(MESSAGES, 1):
                    m = self.grid.message(si[var], cycle)
                    idx.append(f"{i}:{off}:d={cycle:%Y%m%d%H}:{var}:{level}:anl:")
                    blob += m
                    off += len(m)
                self._files[key] = (blob, "\n".join(idx) + "\n")
                while len(self._files) > 4:
                    self._files.popitem(last=False)
            return self._files[key]

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000, **_):
        if Bucket == "noaa-mrms-pds":
            return {"Contents": [{"Key": Prefix}]} if self._mrms(Prefix) else {}
        m = re.match(r"^([a-z0-9]+)\.(\d{8})/\1\.t(\d{2})z\.2dvaranl_ndfd$", Prefix)
        if not m:
            return {}
        cyc = datetime.strptime(m[2] + m[3], "%Y%m%d%H").replace(tzinfo=timezone.utc)
        if not self._cycle_ok(m[1], cyc):
            return {}
        return {"Contents": [{"Key": Prefix + ".grb2_wexp"}, {"Key": Prefix + ".grb2_wexp.idx"}]}

    def get_object(self, Bucket, Key, Range=None, **_):
        if Bucket == "noaa-rap-pds":
            return {"Body": io.BytesIO(self._rap(Key))}
        if Bucket == "noaa-mrms-pds":
            got = self._mrms(Key)
            if got is None:
                raise KeyError(Key)
            return {"Body": io.BytesIO(gzip.compress(latlon_message(self._qpe_total(*got), got[1]), 1))}
        pm = self._PCP_KEY.match(Key)
        if pm:                                             # hourly precipitation file: a single whole-file message, own crop
            cyc = datetime.strptime(pm["dh"], "%Y%m%d%H").replace(tzinfo=timezone.utc)
            hrs_before = int((self.now - cyc).total_seconds() // 3600)
            if ("pcp:" + pm["p"], hrs_before) in self.missing or hrs_before < 0:
                raise KeyError(Key)
            self.pcp_requests.append(Key)
            return {"Body": io.BytesIO(self.grid.message(self.grid.precip_mm(cyc, pm["p"].startswith("urma")), cyc,
                                                         crop=self.PCP_CROP))}
        m = self._KEY.match(Key)
        if not m:
            raise KeyError(Key)
        cyc = datetime.strptime(m["d"] + m["h"], "%Y%m%d%H").replace(tzinfo=timezone.utc)
        if not self._cycle_ok(m["p"], cyc):
            raise KeyError(Key)
        blob, idx = self._file(m["p"], cyc)
        data = idx.encode() if m["idx"] else blob
        if not m["idx"]:
            self.range_requests.append((Key, Range))
        if Range:
            a, b = re.match(r"bytes=(\d+)-(\d*)", Range).groups()
            data = data[int(a): (int(b) + 1 if b else None)]
        return {"Body": io.BytesIO(data)}
