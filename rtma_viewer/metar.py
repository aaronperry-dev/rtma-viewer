"""Just enough METAR decoding for a station plot, and NOAA's hourly "cycle" files of raw reports.

https://tgftp.nws.noaa.gov/data/observations/metar/cycles/HHZ.TXT holds every report received for the hour HH (roughly HH-0:15
to HH+0:45) as pairs of lines: a "YYYY/MM/DD HH:MM" stamp, then the raw METAR.  Each file is overwritten a day later.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

CYCLE_URL = "https://tgftp.nws.noaa.gov/data/observations/metar/cycles/{hour:02d}Z.TXT"
BEFORE, AFTER = timedelta(minutes=20), timedelta(minutes=10)      # reports this close to the chart time are used


@dataclass
class Ob:
    icao: str
    time: datetime
    temp_c: float | None = None
    dewpoint_c: float | None = None
    wind_dir: int | None = None          # degrees true the wind blows FROM; None: variable or missing
    wind_kt: float | None = None         # 0 = calm
    gust_kt: float | None = None
    visibility_mi: float | None = None
    visibility_below: bool = False       # "M1/4SM": less than the value
    weather: tuple = ()                  # present-weather groups, e.g. ("-SN", "BR")
    cover: str | None = None             # CLR | FEW | SCT | BKN | OVC | VV (sky obscured); None: not reported
    ceiling_ft: int | None = None        # lowest broken / overcast layer or vertical visibility
    altimeter_inhg: float | None = None
    raw: str = field(default="", repr=False)

    @property
    def flight_category(self) -> str | None:
        """VFR / MVFR / IFR / LIFR from ceiling and visibility; None when neither was reported."""
        if self.cover is None and self.visibility_mi is None:
            return None
        c = self.ceiling_ft if self.ceiling_ft is not None else 99999
        v = self.visibility_mi if self.visibility_mi is not None else 99.0
        if c < 500 or v < 1:
            return "LIFR"
        if c < 1000 or v < 3:
            return "IFR"
        if c <= 3000 or v <= 5:
            return "MVFR"
        return "VFR"


_TIME = re.compile(r"^(\d{2})(\d{2})(\d{2})Z$")
_WIND = re.compile(r"^(\d{3}|VRB)P?(\d{2,3})(?:GP?(\d{2,3}))?(KT|MPS)$")
_VIS = re.compile(r"^([MP])?(?:(\d{1,2})|(\d)/(\d{1,2}))SM$")
_WX = re.compile(r"^(?:\+|-|VC)?(?:MI|PR|BC|DR|BL|SH|TS|FZ)?(?:DZ|RA|SN|SG|IC|PL|GR|GS|UP|BR|FG|FU|VA|DU|SA|HZ|PY|PO|SQ|FC|SS|DS)+$"
                 r"|^(?:\+|-|VC)?(?:TS|SH)$")
_SKY = re.compile(r"^(FEW|SCT|BKN|OVC|VV)(\d{3}|///)(?:CB|TCU|///)?$")
_TEMP = re.compile(r"^(M?\d{2})/(M?\d{2}|//)?$")
_ALT = re.compile(r"^([AQ])(\d{4})$")
_TENTHS = re.compile(r"\bT([01])(\d{3})(?:([01])(\d{3}))?\b")
_COVER_RANK = {"CLR": 0, "FEW": 1, "SCT": 2, "BKN": 3, "OVC": 4, "VV": 5}


def decode(raw: str, when: datetime) -> Ob | None:
    """Decode one report.  ``when`` (its file stamp) supplies the month and year.  None if it is not a METAR."""
    body, _, remarks = raw.strip().rstrip("=").partition(" RMK")
    tok = body.split()
    if tok and tok[0] in ("METAR", "SPECI"):
        tok = tok[1:]
    if len(tok) < 3 or len(tok[0]) != 4:
        return None
    t = _TIME.match(tok[1])
    if not t:
        return None
    day, hour, minute = map(int, t.groups())
    time = None
    for d in (when, when - timedelta(days=1), when + timedelta(days=1)):          # the stamp may be across midnight
        if d.day == day and hour < 24 and minute < 60:
            time = datetime(d.year, d.month, d.day, hour, minute, tzinfo=timezone.utc)
            break
    if time is None:
        return None
    ob = Ob(tok[0], time, raw=raw.strip())
    wx, rest = [], tok[2:]
    i = 0
    while i < len(rest):
        w = rest[i]
        i += 1
        if w in ("TEMPO", "BECMG", "NOSIG"):                                     # trend forecast: not an observation
            break
        if m := _WIND.match(w):
            factor = 1.943844 if m[4] == "MPS" else 1.0
            ob.wind_kt = int(m[2]) * factor
            ob.wind_dir = None if m[1] == "VRB" or ob.wind_kt == 0 else int(m[1])
            ob.gust_kt = int(m[3]) * factor if m[3] else None
        elif w.isdigit() and len(w) == 1 and i < len(rest) and re.match(r"^\d/\d{1,2}SM$", rest[i]):   # "1 1/2SM"
            n, d = rest[i][:-2].split("/")
            ob.visibility_mi = int(w) + int(n) / int(d)
            i += 1
        elif m := _VIS.match(w):
            ob.visibility_mi = float(m[2]) if m[2] else int(m[3]) / int(m[4])
            ob.visibility_below = m[1] == "M"
        elif _WX.match(w):
            wx.append(w)
        elif w in ("CLR", "SKC", "NSC", "NCD"):
            ob.cover = ob.cover or "CLR"
        elif m := _SKY.match(w):
            cover, height = m[1], None if m[2] == "///" else int(m[2]) * 100
            if ob.cover is None or _COVER_RANK[cover] > _COVER_RANK[ob.cover]:
                ob.cover = cover
            if cover in ("BKN", "OVC", "VV") and height is not None:
                ob.ceiling_ft = height if ob.ceiling_ft is None else min(ob.ceiling_ft, height)
        elif m := _TEMP.match(w):
            val = lambda s: -float(s[1:]) if s.startswith("M") else float(s)
            ob.temp_c = val(m[1])
            ob.dewpoint_c = val(m[2]) if m[2] and m[2] != "//" else None
        elif m := _ALT.match(w):
            ob.altimeter_inhg = int(m[2]) / 100.0 if m[1] == "A" else int(m[2]) * 0.0295299830714
    ob.weather = tuple(wx)
    if m := _TENTHS.search(remarks):                                             # temperatures to a tenth of a degree
        ob.temp_c = int(m[2]) / 10.0 * (-1 if m[1] == "1" else 1)
        if m[4]:
            ob.dewpoint_c = int(m[4]) / 10.0 * (-1 if m[3] == "1" else 1)
    return ob


def parse_cycle(text: str, valid: datetime, stations) -> dict[str, Ob]:
    """For each wanted station the report that best represents ``valid``: the one closest to it, within -20 / +10 minutes."""
    wanted, best = set(stations), {}
    stamp = None
    for line in text.splitlines():
        line = line.strip()
        if len(line) == 16 and line[4:5] == "/":
            try:
                stamp = datetime.strptime(line, "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc)
            except ValueError:
                stamp = None
            continue
        if stamp is None or not line:
            continue
        head = line.split(None, 2)
        icao = head[1] if head[0] in ("METAR", "SPECI") and len(head) > 1 else head[0]
        if icao not in wanted or abs(stamp - valid) > timedelta(hours=2):
            continue
        ob = decode(line, stamp)
        if ob is None or not (-BEFORE <= ob.time - valid <= AFTER):
            continue
        old = best.get(icao)
        score = (abs(ob.time - valid), -len(ob.raw))                             # ties: the fuller (corrected) report
        if old is None or score < (abs(old.time - valid), -len(old.raw)):
            best[icao] = ob
    return best
