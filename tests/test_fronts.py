"""WPC coded surface bulletin parsing / archive and front symbols."""
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from rtma_viewer import fronts, symbols
from rtma_viewer.config import PANEL_VARIABLES, VARIABLES, hours_needed

DATA = Path(__file__).parent / "data" / "codsus_20261207_15z.txt"
UTC = timezone.utc


@pytest.fixture(scope="module")
def real():
    return fronts.parse(DATA.read_text())


def test_parse_real_bulletin(real):
    assert real.valid == datetime(2026, 12, 7, 15, tzinfo=UTC)
    assert len(real.highs()) == 16 and len(real.lows()) == 14
    assert Counter(f.kind for f in real.fronts) == {"trough": 27, "stationary": 8, "occluded": 4, "cold": 4, "warm": 1}
    h = real.highs()[0]
    assert (h.lat, h.lon, h.pressure) == (70.3, -93.8, 1015.0)            # "1015 7030938": 70.3 N, 93.8 W
    w = next(f for f in real.fronts if f.kind == "warm")
    assert w.points[0] == (43.7, -73.2) and len(w.points) == 13


def test_parse_wrapped_lists_and_strength_words():
    text = ("ASUS02 KWBC 010300\nCODSUS\nCODED SURFACE FRONTAL POSITIONS\n1000 PM EST TUE DEC 31 2024\nVALID 010103Z\n"
            "HIGHS 1030 4000800 1022 3500900\nLOWS 995 4500700\nCOLD WK 4000800 4100810\n 4200820 4300830\nSTNRY 3000700 3100710 $$\n")
    an = fronts.parse(text)
    assert an.valid == datetime(2025, 1, 1, 3, tzinfo=UTC)               # issued 31 Dec, valid 1 Jan: the year rolls over
    assert [(c.kind, c.pressure) for c in an.centers] == [("H", 1030.0), ("H", 1022.0), ("L", 995.0)]
    cold = an.fronts[0]
    assert cold.kind == "cold" and len(cold.points) == 4 and cold.points[-1] == (43.0, -83.0)
    assert an.fronts[1].kind == "stationary"


def test_parse_needs_valid_line():
    with pytest.raises(ValueError):
        fronts.parse("nothing here")


def _bulletin(hour):
    return DATA.read_text().replace("VALID 120715Z", f"VALID 1207{hour:02d}Z")


def test_files_are_wpcs_discussions_directory():
    assert fronts.BASE_URL == "https://www.wpc.ncep.noaa.gov/discussions/"
    assert fronts.FILES[0] == "codsus_hr" and fronts.FILES[1:] == tuple(f"codsus{h:02d}_hr" for h in range(0, 24, 3))


def test_archive_saves_every_bulletin_and_finds_nearest(tmp_path):
    arch = fronts.Archive(tmp_path)
    assert arch.update(lambda: []) is None
    newest = arch.update(lambda: [_bulletin(15), _bulletin(9), _bulletin(12), "VALID but no date"])
    assert newest.valid == datetime(2026, 12, 7, 15, tzinfo=UTC)
    assert sorted(p.stem for p in tmp_path.glob("*.txt")) == ["2026120709", "2026120712", "2026120715"]
    t = newest.valid
    assert arch.nearest(t - timedelta(hours=5)).valid.hour == 9              # back-filled hours are used for earlier maps
    assert arch.nearest(t + timedelta(minutes=80)).valid == t                # within 90 minutes
    assert arch.nearest(t + timedelta(hours=3)) is None                      # a full synoptic interval later: not current
    assert arch.nearest(t + timedelta(hours=3), max_back=fronts.MAX_BACK).valid == t     # ... unless falling back to the last one
    assert arch.nearest(t + timedelta(hours=5), max_back=fronts.MAX_BACK) is None
    assert fronts.Archive(tmp_path / "empty").nearest(t) is None


def test_archive_takes_reissues_but_not_empty_files(tmp_path):
    arch = fronts.Archive(tmp_path)
    arch.update(lambda: [_bulletin(15)])
    arch.update(lambda: [_bulletin(15).replace("\nTROF", "\nCOLD 4000700 4100710\nTROF", 1)])
    n = len(fronts.parse(DATA.read_text()).fronts)
    assert len(arch.nearest(datetime(2026, 12, 7, 15, tzinfo=UTC)).fronts) == n + 1
    assert arch.update(lambda: ["1122 AM EST MON DEC 07 2026\nVALID 120715Z\n"]) is None
    assert len(arch.nearest(datetime(2026, 12, 7, 15, tzinfo=UTC)).fronts) == n + 1


def test_one_unreachable_file_does_not_lose_the_others(monkeypatch):
    class Reply:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return DATA.read_bytes()

    def urlopen(req, timeout):
        if req.full_url.endswith("codsus03_hr"):
            raise OSError("boom")
        return Reply()

    monkeypatch.setattr(fronts.urllib.request, "urlopen", urlopen)
    assert len(fronts.fetch_texts()) == len(fronts.FILES) - 1


# --------------------------------------------------------------------------------------------------------------- symbols
def _flat(lon, lat):
    """A trivial 'projection': 1 degree = 100 km."""
    return np.column_stack([np.asarray(lon, float) * 100e3, np.asarray(lat, float) * 100e3, np.zeros(np.size(lon))])


def test_catmull_rom_passes_through_the_points():
    pts = np.array([[0, 0], [100e3, 50e3], [200e3, 0], [300e3, 80e3]], float)
    d = symbols.catmull_rom(pts)
    for p in pts:
        assert np.min(np.hypot(*(d - p).T)) < 1.0
    assert np.all(np.hypot(*np.diff(d, axis=0).T) < 10e3)


def _sides(kind):
    """Symbols of a line running west to east (left = north): [(colour, "left" | "right"), ...]."""
    front = fronts.Front(kind, tuple((40.0, 10.0 + i) for i in range(5)))
    _, polys = symbols.front_symbols(front, _flat)
    return [(colour, "left" if poly[:, 1].mean() > 4.0e6 else "right") for poly, colour in polys]


def test_symbols_follow_the_bulletins_point_order():
    for kind in ("cold", "warm", "occluded"):
        got = _sides(kind)
        assert len(got) >= 5 and set(got) == {(symbols.COLORS[kind], "left")}
    assert set(_sides("stationary")) == {(symbols.COLORS["cold"], "left"), (symbols.COLORS["warm"], "right")}
    assert _sides("trough") == []
    reverse = fronts.Front("cold", tuple((40.0, 14.0 - i) for i in range(5)))
    assert all(poly[:, 1].mean() < 4.0e6 for poly, _ in symbols.front_symbols(reverse, _flat)[1])


def test_real_cold_front_points_east(real):
    cold = next(f for f in real.fronts if f.points[0] == (43.7, -73.2) and f.kind == "cold")   # New York to Alabama
    _, polys = symbols.front_symbols(cold, _flat)
    line = symbols.catmull_rom(_flat([p[1] for p in cold.points], [p[0] for p in cold.points])[:, :2])
    for poly, _ in polys:
        apex = poly[2]
        assert apex[0] > np.interp(apex[1], line[::-1, 1], line[::-1, 0])     # every triangle is east of the line


def test_draw_analysis_runs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = fronts.Analysis(datetime(2026, 1, 1, tzinfo=UTC), "WPC", (fronts.Center("L", 40.5, 12.0, 996.0), fronts.Center("H", 90.0, 12.0, 1030.0)),
                         (fronts.Front("cold", ((40.0, 10.0), (40.0, 14.0))), fronts.Front("trough", ((41.0, 10.0), (41.0, 14.0)))))
    fig, ax = plt.subplots()
    symbols.draw_analysis(ax, an, _flat, (9e5, 15e5, 3.5e6, 4.5e6), "x")
    texts = [t.get_text() for t in ax.texts] + [t.get_text() for t in ax.get_children() if hasattr(t, "get_text")]
    assert "L" in texts and "996" in texts and "H" not in texts               # the high at 90 N is off the map
    plt.close(fig)


# -------------------------------------------------------------------------------------------------------------- wiring
def test_surface_analysis_variable_is_wired():
    var = PANEL_VARIABLES["sfcwpc"]
    assert var.overlay == "wpc" and not var.changes and var.requires == ("mslp",)
    assert var.labeler(1013.0) == ""                                         # no station values over the fronts map
    assert [k for k, v in VARIABLES.items() if v.overlay] == ["sfcwpc"]
    assert 0 in hours_needed()["pressure"]
