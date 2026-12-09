"""Surface chart: METAR decoding, station symbols, selection and an offline build."""
import json
from datetime import datetime, timezone

import numpy as np

from rtma_viewer import build, chart, fronts, metar, testing

T = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)
STAMP = datetime(2026, 12, 8, 23, 54, tzinfo=timezone.utc)


def ob(raw):
    return metar.decode(raw, STAMP)


def test_decode_us_report():
    o = ob("KBOS 082354Z 31003KT 10SM CLR 06/M03 A3008 RMK AO2 SLP186 T00561033")
    assert (o.icao, o.time) == ("KBOS", STAMP)
    assert (o.wind_dir, o.wind_kt, o.gust_kt) == (310, 3, None)
    assert o.visibility_mi == 10 and o.cover == "CLR" and o.ceiling_ft is None
    assert (o.temp_c, o.dewpoint_c) == (5.6, -3.3)          # the tenths in the remarks
    assert o.altimeter_inhg == 30.08 and o.flight_category == "VFR"


def test_decode_canadian_snow_report():
    o = ob("CYMT 090000Z AUTO 25008G17KT 9SM -SN OVC030 M09/M11 A2984 RMK SLP137")
    assert o.time == T                                       # the day after the file stamp
    assert (o.wind_dir, o.wind_kt, o.gust_kt) == (250, 8, 17)
    assert o.weather == ("-SN",) and o.cover == "OVC" and o.ceiling_ft == 3000
    assert (o.temp_c, o.dewpoint_c) == (-9, -11) and o.flight_category == "MVFR"


def test_decode_fractions_calm_variable_and_obscured():
    o = ob("METAR KXXX 082354Z 00000KT 1 1/2SM BR VV004 01/01 A2999")
    assert o.visibility_mi == 1.5 and o.wind_kt == 0 and o.wind_dir is None
    assert o.cover == "VV" and o.ceiling_ft == 400 and o.flight_category == "LIFR"
    o = ob("KXXX 082354Z VRB04KT M1/4SM FZFG BKN008 OVC020 M02/M02 A2999")
    assert o.wind_dir is None and o.wind_kt == 4 and o.visibility_below
    assert o.ceiling_ft == 800 and o.cover == "OVC"
    assert chart.visibility_text(o) == "<1/4"


def test_missing_groups_stay_missing():
    o = ob("CWNZ 082354Z AUTO 22002KT M07/M08 RMK AO1")
    assert o.visibility_mi is None and o.cover is None and o.altimeter_inhg is None and o.flight_category is None


def test_cycle_file_picks_the_report_nearest_the_chart_time():
    text = "\n".join(["2026/12/08 23:45", "KBOS 082345Z 31003KT 10SM CLR 07/M03 A3007", "",
                      "2026/12/08 23:54", "KBOS 082354Z 31003KT 10SM CLR 06/M03 A3008", "",
                      "2026/12/09 00:30", "KBOS 090030Z 31003KT 10SM CLR 05/M03 A3009", "",
                      "2026/12/08 00:00", "KPWM 080000Z 31003KT 10SM CLR 05/M03 A3009", ""])   # yesterday's
    got = metar.parse_cycle(text, T, ["KBOS", "KPWM"])
    assert list(got) == ["KBOS"] and got["KBOS"].altimeter_inhg == 30.08


def test_weather_symbols():
    assert chart.weather_symbols(["-SN"]) == "∗∗"
    assert chart.weather_symbols(["+RA", "BR"]) == "•••"
    assert chart.weather_symbols(["-FZDZ"]) == "∾,"
    assert chart.weather_symbols(["BR"]) == "="
    assert chart.weather_symbols(["VCSH"]) == ""
    assert chart.weather_symbols(["-SN", "-SN", "DRSN"]) == "∗∗"
    assert chart.weather_symbols(["BLSN"]) == ""


def test_wind_barbs():
    west = np.array([-1.0, 0.0])
    count = lambda kt: tuple(map(len, chart.barb_segments(kt, west)))      # (lines incl. the staff, flags)
    assert count(2) == (1, 0) and count(5) == (2, 0) and count(10) == (2, 0)
    assert count(25) == (4, 0) and count(65) == (3, 1)
    lines, _ = chart.barb_segments(10, west)
    assert lines[1][1][1] > 0                             # a west wind's barb points north (Northern Hemisphere)


def test_plots_do_not_collide_or_cover_pressure_centres():
    obs = metar.parse_cycle(testing.demo_metars(T), T, [s[0] for s in chart.stations()])
    chosen = chart.select(obs)
    assert len(chosen) > 35
    sx, sy = chart.SEP_IN[0] * chart.M_PER_IN, chart.SEP_IN[1] * chart.M_PER_IN
    for i, a in enumerate(chosen):
        assert all(((a[3] - b[3]) / sx) ** 2 + ((a[4] - b[4]) / sy) ** 2 >= 1 for b in chosen[:i])
    boston = next(s for s in chart.stations() if s[0] == "KBOS")
    covered = chart.select(obs, centers=[fronts.Center("L", boston[1], boston[2], 1000)])
    assert "KBOS" not in [c[0] for c in covered]


def test_pressure_analysis():
    lat, lon, mb = chart.pressure_analysis(testing.FakeS3(datetime(2026, 12, 9, 3, tzinfo=timezone.utc)), T)
    assert mb.shape == lat.shape and 960 < mb.min() < mb.max() < 1040


def test_demo_build_of_the_chart(tmp_path):
    rc = build.main(["--demo", "--products", "sfc", "--now", "2026-12-09T03:10:00Z", "--dpi", "100",
                     "--out", str(tmp_path / "public"), "--cache", str(tmp_path / "cache")])
    assert rc == 0
    p = json.loads((tmp_path / "public" / "data.json").read_text())["products"]["sfc"]
    assert p["status"] == "ok" and p["kind"] == "chart" and p["cycle"] == "2026-12-09T00:00:00Z"
    assert [v["key"] for v in p["variables"]] == [f"t{3 * k}" for k in range(7)]
    for v in p["variables"]:
        panel = p["panels"][v["key"]]["0"]
        assert panel["plotted"] > 35 and (tmp_path / "public" / panel["file"]).stat().st_size > 20_000
        assert (tmp_path / "public" / panel["thumb"]).exists()
