"""MRMS Pass 2 and Stage IV totals, against the synthetic feeds in rtma_viewer.testing (offline)."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import shapely

from rtma_viewer import build, qpe, testing
from rtma_viewer.config import _mm_to_in

NOW = datetime(2026, 12, 9, 15, 40, tzinfo=timezone.utc)
LAND = shapely.box(-73.0, 41.5, -67.0, 47.0)
H = timedelta(hours=1)


def expected(grid, end, hours):
    """Inches on the window grid from the synthetic hourly precipitation."""
    mm = sum(testing.qpe_hour_mm(end - i * H) for i in range(hours))
    return _mm_to_in(mm[grid.slices])


def test_urls():
    t = datetime(2026, 12, 9, 1, tzinfo=timezone.utc)
    assert qpe.mrms_key(1, t) == ("CONUS/MultiSensor_QPE_01H_Pass2_00.00/20261209/"
                                  "MRMS_MultiSensor_QPE_01H_Pass2_00.00_20261209-010000.grib2.gz")
    assert qpe.st4_url(6, t.replace(hour=0)).endswith("/pcpanl.20261209/st4_conus.2026120900.06h.grb2")


def test_mrms_parts_add_up_to_their_period():
    assert tuple(qpe.MRMS_PARTS) == qpe.PERIODS
    for hours, parts in qpe.MRMS_PARTS.items():
        covered = sorted(back + i for acc, back in parts for i in range(acc))
        assert covered == list(range(hours))


def test_mrms_totals():
    got = qpe.load_mrms(testing.FakeS3(NOW), NOW)
    assert got.end == datetime(2026, 12, 9, 14, tzinfo=timezone.utc)
    for hours in qpe.PERIODS:
        data, have = got.totals[hours]
        assert have == hours
        np.testing.assert_allclose(data, expected(got.grid, got.end, hours), atol=0.003)


def test_mrms_missing_file_blanks_only_the_periods_that_need_it():
    # the 12 h file ending 24 h before the end time is only used by the 36 h total
    got = qpe.load_mrms(testing.FakeS3(NOW, missing={("mrms12", 25)}), NOW)
    assert got.totals[36] is None
    assert all(got.totals[h] is not None for h in qpe.PERIODS if h != 36)


def test_mrms_waits_for_a_complete_hour():
    got = qpe.load_mrms(testing.FakeS3(NOW, missing={("mrms72", 1)}), NOW)
    assert got.end == datetime(2026, 12, 9, 13, tzinfo=timezone.utc)
    assert all(got.totals[h] is not None for h in qpe.PERIODS)


def test_stage4_totals(tmp_path):
    got = qpe.load_stage4(tmp_path, LAND, NOW, testing.FakeS3(NOW).fetch_url)
    assert got.end == datetime(2026, 12, 9, 13, tzinfo=timezone.utc)
    for hours in qpe.PERIODS:
        data, have = got.totals[hours]
        assert have == hours
        np.testing.assert_allclose(data, expected(got.grid, got.end, hours), atol=0.003)


def test_stage4_uses_hourly_files_when_a_6h_file_is_missing(tmp_path):
    # no 6 h file ending 12Z (3 h before NOW), so those hours come from the 1 h files
    got = qpe.load_stage4(tmp_path, LAND, NOW, testing.FakeS3(NOW, missing={("st4_6", 3)}).fetch_url)
    data, have = got.totals[24]
    assert have == 24
    np.testing.assert_allclose(data, expected(got.grid, got.end, 24), atol=0.003)


def test_stage4_counts_missing_hours(tmp_path):
    # neither the 1 h nor the 6 h file ending 00Z exists: that one hour is lost, the other five come from 1 h files
    got = qpe.load_stage4(tmp_path, LAND, NOW, testing.FakeS3(NOW, missing={("st4_1", 15), ("st4_6", 15)}).fetch_url)
    assert {h: got.totals[h][1] for h in qpe.PERIODS} == {1: 1, 2: 2, 6: 6, 12: 12, 24: 23, 36: 35, 48: 47, 72: 71}


def test_stage4_rejects_a_file_that_does_not_cover_new_england(tmp_path):
    def holes(url):
        end = datetime.strptime(url.split("st4_conus.")[1][:10], "%Y%m%d%H").replace(tzinfo=timezone.utc)
        if end > NOW - 2 * H:
            return None
        mm = testing.qpe_hour_mm(end).copy()
        if end == datetime(2026, 12, 9, 13, tzinfo=timezone.utc):
            mm[:, : mm.shape[1] // 2] = np.nan
        return testing.latlon_message(mm, end)

    got = qpe.load_stage4(tmp_path, LAND, NOW, holes)
    assert got.end == datetime(2026, 12, 9, 12, tzinfo=timezone.utc)


def test_stage4_falls_back_to_its_cache_when_the_server_is_down(tmp_path):
    first = qpe.load_stage4(tmp_path, LAND, NOW, testing.FakeS3(NOW).fetch_url)
    again = qpe.load_stage4(tmp_path, LAND, NOW, lambda url: None)
    assert again.end == first.end and again.bytes_downloaded == 0
    np.testing.assert_allclose(again.totals[72][0], first.totals[72][0])


def test_demo_build_of_the_precipitation_products(tmp_path):
    rc = build.main(["--demo", "--products", "mrms,st4", "--now", "2026-12-09T15:40:00Z", "--out", str(tmp_path / "public"),
                     "--cache", str(tmp_path / "cache")])
    assert rc == 0
    data = json.loads((tmp_path / "public" / "data.json").read_text())
    for key in ("mrms", "st4"):
        p = data["products"][key]
        assert p["status"] == "ok" and p["kind"] == "qpe"
        assert [v["key"] for v in p["variables"]] == [f"qpe{h}" for h in qpe.PERIODS]
        for v in p["variables"]:
            panel = p["panels"][v["key"]]["0"]
            assert (tmp_path / "public" / panel["file"]).stat().st_size > 10_000
            assert panel["hours"] == panel["period"]
