"""Tests des Tarifmodells (Spot -> Bezugspreis) inkl. §14a-Fensterlogik."""
from __future__ import annotations

import pandas as pd

from ems import energycharts, tariff
from ems.config import parse_grid_fee_windows, parse_tariff_periods
from ems.local_history import read_spot, write_spot


def _cfg(**tkw):
    from tests.test_synthetic import make_config
    c = make_config()
    c.tariff.enabled = True
    for k, v in tkw.items():
        setattr(c.tariff, k, v)
    return c


def test_energycharts_to_map():
    # EUR/MWh -> ct/kWh (/10); None übersprungen
    payload = {"unix_seconds": [1720476000, 1720476900],
               "price": [119.71, None]}
    m = energycharts._to_map(payload)
    assert len(m) == 1
    (k, v), = m.items()
    assert abs(v - 11.971) < 1e-9
    assert k.endswith("+00:00")


def test_apply_tariff_dynamic_formula():
    """netto = spot*(1+auf%) + marge + abgaben + netz; brutto = netto*(1+MwSt)."""
    cfg = _cfg(type="dynamic", markup_percent=10.0, markup_ct_kwh=1.0,
               levies_ct_kwh=5.0, vat_percent=19.0,
               grid_fee_mode="static", grid_fee_ct_kwh=8.0)
    idx = pd.date_range("2026-01-01 10:00", periods=2, freq="15min", tz="Europe/Berlin")
    spot = pd.Series([10.0, 20.0], index=idx)
    out = tariff.apply_tariff(spot, cfg)
    # 10*1.1 + 1 + 5 + 8 = 25 -> *1.19 = 29.75
    assert abs(out.iloc[0] - 29.75) < 1e-6
    # 20*1.1 + 1 + 5 + 8 = 36 -> *1.19 = 42.84
    assert abs(out.iloc[1] - 42.84) < 1e-6


def test_apply_tariff_preserves_nan():
    cfg = _cfg(type="dynamic", grid_fee_mode="included")
    idx = pd.date_range("2026-01-01 10:00", periods=2, freq="15min", tz="Europe/Berlin")
    out = tariff.apply_tariff(pd.Series([10.0, float("nan")], index=idx), cfg)
    assert not pd.isna(out.iloc[0]) and pd.isna(out.iloc[1])


def test_price_series_complete_outage_uses_safe_fallback(tmp_path):
    from ems.main import _price_series
    from tests.test_synthetic import make_config
    cfg = make_config()
    cfg.tariff.enabled = True
    cfg.tariff.type = "dynamic"
    cfg.tariff.fixed_ct_kwh = 31.5
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "empty.sqlite")
    now = pd.Timestamp("2026-07-01 12:00", tz=cfg.general.timezone)
    idx = pd.date_range(now, periods=16, freq="15min")
    out = _price_series(None, cfg, idx, now)
    assert out.notna().all() and (out == 31.5).all()


def test_fixed_tariff_constant():
    cfg = _cfg(type="fixed", fixed_ct_kwh=34.0)
    idx = pd.date_range("2026-01-01 10:00", periods=3, freq="15min", tz="Europe/Berlin")
    out = tariff.apply_tariff(pd.Series([1.0, 2.0, 3.0], index=idx), cfg)
    assert (out == 34.0).all()


def test_14a_windows_hours_and_wrap():
    windows = parse_grid_fee_windows([
        {"ct_kwh": 12.0, "hours": ["16-20"]},          # HT nachmittags
        {"ct_kwh": 3.0, "hours": ["0-6"], "date_from": "11-01", "date_to": "02-28"},  # NT Winter-Nacht
    ])
    cfg = _cfg(type="dynamic", vat_percent=0.0, grid_fee_mode="14a",
               grid_fee_default_ct_kwh=8.0, grid_fee_windows=windows)
    # 17:00 -> HT 12; 03:00 im Januar -> Winter-NT 3; 12:00 -> Default 8
    idx = pd.to_datetime(["2026-01-15 17:00", "2026-01-15 03:00", "2026-01-15 12:00"]
                         ).tz_localize("Europe/Berlin")
    fee = tariff.grid_fee_series(idx, cfg.tariff)
    assert list(fee) == [12.0, 3.0, 8.0]
    # 03:00 im Juli fällt NICHT in den Winter-Datumsbereich -> Default
    jul = pd.to_datetime(["2026-07-15 03:00"]).tz_localize("Europe/Berlin")
    assert tariff.grid_fee_series(jul, cfg.tariff).iloc[0] == 8.0


def test_hours_range_parse():
    from ems.config import _parse_hours
    assert _parse_hours(["16-20"]) == [16, 17, 18, 19]
    assert _parse_hours([22, "6-9"]) == [6, 7, 8, 22]
    assert _parse_hours("22-2") == [0, 1, 22, 23]      # Wrap über Mitternacht


def test_read_spot_roundtrip_and_hold(tmp_path):
    """Stündliche Spot-Werte werden beim Auslesen auf 15-min gehalten; nach dem
    letzten Punkt bleibt NaN (löst Schätzung aus)."""
    db = str(tmp_path / "s.sqlite")
    base = pd.Timestamp("2026-01-01 00:00", tz="UTC")
    mapping = {(base + pd.Timedelta(hours=i)).isoformat(): 10.0 + i for i in range(3)}
    assert write_spot(db, mapping) == 3
    tz = "Europe/Berlin"
    # 4 Stunden Grid ab base; letzter Spot bei +2h -> +2h15..+2h45 gehalten, danach NaN
    s = read_spot(db, base.tz_convert(tz), (base + pd.Timedelta(hours=4)).tz_convert(tz),
                  tz, 15)
    assert len(s) == 16
    assert abs(s.iloc[0] - 10.0) < 1e-9          # 00:00
    assert abs(s.iloc[4] - 11.0) < 1e-9          # +1h gehalten
    assert abs(s.iloc[8] - 12.0) < 1e-9          # +2h
    assert abs(s.iloc[11] - 12.0) < 1e-9         # +2h45 noch gehalten
    assert pd.isna(s.iloc[12])                   # danach NaN


def test_read_spot_native_15min_does_not_extend_past_last_value(tmp_path):
    """Regression: Energy-Charts liefert die jüngste Historie bereits nativ
    15-min-genau. Das alte ffill(limit=spl-1) hielt den letzten ECHTEN 15-min-
    Wert fälschlich 3 weitere Slots (bis zu 45 min) über das reale Datenende
    hinaus - z.B. 23:45 heute erschien dann bis 00:30 morgen "gültig". Bei
    lückenlosen 15-min-Quelldaten darf NACH dem letzten Wert sofort NaN stehen."""
    db = str(tmp_path / "s15.sqlite")
    base = pd.Timestamp("2026-01-01 22:00", tz="UTC")   # = 23:00 CET
    mapping = {(base + pd.Timedelta(minutes=15 * i)).isoformat(): 20.0 + i
               for i in range(4)}                        # 23:00, 23:15, 23:30, 23:45
    assert write_spot(db, mapping) == 4
    tz = "Europe/Berlin"
    s = read_spot(db, base.tz_convert(tz), (base + pd.Timedelta(hours=2)).tz_convert(tz),
                  tz, 15)
    last_real = s.dropna().index[-1]
    assert last_real.strftime("%H:%M") == "23:45", \
        f"letzter echter Wert sollte 23:45 sein, ist {last_real}"
    assert pd.isna(s[s.index > last_real]).all(), \
        "Slots nach dem letzten echten 15-min-Wert dürfen nicht gehalten werden"


def test_read_spot_signal_keeps_raw_sign_separate_from_retail(tmp_path):
    cfg = _cfg(type="dynamic", markup_ct_kwh=20.0, vat_percent=19.0)
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "spot.sqlite")
    start = pd.Timestamp("2026-01-01 00:00", tz="UTC")
    write_spot(cfg.e3dc_rscp.history_db_path, {start.isoformat(): -2.0})
    end = start + pd.Timedelta(hours=1)
    raw = tariff.read_spot_signal(cfg, None, start, end)
    retail = tariff.read_price_signal(cfg, None, start, end)
    assert raw.iloc[0] == -2.0
    assert retail.iloc[0] > 0.0


# Tarif 2026 -> 2027, wie er an der Anlage hinterlegt ist
_ALT = dict(type="dynamic", markup_percent=0.0, markup_ct_kwh=2.05,
            levies_ct_kwh=6.36, vat_percent=19.0, grid_fee_mode="14a",
            grid_fee_default_ct_kwh=4.72)
_NEU = {"valid_from": "2027-01-01", "markup_ct_kwh": 2.09, "levies_ct_kwh": 5.04,
        "grid_fee_default_ct_kwh": 5.51,
        "grid_fee_windows": [{"ct_kwh": 8.74, "months": [4, 5, 6, 7, 8, 9],
                              "hours": ["18-21"]}]}


def _zeitraum_cfg(*perioden):
    alt = parse_grid_fee_windows([{"ct_kwh": 9.03, "months": [4, 5, 6, 7, 8, 9],
                                   "hours": ["17-22"]}])
    return _cfg(**_ALT, grid_fee_windows=alt,
                periods=parse_tariff_periods(list(perioden)))


def test_tariff_period_switches_at_local_midnight():
    """Ein Plan ueber den Stichtag hinweg rechnet beide Tarife - die Grenze ist
    lokale Mitternacht, auch bei UTC-Index (23:00 UTC = 00:00 Berlin)."""
    cfg = _zeitraum_cfg(_NEU)
    alt, neu = (10 + 2.05 + 6.36 + 4.72) * 1.19, (10 + 2.09 + 5.04 + 5.51) * 1.19
    for tz in ("Europe/Berlin", "UTC"):
        idx = pd.date_range("2026-12-31 23:30", periods=4, freq="15min",
                            tz="Europe/Berlin").tz_convert(tz)
        out = tariff.apply_tariff(pd.Series(10.0, index=idx), cfg)
        assert out.index.equals(idx)
        assert out.round(6).tolist() == [round(x, 6) for x in (alt, alt, neu, neu)]


def test_tariff_period_replaces_windows_and_keeps_the_past():
    cfg = _zeitraum_cfg(_NEU)

    def netz(ts):
        idx = pd.DatetimeIndex([pd.Timestamp(ts, tz="Europe/Berlin")])
        t = tariff.tariff_at(cfg.tariff, idx[0].date())
        return float(tariff.grid_fee_series(idx, t).iloc[0])

    assert netz("2026-07-01 17:30") == 9.03      # 2026: Hochlast 17-22
    assert netz("2027-07-01 17:30") == 5.51      # 2027: erst ab 18 Uhr
    assert netz("2027-07-01 18:30") == 8.74
    assert netz("2027-07-01 21:00") == 5.51
    assert cfg.tariff.markup_ct_kwh == 2.05      # Grundblock unveraendert


def test_tariff_periods_inherit_from_the_previous_one_and_keep_nan():
    cfg = _zeitraum_cfg({"valid_from": "2028-01-01", "levies_ct_kwh": 7.0}, _NEU)
    t = tariff.tariff_at(cfg.tariff, pd.Timestamp("2028-02-01").date())
    assert (t.levies_ct_kwh, t.markup_ct_kwh) == (7.0, 2.09)
    idx = pd.date_range("2026-12-31 23:45", periods=2, freq="15min", tz="Europe/Berlin")
    out = tariff.apply_tariff(pd.Series([float("nan"), 10.0], index=idx), cfg)
    assert pd.isna(out.iloc[0]) and not pd.isna(out.iloc[1])


def test_tariff_periods_reject_bad_dates():
    import pytest
    for schlecht in ([{"markup_ct_kwh": 1.0}], [{"valid_from": "0.10.2027"}],
                     [_NEU, _NEU], [{"valid_from": "2027-01-01", "grid_fee_mode": "x"}]):
        with pytest.raises(ValueError, match="tariff.periods"):
            parse_tariff_periods(schlecht)
