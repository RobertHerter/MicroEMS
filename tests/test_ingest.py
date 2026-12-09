"""Tests der Ingest-API (externe Einspeisung) + No-op-Repository (ohne InfluxDB)."""
from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from ems import ingest
from ems.influx import NoOpRepository, make_repository
from ems.local_history import (read_actual, read_house_load, read_pv_forecast)
from tests.test_synthetic import make_config

UTC = "UTC"
TZ = "Europe/Berlin"


def _cfg(tmp_path):
    c = make_config()
    c.e3dc_rscp.history_db_path = str(tmp_path / "h.sqlite")
    return c


def test_live_cache_set_get_and_expiry():
    ingest._live.clear()
    ingest.set_live({"soc_percent": 55.0, "pv_w": 1200.0, "house_load_w": 800.0,
                     "grid_w": -400.0, "battery_w": 400.0, "ignored": 1})
    assert ingest.get_live() == {"soc_percent": 55.0, "pv_w": 1200.0,
                                 "house_load_w": 800.0, "grid_w": -400.0,
                                 "battery_w": 400.0}
    assert ingest.get_live(max_age_s=-1.0) is None      # abgelaufen


def test_ingest_house_load(tmp_path):
    c = _cfg(tmp_path)
    msg = ingest.ingest(c, "house_load", {"values": {
        "2026-07-11T10:00:00+00:00": 500.0, "2026-07-11T10:15:00+00:00": 600.0}})
    assert "2 Fenster" in msg
    s = read_house_load(c.e3dc_rscp.history_db_path,
                        pd.Timestamp("2026-07-11 09:00", tz=UTC),
                        pd.Timestamp("2026-07-11 12:00", tz=UTC), TZ)
    assert len(s) == 2 and s.iloc[0] == 500.0


def test_ingest_actuals_and_pv_forecast(tmp_path):
    c = _cfg(tmp_path)
    db = c.e3dc_rscp.history_db_path
    ingest.ingest(c, "actuals", {"values": {"2026-07-11T10:00:00+00:00": {
        "pv_w": 1000, "house_w": 500, "grid_w": -200, "battery_w": 300, "soc": 60}}})
    a = read_actual(db, "pv_w", pd.Timestamp("2026-07-11 09:00", tz=UTC),
                    pd.Timestamp("2026-07-11 12:00", tz=UTC), TZ)
    assert a.iloc[0] == 1000.0
    ingest.ingest(c, "pv_forecast", {"source": "ext", "values": {
        "2026-07-11T10:00:00+00:00": {"pv_w": 2000, "pv10_w": 1500, "pv90_w": 2500}}})
    pv = read_pv_forecast(db, pd.Timestamp("2026-07-11 09:00", tz=UTC),
                          pd.Timestamp("2026-07-11 11:00", tz=UTC), TZ, 15, "sum", "pv")
    assert pv.dropna().iloc[0] == 2000.0


def test_ingest_normalizes_naive_ts_to_utc(tmp_path):
    c = _cfg(tmp_path)
    ingest.ingest(c, "spot", {"values": {"2026-07-11T10:00:00": 12.5}})
    con = sqlite3.connect(c.e3dc_rscp.history_db_path)
    ts = con.execute("SELECT ts FROM spot_price").fetchone()[0]
    con.close()
    assert ts == "2026-07-11T10:00:00+00:00"


def test_ingest_unknown_kind_raises(tmp_path):
    with pytest.raises(KeyError):
        ingest.ingest(_cfg(tmp_path), "bogus", {})


def test_noop_repository_when_influx_disabled():
    c = make_config()
    c.influxdb.enabled = False
    repo = make_repository(c)
    assert isinstance(repo, NoOpRepository)
    assert repo.signal_available("battery_soc") is False
    assert repo.read_scalar_latest("battery_soc", None, None) is None
    assert repo.read_slots("battery_soc", None, None).empty
    repo.write_frame("control_table", None)          # no-op, kein Fehler
    assert repo.read_slots_output("predicted_state", "x", None, None) is None
    repo.close()


def test_last_control_roundtrip_and_types(tmp_path):
    """Sofort-Reapply: aktueller Steuerbefehl wird gesichert und beim Start
    wieder gelesen (numerische + bool-Felder; genau EINE Zeile)."""
    import pandas as pd
    from ems.local_history import write_last_control, read_last_control
    db = str(tmp_path / "h.sqlite")
    ts = pd.Timestamp("2026-07-20 11:30", tz="Europe/Berlin")
    cmd = {"batt_charge_limit_w": 5000.0, "batt_discharge_limit_w": 12000.0,
           "batt_grid_charge_w": 0.0, "charge_limited": True,
           "discharge_limited": False}
    write_last_control(db, ts, cmd)
    # zweiter Schreibvorgang überschreibt (nur eine Zeile)
    write_last_control(db, ts + pd.Timedelta(minutes=15),
                       {**cmd, "batt_charge_limit_w": 3000.0})
    r_ts, r_cmd = read_last_control(db, "Europe/Berlin")
    assert r_ts == ts + pd.Timedelta(minutes=15)
    assert r_cmd["batt_charge_limit_w"] == 3000.0
    assert r_cmd["charge_limited"] == 1.0 and r_cmd["discharge_limited"] == 0.0


def test_read_last_control_empty(tmp_path):
    from ems.local_history import read_last_control
    ts, cmd = read_last_control(str(tmp_path / "empty.sqlite"), "Europe/Berlin")
    assert ts is None and cmd is None


def test_control_verification_roundtrip(tmp_path):
    from ems.local_history import (read_latest_control_verification,
                                   write_control_verification)
    db = str(tmp_path / "history.sqlite")
    status = {
        "checked_at": "2026-07-20T12:30:00+00:00",
        "ok": False, "state": "mismatch", "mode": "limits",
        "message": "Ladelimit abweichend",
        "expected": {"max_charge_w": 1200},
        "actual": {"max_charge_w": 2500},
    }
    write_control_verification(db, status)
    read = read_latest_control_verification(db, "Europe/Berlin")
    assert read["ok"] is False and read["state"] == "mismatch"
    assert read["expected"]["max_charge_w"] == 1200


# ---- Eingangspruefung (Pruefung vom 09.12.2026) -------------------------- #
JETZT = pd.Timestamp.now(tz="UTC").floor("15min")
T = JETZT.isoformat()


def _zeilen(c, tabelle):
    con = sqlite3.connect(c.e3dc_rscp.history_db_path)
    try:
        return con.execute(f"SELECT * FROM {tabelle}").fetchall()
    except sqlite3.OperationalError:
        return []
    finally:
        con.close()


@pytest.mark.parametrize("kind,wert", [
    ("house_load", float("nan")), ("house_load", float("inf")),
    ("house_load", 1e300), ("house_load", -5e9), ("house_load", "abc"),
    ("temperature", float("nan")), ("temperature", 900.0),
    ("spot", float("nan")), ("spot", 1e9),
])
def test_ingest_rejects_implausible_values(tmp_path, kind, wert):
    c = _cfg(tmp_path)
    with pytest.raises(ValueError):
        ingest.ingest(c, kind, {"values": {T: wert}})
    tabelle = {"house_load": "house_load", "temperature": "temperature",
               "spot": "spot_price"}[kind]
    assert _zeilen(c, tabelle) == []


@pytest.mark.parametrize("ts", ["9999-12-31T23:45Z", "1677-01-01", "0001-01-01",
                                "kein datum", ""])
def test_ingest_rejects_timestamps_far_from_now(tmp_path, ts):
    """Sonst liess sich Historie beliebig weit vor- und zurueckschreiben;
    last_timestamp() lieferte danach das Jahr 9999."""
    c = _cfg(tmp_path)
    with pytest.raises(ValueError):
        ingest.ingest(c, "house_load", {"values": {ts: 500.0}})
    assert _zeilen(c, "house_load") == []


def test_ingest_actuals_are_converted_and_all_or_nothing(tmp_path):
    """Ein Textwert landete als TEXT in actuals.pv_w - read_actual scheiterte
    danach fuer jedes Fenster mit dieser Zeile (Ersparnis-Tracking,
    Sonntagslauf, PV-Quellenwahl)."""
    c = _cfg(tmp_path)
    zweite = (JETZT + pd.Timedelta(minutes=15)).isoformat()
    with pytest.raises(ValueError):
        ingest.ingest(c, "actuals", {"values": {
            T: {"pv_w": 1000, "soc": 60},
            zweite: {"pv_w": "abc", "soc": 61}}})
    assert _zeilen(c, "actuals") == []            # auch die gute Zeile nicht
    with pytest.raises(ValueError):
        ingest.ingest(c, "actuals", {"values": {T: {"pv_w": 1, "soc": 250}}})
    ingest.ingest(c, "actuals", {"values": {T: {"pv_w": "1000.5", "soc": 60}}})
    zeile = _zeilen(c, "actuals")[0]
    assert zeile[1] == 1000.5 and isinstance(zeile[1], float)


def test_ingest_live_rejects_non_finite_values():
    ingest._live.clear()
    with pytest.raises(ValueError):
        ingest.set_live({"soc_percent": float("nan"), "pv_w": 100.0})
    with pytest.raises(ValueError):
        ingest.set_live({"soc_percent": 140.0})
    assert ingest.get_live() is None


def test_ingest_pv_forecast_protects_internal_sources(tmp_path):
    """source war freier Text: ein Client konnte die Cache-Zeilen echter
    Quellen (pvmodel:Ost, Solcast-Resource) ueberschreiben."""
    c = _cfg(tmp_path)
    werte = {"values": {T: {"pv_w": 2000}}}
    for quelle in ("pvmodel:Ost", "pvlib", "solcast", "x" * 80, "a b", ""):
        with pytest.raises(ValueError):
            ingest.ingest(c, "pv_forecast", {"source": quelle, **werte})
    assert _zeilen(c, "pv_forecast") == []
    assert "1 Werte" in ingest.ingest(c, "pv_forecast", {"source": "ext", **werte})


def test_ingest_pv_forecast_checks_everything_before_writing(tmp_path):
    """Frueher stand der Cache schon, wenn issue_time abgelehnt wurde - und
    mit einem frei gewaehlten issue_time liessen sich Zeilen in das
    unveraenderliche Archiv setzen (2099 als "juengster Stand")."""
    c = _cfg(tmp_path)
    werte = {"source": "ext", "values": {T: {"pv_w": 2000}}}
    for stand in ("2099-01-01T00:00:00Z", "unsinn"):
        with pytest.raises(ValueError):
            ingest.ingest(c, "pv_forecast", {**werte, "issue_time": stand})
    assert _zeilen(c, "pv_forecast") == []
    assert _zeilen(c, "pv_forecast_archive") == []


def test_ingest_missing_field_is_a_value_error_not_unknown_kind(tmp_path):
    """KeyError meldete der Server als 404 "Unbekannter Ingest-Typ"."""
    c = _cfg(tmp_path)
    with pytest.raises(ValueError):
        ingest.ingest(c, "pv_forecast",
                      {"source": "ext", "values": {T: {"pv10_w": 5}}})
    with pytest.raises(ValueError):
        ingest.ingest(c, "house_load", ["keine", "zuordnung"])
