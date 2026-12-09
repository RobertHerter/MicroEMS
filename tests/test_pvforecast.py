"""Tests der freien pvlib-PV-Ertragsprognose (ems/pvforecast.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pvlib")

from ems import local_history, pvforecast
from ems.config import PvArray, PvModelConfig, WeatherConfig
from tests.test_synthetic import make_config

UTC_DAY = pd.date_range("2026-07-15 00:00", "2026-07-15 23:00", freq="1h", tz="UTC")


def _maps(ghi_peak=850.0, temp=25.0):
    hour = UTC_DAY.hour + UTC_DAY.minute / 60.0
    ghi = np.clip(ghi_peak * np.exp(-((hour - 11) ** 2) / 9), 0, None)
    dni = np.clip(0.88 * ghi_peak * np.exp(-((hour - 11) ** 2) / 10), 0, None)
    dhi = np.clip(0.25 * ghi, 0, None)

    def m(vals):
        return {t.isoformat(): float(v) for t, v in zip(UTC_DAY, vals)}
    return {"shortwave_radiation": m(ghi), "direct_normal_irradiance": m(dni),
            "diffuse_radiation": m(dhi),
            "temperature_2m": m(np.full(len(UTC_DAY), temp)),
            "wind_speed_10m": m(np.full(len(UTC_DAY), 2.0))}


def _cfg(arrays, **pm):
    cfg = make_config()
    cfg.weather = WeatherConfig(enabled=True)
    cfg.general.latitude, cfg.general.longitude = 47.85, 12.07
    cfg.pv_model = PvModelConfig(enabled=True, arrays=arrays, **pm)
    return cfg


def _peak_hour_local(series):
    ts = pd.to_datetime(list(series), utc=True).tz_convert("Europe/Berlin")
    vals = np.array([v[0] for v in series.values()])
    return ts[int(np.argmax(vals))].hour


def test_orientation_shifts_peak_time():
    """Ost-Array spitzt früher als West-Array (POA-Transposition wirkt)."""
    cfg = _cfg([PvArray("Ost", 5.0, 30, 90), PvArray("West", 5.0, 30, 270)])
    out = pvforecast.compute(cfg, _maps())
    assert _peak_hour_local(out["pvmodel:Ost"]) < _peak_hour_local(out["pvmodel:West"])


def test_yield_scales_with_kwp():
    cfg1 = _cfg([PvArray("A", 5.0, 30, 180)])
    cfg2 = _cfg([PvArray("A", 10.0, 30, 180)])
    e1 = sum(v[0] for v in pvforecast.compute(cfg1, _maps())["pvmodel:A"].values())
    e2 = sum(v[0] for v in pvforecast.compute(cfg2, _maps())["pvmodel:A"].values())
    assert abs(e2 - 2 * e1) < 0.02 * e2, "Ertrag nicht linear in kWp"


def test_night_is_zero_and_bands_ordered():
    cfg = _cfg([PvArray("S", 5.0, 30, 180)], p10_uncertainty=0.35,
               p90_uncertainty=0.15)
    out = pvforecast.compute(cfg, _maps())["pvmodel:S"]
    for ts, (pv, p10, p90) in out.items():
        assert p10 <= pv <= p90 + 1e-9
        h = pd.Timestamp(ts).tz_convert("Europe/Berlin").hour
        if h < 4 or h > 22:
            assert pv < 1.0, f"Nacht {h}h liefert {pv:.0f} W"
    assert max(v[0] for v in out.values()) > 2000.0    # tagsüber realer Ertrag


def test_system_loss_reduces_yield():
    base = _cfg([PvArray("S", 5.0, 30, 180)], system_loss=0.0)
    lossy = _cfg([PvArray("S", 5.0, 30, 180)], system_loss=0.20)
    eb = sum(v[0] for v in pvforecast.compute(base, _maps())["pvmodel:S"].values())
    el = sum(v[0] for v in pvforecast.compute(lossy, _maps())["pvmodel:S"].values())
    assert el < eb
    assert abs(el - 0.80 * eb) < 0.01 * eb


def test_enabled_and_source_ids():
    cfg = _cfg([PvArray("Ost", 5.0, 30, 90), PvArray("West", 5.0, 30, 270)])
    assert pvforecast.enabled(cfg)
    assert pvforecast.source_ids(cfg) == ["pvmodel:Ost", "pvmodel:West"]
    cfg.pv_model.enabled = False
    assert not pvforecast.enabled(cfg)


def test_config_parses_weather_ensemble(tmp_path):
    import yaml
    from ems.config import load_config
    base = yaml.safe_load(open("config.example.yaml"))
    base["pv_model"]["weather_models"] = [
        "best_match", "dwd_icon", "ecmwf_ifs"]
    base["pv_model"]["ensemble_horizon_hours"] = [6, 24, 48]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(base))
    cfg = load_config(str(p))
    assert cfg.pv_model.weather_models == [
        "best_match", "dwd_icon", "ecmwf_ifs"]
    assert cfg.pv_model.ensemble_horizon_hours == [6.0, 24.0, 48.0]


def test_refresh_writes_members_and_compatible_ensemble(tmp_path, monkeypatch):
    """Ein Modellfehler darf die übrigen Mitglieder nicht blockieren; die
    Ensemble-Ausgabe bleibt unter den bisherigen pvmodel:<Array>-IDs lesbar."""
    cfg = _cfg([PvArray("Ost", 5.0, 20, 90),
                PvArray("West", 5.0, 20, 270)])
    cfg.pv_model.weather_models = ["best_match", "dwd_icon", "ecmwf_ifs"]
    cfg.pv_model.ensemble_horizon_hours = [6, 24, 48]
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "h.sqlite")

    def fake_models(*args, **kwargs):
        # ECMWF simuliert nicht verfügbar; zwei Mitglieder reichen weiter.
        return {"best_match": _maps(800.0), "dwd_icon": _maps(900.0)}

    from ems import weather
    monkeypatch.setattr(weather, "fetch_pv_weather_models", fake_models)
    monkeypatch.setattr(pvforecast, "_last_refresh", 0.0)
    written = pvforecast.refresh(cfg, force=True)
    assert written > 0

    con = local_history._con(cfg.e3dc_rscp.history_db_path)
    sources = {row[0] for row in con.execute(
        "SELECT DISTINCT source FROM pv_forecast").fetchall()}
    con.close()
    assert {"pvmodel:Ost", "pvmodel:West"} <= sources
    assert "pvmodel-member:best_match:Ost" in sources
    assert "pvmodel-member:dwd_icon:West" in sources
    assert not any("ecmwf_ifs" in source for source in sources)
    status = pvforecast.ensemble_status()
    assert status["models"] == ["best_match", "dwd_icon"]


def test_read_pv_signal_dispatches_to_pvmodel(tmp_path):
    """read_pv_signal (Solcast-Dispatcher) liefert bei aktivem pvlib-Modell die
    lokal geschriebene pvlib-Prognose."""
    from ems import local_history, solcast
    cfg = _cfg([PvArray("S", 5.0, 30, 180)])
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "h.sqlite")
    per_source = pvforecast.compute(cfg, _maps())
    for src, m in per_source.items():
        local_history.write_pv_forecast(cfg.e3dc_rscp.history_db_path, src, m)
    start = UTC_DAY[0].tz_convert("Europe/Berlin")
    end = UTC_DAY[-1].tz_convert("Europe/Berlin")
    s = solcast.read_pv_signal(cfg, None, "pv_forecast", start, end)
    assert not s.empty and float(s.max()) > 2000.0


def test_config_rejects_solcast_and_pvmodel_together(tmp_path):
    import yaml
    from ems.config import load_config
    base = yaml.safe_load(open("config.example.yaml"))
    base["solcast"] = {"enabled": True, "sources": [
        {"api_key": "k", "resource_id": "r"}]}
    base["pv_model"] = {"enabled": True, "arrays": [
        {"name": "S", "kwp": 5, "tilt": 30, "azimuth": 180}]}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="nicht gleichzeitig"):
        load_config(str(p))


def test_config_rejects_pvmodel_without_arrays(tmp_path):
    import yaml
    from ems.config import load_config
    base = yaml.safe_load(open("config.example.yaml"))
    base["pv_model"] = {"enabled": True, "arrays": []}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match="arrays"):
        load_config(str(p))


def test_read_pv_forecast_interpolates_hourly_without_gaps(tmp_path):
    """Regression: pvlib schreibt STÜNDLICHE Zeitstempel. read_pv_forecast muss
    sie glatt aufs 15-min-Raster interpolieren - das alte ffill(limit=1) hielt
    nur EINEN Sub-Slot und ließ danach NaN-Löcher (Zackenkurve im Dashboard)."""
    from ems import local_history
    db = str(tmp_path / "h.sqlite")
    base = pd.Timestamp("2026-07-15 08:00", tz="UTC")
    # zwei Arrays, je stündlich 08:00..14:00
    for arr, scale in (("pvmodel:Ost", 1.0), ("pvmodel:West", 0.8)):
        m = {}
        for h in range(7):
            ts = (base + pd.Timedelta(hours=h)).isoformat()
            w = 1000.0 * (h + 1) * scale
            m[ts] = (w, 0.7 * w, 1.2 * w)
        local_history.write_pv_forecast(db, arr, m)
    start = base.tz_convert("Europe/Berlin")
    end = (base + pd.Timedelta(hours=8)).tz_convert("Europe/Berlin")   # > letzter Punkt
    s = local_history.read_pv_forecast(db, start, end, "Europe/Berlin", 15,
                                       "sum", "pv",
                                       ["pvmodel:Ost", "pvmodel:West"])
    last_real = (base + pd.Timedelta(hours=6)).tz_convert("Europe/Berlin")  # 14:00
    # zwischen den Stundenwerten (bis zum letzten echten Punkt) KEIN NaN-Loch
    interior = s[s.index <= last_real]
    assert interior.notna().all(), "NaN-Löcher zwischen Stundenwerten"
    # das letzte Stundenmittel gilt bis zum Ende SEINER Stunde, danach bleibt
    # NaN (löst Schätzung/Frische aus)
    ende_real = last_real + pd.Timedelta(hours=1)
    mitte = last_real + pd.Timedelta(minutes=30)
    assert s[(s.index >= mitte) & (s.index < ende_real)].eq(7000.0 * 1.8).all()
    assert s[s.index >= ende_real].isna().all()
    # Mitte zu Mitte: das Mittel 08-09 Uhr steht für 08:30. Davor gilt es
    # unverändert, danach wird zur nächsten Intervallmitte interpoliert.
    assert float(s.iloc[0]) == float(s.iloc[1]) == 1800.0
    assert float(s.iloc[1]) < float(s.iloc[2]) < float(s.iloc[3]) < float(s.iloc[4])
    # Slot 09:00 (Mitte 09:07,5) = 3/8 * Mittel(08-09) + 5/8 * Mittel(09-10)
    assert float(s.iloc[4]) == pytest.approx(0.375 * 1800.0 + 0.625 * 3600.0)


def test_read_pv_forecast_filters_sources_no_cross_pollution(tmp_path):
    """Regression: Solcast UND pvlib-Schatten schreiben in dieselbe Tabelle.
    Ein Read der einen Quelle (ohne require_complete) darf die andere NICHT
    mitsummieren - sonst Verdopplung/Sägezahn an gemeinsamen Zeitstempeln."""
    from ems import local_history
    db = str(tmp_path / "h.sqlite")
    base = pd.Timestamp("2026-07-15 08:00", tz="UTC")
    # Solcast (30-min) und pvmodel (stündlich) mit teils GLEICHEN Zeitstempeln
    sol = {(base + pd.Timedelta(minutes=30 * k)).isoformat(): (1000.0, 700.0, 1200.0)
           for k in range(5)}
    pvm = {(base + pd.Timedelta(hours=k)).isoformat(): (5000.0, 3000.0, 6000.0)
           for k in range(3)}
    local_history.write_pv_forecast(db, "solA", sol)
    local_history.write_pv_forecast(db, "pvmodel:X", pvm)
    start = base.tz_convert("Europe/Berlin")
    end = (base + pd.Timedelta(hours=3)).tz_convert("Europe/Berlin")
    # nur Solcast lesen (kein require_complete) -> nie den pvmodel-Wert dazu
    s = local_history.read_pv_forecast(db, start, end, "Europe/Berlin", 15,
                                       "sum", "pv", sources=["solA"])
    assert float(s.dropna().max()) < 1100.0, "pvmodel wurde mitsummiert"
    # pvmodel getrennt lesbar
    p = local_history.read_pv_forecast(db, start, end, "Europe/Berlin", 15,
                                       "sum", "pv", sources=["pvmodel:X"])
    assert 4900.0 < float(p.dropna().max()) < 5100.0


# --------------------------------------------------------------------------- #
# Zeitbezug der Sonnenposition
# --------------------------------------------------------------------------- #
def _spy_solarposition(monkeypatch):
    """Faengt den Zeitindex ab, mit dem pvlib die Sonnenposition rechnet."""
    import pvlib
    gesehen = {}
    original = pvlib.solarposition.get_solarposition

    def spion(times, *args, **kwargs):
        gesehen.setdefault("times", pd.DatetimeIndex(times))
        return original(times, *args, **kwargs)

    monkeypatch.setattr(pvlib.solarposition, "get_solarposition", spion)
    return gesehen


def test_solar_position_uses_the_true_interval_midpoint(monkeypatch):
    """Open-Meteo stempelt Strahlung auf das Intervall-ENDE ("preceding hour
    mean": 10:00 = Mittel 09:00-10:00). Die Sonne gehoert in die Mitte davor.

    Bis 12.11.2026 galt die Marke als Intervall-Anfang, die Sonne stand bei
    Marke + 30 min - eine volle Stunde zu spaet - und die Prognose lag im Mittel
    37 min hinter der Ist-PV.
    """
    gesehen = _spy_solarposition(monkeypatch)
    cfg = _cfg([PvArray("Sued", 5.0, 30, 180)])
    pvforecast.compute(cfg, _maps())

    times = gesehen["times"]
    assert (times == UTC_DAY - pd.Timedelta(minutes=30)).all()


def test_midpoint_follows_the_data_cadence(monkeypatch):
    """Bei viertelstuendlichen Daten sind es 7,5 min, nicht fest 30."""
    viertel = pd.date_range("2026-07-15 00:00", "2026-07-15 23:45",
                            freq="15min", tz="UTC")
    hour = viertel.hour + viertel.minute / 60.0
    ghi = np.clip(850.0 * np.exp(-((hour - 11) ** 2) / 9), 0, None)

    def m(vals):
        return {t.isoformat(): float(v) for t, v in zip(viertel, vals)}
    maps = {"shortwave_radiation": m(ghi),
            "direct_normal_irradiance": m(0.88 * ghi),
            "diffuse_radiation": m(0.25 * ghi),
            "temperature_2m": m(np.full(len(viertel), 25.0)),
            "wind_speed_10m": m(np.full(len(viertel), 2.0))}

    gesehen = _spy_solarposition(monkeypatch)
    out = pvforecast.compute(_cfg([PvArray("Sued", 5.0, 30, 180)]), maps)
    assert gesehen["times"][0] == viertel[0] - pd.Timedelta(minutes=7.5)
    stempel = pd.to_datetime(sorted(out["pvmodel:Sued"]), utc=True)
    assert stempel[0] == viertel[0] - pd.Timedelta(minutes=15)


def test_result_is_stamped_at_the_interval_start():
    """Ausgabe auf dem Intervall-ANFANG - dieselbe Konvention wie Solcast
    (period_end - period) in der pv_forecast-Tabelle. Sonst laege pvlib beim
    Auslesen eine halbe Stunde hinter Solcast."""
    cfg = _cfg([PvArray("Sued", 5.0, 30, 180)])
    out = pvforecast.compute(cfg, _maps())
    stempel = pd.to_datetime(sorted(out["pvmodel:Sued"]), utc=True)
    assert (stempel == UTC_DAY - pd.Timedelta(hours=1)).all()


def test_interval_value_matches_the_preceding_hour():
    """Der Wert, den Open-Meteo um 12:00 meldet, gehoert zur Stunde 11-12 und
    landet dort - nicht in 12-13."""
    cfg = _cfg([PvArray("Sued", 5.0, 30, 180)])
    maps = _maps()
    stunde = UTC_DAY[12]
    for feld in ("shortwave_radiation", "direct_normal_irradiance",
                 "diffuse_radiation"):
        maps[feld] = {k: (v if k == stunde.isoformat() else 0.0)
                      for k, v in maps[feld].items()}
    out = pvforecast.compute(cfg, maps)["pvmodel:Sued"]
    erzeugt = {pd.Timestamp(k): v[0] for k, v in out.items() if v[0] > 0}
    assert list(erzeugt) == [stunde - pd.Timedelta(hours=1)]


def test_fix_moves_the_yield_about_an_hour_earlier():
    """Wirkungsrichtung festnageln: gegen die alte Lesart (Marke = Anfang,
    Sonne bei Marke + 30 min) liegt der Energieschwerpunkt jetzt deutlich
    frueher - gemessen waren es 37 min Verspaetung."""
    import pvlib
    cfg = _cfg([PvArray("Ost", 5.0, 30, 90), PvArray("West", 5.0, 30, 270)])
    maps = _maps()

    def schwerpunkt(out, versatz_h=0.0):
        werte, stunden = [], []
        for reihe in out.values():
            for stamp, v in reihe.items():
                werte.append(v[0])
                ts = pd.Timestamp(stamp).tz_convert("Europe/Berlin")
                stunden.append(ts.hour + ts.minute / 60.0 + versatz_h)
        w = np.array(werte)
        return float((np.array(stunden) * w).sum() / w.sum())

    neu = schwerpunkt(pvforecast.compute(cfg, maps))

    # Alte Lesart nachstellen: Sonne eine Stunde spaeter (Marke + 30 min statt
    # Marke - 30 min), Ausgabe auf der Marke statt eine Stunde davor.
    original = pvlib.solarposition.get_solarposition
    try:
        pvlib.solarposition.get_solarposition = (
            lambda times, *a, **k: original(
                pd.DatetimeIndex(times) + pd.Timedelta(hours=1), *a, **k))
        alt = schwerpunkt(pvforecast.compute(cfg, maps), versatz_h=1.0)
    finally:
        pvlib.solarposition.get_solarposition = original

    assert 0.5 < alt - neu < 1.5, (alt, neu)


# ---- Pruefung vom 09.12.2026: fehlende Direkt-/Diffusstrahlung ------------ #
def _ertrag(out, name="pvmodel:S"):
    return sum(v[0] for v in out[name].values())


def test_model_without_direct_and_diffuse_radiation_is_dropped():
    """Fehlende DNI/DHI wurden zu 0 W/m2: aus 56,8 kWh wurden 1,3 kWh - ein
    Mitglied, das gueltig aussah und das Ensemble nach unten zog. Ein Modell
    ohne diese Felder liefert keine Prognose (und faellt aus dem Ensemble)."""
    cfg = _cfg([PvArray("S", 10.0, 30, 180)])
    maps = _maps()
    maps["direct_normal_irradiance"] = {}
    maps["diffuse_radiation"] = {}
    assert pvforecast.compute(cfg, maps) == {}


def test_model_with_a_hole_in_daylight_radiation_is_dropped():
    cfg = _cfg([PvArray("S", 10.0, 30, 180)])
    maps = _maps()
    mittag = UTC_DAY[11].isoformat()
    del maps["diffuse_radiation"][mittag]
    assert pvforecast.compute(cfg, maps) == {}


def test_missing_radiation_at_night_does_not_drop_the_model():
    cfg = _cfg([PvArray("S", 10.0, 30, 180)])
    voll = _ertrag(pvforecast.compute(cfg, _maps()))
    maps = _maps()
    for ts, ghi in list(maps["shortwave_radiation"].items()):
        if ghi <= 1.0:
            maps["direct_normal_irradiance"].pop(ts, None)
            maps["diffuse_radiation"].pop(ts, None)
    assert _ertrag(pvforecast.compute(cfg, maps)) == pytest.approx(voll, rel=5e-3)
