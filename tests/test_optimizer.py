"""Gezielte Optimierer-Tests (pytest).

Deckt die Randfälle ab, die der Synthetik-E2E-Test nicht prüft:
Ladestrategien (peak/asap/late/auto), negative Preise, Netz-Entlade-Arbitrage,
Infeasibility-Fallback und DST-Umstellungstage (92/100 Slots pro Tag).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ems.optimizer import (
    Optimizer, OptimizerInputs, _complete_pv10, _seasonal_peak_values,
)
from tests.test_synthetic import make_config

TZ = "Europe/Berlin"
FREQ = "15min"
TOL = 1.0  # W


def test_seasonal_peak_tuning_interpolates_smoothly_between_solstices():
    cfg = make_config()
    o = cfg.optimization
    o.seasonal_peak_tuning = True
    o.auto_peak_threshold_winter_percent = 95.0
    o.auto_peak_threshold_summer_percent = 75.0
    o.peak_charge_ramp_penalty_winter_ct_kw = 0.5
    o.peak_charge_ramp_penalty_summer_ct_kw = 2.0

    summer = _seasonal_peak_values(o, pd.Timestamp("2026-06-21", tz=TZ))
    winter = _seasonal_peak_values(o, pd.Timestamp("2026-12-21", tz=TZ))
    spring = _seasonal_peak_values(o, pd.Timestamp("2026-03-21", tz=TZ))

    assert summer[0] == pytest.approx(75.0)
    assert summer[1] == pytest.approx(2.0)
    assert winter[0] == pytest.approx(95.0, abs=0.02)
    assert winter[1] == pytest.approx(0.5, abs=0.002)
    assert 84.0 < spring[0] < 86.0
    assert 1.20 < spring[1] < 1.30


def test_seasonal_peak_tuning_disabled_preserves_legacy_values():
    cfg = make_config()
    o = cfg.optimization
    o.seasonal_peak_tuning = False
    o.auto_peak_threshold_percent = 82.0
    o.peak_charge_ramp_penalty_ct_kw = 1.25
    threshold, ramp, _ = _seasonal_peak_values(
        o, pd.Timestamp("2026-12-21", tz=TZ))
    assert threshold == 82.0
    assert ramp == 1.25


def test_partial_p10_gap_uses_conservative_slot_fallback():
    """Ein einzelner fehlender Quantil-Slot darf den restlichen p10-Pfad
    nicht mehr fuer den gesamten Horizont deaktivieren."""
    expected = np.array([0.0, 1000.0, 2000.0, 1500.0, 0.0])
    raw = np.array([0.0, 600.0, 1200.0, np.nan, 0.0])
    completed, missing, factor = _complete_pv10(raw, expected)

    assert missing == 1
    assert factor == pytest.approx(0.6)
    assert completed[1] == 600.0 and completed[2] == 1200.0
    assert completed[3] == pytest.approx(900.0)


def _day_index(day: str, days: int = 1) -> pd.DatetimeIndex:
    # Tagesgrenzen über Wanduhrzeit (wie main.py mit normalize()), damit
    # DST-Tage korrekt 92/100 Slots haben.
    start = pd.Timestamp(f"{day} 00:00", tz=TZ)
    end = (pd.Timestamp(f"{day} 00:00") + pd.Timedelta(days=days)).tz_localize(TZ)
    return pd.date_range(start, end, freq=FREQ, inclusive="left")


def _inputs(idx, pv=0.0, load=500.0, price=30.0, feedin=8.0,
            soc=5000.0, **kw) -> OptimizerInputs:
    n = len(idx)

    def arr(x):
        return np.full(n, float(x)) if np.isscalar(x) else np.asarray(x, dtype=float)

    return OptimizerInputs(
        index=idx, house_load_w=arr(load), pv_w=arr(pv),
        price_ct_kwh=arr(price), feedin_ct_kwh=arr(feedin),
        initial_house_soc_wh=float(soc), **kw,
    )


def _pv_gauss(idx, peak_w: float) -> np.ndarray:
    hour = np.asarray(idx.hour + idx.minute / 60.0, dtype=float)
    return np.clip(peak_w * np.exp(-((hour - 13.0) ** 2) / 6.0), 0.0, None)


def test_peak_strategy_shaves_and_fills_battery():
    """Peak-Tag: kein Netzladen, Einspeise-Linie gesetzt, Akku wird voll."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "peak"
    idx = _day_index("2026-06-10")
    res = Optimizer(cfg).solve(_inputs(idx, pv=_pv_gauss(idx, 8000), soc=1500))
    assert not res.infeasible
    t = res.table
    assert (t["batt_ac_charge_w"] <= TOL).all(), "Peak-Tag darf nicht netzladen"
    assert t["export_line_w"].notna().any(), "Einspeise-Linie fehlt"
    assert t["house_soc_percent"].max() >= 99.0, "Akku sollte voll werden"
    assert (t["pv_curtail_w"] <= TOL).all(), \
        "Abregeln statt Linie anheben ist verboten (kein Export-Limit gesetzt)"
    # Kein Entladen, solange PV die Last deckt (wäre Akku->Netz in Tarnung,
    # z.B. um die Linie des Folgetags zu drücken - nicht ausführbar)
    surplus_slots = t["pv_w"] > t["house_load_w"]
    assert (t.loc[surplus_slots, "batt_discharge_w"] <= TOL).all(), \
        "Entladen trotz PV-Überschuss"


def test_auto_peak_uses_relaxed_p10_capacity_threshold():
    """Auto schaltet bei 90 % p10-Tagesueberschuss auf Peak, bei 70 % aber
    weiterhin konservativ auf ASAP. Die konfigurierte Grenze liegt bei 85 %."""
    cfg = make_config()                       # 10 kWh, 9 kWh nutzbar
    cfg.optimization.charge_strategy = "auto"
    idx = _day_index("2026-06-10")
    daylight = (idx.hour >= 10) & (idx.hour < 14)  # 4 h
    load = np.full(len(idx), 500.0)

    def solve_for(fraction):
        target_wh = fraction * (
            cfg.house_battery.max_soc_wh - cfg.house_battery.min_soc_wh)
        pv10 = np.where(daylight, 500.0 + target_wh / 4.0, 0.0)
        pv = np.where(daylight, 1.5 * pv10, 0.0)
        return Optimizer(cfg).solve(_inputs(
            idx, pv=pv, pv10_w=pv10, load=load,
            soc=cfg.house_battery.min_soc_wh,
        ))

    peak = solve_for(0.90)
    asap = solve_for(0.70)
    assert peak.table["export_line_w"].notna().any(), \
        "90 % p10-Ueberschuss sollte mit 85-%-Schwelle Peak waehlen"
    assert asap.table["export_line_w"].isna().all(), \
        "70 % p10-Ueberschuss muss weiterhin ASAP bleiben"


def test_auto_peak_accounts_for_soc_at_surplus_start():
    """Ein teilgeladener Akku braucht keinen vollen Tagesueberschuss: Auto
    nutzt die freie Kapazitaet am prognostizierten PV-Beginn plus Reserve."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "auto"
    idx = _day_index("2026-06-10")[(8 * 4):]  # vollstaendiger Nachmittag im Horizont
    daylight = (idx.hour >= 10) & (idx.hour < 14)
    load = np.full(len(idx), 500.0)
    # Nur 4,5 kWh p10-Ueberschuss (< 85 % von 9 kWh), aber der Akku startet
    # mit 80 % und hat selbst nach der Morgenlast samt 10-%-Reserve genug Platz.
    pv10 = np.where(daylight, 500.0 + 4500.0 / 4.0, 0.0)
    pv = np.where(daylight, 1.5 * pv10, 0.0)
    res = Optimizer(cfg).solve(_inputs(
        idx, pv=pv, pv10_w=pv10, load=load,
        soc=0.80 * cfg.house_battery.capacity_wh,
    ))
    assert res.table["export_line_w"].notna().any(), \
        "Auto ignoriert den teilgeladenen Akku bei der Peak-Entscheidung"


def test_auto_peak_uses_expected_surplus_when_p10_band_is_extremely_wide():
    """Ein sehr hoher Erwartungsueberschuss darf ein noch belastbares, aber
    unter der normalen Schwelle liegendes p10 plausibilisieren. Das bildet
    klare 80+-kWh-Tage mit ungewoehnlich breitem Solcast-Band ab."""
    cfg = make_config()                       # 10 kWh, 9 kWh nutzbar
    cfg.optimization.charge_strategy = "auto"
    idx = _day_index("2026-06-10")
    daylight = (idx.hour >= 10) & (idx.hour < 14)
    load = np.full(len(idx), 500.0)
    usable = cfg.house_battery.max_soc_wh - cfg.house_battery.min_soc_wh
    # p10 = 70 % nutzbare Kapazitaet: unter der regulaeren 85-%-Schwelle,
    # aber ueber dem neuen 60-%-Mindestboden. Erwartung = 240 % und damit
    # eindeutig genug fuer Peak-Shaving.
    p10_wh, expected_wh = 0.70 * usable, 2.40 * usable
    pv10 = np.where(daylight, 500.0 + p10_wh / 4.0, 0.0)
    pv = np.where(daylight, 500.0 + expected_wh / 4.0, 0.0)

    res = Optimizer(cfg).solve(_inputs(
        idx, pv=pv, pv10_w=pv10, load=load,
        soc=cfg.house_battery.min_soc_wh,
    ))

    assert res.table["export_line_w"].notna().any(), \
        "Extrem breites p10-Band blockiert trotz starkem Erwartungswert Peak"


def test_auto_terminal_does_not_curtail_exportable_pv():
    """Regression: bei vollem Akku und PV-Überschuss darf PV nicht ABGEREGELT
    werden, solange sie einspeisbar ist (Einspeisung > 0). Der frühere aggressive
    'auto'-Terminalwert (p75/Mittel) ließ den Akku horten (voll bleiben) und regelte
    die Nachmittags-PV ab, statt sie einzuspeisen - reiner Erlösverlust. Mit
    Median/p25/Einspeisung wird eingespeist statt weggeworfen."""
    cfg = make_config()                       # terminal_soc_value="auto"
    cfg.inverter.max_export_w = None          # Einspeisung nicht begrenzt
    idx = _day_index("2026-07-14")
    len(idx)
    hour = np.asarray(idx.hour + idx.minute / 60.0, dtype=float)
    # Preis-Spreizung (mittags billig) -> p25 << Mittel, damit die alte/neue Kurve
    # sich unterscheiden. Kräftige PV füllt den Akku, Nachmittags-Überschuss bleibt.
    price = np.where((hour >= 10) & (hour < 15), 6.0, 30.0)
    res = Optimizer(cfg).solve(_inputs(
        idx, pv=_pv_gauss(idx, 10000), load=500.0, price=price, feedin=8.0,
        soc=cfg.house_battery.min_soc_wh))
    assert not res.infeasible
    t = res.table
    curt_kwh = float(t["pv_curtail_w"].sum()) * 0.25 / 1000.0
    assert curt_kwh < 0.5, \
        f"PV abgeregelt ({curt_kwh:.1f} kWh) statt eingespeist (Einspeisung möglich)"


def test_make_solver_sets_mip_gap_and_time_limit():
    """solver_mip_gap -> gapRel am Solver; 0 = kein gapRel (exakt)."""
    import pulp
    from ems.optimizer import make_solver
    cfg = make_config()
    cfg.optimization.solver = "highs"            # Live-Solver
    cfg.optimization.solver_time_limit_s = 60
    cfg.optimization.solver_mip_gap = 0.01
    s = make_solver(cfg)
    if not isinstance(s, pulp.HiGHS):
        import pytest
        pytest.skip("HiGHS nicht verfügbar")
    assert getattr(s, "gapRel", None) == 0.01
    assert getattr(s, "timeLimit", None) == 60
    cfg.optimization.solver_mip_gap = 0.0
    assert getattr(make_solver(cfg), "gapRel", None) in (None, 0)


def test_polish_solver_disables_configured_mip_gaps():
    """Die Politur ist wirklich gap-frei.

    Sonst darf der Solver trotz Politur eine isolierte Entladesperre als
    innerhalb der globalen Kostenlücke akzeptieren und sie als 0-W-Limit an
    die Anlage ausgeben.
    """
    import pulp
    from ems.optimizer import make_solver

    cfg = make_config()
    cfg.optimization.solver = "highs"
    cfg.optimization.solver_mip_gap = 0.01
    cfg.optimization.solver_mip_gap_abs_ct = 25.0
    s = make_solver(cfg, exact=True)
    if not isinstance(s, pulp.HiGHS):
        pytest.skip("HiGHS nicht verfügbar")
    assert getattr(s, "gapRel", None) == 0
    assert getattr(s, "gapAbs", None) == 0


def test_asap_strategy_exports_only_when_full_or_at_max():
    """asap: Einspeisung nur bei vollem Akku oder maximaler Ladeleistung."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "asap"
    idx = _day_index("2026-06-10")
    res = Optimizer(cfg).solve(_inputs(idx, pv=_pv_gauss(idx, 8000), soc=1500))
    assert not res.infeasible
    t = res.table
    hb = cfg.house_battery
    exporting = t["grid_export_w"] > TOL
    full = t["house_soc_wh"] >= hb.max_soc_wh - 50.0
    at_max = (t["batt_dc_charge_w"] + t["batt_ac_charge_w"]) >= hb.max_total_charge_w - 50.0
    assert (full | at_max)[exporting].all(), \
        "Einspeisung obwohl Akku weder voll noch mit Max-Leistung lädt"
    assert t["house_soc_percent"].max() >= 99.0


def test_late_strategy_reaches_max_soc_later_than_asap_without_grid_charge():
    """Late erreicht dasselbe Max-SoC-Ziel, verschiebt die Volladung aber ans
    Ende des PV-Fensters – auch bei kleiner Last und damit ohne Bedarfszwang."""
    idx = _day_index("2026-06-10")
    inp = _inputs(idx, pv=_pv_gauss(idx, 8000), load=500.0, soc=1500.0)

    cfg_asap = make_config()
    cfg_asap.optimization.charge_strategy = "asap"
    asap = Optimizer(cfg_asap, store_warm=False).solve(inp)

    cfg_late = make_config()
    cfg_late.optimization.charge_strategy = "late"
    late = Optimizer(cfg_late, store_warm=False).solve(inp)

    assert not late.infeasible
    assert late.table["house_soc_percent"].max() >= 99.0
    assert (late.table["batt_ac_charge_w"] <= TOL).all()
    asap_full = asap.table.index[asap.table["house_soc_percent"] >= 99.0][0]
    late_full = late.table.index[late.table["house_soc_percent"] >= 99.0][0]
    assert late_full >= asap_full + pd.Timedelta(hours=2)
    assert (late.table["mode"] == "late").any()


def test_late_strategy_maximizes_reachable_soc_when_full_is_impossible():
    """Zu wenig PV aktiviert den weichen Ziel-Slack statt eines Fallbacks;
    der höchste SoC liegt am Ende des PV-Fensters, ohne Netzladen zu erzwingen."""
    idx = _day_index("2026-06-10")
    inp = _inputs(idx, pv=_pv_gauss(idx, 1600), load=500.0, soc=1500.0)
    cfg = make_config()
    cfg.optimization.charge_strategy = "late"
    result = Optimizer(cfg, store_warm=False).solve(inp)
    table = result.table
    late_max = float(table["house_soc_percent"].max())
    assert not result.infeasible
    assert late_max < 99.0
    assert (table["batt_ac_charge_w"] <= TOL).all()
    last_surplus = table.index[table["pv_w"] > table["house_load_w"]][-1]
    assert table["house_soc_percent"].idxmax() == last_surplus
    assert late_max > 100.0 * 1500.0 / cfg.house_battery.capacity_wh


@pytest.mark.parametrize("strategy", ["asap", "peak", "auto"])
def test_late_tuning_is_inactive_for_existing_strategies(strategy):
    """Die neuen Gewichte dürfen die Zielfunktion bestehender Modi nicht ändern."""
    idx = _day_index("2026-06-10")
    inp = _inputs(idx, pv=_pv_gauss(idx, 6500), load=700.0, soc=2500.0)
    tables = []
    for target_pen, delay_pen in ((0.0, 0.0), (1_000_000.0, 1_000_000.0)):
        cfg = make_config()
        # HiGHS mit Seed und threads=1 ist deterministisch; CBC waehlt unter
        # Last innerhalb der MIP-Gap teils andere, gleichwertige Loesungen -
        # der Vergleich "gleiche Zielfunktion, gleicher Plan" wurde dadurch
        # unter -n auto sporadisch rot.
        cfg.optimization.solver = "highs"
        cfg.optimization.charge_strategy = strategy
        cfg.optimization.late_target_penalty_ct_kwh = target_pen
        cfg.optimization.late_charge_delay_ct_kwh = delay_pen
        tables.append(Optimizer(cfg, store_warm=False).solve(inp).table)
    cols = ["batt_dc_charge_w", "batt_ac_charge_w", "batt_discharge_w",
            "grid_import_w", "grid_export_w", "house_soc_wh"]
    assert np.allclose(tables[0][cols], tables[1][cols], atol=0.2)


def test_negative_prices_charge_from_grid():
    """Negative Preise: Netzladen findet in den negativen Slots statt;
    nie gleichzeitiger Import und Export."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "asap"
    idx = _day_index("2026-01-20")
    price = np.where(idx.hour < 4, -5.0, 30.0).astype(float)
    res = Optimizer(cfg).solve(_inputs(idx, pv=0.0, load=300.0, price=price, soc=1500))
    assert not res.infeasible
    t = res.table
    charged = t.loc[t["batt_ac_charge_w"] > TOL]
    assert len(charged) > 0, "Bei negativen Preisen sollte netzgeladen werden"
    assert (charged["price_ct_kwh"] < 10.0).all(), \
        "Netzladen sollte nur in den billigen/negativen Slots stattfinden"
    both = (t["grid_import_w"] > TOL) & (t["grid_export_w"] > TOL)
    assert not both.any(), "Gleichzeitiger Import und Export"


@pytest.mark.parametrize("strategy", ["asap", "peak", "auto", "late"])
def test_zero_at_negative_price_avoids_export_in_every_strategy(strategy):
    """Ohne Vergütung darf kein Modus PV kostenlos einspeisen: erst laden,
    danach den nicht speicherbaren Rest abregeln."""
    cfg = make_config()
    cfg.optimization.charge_strategy = strategy
    cfg.feed_in.zero_at_negative_price = True
    cfg.e3dc_rscp.control_enabled = True
    cfg.e3dc_rscp.curtailment_control_enabled = True
    idx = _day_index("2026-06-10")
    hour = np.asarray(idx.hour + idx.minute / 60.0, dtype=float)
    negative = (hour >= 10.0) & (hour < 15.0)
    price = np.where(negative, -5.0, 30.0)
    feedin = np.where(negative, 0.0, 8.0)
    result = Optimizer(cfg, store_warm=False).solve(_inputs(
        idx, pv=_pv_gauss(idx, 8000), load=500.0, price=price,
        feedin=feedin, soc=1500.0, spot_price_ct_kwh=price))
    table = result.table.loc[negative]
    assert not result.infeasible
    assert float(table["grid_export_w"].sum()) <= TOL
    assert float(table["batt_dc_charge_w"].sum()) > 0.0
    assert float(table["pv_curtail_w"].sum()) > 0.0


def test_curtailment_is_not_planned_without_a_real_actuator():
    """Ohne RSCP-Aktor oder feste WR-Grenze muss unvermeidbarer Export im
    Plan sichtbar bleiben; rechnerische Phantom-Abregelung ist verboten."""
    cfg = make_config()
    cfg.feed_in.zero_at_negative_price = True
    cfg.inverter.max_export_w = None
    cfg.e3dc_rscp.curtailment_control_enabled = False
    idx = _day_index("2026-06-10")
    spot = np.full(len(idx), -5.0)
    result = Optimizer(cfg, store_warm=False).solve(_inputs(
        idx, pv=_pv_gauss(idx, 8000), load=500.0, price=30.0,
        feedin=0.0, soc=1500.0, spot_price_ct_kwh=spot))
    assert not result.infeasible
    assert float(result.table["pv_curtail_w"].sum()) <= TOL
    assert float(result.table["grid_export_w"].sum()) > TOL


def test_raw_spot_not_retail_price_controls_negative_export_rule():
    cfg = make_config()
    cfg.feed_in.zero_at_negative_price = True
    cfg.e3dc_rscp.control_enabled = True
    cfg.e3dc_rscp.curtailment_control_enabled = True
    idx = _day_index("2026-06-10")
    result = Optimizer(cfg, store_warm=False).solve(_inputs(
        idx, pv=_pv_gauss(idx, 8000), load=500.0, price=35.0,
        feedin=0.0, soc=1500.0,
        spot_price_ct_kwh=np.full(len(idx), -2.0)))
    assert float(result.table["pv_curtail_w"].sum()) > TOL


def test_auto_peak_basis_is_exposed_on_result():
    """#5: bei charge_strategy=auto trägt das Ergebnis die p10-gestützte
    Peak/asap-Entscheidungsbasis je Tag; bei festen Strategien ist sie None."""
    idx = _day_index("2026-06-10")
    cfg = make_config()
    cfg.optimization.charge_strategy = "auto"
    r = Optimizer(cfg, store_warm=False).solve(
        _inputs(idx, pv=_pv_gauss(idx, 6000), load=500.0))
    assert isinstance(r.auto_peak_basis, dict) and r.auto_peak_basis
    day = next(iter(r.auto_peak_basis.values()))
    assert {"basis", "mode", "p10_kwh", "expected_kwh", "threshold_kwh"} <= set(day)

    cfg2 = make_config()
    cfg2.optimization.charge_strategy = "asap"
    r2 = Optimizer(cfg2, store_warm=False).solve(_inputs(idx, pv=_pv_gauss(idx, 6000)))
    assert r2.auto_peak_basis is None


def test_full_hold_penalty_reduces_time_at_high_soc():
    """#4b: die optionale Voll-Verweil-Strafe (Zellschonung) senkt die über der
    Schwelle gehaltene SoC-Energie; Default 0 lässt das Verhalten unverändert."""
    idx = _day_index("2026-06-10")
    pv = _pv_gauss(idx, 9000)

    def above95(cfg):
        r = Optimizer(cfg, store_warm=False).solve(
            _inputs(idx, pv=pv, load=400.0, price=30.0, feedin=8.0, soc=1500.0))
        assert not r.infeasible
        soc = pd.to_numeric(r.table["house_soc_percent"], errors="coerce")
        return float((soc.clip(lower=95.0) - 95.0).sum())

    base_cfg = make_config()
    base_cfg.optimization.charge_strategy = "asap"
    base = above95(base_cfg)
    assert base > 0.0                                  # Szenario füllt den Akku

    pen_cfg = make_config()
    pen_cfg.optimization.charge_strategy = "asap"
    pen_cfg.house_battery.full_hold_penalty_ct_kwh = 20.0
    pen_cfg.house_battery.full_hold_soc_threshold_percent = 95.0
    assert above95(pen_cfg) < base                     # Strafe verkürzt Vollstand


def test_negative_export_rule_off_without_real_spot_series():
    """P2#5: ohne echte Spot-Reihe greift die Negativpreis-Regel NICHT (wie in
    der Ersparnis-Abrechnung). Ein negativer RETAIL-Preis allein darf keine
    Abregelung auslösen – der Überschuss wird eingespeist statt abgeregelt.
    (Zuvor fiel der Optimierer auf den Retailpreis zurück -> Divergenz zur
    Abrechnung.)"""
    cfg = make_config()
    cfg.feed_in.zero_at_negative_price = True
    cfg.e3dc_rscp.control_enabled = True
    cfg.e3dc_rscp.curtailment_control_enabled = True
    idx = _day_index("2026-06-10")
    result = Optimizer(cfg, store_warm=False).solve(_inputs(
        idx, pv=_pv_gauss(idx, 8000), load=500.0, price=-2.0,
        feedin=0.0, soc=1500.0, spot_price_ct_kwh=None))   # keine Spot-Reihe
    assert not result.infeasible
    assert float(result.table["pv_curtail_w"].sum()) <= TOL
    assert float(result.table["grid_export_w"].sum()) > TOL


def test_remunerated_export_at_negative_price_remains_unchanged():
    """Ist zero_at_negative_price aus und Einspeisung vergütet, bleibt das
    bisherige Verhalten erhalten: Überschuss wird nicht grundlos abgeregelt."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "peak"
    cfg.feed_in.zero_at_negative_price = False
    idx = _day_index("2026-06-10")
    hour = np.asarray(idx.hour + idx.minute / 60.0, dtype=float)
    negative = (hour >= 10.0) & (hour < 15.0)
    result = Optimizer(cfg, store_warm=False).solve(_inputs(
        idx, pv=_pv_gauss(idx, 8000), load=500.0,
        price=np.where(negative, -5.0, 30.0), feedin=8.0, soc=1500.0))
    table = result.table.loc[negative]
    assert float(table["grid_export_w"].sum()) * 0.25 / 1000.0 > 5.0
    assert float(table["pv_curtail_w"].sum()) * 0.25 / 1000.0 < 0.1


@pytest.mark.slow
def test_grid_discharge_arbitrage():
    """Akku->Netz nur, wenn künftiger Importpreis unter der Einspeisung liegt:
    jetzt zu 8 ct einspeisen, später zu 2 ct zurückladen."""
    cfg = make_config()
    cfg.optimization.allow_grid_discharge = True
    cfg.optimization.charge_strategy = "asap"
    idx = _day_index("2026-01-20")
    price = np.where(idx.hour < 8, 40.0, 2.0).astype(float)
    res = Optimizer(cfg).solve(
        _inputs(idx, pv=0.0, load=200.0, price=price, soc=10000))
    assert not res.infeasible
    t = res.table
    gd = t.loc[t["batt_grid_discharge_w"] > TOL]
    assert len(gd) > 0, "Arbitrage: Netz-Entladen sollte stattfinden"
    assert (gd["mode"] == "grid_discharge").all()
    recharge = t.loc[(t["batt_ac_charge_w"] > TOL), "price_ct_kwh"]
    assert len(recharge) > 0 and (recharge < 10.0).all(), \
        "Zurückladen sollte in der Billigphase stattfinden"

    # Kontrolle: ohne Preisgefälle unter die Einspeisung (flacher Preis über
    # feedin) bleibt Akku->Netz gesperrt - kein unwirtschaftliches Dumpen.
    res_flat = Optimizer(cfg).solve(
        _inputs(idx, pv=0.0, load=200.0, price=30.0, soc=10000))
    assert (res_flat.table["batt_grid_discharge_w"] <= TOL).all(), \
        "Netz-Entladen trotz flachem Preis"


def test_unreachable_car_target_is_soft():
    """Unerreichbarer Auto-Ziel-SoC -> KEIN Fallback: es wird so viel wie
    möglich geladen und die Fehlmenge gemeldet; der Rest optimiert normal."""
    cfg = make_config()
    from datetime import time
    cfg.vehicle.departure_time = time(2, 0)   # in 2 h; 36 kWh fehlen, max ~20 kWh
    idx = _day_index("2026-01-20")[:16]       # 4 h Horizont
    res = Optimizer(cfg).solve(_inputs(
        idx, initial_car_soc_wh=0.2 * cfg.vehicle.capacity_wh, car_present=True))
    assert not res.infeasible, "weiches Ziel darf nicht unlösbar machen"
    assert res.car_target_shortfall_wh > 10000, "Fehlmenge muss gemeldet werden"
    t = res.table
    # bis zur Abfahrt wird praktisch durchgehend mit Max-Leistung geladen
    pre = t.iloc[:8]["car_charge_w"]
    assert float(pre.mean()) > 0.9 * cfg.vehicle.max_charge_w
    # Ziel bei Abfahrt trotzdem verfehlt (Slack aktiv)
    assert float(t.iloc[7]["car_soc_percent"]) < cfg.vehicle.target_soc_percent


def test_p10_floor_forces_early_charging():
    """p10-Absicherung: Der Plan hält je Slot den SoC-Mindestpfad ein, sodass
    selbst der restliche p10-Überschuss des Tages den Akku noch füllt."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "auto"
    # Genug p10-Tagesueberschuss fuer die automatische Peak-Einstufung.
    cfg.house_battery.capacity_wh = 8000.0
    idx = _day_index("2026-06-10")
    pv = _pv_gauss(idx, 8000)
    load = 500.0
    pv10 = 0.35 * pv          # deutlich pessimistischer als der Erwartungswert
    # realistisches Preisprofil: Abendspitze teurer als der Tag
    price = np.where(idx.hour >= 19, 35.0, 25.0).astype(float)
    res = Optimizer(cfg).solve(_inputs(idx, pv=pv, load=load, price=price,
                                       soc=1500, pv10_w=pv10))
    assert not res.infeasible
    t = res.table
    hb = cfg.house_battery
    assert t["house_soc_percent"].max() >= 99.0, "Akku sollte voll werden"

    # SoC-Mindestpfad nachrechnen: max_soc - eff * künftiger p10-Überschuss
    surplus10 = np.maximum(pv10 - load, 0.0)
    suffix = np.concatenate([np.cumsum(surplus10[::-1])[::-1][1:], [0.0]])
    floor = hb.max_soc_wh - hb.charge_efficiency * suffix * cfg.general.dt_hours
    floor = np.clip(floor, hb.min_soc_wh, hb.max_soc_wh)
    soc = t["house_soc_wh"].values
    # Weiche Nebenbedingung: nachts (keine PV, kein Netzladen am Peak-Tag)
    # ist der Pfad unerreichbar -> Slack. Ab Vormittag muss er eingehalten
    # sein - aber nur, solange noch p10-Überschuss aussteht (danach entfällt
    # der Pfad bewusst, damit das Abendentladen frei ist).
    active = (idx.hour >= 11) & (suffix > 0.0)
    assert (soc[active] >= floor[active] - 1.0).all(), \
        "SoC unterschreitet den p10-Mindestpfad trotz ausreichender PV"

    # Vergleich: ohne p10 lädt der Plan später (SoC am Vormittag niedriger
    # oder gleich, irgendwo echt niedriger)
    base = Optimizer(cfg).solve(_inputs(idx, pv=pv, load=load, price=price,
                                        soc=1500))
    # Erst ab Beginn eines belastbaren p10-Ueberschusses vergleichen. Nachts
    # soll der abgesicherte Plan ausdruecklich NICHT mehr Energie reservieren.
    morning = (idx.hour < 12) & (np.maximum.accumulate(surplus10 >= 100.0))
    soc_base = base.table["house_soc_wh"].values
    assert (soc[morning] >= soc_base[morning] - 1.0).all()
    assert (soc[morning] > soc_base[morning] + 100.0).any(), \
        "p10-Absicherung sollte früheres Laden erzwingen"

    # Nach PV-Ende darf der Mindestpfad das Abendentladen NICHT blockieren
    # (Regression: 'Entladesperre 19:00-23:45' am Peak-Tag).
    evening = idx.hour >= 21
    assert (t.loc[evening, "batt_discharge_w"] > TOL).any(), \
        "Abends muss der Akku die Last decken dürfen (kein hold)"
    assert not (t.loc[evening, "mode"] == "hold").any(), \
        "p10-Pfad darf abends keine Entladesperre erzeugen"


def test_p10_floor_does_not_reserve_battery_before_sunrise():
    """Regression: Die p10-Absicherung eines Peak-Tags darf nicht schon in
    der Nacht Energie fuer die spaetere PV-Vollladung reservieren.

    Bei hohem Anfangs-SoC erzeugte der Mindestpfad sonst stundenlange
    Entladesperren: Der Akku musste vor Sonnenaufgang auf dem aus dem
    *zukuenftigen* p10-Ueberschuss abgeleiteten SoC-Floor bleiben.
    """
    cfg = make_config()
    cfg.optimization.charge_strategy = "auto"
    cfg.house_battery.capacity_wh = 8000.0
    idx = _day_index("2026-06-10")
    pv = _pv_gauss(idx, 8000)
    pv10 = 0.35 * pv
    load = 500.0
    res = Optimizer(cfg).solve(_inputs(
        idx, pv=pv, pv10_w=pv10, load=load, price=30.0,
        soc=cfg.house_battery.max_soc_wh,
    ))
    assert not res.infeasible

    surplus10 = pv10 - load
    first_surplus = int(np.flatnonzero(surplus10 >= 100.0)[0])
    before_pv = res.table.iloc[:first_surplus]
    # Nur echte Restlast pruefen. Der Erwartungswert kann schon vor dem
    # konservativeren p10 einen PV-Ueberschuss zeigen; dort ist 0 W Entladung
    # natuerlich und keine Sperre.
    deficit = before_pv["pv_w"] < before_pv["house_load_w"] - 100.0
    night = before_pv.loc[deficit]
    assert (night["batt_discharge_w"] > TOL).all(), \
        "p10-Pfad reserviert den Akku schon vor dem ersten PV-Ueberschuss"
    assert not night["mode"].isin(["hold", "limit_discharge"]).any(), \
        "p10-Pfad erzeugt vor Sonnenaufgang eine Entladesperre"


def test_expected_override_caps_unreachable_p10_target_at_natural_dawn_soc():
    """Wenn nur der hohe Erwartungswert Auto-Peak auslöst, darf der deutlich
    schwächere p10-Pfad vor PV-Beginn nicht für ein unerreichbares 100-%-Ziel
    Akkuenergie reservieren (Regression 18.07. 06:00/06:15)."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "auto"
    cfg.optimization.terminal_soc_value = 0.0
    idx = _day_index("2026-06-10")
    pv = _pv_gauss(idx, 9000.0)
    pv10 = 0.36 * pv  # p10 unter Normalschwelle, aber über 60-%-Mindestboden
    common = dict(pv=pv, load=1500.0, price=30.0,
                  soc=cfg.house_battery.max_soc_wh)

    plain = Optimizer(cfg).solve(_inputs(idx, **common))
    guarded = Optimizer(cfg).solve(_inputs(idx, pv10_w=pv10, **common))
    assert guarded.table["export_line_w"].notna().any(), \
        "Testszenario muss den erwartungswertbasierten Peak-Override auslösen"

    first_p10_surplus = int(np.flatnonzero(pv10 - 1500.0 >= 100.0)[0])
    before = slice(0, first_p10_surplus)
    expected_deficit = pv[before] < 1400.0
    guarded_dis = guarded.table["batt_discharge_w"].values[before]
    plain_dis = plain.table["batt_discharge_w"].values[before]
    assert (guarded_dis[expected_deficit]
            >= plain_dis[expected_deficit] - TOL).all(), \
        "Unerreichbarer p10-Pfad reserviert weiter Akku vor PV-Beginn"


def test_forced_peak_ignores_p10_early_charge_path():
    """Explizites Peak ist reines Peak-Shaving; p10 darf keine zusaetzlichen
    Vormittags-Ladebloecke unterhalb der Einspeise-Linie erzwingen."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "peak"
    idx = _day_index("2026-06-10")
    pv = _pv_gauss(idx, 8000)
    common = dict(pv=pv, load=500.0, price=25.0, soc=1500.0)

    plain = Optimizer(cfg).solve(_inputs(idx, **common))
    guarded = Optimizer(cfg).solve(_inputs(idx, pv10_w=0.35 * pv, **common))
    assert not plain.infeasible and not guarded.infeasible
    np.testing.assert_allclose(
        guarded.table["batt_dc_charge_w"],
        plain.table["batt_dc_charge_w"], atol=TOL,
    )


def test_peak_charge_ramp_penalty_smooths_p10_catchup():
    """p10-Sicherung darf keine einzelne Lade-Spitze zwischen Linien-Slots
    erzeugen; der weiche Rampenmalus reduziert die Gesamtvariation."""
    idx = _day_index("2026-06-10")
    pv = _pv_gauss(idx, 8000)
    pv10 = 0.35 * pv

    def solve(ramp_penalty):
        cfg = make_config()
        cfg.optimization.charge_strategy = "auto"
        cfg.optimization.peak_charge_ramp_penalty_ct_kw = ramp_penalty
        cfg.house_battery.capacity_wh = 8000.0
        return Optimizer(cfg).solve(_inputs(
            idx, pv=pv, pv10_w=pv10, load=500.0, price=25.0, soc=1500.0,
        )).table["batt_dc_charge_w"].values

    raw = solve(0.0)
    smooth = solve(2.0)
    tv_raw = float(np.abs(np.diff(raw)).sum())
    tv_smooth = float(np.abs(np.diff(smooth)).sum())
    jump_smooth = float(np.abs(np.diff(smooth)).max())
    assert tv_smooth < tv_raw - 100.0, \
        "Rampenmalus glaettet den Peak-Ladeverlauf nicht messbar"
    # Ohne Abregel-Aktor ist die unbestrafte Referenz stärker degeneriert und
    # CBC kann zufällig bereits eine glatte Variante wählen. Entscheidend ist
    # deshalb zusätzlich eine absolute Obergrenze des aktiv geglätteten Plans.
    assert jump_smooth < 1400.0, \
        "Rampenmalus begrenzt die groesste einzelne Ladeleistungs-Spitze nicht"


def test_grid_charge_is_explicit_not_disguised():
    """Billig-Laden zur Preisdelle muss als expliziter Netzlade-Befehl (ac)
    erscheinen. DC-Laden ist auf den PV-Überschuss begrenzt - 'ganze PV in
    den Akku + Last aus dem Netz' wäre getarntes Netzladen (nicht ausführbar,
    umgeht den AC-Wirkungsgrad)."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "asap"
    idx = _day_index("2026-01-20")
    price = np.where((idx.hour >= 11) & (idx.hour < 15), 12.0, 38.0).astype(float)
    pv = _pv_gauss(idx, 3000)
    load = 1500.0
    res = Optimizer(cfg).solve(_inputs(idx, pv=pv, load=load, price=price,
                                       soc=1500))
    assert not res.infeasible
    t = res.table
    surplus = np.maximum(pv - load, 0.0)
    assert (t["batt_dc_charge_w"].values <= surplus + TOL).all(), \
        "DC-Laden über PV-Überschuss = getarntes Netzladen"
    # das gewollte Billig-Laden erscheint als expliziter Befehl ...
    charged = t.loc[t["batt_grid_charge_w"] > TOL]
    assert len(charged) > 0, "Billigfenster sollte explizit netzgeladen werden"
    # ... nur in den billigen Stunden
    assert (charged["price_ct_kwh"] < 15.0).all()


def test_export_cap_at_grid_connection():
    """Einspeisebegrenzung am Netzanschluss wird nie überschritten."""
    cfg = make_config()
    cfg.inverter.max_export_w = 2000.0
    idx = _day_index("2026-06-10")
    res = Optimizer(cfg).solve(_inputs(idx, pv=_pv_gauss(idx, 8000),
                                       load=300.0, soc=1500))
    assert not res.infeasible
    assert (res.table["grid_export_w"] <= 2000.0 + TOL).all()


@pytest.mark.slow
def test_car_switch_penalty_limits_toggling():
    """Hoher Schalt-Malus: Auto lädt in EINEM zusammenhängenden Block, auch
    wenn die Preise zappeln."""
    from datetime import time
    cfg = make_config()
    cfg.optimization.car_switch_penalty_ct = 1000.0
    cfg.vehicle.departure_time = time(7, 0)
    # 8-h-Fenster bis kurz nach der Abfahrt genügt (danach lädt das Auto nicht) –
    # ein voller Tag (96 Slots) machte das Auto-MILP nur unnötig langsam.
    start = pd.Timestamp("2026-01-20 00:00", tz=TZ)
    idx = pd.date_range(start, periods=8 * 4, freq=FREQ)
    price = np.where(idx.hour % 2 == 0, 10.0, 40.0).astype(float)  # Zickzack
    res = Optimizer(cfg).solve(_inputs(
        idx, pv=0.0, load=300.0, price=price,
        initial_car_soc_wh=0.4 * cfg.vehicle.capacity_wh, car_present=True))
    assert not res.infeasible
    on = (res.table["car_charge_w"].values > TOL).astype(int)
    starts = int(np.sum(np.diff(on) == 1) + on[0])
    assert on.sum() > 0, "Auto muss laden (Ziel-SoC)"
    assert starts == 1, f"Erwartet 1 Ladeblock, {starts} Starts gefunden"


def test_car_taper_limits_power_at_high_soc():
    """Ladekurve: oberhalb taper_start sinkt die zulässige Leistung linear."""
    cfg = make_config()
    from datetime import time
    cfg.vehicle.target_soc_percent = 100.0
    cfg.vehicle.taper_start_soc_percent = 50.0
    cfg.optimization.car_switch_penalty_ct = 0.0
    # Mit Taper dauert 40 -> 100 % ca. 7.6 h -> Abfahrt 20:00 statt 07:00.
    cfg.vehicle.departure_time = time(20, 0)
    idx = _day_index("2026-01-20")
    res = Optimizer(cfg).solve(_inputs(
        idx, pv=0.0, load=300.0, price=20.0,
        initial_car_soc_wh=0.4 * cfg.vehicle.capacity_wh, car_present=True))
    assert not res.infeasible
    t = res.table
    veh = cfg.vehicle
    assert t["car_soc_percent"].max() >= 99.5, "Ziel 100 % nicht erreicht"
    soc_start = np.r_[40.0, t["car_soc_percent"].values[:-1]]  # SoC am Slot-Anfang
    limit = veh.min_charge_w + (veh.max_charge_w - veh.min_charge_w) * \
        (100.0 - soc_start) / (100.0 - veh.taper_start_soc_percent)
    over = t["car_charge_w"].values > np.minimum(limit, veh.max_charge_w) + 5.0
    assert not over.any(), "Ladeleistung überschreitet die Taper-Kurve"


def test_departure_times_per_weekday():
    """mo-fr 07:00, Wochenende keine Abfahrt: Slots nur an Werktagen."""
    from datetime import time
    from ems.config import parse_departure_times
    cfg = make_config()
    cfg.vehicle.departure_times = parse_departure_times(
        {"sa": None, "so": "-"}, time(7, 0))
    # ganze Woche ab Montag 2026-01-19
    idx = _day_index("2026-01-19", days=7)
    slots = Optimizer(cfg)._departure_slot_indices(idx)
    assert len(slots) == 5, "genau 5 Werktags-Abfahrten erwartet"
    stamps = idx[slots]
    assert all(ts.weekday() < 5 for ts in stamps)
    assert all(ts.hour == 7 and ts.minute == 0 for ts in stamps)
    # Parser: unbekannter Wochentag -> Fehler
    try:
        parse_departure_times({"xx": "07:00"}, time(7, 0))
        assert False, "ValueError erwartet"
    except ValueError:
        pass


def test_departure_off_grid_snaps_to_earlier_slot():
    """Abfahrt 07:50 liegt nicht auf dem 15-min-Raster: der Zielslot wird auf
    den FRÜHEREN Slot (07:45) abgerundet, statt still zu entfallen."""
    from datetime import time
    cfg = make_config()
    cfg.vehicle.departure_times = None
    cfg.vehicle.departure_time = time(7, 50)
    idx = _day_index("2026-01-19")               # Montag
    slots = Optimizer(cfg)._departure_slot_indices(idx)
    assert len(slots) == 1, "genau ein (abgerundeter) Abfahrtslot erwartet"
    ts = idx[slots[0]]
    assert ts.hour == 7 and ts.minute == 45
    # exakt auf dem Raster bleibt unverändert
    cfg.vehicle.departure_time = time(7, 45)
    slots = Optimizer(cfg)._departure_slot_indices(idx)
    assert len(slots) == 1 and idx[slots[0]].minute == 45


def test_weekend_without_departures_no_forced_charging():
    """Alle Tage ohne Abfahrt: kein erzwungenes Laden zum Horizontende."""
    cfg = make_config()
    cfg.vehicle.departure_times = {d: None for d in range(7)}
    idx = _day_index("2026-01-24")               # Samstag
    res = Optimizer(cfg).solve(_inputs(
        idx, pv=0.0, load=300.0, price=30.0,
        initial_car_soc_wh=0.4 * cfg.vehicle.capacity_wh, car_present=True))
    assert not res.infeasible
    assert res.car_target_shortfall_wh == 0.0
    assert (res.table["car_charge_w"] <= TOL).all(), \
        "Ohne Abfahrtstage darf kein Laden erzwungen werden"


def test_dst_spring_forward_day():
    """DST-Frühjahrstag (23 h, 92 Slots): Tages-Logik läuft ohne Fehler."""
    cfg = make_config()
    idx = _day_index("2026-03-29")            # Zeitumstellung 02:00 -> 03:00
    assert len(idx) == 92
    res = Optimizer(cfg).solve(_inputs(idx, pv=_pv_gauss(idx, 6000), soc=3000))
    assert not res.infeasible
    assert len(res.table) == 92
    hb = cfg.house_battery
    assert res.table["house_soc_percent"].between(
        hb.min_soc_percent - 0.5, hb.max_soc_percent + 0.5).all()


def test_dst_autumn_day():
    """DST-Herbsttag (25 h, 100 Slots): Tages-Logik läuft ohne Fehler."""
    cfg = make_config()
    idx = _day_index("2026-10-25")            # Zeitumstellung 03:00 -> 02:00
    assert len(idx) == 100
    res = Optimizer(cfg).solve(_inputs(idx, pv=_pv_gauss(idx, 3000), soc=3000))
    assert not res.infeasible
    assert len(res.table) == 100


def test_no_spurious_discharge_block_when_pv_near_load():
    """PV≈Last (nur ~30 W Netto-Restlast): keine sinnlose Entladesperre, wenn der
    Akku ohnehin fast nichts täte (Melde-Schwelle act_floor, s. 5:45-Artefakt)."""
    import numpy as np
    cfg = make_config()
    cfg.optimization.terminal_soc_value = 31.0     # Restwert knapp > Preis -> halten
    idx = _day_index("2026-06-10")
    n = len(idx)
    load = np.full(n, 1000.0)
    pv = np.full(n, 970.0)                          # Netto-Entladung ~30 W < 100 W
    res = Optimizer(cfg).solve(_inputs(idx, pv=pv, load=load, price=30.0,
                                       soc=cfg.house_battery.capacity_wh * 0.6))
    assert not res.infeasible
    assert not res.table["mode"].isin(["hold", "limit_discharge"]).any(), \
        "sinnlose Entladesperre bei PV≈Last"
    assert (res.table["batt_discharge_limit_w"] > 1.0).all()


def test_warm_start_second_solve_reuses_previous_solution():
    """MIP-Warmstart: die Lösung des ersten Laufs wird (um den Zeitversatz
    verschoben) als Startlösung des Folgelaufs gesetzt - Folgelauf bleibt
    korrekt (Optimal, konsistente Tabelle). Nicht-Slot-Variablen (L_day_*)
    werden beim Verschieben ausgelassen."""
    import ems.optimizer as O
    O._warm_cache.clear()
    cfg = make_config()
    idx = _day_index("2026-06-10")
    res1 = Optimizer(cfg).solve(_inputs(idx, pv=_pv_gauss(idx, 6000),
                                        load=800.0, price=30.0))
    assert not res1.infeasible
    assert O._warm_cache and O._warm_cache["values"], "Warm-Cache leer"
    assert O._warm_cache["start"] == idx[0]
    # verschobene Werte für den Folgezyklus (1 Slot später) sind abrufbar
    warm = O._shifted_warm_values(idx[1], 15)
    assert warm, "keine verschobenen Warm-Werte"
    assert not any(k.startswith("L_day") for k in warm)
    # Folgelauf (1 Slot später) nutzt den Warmstart und bleibt korrekt
    res2 = Optimizer(cfg).solve(_inputs(idx[1:], pv=_pv_gauss(idx[1:], 6000),
                                        load=800.0, price=30.0))
    assert not res2.infeasible
    assert len(res2.table) == len(idx) - 1
    O._warm_cache.clear()


def test_highs_random_seed_gives_deterministic_results():
    """Regression: identischer Input lieferte je Solver-Lauf gelegentlich eine
    ANDERE unter mehreren gleichwertigen (Gap-Toleranz-)Lösungen - einmal live
    beobachtet als sinnloses Netzladen, das ein sofortiger Neulauf mit
    demselben Input nicht reproduzierte. Fester random_seed in make_solver
    macht "derselbe Input -> dieselbe Lösung" verlässlich."""
    import ems.optimizer as O
    O._warm_cache.clear()
    cfg = make_config()
    idx = _day_index("2026-06-10")
    inp = _inputs(idx, pv=_pv_gauss(idx, 6000), load=800.0, price=30.0)
    r1 = Optimizer(cfg).solve(inp)
    O._warm_cache.clear()          # kein Warmstart-Effekt, reiner Solver-Vergleich
    r2 = Optimizer(cfg).solve(inp)
    assert not r1.infeasible and not r2.infeasible
    assert r1.total_cost_ct == pytest.approx(r2.total_cost_ct, abs=1e-6)
    np.testing.assert_allclose(r1.table["batt_ac_charge_w"].values,
                               r2.table["batt_ac_charge_w"].values, atol=1e-6)
    O._warm_cache.clear()


def test_max_import_w_caps_grid_draw():
    """Hausanschluss-Grenze: auch bei stark negativen Preisen (Netzladen
    maximal attraktiv) darf der geplante Netzbezug die Sicherungsgrenze
    nie überschreiten."""
    cfg = make_config()
    cfg.inverter.max_import_w = 3000.0
    idx = _day_index("2026-01-15")
    n = len(idx)
    price = np.full(n, 30.0)
    price[20:36] = -10.0                      # 4 h stark negativ -> Netzladen
    res = Optimizer(cfg).solve(_inputs(idx, pv=0.0, load=800.0, price=price,
                                       soc=cfg.house_battery.min_soc_wh))
    assert not res.infeasible
    imp = res.table["grid_import_w"].values
    assert (imp <= 3000.0 + TOL).all(), f"max Import {imp.max():.0f} W > Limit"
    assert (res.table["batt_ac_charge_w"].values > 5).any(), \
        "Szenario prüft nichts - bei -10 ct sollte netzgeladen werden"


def test_infeasible_diagnosis_names_probable_cause():
    """Bei Infeasibility grenzt die Relaxations-Diagnose die Ursache ein und
    hängt sie als infeasible_reason an (fürs Log/Ereignis-Panel). Hier wird die
    Unlösbarkeit über min_soc > max_soc erzwungen -> Diagnose muss die
    Akku-SoC-Grenze benennen (inkl. Eingangslage)."""
    cfg = make_config()
    cfg.optimization.solver = "highs"            # Live-Solver; meldet Infeasible sauber
    cfg.house_battery.min_soc_percent = 95.0
    cfg.house_battery.max_soc_percent = 90.0     # leeres SoC-Intervall -> infeasible
    idx = _day_index("2026-07-15")
    res = Optimizer(cfg).solve(_inputs(
        idx, pv=0.0, load=500.0, price=30.0,
        soc=cfg.house_battery.capacity_wh * 0.5))
    assert res.infeasible
    assert res.infeasible_reason, "keine Ursachen-Diagnose gesetzt"
    assert "Akku-Mindest-SoC" in res.infeasible_reason
    assert "SoC" in res.infeasible_reason and "Slots" in res.infeasible_reason


def test_mode_prefill_charges_minimum_soc_before_shaping():
    """peak/late schieben das Laden bewusst nach hinten - bei leerem Akku blieb
    er dadurch den ganzen Vormittag fast leer, waehrend die PV ins Netz ging.
    Mit mode_prefill_soc_percent wird der Boden zuerst geladen; danach greift
    die Modus-Formung wieder. Der Boden wird NICHT gehalten (kein Entladeverbot)."""
    cfg = make_config()
    cfg.optimization.charge_strategy = "late"
    idx = _day_index("2026-07-15")
    inp = _inputs(idx, pv=_pv_gauss(idx, 8000.0), load=400.0, price=30.0,
                  soc=cfg.house_battery.min_soc_wh)          # Akku leer

    def first_at_30(res):
        soc = res.table["house_soc_percent"].values
        hit = np.where(soc >= 30.0)[0]
        return int(hit[0]) if len(hit) else 10**6

    off = Optimizer(cfg).solve(inp)
    cfg.optimization.mode_prefill_soc_percent = 30.0
    on = Optimizer(cfg).solve(inp)
    assert not off.infeasible and not on.infeasible
    assert first_at_30(on) < first_at_30(off), \
        "Vorladen erreicht den Mindest-SoC nicht frueher"
    # Wirtschaftlich darf das kaum kosten (PV waere sonst exportiert worden).
    assert on.total_cost_ct <= off.total_cost_ct + 100.0
    # Kein Netzladen: in peak/late gilt ac == 0, der Boden darf das nicht kippen.
    assert float(on.table["batt_ac_charge_w"].max()) < 1.0
    # 0 % (Default) laesst das Verhalten unveraendert.
    cfg.optimization.mode_prefill_soc_percent = 0.0
    assert first_at_30(Optimizer(cfg).solve(inp)) == first_at_30(off)


def test_grid_overload_limit_is_soft_not_infeasible():
    """Eine Lastspitze, die selbst mit voller Akku-Entladung (5 kW) über der
    Hausanschluss-Grenze (3 kW) liegt, macht den Plan NICHT infeasible (kein
    Rückfall auf 'auto ohne Eingriff'): die Grenze ist weich, der betroffene
    Slot zahlt die hohe Strafe, grid_overload_wh > 0, der Rest bleibt optimiert
    und außerhalb der Spitze unter der Grenze."""
    cfg = make_config()
    cfg.inverter.max_import_w = 3000.0
    idx = _day_index("2026-01-15")
    n = len(idx)
    load = np.full(n, 500.0)
    load[40:44] = 12000.0                     # 1 h weit über Grenze + Entladung
    res = Optimizer(cfg).solve(_inputs(
        idx, pv=0.0, load=load, price=30.0, soc=cfg.house_battery.min_soc_wh))
    assert not res.infeasible, "weiche Grenze darf nicht auf neutral zurückfallen"
    assert res.grid_overload_wh > 100.0, "Überschreitung muss gemeldet werden"
    imp = res.table["grid_import_w"].values
    assert imp[0] <= 3000.0 + TOL, "außerhalb der Spitze unter der Grenze"


def _evening_reserve_scenario(cfg):
    """Voller Akku, keine PV, konstante Last; das Abendfenster 16-20 Uhr ist
    das teuerste (30 ct) - ohne Reserve entlädt der Akku genau dort und läuft
    im Fenster leer. Der Akku (9 kWh nutzbar) deckt nicht den ganzen Tag."""
    idx = _day_index("2026-01-20")
    hour = np.asarray(idx.hour, dtype=float)
    price = np.where((hour >= 16) & (hour < 20), 30.0, 20.0)
    # Störeinfluss ausblenden, um den Reserve-Mechanismus isoliert zu prüfen.
    cfg.optimization.battery_hold_penalty_ct_kwh = 0.0
    return idx, _inputs(idx, pv=0.0, load=2000.0, price=price,
                        soc=cfg.house_battery.max_soc_wh)


def _in_window_min_soc(table, idx):
    mask = (idx.hour >= 16) & (idx.hour < 20)
    return float(table.loc[mask, "house_soc_percent"].min())


def _enable_evening_reserve(cfg, penalty):
    from datetime import time
    o = cfg.optimization
    o.evening_reserve_soc_percent = 70.0
    o.evening_reserve_start = time(16, 0)
    o.evening_reserve_end = time(20, 0)
    o.evening_reserve_penalty_ct_kwh = penalty


def test_evening_reserve_holds_soc_before_peak():
    """Abend-Reserve (weicher SoC-Boden) hält den Akku im Fenster über der
    konfigurierten Reserve, obwohl er dort ohne Reserve am günstigsten leerläuft."""
    cfg_off = make_config()
    idx, inp = _evening_reserve_scenario(cfg_off)
    off = Optimizer(cfg_off).solve(inp)
    assert not off.infeasible
    soc_off = _in_window_min_soc(off.table, idx)

    cfg_on = make_config()
    _, inp_on = _evening_reserve_scenario(cfg_on)
    _enable_evening_reserve(cfg_on, penalty=100.0)   # >> Preis-Spread (10 ct)
    on = Optimizer(cfg_on).solve(inp_on)
    assert not on.infeasible
    soc_on = _in_window_min_soc(on.table, idx)

    assert soc_off < 40.0, \
        f"Ohne Reserve sollte der Akku im Fenster leerlaufen (min {soc_off:.0f} %)"
    assert soc_on >= 68.0, \
        f"Mit Reserve muss der SoC im Fenster >= ~70 % bleiben (min {soc_on:.0f} %)"


def test_evening_reserve_yields_to_large_price_advantage():
    """Weiche Grenze: ein hinreichend großer Spread überstimmt die Reserve -
    bei kleinem Malus entlädt der Akku trotzdem in die teure Stunde."""
    cfg = make_config()
    idx, inp = _evening_reserve_scenario(cfg)
    _enable_evening_reserve(cfg, penalty=1.0)        # << Preis-Spread (10 ct)
    res = Optimizer(cfg).solve(inp)
    assert not res.infeasible
    soc = _in_window_min_soc(res.table, idx)
    assert soc < 40.0, \
        f"Kleiner Malus darf die Arbitrage nicht blockieren (min {soc:.0f} %)"


def _two_peak_scenario(cfg):
    """Voller Akku, keine PV, konstante Last; zwei Preisspitzen: Morgen 42 ct
    (06-11) minimal teurer als Abend 40 ct (18-23). Der Akku reicht nur für EINE
    Spitze. Ohne Reserve deckt er die (teurere) Morgenspitze -> abends leer."""
    idx = _day_index("2026-01-20")
    hour = np.asarray(idx.hour, dtype=float)
    price = np.full(len(idx), 20.0)
    price[(hour >= 6) & (hour < 11)] = 42.0
    price[(hour >= 18) & (hour < 23)] = 40.0
    cfg.optimization.battery_hold_penalty_ct_kwh = 0.0
    cfg.optimization.terminal_soc_value = 0.0   # End-SoC nicht bewerten (isoliert)
    # Kein Netzladen: sonst lädt der Optimierer mittags günstig nach und deckt
    # BEIDE Spitzen -> es gäbe keinen Engpass, den die Reserve entscheiden muss.
    cfg.house_battery.max_ac_charge_w = 0.0
    return idx, _inputs(idx, pv=0.0, load=1500.0, price=price,
                        soc=cfg.house_battery.max_soc_wh)


def _soc_at(table, idx, hour):
    return float(table.loc[idx.hour == hour, "house_soc_percent"].iloc[0])


def test_adaptive_evening_reserve_holds_for_evening_peak():
    """Adaptive Reserve dimensioniert Höhe/Fenster aus der Abend-Restlast: der
    Akku wird bis zum Abend-Peak gehalten statt in der teureren Morgenspitze
    verbraucht - obwohl das (deterministisch) minimal teurer ist."""
    cfg_off = make_config()
    idx, inp = _two_peak_scenario(cfg_off)
    off = Optimizer(cfg_off).solve(inp)
    assert not off.infeasible

    cfg_on = make_config()
    _, inp_on = _two_peak_scenario(cfg_on)
    o = cfg_on.optimization
    o.evening_reserve_auto = True
    o.evening_reserve_penalty_ct_kwh = 100.0
    o.evening_reserve_hold_from_hour = 11
    on = Optimizer(cfg_on).solve(inp_on)
    assert not on.infeasible

    # Ohne Reserve: Akku in der Morgenspitze verbraucht -> um 18 Uhr fast leer.
    assert _soc_at(off.table, idx, 18) < 40.0, \
        f"Ohne Reserve sollte der Akku bis zum Abend leer sein ({_soc_at(off.table, idx, 18):.0f} %)"
    # Mit Auto-Reserve: für die Abendspitze gehalten -> um 18 Uhr noch hoch.
    assert _soc_at(on.table, idx, 18) >= 80.0, \
        f"Auto-Reserve muss den Akku für den Abend halten ({_soc_at(on.table, idx, 18):.0f} %)"


def test_adaptive_evening_reserve_skips_flat_price_days():
    """An einem flachen Preistag (kein Abend-Peak) legt die adaptive Reserve
    keinen Boden an -> der Akku wird normal (früh) genutzt."""
    cfg = make_config()
    idx = _day_index("2026-01-20")
    o = cfg.optimization
    o.evening_reserve_auto = True
    o.evening_reserve_penalty_ct_kwh = 100.0
    o.battery_hold_penalty_ct_kwh = 0.0
    o.terminal_soc_value = 0.0
    inp = _inputs(idx, pv=0.0, load=1500.0, price=25.0,   # konstant, kein Peak
                  soc=cfg.house_battery.max_soc_wh)
    res = Optimizer(cfg).solve(inp)
    assert not res.infeasible
    # Ohne erkannten Peak keine Reserve -> Akku deckt die frühesten Laststunden
    # (keine künstliche Zurückhaltung bis zum Abend).
    assert _soc_at(res.table, idx, 6) < 95.0


def test_sufficiency_block_stays_feasible_with_full_battery_and_tiny_need():
    """Voller Akku + Restlastphase mit Bedarf < 1 Wh war unloesbar.

    ``available - need + 1 <= usable * sufficient`` laesst bei available =
    usable und need < 1 Wh auch sufficient=1 nicht zu - der gesamte Horizont
    fiel auf den neutralen Plan zurueck. Ausloeser: ein einzelner Slot mit
    2-4 W Defizit zwischen Ueberschuss-Slots.
    """
    import numpy as np
    import pandas as pd
    cfg = make_config()
    cfg.optimization.standby_discharge_w = 0.0
    cfg.optimization.battery_hold_penalty_ct_kwh = 5.0
    cfg.optimization.allow_grid_discharge = False
    cfg.controllable_loads = []
    idx = pd.date_range(pd.Timestamp("2026-07-26 10:00", tz="Europe/Berlin"),
                        periods=16, freq="15min")
    n = len(idx)
    house = np.full(n, 500.0)
    pv = np.full(n, 2500.0)
    pv[0] = 500.0 - 3.0                    # 3 W Defizit -> ~0,8 Wh Bedarf
    price = np.full(n, 25.0)
    inp = OptimizerInputs(
        index=idx, house_load_w=house, pv_w=pv, price_ct_kwh=price,
        feedin_ct_kwh=np.full(n, 8.0),
        initial_house_soc_wh=cfg.house_battery.max_soc_wh,
        spot_price_ct_kwh=price)
    res = Optimizer(cfg, store_warm=False, stabilize_plan=False).solve(inp)
    assert res.status == "Optimal", res.status
    assert not res.infeasible


def _polish_problem():
    import pulp
    from ems.lp_compat import lp_var
    prob = pulp.LpProblem("p", pulp.LpMinimize)
    x = lp_var(prob, "x", 0, 10)
    b = lp_var(prob, "b", 0, 1, cat="Binary")
    prob += x + 5 * b
    prob += x + 10 * b >= 4
    x.varValue, b.varValue = 4.0, 0.0     # Ausgangsstand: Zielwert 4
    return prob, x, b


def test_polish_keeps_previous_solution_when_objective_gets_worse(monkeypatch):
    """Ein Zeitlimit-Zwischenstand meldet ebenfalls "Optimal" - die Politur
    darf ihn nicht uebernehmen, wenn er schlechter ist als der Ausgangsstand."""
    from ems import optimizer as opt
    prob, x, b = _polish_problem()
    seen = {}

    def fake_make_solver(cfg, warm_values=None, exact=False, time_limit_s=None):
        seen["limit"], seen["exact"] = time_limit_s, exact
        return object()

    def fake_solve(prob_, solver):
        x.varValue = 9.0                   # zulaessig, aber schlechter (9 > 4)
        return opt.OPTIMAL

    cfg = make_config()
    cfg.optimization.solver_time_limit_s = 120
    monkeypatch.setattr(opt, "make_solver", fake_make_solver)
    monkeypatch.setattr(opt, "lp_solve", fake_solve)
    assert opt._polish_continuous(prob, cfg) is False
    assert (x.varValue, b.varValue) == (4.0, 0.0)
    assert (b.lowBound, b.upBound) == (0, 1)
    # eigenes kurzes Zeitlimit statt des vollen Hauptlauf-Budgets
    assert seen == {"limit": 30.0, "exact": True}
    cfg.optimization.solver_time_limit_s = 10
    opt._polish_continuous(prob, cfg)
    assert seen["limit"] == 10.0


def test_polish_accepts_equal_or_better_objective(monkeypatch):
    from ems import optimizer as opt
    prob, x, b = _polish_problem()
    x.varValue = 6.0                       # Ausgangsstand mit Rest: Zielwert 6
    cfg = make_config()
    assert opt._polish_continuous(prob, cfg) is True
    assert x.varValue == pytest.approx(4.0)


def test_make_solver_time_limit_override():
    from ems.optimizer import make_solver
    cfg = make_config()
    cfg.optimization.solver_time_limit_s = 60
    assert getattr(make_solver(cfg, exact=True, time_limit_s=30.0),
                   "timeLimit", None) == 30.0
    assert getattr(make_solver(cfg), "timeLimit", None) == 60


# ---- Offener Punkt 14 der Pruefung vom 09.12.2026 ------------------------- #
@pytest.mark.parametrize("grenzen", [
    {"max_charge_w": 9000.0},                    # z.B. per autoread_limits
    {"max_charge_w": None, "max_ac_charge_w": 7000.0},
])
def test_asap_stays_feasible_when_total_charge_limit_exceeds_dc_limit(grenzen):
    """"Laedt mit voller Leistung" war an die GESAMT-Ladegrenze gebunden. Liegt
    sie ueber der DC-Grenze, ist sie nur mit Netzladen erreichbar - und das
    schliesst Einspeisen aus. Jeder asap-Slot mit PV-Ueberschuss ueber der
    DC-Grenze und nicht vollem Akku war unloesbar; der ganze Horizont fiel auf
    "auto" zurueck. autoread_limits ueberschreibt beim Start nur max_charge_w."""
    cfg = make_config()
    cfg.vehicle.enabled = False
    cfg.optimization.charge_strategy = "asap"
    hb = cfg.house_battery
    hb.capacity_wh = 30000.0
    hb.max_dc_charge_w = 5000.0
    for name, wert in grenzen.items():
        setattr(hb, name, wert)
    assert hb.max_total_charge_w > hb.max_dc_charge_w
    idx = _day_index("2026-06-10")
    res = Optimizer(cfg, store_warm=False, stabilize_plan=False).solve(
        _inputs(idx, pv=_pv_gauss(idx, 8000), soc=3000))
    assert not res.infeasible, res.infeasible_reason
    t = res.table
    # Die Regel selbst bleibt: eingespeist wird nur bei vollem Akku oder
    # voller Ladung aus PV.
    einspeisung = t["grid_export_w"] > TOL
    voll = t["house_soc_wh"] >= hb.max_soc_wh - 50.0
    volle_ladung = (t["batt_dc_charge_w"] + t["batt_ac_charge_w"]
                    >= hb.max_dc_charge_w - 50.0)
    assert (voll | volle_ladung)[einspeisung].all()


# ---- Offener Punkt 15 der Pruefung vom 09.12.2026 ------------------------- #
def _plan_mit_last_im_ueberschuss(strategie: str):
    from ems.config import ControllableLoad
    cfg = make_config()
    cfg.vehicle.enabled = False
    cfg.optimization.charge_strategy = strategie
    cfg.controllable_loads = [ControllableLoad(
        name="wp", type="deferrable", power_w=2000.0, runtime_minutes=240.0,
        window_from_hour=11, window_to_hour=15, switch_penalty_ct=0.0,
        deadline_hours=0.0)]
    idx = _day_index("2026-10-10")
    h = np.asarray(idx.hour, dtype=float)
    preis = np.where((h >= 10) & (h < 16), 12.0, 40.0)
    last = np.where(h >= 17, 1500.0, 400.0)
    inp = _inputs(idx, pv=_pv_gauss(idx, 3500), load=last, price=preis,
                  soc=1000)
    res = Optimizer(cfg, store_warm=False, stabilize_plan=False).solve(inp)
    assert not res.infeasible, res.infeasible_reason
    return cfg, inp, res


@pytest.mark.parametrize("strategie", ["peak", "asap"])
def test_dc_charge_is_limited_to_the_surplus_left_by_controllable_loads(strategie):
    """Die DC-Ladegrenze rechnete nur mit der Grundlast. Lief im selben Slot
    eine steuerbare Last, durfte der ganze (PV - Grundlast) in den Akku und die
    Last kam aus dem Netz: getarntes Netzladen. Der E3DC fuehrt das im
    Automatikbetrieb nicht aus - er laedt nur, was nach ALLEN Verbrauchern
    uebrig ist; der geplante SoC war zu hoch."""
    cfg, inp, res = _plan_mit_last_im_ueberschuss(strategie)
    t = res.table
    rest = (t["pv_w"] - t["house_load_w"] - t["load_wp_w"]).clip(lower=0.0)
    zuviel = (t["batt_dc_charge_w"] - rest).clip(lower=0.0)
    assert zuviel.max() <= 5.0, (
        f"{int((zuviel > 5.0).sum())} Slots mit DC-Laden ueber dem Rest-"
        f"Ueberschuss, {zuviel.sum() * 0.25 / 1000:.2f} kWh")


def test_validator_flags_dc_charge_beyond_the_surplus_after_loads():
    """Die Planpruefung hatte dieselbe Luecke und meldete nichts."""
    from ems.validate import validate_plan
    cfg, inp, res = _plan_mit_last_im_ueberschuss("peak")
    t = res.table
    laeuft = t["load_wp_w"] > 5.0
    assert laeuft.any()
    # Plan verfaelschen: im ersten Slot mit laufender Last den ganzen
    # Grundlast-Ueberschuss laden.
    k = t.index[laeuft][0]
    t.loc[k, "batt_dc_charge_w"] = max(0.0, t.loc[k, "pv_w"]
                                       - t.loc[k, "house_load_w"])
    assert t.loc[k, "batt_dc_charge_w"] > 200.0
    regeln = [v.rule for v in validate_plan(cfg, res, inp)
              if v.severity == "error"]
    assert "pv.dc_le_surplus" in regeln


# ---- Offener Punkt 16 der Pruefung vom 09.12.2026 (Kleinteile) ------------ #
def _nacht_index(stunden: int = 6) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp("2026-12-10 00:00", tz="Europe/Berlin"),
                         periods=stunden * 4, freq="15min")


def test_hold_rule_allows_the_import_the_inverter_cannot_avoid():
    """Der "unvermeidbare Netzbezug" der Halteregel rechnete nur mit der
    Entladeleistung des Akkus. Die Entladung ist aber auch durch den
    Wechselrichter begrenzt: bei max_discharge_w > WR-Leistung (so setzt es
    _apply_system_limits: 12120 W gegen 12000 W) und einem Slot mit mehr
    Last als der WR liefert war der Plan unloesbar."""
    cfg = make_config()
    cfg.vehicle.enabled = False
    cfg.inverter.max_ac_power_w = 12000.0
    cfg.house_battery.max_discharge_w = 12120.0
    cfg.house_battery.capacity_wh = 20000.0
    idx = _nacht_index()
    last = np.full(len(idx), 600.0)
    last[0] = 12500.0
    res = Optimizer(cfg, store_warm=False, stabilize_plan=False).solve(
        _inputs(idx, load=last, soc=15000))
    assert not res.infeasible, res.infeasible_reason
    assert res.table["grid_import_w"].iloc[0] == pytest.approx(500.0, abs=5.0)


@pytest.mark.parametrize("abstand_wh", [-5.0, -0.5, -0.05, 0.5, 5.0])
def test_sufficiency_has_no_infeasible_band_just_below_the_need(abstand_wh):
    """sufficient wurde erzwungen, sobald die verfuegbare Energie mehr als
    Bedarf - 1 Wh betrug; alle Defizit-Slots zu decken braucht aber den
    ganzen Bedarf. Dazwischen (available in (need - 1, need)) war der Plan
    unloesbar - ein Zyklus Rueckfall auf "auto" samt Alarm."""
    cfg = make_config()
    cfg.vehicle.enabled = False
    hb = cfg.house_battery
    idx = _nacht_index()
    bedarf = len(idx) * 600.0 * 0.25 / hb.discharge_efficiency
    res = Optimizer(cfg, store_warm=False, stabilize_plan=False).solve(
        _inputs(idx, load=600.0, soc=hb.min_soc_wh + bedarf + abstand_wh))
    assert not res.infeasible, res.infeasible_reason


def test_power_headroom_does_not_become_a_limit_command():
    """power_headroom_percent soll dem Echtzeit-Regler Reserve LASSEN. Die
    Befehlsuebersetzung verglich die gedrosselt geplante Leistung aber mit
    der vollen Nennleistung und meldete jeden Slot an der Planungsgrenze als
    Eingriff - der E3DC wurde genau dort gedeckelt."""
    cfg = make_config()
    cfg.vehicle.enabled = False
    cfg.optimization.power_headroom_percent = 10.0
    cfg.optimization.charge_strategy = "asap"
    cfg.house_battery.capacity_wh = 30000.0
    idx = _day_index("2026-06-10")
    last = np.full(len(idx), 500.0)
    last[80:84] = 7000.0
    res = Optimizer(cfg, store_warm=False, stabilize_plan=False).solve(
        _inputs(idx, pv=_pv_gauss(idx, 8000), load=last, soc=6000))
    assert not res.infeasible
    t = res.table
    hb = cfg.house_battery
    an_ladegrenze = t["batt_dc_charge_w"] >= 0.9 * hb.max_dc_charge_w - 5.0
    an_entladegrenze = t["batt_discharge_w"] >= 0.9 * hb.max_discharge_w - 5.0
    assert an_ladegrenze.any() and an_entladegrenze.any()
    assert not t.loc[an_ladegrenze, "mode"].isin(
        ["limit_charge", "block_charge"]).any()
    assert not t.loc[an_entladegrenze, "mode"].isin(
        ["limit_discharge", "hold"]).any()


def _dcfrei_variablen(monkeypatch, lasten) -> int:
    """Zaehlt die Hilfsbinaeren der DC-Ladegrenze, die ein Lauf anlegt."""
    import ems.optimizer as O
    namen = []
    echt = O.lp_var

    def mitschreiben(prob, name, *a, **k):
        namen.append(name)
        return echt(prob, name, *a, **k)

    monkeypatch.setattr(O, "lp_var", mitschreiben)
    cfg = make_config()
    cfg.vehicle.enabled = False
    cfg.controllable_loads = lasten
    idx = _day_index("2026-06-10")
    res = Optimizer(cfg, store_warm=False, stabilize_plan=False).solve(
        _inputs(idx, pv=_pv_gauss(idx, 6000), load=400.0, soc=3000,
                ambient_temp_c=np.full(len(idx), 20.0),
                load_state={"pool": 27.5}))
    assert not res.infeasible, res.infeasible_reason
    return sum(n.startswith("dcfrei_") for n in namen)


def test_dc_surplus_binaries_only_where_a_load_can_draw_from_the_grid(monkeypatch):
    """Die Hilfsbinaeren der DC-Ladegrenze kosten Rechenzeit (Sommer-Replay
    09.12.2026 mit Pool: 12 Staende, in den schweren Faellen +30 bis +100 %,
    einmal ins Zeitlimit) und nuetzen nur, wo eine Last ueberhaupt Netzstrom
    ziehen darf. Eine thermische Last mit no_grid_import kann das nicht -
    dort hat das alte Modell im Replay kein getarntes Netzladen geplant."""
    from ems.config import ControllableLoad, LoadStage

    def pool(nur_pv: bool):
        return ControllableLoad(
            name="pool", type="thermal", volume_l=7000.0, target_c=28.0,
            min_c=27.0, max_c=29.0, loss_w_per_k=100.0, switch_penalty_ct=0.0,
            no_grid_import=nur_pv,
            stages=[LoadStage(name="klein", power_w=400.0, heat_w=3000.0)])

    assert _dcfrei_variablen(monkeypatch, [pool(True)]) == 0
    assert _dcfrei_variablen(monkeypatch, [pool(False)]) > 0
    assert _dcfrei_variablen(monkeypatch, []) == 0
