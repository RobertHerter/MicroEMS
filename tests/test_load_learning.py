"""Lastprofil verschiebbarer Lasten aus der Rueckmeldung anlernen
(ems/load_learning.py). Der Optimierer kann das Profil laengst fahren
(ControllableLoad.power_profile_w) - gelernt wurde es bisher nicht.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ems.load_learning import (APPLY_MIN_RUNS, detect_runs, learn_profile,
                               maybe_apply)
from tests.test_synthetic import make_config

TZ = "Europe/Berlin"
DT = 0.25
# Waschgang: Heizphase, Waschen, Schleudern - genau die Form, die eine
# konstante Leistung nicht abbilden kann.
CYCLE = [2000.0, 2000.0, 300.0, 200.0, 200.0, 200.0, 500.0, 300.0]


def _series(starts, cycle=CYCLE, days=4, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-07-01", periods=96 * days, freq="15min", tz=TZ)
    v = np.zeros(len(idx))
    for day, slot in enumerate(starts):
        c = np.array(cycle, dtype=float)
        if noise:
            c = c * (1.0 + rng.normal(0.0, noise, len(c)))
        v[day * 96 + slot:day * 96 + slot + len(c)] = c
    return pd.Series(v, index=idx)


def test_runs_are_detected_and_the_profile_is_recovered():
    profile = learn_profile(_series([30, 40, 50]), DT)
    assert profile is not None
    assert profile.n_runs == 3
    assert profile.power_w == pytest.approx(CYCLE)
    assert profile.runtime_minutes == pytest.approx(120.0)
    assert profile.energy_kwh == pytest.approx(1.425, abs=0.01)
    assert profile.usable is True


def test_short_dips_inside_a_run_do_not_split_it():
    """Zwischen Waschen und Schleudern faellt die Leistung kurz auf 0 - das ist
    EIN Lauf, nicht zwei."""
    cycle = [2000.0, 2000.0, 0.0, 0.0, 500.0, 300.0]
    runs = detect_runs(_series([30], cycle=cycle))
    assert len(runs) == 1 and runs[0].slots == 6


def test_a_long_gap_starts_a_new_run():
    idx = pd.date_range("2026-07-01", periods=40, freq="15min", tz=TZ)
    v = np.zeros(40)
    v[2:6] = 1500.0
    v[20:24] = 1500.0          # deutlich spaeter -> eigener Lauf
    assert len(detect_runs(pd.Series(v, index=idx))) == 2


def test_standby_is_not_a_run():
    """Uhr und Display ziehen dauerhaft ein paar Watt - kein Waschgang."""
    idx = pd.date_range("2026-07-01", periods=96, freq="15min", tz=TZ)
    assert detect_runs(pd.Series(np.full(96, 8.0), index=idx)) == []


def test_median_ignores_an_aborted_run():
    """Ein abgebrochener Lauf darf das Profil nicht verziehen - deshalb Median
    je Slotposition statt Mittelwert."""
    s = _series([30, 40, 50])
    s.iloc[3 * 96 + 10:3 * 96 + 12] = 2000.0      # kurzer Fehlstart am 4. Tag
    profile = learn_profile(s, DT)
    assert profile.power_w == pytest.approx(CYCLE)


def test_noisy_runs_still_give_a_sane_profile():
    profile = learn_profile(_series([30, 40, 50, 60], noise=0.08), DT)
    assert profile.n_runs == 4
    assert profile.power_w[0] == pytest.approx(2000.0, rel=0.15)
    assert profile.energy_kwh == pytest.approx(1.425, rel=0.15)


def test_empty_input():
    assert learn_profile(pd.Series(dtype="float64"), DT) is None


# --------------------------------------------------------------------------- #
# Uebernahme
# --------------------------------------------------------------------------- #
def _load(name="Waschmaschine"):
    cfg = make_config()
    for ld in cfg.controllable_loads:
        if ld.type == "deferrable":
            return ld
    from ems.config import ControllableLoad
    return ControllableLoad(name=name, type="deferrable", enabled=True)


def test_apply_writes_profile_and_runtime(tmp_path, monkeypatch):
    written = {}
    monkeypatch.setattr("ems.config.save_override",
                        lambda p, k, v: written.update({k: v}))
    profile = learn_profile(_series([30, 40, 50]), DT)
    out = maybe_apply(profile, _load(), str(tmp_path / "config.yaml"))
    assert out is not None
    keys = sorted(written)
    assert any(k.endswith("power_profile_w") for k in keys)
    assert any(k.endswith("runtime_minutes") for k in keys)
    assert written[[k for k in keys if k.endswith("power_profile_w")][0]] \
        == pytest.approx(CYCLE)


def test_apply_refuses_a_single_run(tmp_path, monkeypatch):
    """Ein einzelner Lauf ist kein Profil - erst ab mehreren uebernehmen."""
    monkeypatch.setattr("ems.config.save_override",
                        lambda *a, **k: pytest.fail("darf nicht schreiben"))
    profile = learn_profile(_series([30]), DT)
    assert profile.n_runs < APPLY_MIN_RUNS
    assert maybe_apply(profile, _load(), str(tmp_path / "config.yaml")) is None


# --------------------------------------------------------------------------- #
# Bedienelement: Panel und Endpoint
# --------------------------------------------------------------------------- #
def test_dashboard_panel_shows_learned_profiles():
    from ems.config import ControllableLoad
    from ems.dashboard import _load_profile_block
    cfg = make_config()
    cfg.controllable_loads = [ControllableLoad(
        name="Waschmaschine", type="deferrable", enabled=True,
        power_w=2000.0, runtime_minutes=120.0)]
    html = _load_profile_block(cfg)
    assert 'id="profile-panel"' in html and 'id="lp-tiles"' in html
    assert "▤ Gelernte Lastprofile" in html
    assert 'id="lp-dot"' in html and 'id="lp-summary"' in html
    # "In der Planung" heisst aktiv UND Profil - hier fehlt das Profil.
    assert "0/1 in der Planung" in html
    assert "learned+'/'+rows.length+' gelernt" in html
    assert "api/load-profiles.json" in html
    assert "toggle" in html                     # laedt erst beim Aufklappen
    # Ohne verschiebbare Last gibt es nichts anzuzeigen.
    cfg.controllable_loads = []
    assert _load_profile_block(cfg) == ""


def test_load_profiles_endpoint(tmp_path):
    from ems import main as m
    cfg = make_config()
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "hist.sqlite")
    assert m._resolve_get_route("/api/load-profiles.json", cfg,
                                has_schedule_runner=False) == (
        "status", "/api/load-profiles.json")
    obj, code = m._status_api_payload("/api/load-profiles.json", cfg)
    assert code == 200 and obj["min_runs"] == APPLY_MIN_RUNS
    # Ohne Rueckmeldung: die Last erscheint, aber ohne erfundenes Profil.
    for row in obj["loads"]:
        assert row["learned"] is None and row.get("reason")


def test_a_long_pause_inside_a_run_is_bridged():
    """Ein Lauf ist nicht beendet, sobald die Leistung auf 0 faellt: Waschpause,
    Abpumpen und die Trocknungsphase der Spuelmaschine ziehen minutenlang fast
    nichts. Erst anhaltende Null beendet den Lauf."""
    idx = pd.date_range("2026-07-01", periods=40, freq="15min", tz=TZ)
    v = np.zeros(40)
    v[0:4] = 2000.0          # Heizphase
    v[4:8] = 0.0             # 1 h fast nichts (Trocknung/Pause)
    v[8:10] = 600.0          # Schleudern
    runs = detect_runs(pd.Series(v, index=idx))
    assert len(runs) == 1, [r.slots for r in runs]
    assert runs[0].slots == 10          # Pause gehoert zum Lauf


def test_a_gap_beyond_the_tolerance_splits_the_run():
    """Zwei Waschgaenge duerfen nicht zu einem verschmelzen."""
    idx = pd.date_range("2026-07-01", periods=48, freq="15min", tz=TZ)
    v = np.zeros(48)
    v[0:4] = 2000.0
    v[12:16] = 2000.0        # 2 h spaeter -> eigener Lauf
    runs = detect_runs(pd.Series(v, index=idx))
    assert len(runs) == 2, [r.slots for r in runs]


# ---- Pruefung vom 09.12.2026: Luecken in der Rueckmeldung ----------------- #
def test_runs_days_apart_are_not_joined_across_missing_rows():
    """Die Rueckmeldung enthaelt nur Slots MIT Zeilen. War die Steckdose (oder
    das EMS) zwischen zwei Laeufen offline, lagen die Laeufe in der Reihe
    direkt hintereinander und wurden zu einem doppelt so langen verschmolzen -
    MAX_GAP_SLOTS zaehlte Zeilen statt Zeit."""
    erster = pd.date_range("2026-07-01 10:00", periods=6, freq="15min", tz=TZ)
    zweiter = pd.date_range("2026-07-04 14:00", periods=6, freq="15min", tz=TZ)
    reihe = pd.Series(1500.0, index=erster.append(zweiter))
    laeufe = detect_runs(reihe)
    assert [len(r.power_w) for r in laeufe] == [6, 6]
    assert [r.start for r in laeufe] == [erster[0], zweiter[0]]


def test_short_hole_inside_a_run_still_counts_as_pause():
    """Fehlen innerhalb eines Laufs wenige Slots (eine verlorene Meldung),
    bleibt es EIN Lauf - die Luecke zaehlt wie eine Pause, als 0 W."""
    idx = pd.date_range("2026-07-01 10:00", periods=8, freq="15min", tz=TZ)
    reihe = pd.Series(1500.0, index=idx).drop(idx[[3, 4]])
    laeufe = detect_runs(reihe)
    assert len(laeufe) == 1
    assert laeufe[0].power_w == [1500.0] * 3 + [0.0] * 2 + [1500.0] * 3
