"""Wann startet der naechste Zyklus - und was passiert beim Dienststart."""
from __future__ import annotations

import pandas as pd

import ems.main as _m
from tests.test_synthetic import make_config

T0 = pd.Timestamp("2026-12-09 12:00:00", tz="Europe/Berlin").timestamp()
V = 900.0      # Raster 15 min
S = 900.0      # Slotlaenge


def test_normaler_zyklus_wartet_bis_zur_naechsten_marke():
    # Zyklus 12:00:10-12:00:25, Slot 12:00 kommandiert -> 12:15:10.
    assert _m._next_cycle_mark(T0 + 25, V, 10.0, T0, S) == T0 + 910


def test_ohne_kommandierten_slot_gilt_das_raster():
    assert _m._next_cycle_mark(T0 + 25, V, 10.0, None, S) == T0 + 910


def test_zyklus_ueber_die_slotgrenze_laesst_den_neuen_slot_nicht_aus():
    """Neuberechnung 12:14:30, Befehl fuer Slot 12:00, Ende 12:15:03: frueher
    naechster Zyklus erst 12:30:10 - der Slot 12:15 behielt 15 min lang den
    Sollwert und die Lastschaltungen des Vorgaengers."""
    jetzt = T0 + 903
    assert _m._next_cycle_mark(jetzt, V, 10.0, T0, S) == T0 + 910


def test_zyklus_der_nach_der_marke_endet_startet_sofort_neu():
    jetzt = T0 + 925                               # 12:15:25, Marke war 12:15:10
    assert _m._next_cycle_mark(jetzt, V, 10.0, T0, S) == jetzt


def test_hat_der_zyklus_schon_den_laufenden_slot_kommandiert_bleibt_das_raster():
    jetzt = T0 + 925                               # Slot 12:15 ist kommandiert
    assert _m._next_cycle_mark(jetzt, V, 10.0, T0 + 900, S) == T0 + 1810


def test_zu_knappe_marke_wird_nicht_uebersprungen_wenn_der_slot_sonst_leer_bliebe():
    # Versatz 0: Zyklusende 2 s vor 12:15, kommandiert war 12:00.
    jetzt = T0 + 898
    assert _m._next_cycle_mark(jetzt, V, 0.0, T0, S) == T0 + 900


def test_zu_knappe_marke_wird_weiter_uebersprungen_wenn_nichts_fehlt():
    # Neuberechnung endet 12:14:58 und hat (dank _control_slot) nichts zu
    # verlieren, wenn der kommandierte Slot unbekannt ist.
    jetzt = T0 + 898
    assert _m._next_cycle_mark(jetzt, V, 0.0, None, S) == T0 + 1800


class _Geraet:
    def __init__(self):
        self.freigabe = 0
        self.befehle = []

    def release_stale_limits(self):
        self.freigabe += 1
        return {"found": False, "released": False}

    def adopt_stale_curtailment(self):
        return {"found": False}

    def apply_pv_curtailment(self, cmd):
        return {"ok": None, "state": "not_required"}

    def apply_control(self, cmd):
        self.befehle.append(cmd)
        return {"ok": True, "state": "confirmed", "mode": "limits",
                "message": "ok", "expected": {}, "actual": {}}


def _cfg(tmp_path):
    cfg = make_config()
    cfg.e3dc_rscp.control_enabled = True
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "h.sqlite")
    return cfg


def test_start_ohne_frischen_befehl_prueft_auf_reste_des_vorgaengers(tmp_path):
    cfg, geraet = _cfg(tmp_path), _Geraet()
    _m._startup_control(cfg, geraet, None)
    assert geraet.freigabe == 1 and geraet.befehle == []


def test_start_mit_altem_befehl_prueft_auf_reste(tmp_path, monkeypatch):
    cfg, geraet = _cfg(tmp_path), _Geraet()
    alt = pd.Timestamp.now(tz=cfg.general.timezone) - pd.Timedelta(hours=2)
    monkeypatch.setattr("ems.local_history.read_last_control",
                        lambda db, tz: (alt, {"batt_discharge_limit_w": 0.0}))
    _m._startup_control(cfg, geraet, None)
    assert geraet.freigabe == 1 and geraet.befehle == []


def test_start_mit_frischem_befehl_wendet_ihn_an(tmp_path, monkeypatch):
    cfg, geraet = _cfg(tmp_path), _Geraet()
    frisch = pd.Timestamp.now(tz=cfg.general.timezone) - pd.Timedelta(minutes=5)
    befehl = {"batt_charge_limit_w": 1000.0, "batt_discharge_limit_w": 0.0,
              "batt_grid_charge_w": 0.0}
    monkeypatch.setattr("ems.local_history.read_last_control",
                        lambda db, tz: (frisch, befehl))
    monkeypatch.setattr(_m, "_store_control_status", lambda *a, **k: None)
    monkeypatch.setattr(_m, "_publish_control_alarm", lambda *a, **k: None)
    _m._startup_control(cfg, geraet, None)
    assert geraet.befehle == [befehl] and geraet.freigabe == 0


def test_start_ohne_steuerung_fasst_das_geraet_nicht_an(tmp_path):
    cfg, geraet = _cfg(tmp_path), _Geraet()
    cfg.e3dc_rscp.control_enabled = False
    _m._startup_control(cfg, geraet, None)
    assert geraet.freigabe == 0 and geraet.befehle == []


def test_groeberes_raster_als_der_slot_bleibt_unveraendert():
    # Zyklus nur alle 30 min bei 15-min-Slots: das ist so eingestellt.
    assert _m._next_cycle_mark(T0 + 25, 1800.0, 10.0, T0, S) == T0 + 1810


def test_start_uebernimmt_eine_liegengebliebene_abregelung_zuerst(tmp_path, monkeypatch):
    """Vor dem Sofort-Reapply: sonst merkte sich der erste Abregelbefehl den
    liegengebliebenen Wert als Normalwert."""
    cfg = _cfg(tmp_path)
    folge = []

    class _G(_Geraet):
        def adopt_stale_curtailment(self):
            folge.append("merker")
            return {"found": False}

        def apply_pv_curtailment(self, cmd):
            folge.append("abregelung")
            return super().apply_pv_curtailment(cmd)

    frisch = pd.Timestamp.now(tz=cfg.general.timezone) - pd.Timedelta(minutes=5)
    monkeypatch.setattr("ems.local_history.read_last_control",
                        lambda db, tz: (frisch, {"batt_discharge_limit_w": 0.0}))
    monkeypatch.setattr(_m, "_store_control_status", lambda *a, **k: None)
    monkeypatch.setattr(_m, "_publish_control_alarm", lambda *a, **k: None)
    _m._startup_control(cfg, _G(), None)
    assert folge[0] == "merker" and "abregelung" in folge
