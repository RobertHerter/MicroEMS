"""Kleinere Funde der Pruefung vom 09.12.2026 in der lokalen Historie."""
from __future__ import annotations

import sqlite3

import pandas as pd

import ems.main as _m
from ems import local_history as lh
from tests.test_synthetic import make_config

TZ = "Europe/Berlin"


def _db(tmp_path) -> str:
    return str(tmp_path / "h.sqlite")


def test_read_spot_works_with_hourly_slots(tmp_path):
    """slot_minutes=60 ist erlaubt (config.py), ergab aber ffill(limit=0) und
    damit einen ValueError in jedem Zyklus, sobald Spotpreise vorlagen."""
    db = _db(tmp_path)
    start = pd.Timestamp("2026-07-11 10:00", tz="UTC")
    lh.write_spot(db, {(start + pd.Timedelta(hours=h)).isoformat(): 10.0 + h
                       for h in range(4)})
    reihe = lh.read_spot(db, start, start + pd.Timedelta(hours=4), TZ, 60)
    assert list(reihe.dropna()) == [10.0, 11.0, 12.0, 13.0]


def test_recalculation_mid_slot_keeps_the_slot_start_soc(tmp_path):
    """Der Zeitstempel ist der Slotbeginn, die Lesung aber von der Wanduhr:
    eine Neuberechnung um :13 ersetzte den Slot-Start-SoC durch den :13-Wert
    (bei 9 kW rund 9 Prozentpunkte) - Eingang fuer Akku-Kalibrierung,
    Drift-Ueberwachung und Ausfuehrungspruefung."""
    db = _db(tmp_path)
    slot = pd.Timestamp("2026-07-11 10:00", tz="UTC")
    lh.write_actuals(db, slot, {"pv_w": 100.0, "soc_percent": 50.0},
                     keep_soc=True)
    lh.write_actuals(db, slot, {"pv_w": 900.0, "soc_percent": 59.0},
                     keep_soc=True)
    con = sqlite3.connect(db)
    pv, soc = con.execute("SELECT pv_w, soc FROM actuals").fetchone()
    con.close()
    assert soc == 50.0                 # Slotbeginn bleibt
    assert pv == 900.0                 # Leistung wird weiter aktualisiert


def test_write_actuals_still_overwrites_soc_by_default(tmp_path):
    """Nachlieferungen (Ingest, Importskripte) duerfen korrigieren."""
    db = _db(tmp_path)
    slot = pd.Timestamp("2026-07-11 10:00", tz="UTC")
    lh.write_actuals(db, slot, {"soc_percent": 50.0})
    lh.write_actuals(db, slot, {"soc_percent": 59.0})
    con = sqlite3.connect(db)
    soc = con.execute("SELECT soc FROM actuals").fetchone()[0]
    con.close()
    assert soc == 59.0


def test_keep_soc_fills_a_missing_slot_start_soc(tmp_path):
    db = _db(tmp_path)
    slot = pd.Timestamp("2026-07-11 10:00", tz="UTC")
    lh.write_actuals(db, slot, {"pv_w": 100.0}, keep_soc=True)
    lh.write_actuals(db, slot, {"pv_w": 100.0, "soc_percent": 42.0},
                     keep_soc=True)
    con = sqlite3.connect(db)
    soc = con.execute("SELECT soc FROM actuals").fetchone()[0]
    con.close()
    assert soc == 42.0


def test_future_dated_event_does_not_empty_the_event_log(tmp_path):
    """Die 30-Tage-Grenze haengt am juengsten Eintrag. Ein Ereignis mit
    Zeitstempel 45 Tage voraus (Uhrensprung) loeschte alle aelteren - und
    jedes weitere gleich in der Transaktion, die es einfuegte."""
    db = _db(tmp_path)
    jetzt = pd.Timestamp.now(tz="UTC")
    lh.write_dashboard_event(db, "test", "gestern", ts=jetzt - pd.Timedelta(days=1))
    lh.write_dashboard_event(db, "test", "voraus", ts=jetzt + pd.Timedelta(days=45))
    lh.write_dashboard_event(db, "test", "heute", ts=jetzt)
    texte = {e["message"] for e in lh.read_dashboard_events(db, TZ, limit=10)}
    assert {"gestern", "heute"} <= texte


def test_backfilled_events_still_survive_their_own_insert(tmp_path):
    db = _db(tmp_path)
    alt = pd.Timestamp("2026-03-01 12:00", tz="UTC")
    lh.write_dashboard_event(db, "test", "nachgetragen", ts=alt)
    assert [e["message"] for e in lh.read_dashboard_events(db, TZ, limit=10)] \
        == ["nachgetragen"]


def test_live_samples_are_pruned_without_history_source(tmp_path):
    """Der 5-s-Schreiber haengt nur an live_nowcast_enabled; aufgeraeumt
    wurde aber nur mit e3dc_rscp.history_source. Ohne den Schalter wuchs die
    Tabelle um 17.280 Zeilen am Tag (rund 1 GB im Jahr)."""
    cfg = make_config()
    cfg.e3dc_rscp.history_db_path = _db(tmp_path)
    cfg.e3dc_rscp.history_source = False
    cfg.forecast.live_nowcast_enabled = True
    cfg.forecast.live_nowcast_retention_days = 2
    jetzt = pd.Timestamp.now(tz="UTC").floor("s")
    for tage in (10, 3, 1, 0):
        lh.write_live_sample(cfg.e3dc_rscp.history_db_path,
                             jetzt - pd.Timedelta(days=tage),
                             {"pv_w": 1.0, "house_load_w": 2.0, "grid_w": 3.0,
                              "battery_w": 4.0})
    _m._prune_live_samples(cfg, jetzt)
    con = sqlite3.connect(cfg.e3dc_rscp.history_db_path)
    n = con.execute("SELECT count(*) FROM live_samples").fetchone()[0]
    con.close()
    assert n == 2


def test_solcast_log_does_not_store_the_api_key(tmp_path):
    """Der Schluessel stand im Klartext in solcast_log und reiste mit jeder
    Kopie der Historie (Auswertungen, DB-Sicherungen). Fuer den Budgetzaehler
    genuegt ein Kennwert."""
    db = _db(tmp_path)
    key = "geheimer-solcast-schluessel-0123456789"
    jetzt = pd.Timestamp.now(tz="UTC")
    lh.log_solcast_call(db, key, "res-1", jetzt.isoformat())
    assert key.encode() not in open(db, "rb").read()
    seit = (jetzt - pd.Timedelta(hours=1)).isoformat()
    assert lh.solcast_calls_since(db, key, seit) == 1
    assert lh.solcast_calls_since(db, "anderer-schluessel", seit) == 0
    assert lh.last_solcast_fetch(db, key, "res-1") == jetzt


def test_existing_plaintext_keys_are_migrated(tmp_path):
    """Altbestand: der Zaehler muss nach dem Update nahtlos weiterzaehlen,
    sonst waere das Tagesbudget am Umstellungstag doppelt verfuegbar."""
    db = _db(tmp_path)
    key = "geheimer-solcast-schluessel-0123456789"
    jetzt = pd.Timestamp.now(tz="UTC")
    lh.write_spot(db, {jetzt.floor("h").isoformat(): 1.0})     # Schema anlegen
    con = sqlite3.connect(db)
    con.execute("INSERT INTO solcast_log(api_key, resource, ts) VALUES(?,?,?)",
                (key, "res-1", jetzt.isoformat()))
    con.commit()
    con.close()
    lh._SCHEMA_DONE.clear()                       # wie ein Dienstneustart
    seit = (jetzt - pd.Timedelta(hours=1)).isoformat()
    assert lh.solcast_calls_since(db, key, seit) == 1
    con = sqlite3.connect(db)
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    gespeichert = [r[0] for r in con.execute("SELECT api_key FROM solcast_log")]
    con.close()
    assert gespeichert and all(g.startswith("sha256:") for g in gespeichert)
