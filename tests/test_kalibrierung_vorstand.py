"""Wochenkalibrierung: der bisherige Stand darf nicht verloren gehen.

Pruefung vom 09.12.2026. ``previous_profile`` wurde nur gelesen, wenn sich
vorher der BERICHT (kalibrierung.yaml) oeffnen liess. Fehlte der - geloescht,
anderes Arbeitsverzeichnis, zurueckgespieltes Volume -, galt das produktive
Profil als nicht vorhanden: jeder Kandidat wurde ungeprueft als "erster
belastbarer Stand" befoerdert und das Profil aus dem leeren Stand neu
geschrieben; Bestandteile ohne Kandidat in dieser Woche fielen heraus.
Ausserdem wurden Bericht und Profil per open(..., "w") geschrieben, waehrend
der Dienst das Profil in jedem Zyklus liest.
"""
from __future__ import annotations

import os
import sqlite3
import types

import pytest
import yaml

import kalibrierung


def _umgebung(tmp_path, bericht=None, profil=None):
    out = tmp_path / "kalibrierung.yaml"
    prof = tmp_path / "kalibrierung_profil.yaml"
    if bericht is not None:
        out.write_text(bericht, encoding="utf-8")
    if profil is not None:
        prof.write_text(yaml.safe_dump(profil), encoding="utf-8")
    cfg = types.SimpleNamespace(
        calibration=types.SimpleNamespace(pv_profile=str(prof)),
        e3dc_rscp=types.SimpleNamespace(
            history_db_path=str(tmp_path / "hist.sqlite")))
    args = types.SimpleNamespace(output=str(out), dry_run=True)
    return args, cfg


PROFIL = {"generated": "2026-12-06T03:00:00+01:00",
          "load_hourly": {str(h): 1.05 for h in range(24)}}


def test_profile_is_kept_when_the_report_file_is_missing(tmp_path):
    args, cfg = _umgebung(tmp_path, bericht=None, profil=PROFIL)
    bericht, profil = kalibrierung._vorheriger_stand(args, cfg)
    assert bericht == {}
    assert profil == PROFIL


def test_truncated_report_does_not_abort_the_run(tmp_path):
    """Ein abgeschnittener Bericht liess den Wochenlauf jede Woche wieder mit
    yaml.YAMLError enden, bis jemand die Datei entfernte."""
    args, cfg = _umgebung(tmp_path, bericht="pv: {a: [1, 2\n", profil=PROFIL)
    bericht, profil = kalibrierung._vorheriger_stand(args, cfg)
    assert bericht == {}
    assert profil == PROFIL


def test_unreadable_profile_counts_as_missing(tmp_path):
    args, cfg = _umgebung(tmp_path, bericht="generated: x\n")
    (tmp_path / "kalibrierung_profil.yaml").write_text("- kein\n- dict\n")
    bericht, profil = kalibrierung._vorheriger_stand(args, cfg)
    assert bericht == {"generated": "x"}
    assert profil == {}


def test_locked_history_does_not_abort_the_run(tmp_path, monkeypatch):
    """sqlite3.OperationalError (gesperrte DB) fing der alte Handler nicht."""
    from ems import local_history

    def gesperrt(*a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(local_history, "write_calibration_snapshot", gesperrt)
    args, cfg = _umgebung(tmp_path, bericht="generated: x\n", profil=PROFIL)
    args.dry_run = False
    bericht, profil = kalibrierung._vorheriger_stand(args, cfg)
    assert profil == PROFIL


def test_yaml_is_written_atomically(tmp_path, monkeypatch):
    ziel = tmp_path / "kalibrierung_profil.yaml"
    ziel.write_text(yaml.safe_dump(PROFIL), encoding="utf-8")
    os.chmod(ziel, 0o640)
    echt = yaml.safe_dump

    def bricht_ab(data, fh=None, **kw):
        fh.write("load_hourly:\n  '0': 1.0\n")      # halb geschrieben ...
        raise RuntimeError("Prozess stirbt mitten im Schreiben")
    monkeypatch.setattr(kalibrierung.yaml, "safe_dump", bricht_ab)
    with pytest.raises(RuntimeError):
        kalibrierung._schreibe_yaml(str(ziel), {"neu": 1}, sort_keys=True)
    monkeypatch.setattr(kalibrierung.yaml, "safe_dump", echt)
    assert yaml.safe_load(ziel.read_text("utf-8")) == PROFIL   # alt und ganz
    assert [p.name for p in tmp_path.iterdir()] == [ziel.name]  # kein Rest

    kalibrierung._schreibe_yaml(str(ziel), {"neu": 1}, sort_keys=True)
    assert yaml.safe_load(ziel.read_text("utf-8")) == {"neu": 1}
    assert ziel.stat().st_mode & 0o777 == 0o640                 # Rechte bleiben


def test_main_writes_report_and_profile_only_atomically():
    import inspect
    quelle = inspect.getsource(kalibrierung.main)
    assert 'open(args.output, "w"' not in quelle
    assert 'open(cfg.calibration.pv_profile, "w"' not in quelle
