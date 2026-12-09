"""Ein Einzellauf (python -m ems.main ohne --loop) neben dem laufenden Dienst.

Offener Punkt der Pruefung vom 09.12.2026: der Einzellauf wandte den Plan am
E3DC an, und sein ``close()`` gab danach die Limits frei und schaltete auf
Automatik - am selben Geraet, das der Dienst steuert. Dessen persistente
Limits (Halten, Peak-Shaping) waren bis zu seinem naechsten Zyklus weg,
waehrend er sie weiter fuer aktiv hielt. Fuer ems/status ist das Nebeneinander
laengst beruecksichtigt, fuer RSCP nicht.
"""
from __future__ import annotations

import sys

from ems import main as m
from tests.test_synthetic import make_config


def _cfg(tmp_path):
    cfg = make_config()
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "hist.sqlite")
    cfg.e3dc_rscp.control_enabled = True
    return cfg


def test_no_service_means_no_lock(tmp_path):
    assert m._service_running(_cfg(tmp_path)) is False


def test_service_lock_is_seen_by_a_second_process(tmp_path):
    cfg = _cfg(tmp_path)
    halter = m._acquire_service_lock(cfg)
    try:
        assert halter is not None
        assert m._service_running(cfg) is True
    finally:
        halter.close()
    assert m._service_running(cfg) is False       # Dienst beendet: wieder frei


def test_checking_does_not_block_the_service_from_starting(tmp_path):
    cfg = _cfg(tmp_path)
    assert m._service_running(cfg) is False
    halter = m._acquire_service_lock(cfg)
    assert halter is not None
    halter.close()


def _einzellauf(monkeypatch, cfg):
    gesehen = {}
    monkeypatch.setattr(m, "load_config", lambda path: cfg)
    monkeypatch.setattr(
        m, "run_once",
        lambda config, *a, **k: gesehen.update(
            control=config.e3dc_rscp.control_enabled,
            curtail=config.e3dc_rscp.curtailment_control_enabled))
    monkeypatch.setattr(sys, "argv", ["ems.main", "--config", "x.yaml"])
    m.main()
    return gesehen


def test_one_shot_run_next_to_the_service_does_not_control(tmp_path, monkeypatch, caplog):
    cfg = _cfg(tmp_path)
    cfg.e3dc_rscp.curtailment_control_enabled = True
    halter = m._acquire_service_lock(cfg)
    try:
        import logging
        with caplog.at_level(logging.WARNING):
            gesehen = _einzellauf(monkeypatch, cfg)
    finally:
        halter.close()
    assert gesehen == {"control": False, "curtail": False}
    assert any("Dienst läuft" in r.getMessage() for r in caplog.records)


def test_one_shot_run_alone_controls_as_configured(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    assert _einzellauf(monkeypatch, cfg)["control"] is True
