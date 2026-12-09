"""Dashboard-Steuer-Dispatcher (_dispatch_control) und Status-JSON-Endpoints
(_status_api_payload) – beide modulweit und dependency-injected, daher ohne
HTTP-Server/Socket direkt testbar."""
from __future__ import annotations

import threading

import pandas as pd
import pytest

import ems.main as m
from ems.config import ControllableLoad, LoadStage
from tests.test_synthetic import make_config


class _Pub:
    def __init__(self):
        self.recalc_event = threading.Event()
        self.load_overrides = {}


class _E3DC:
    def __init__(self, control_status=None):
        self.control_enabled_calls = []
        self.manual_calls = []
        self._status = control_status or {"ok": True, "state": "disabled"}

    def set_control_enabled(self, enabled):
        self.control_enabled_calls.append(enabled)
        return {"enabled": enabled, "control_status": self._status}

    def manual_power(self, action, watts, seconds):
        self.manual_calls.append((action, watts, seconds))
        return {"mode": action, "watts": watts, "seconds": seconds}


def _cfg(tmp_path):
    cfg = make_config()
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "hist.sqlite")
    cfg.controllable_loads = [ControllableLoad(
        name="Pool", type="thermal", enabled=True, target_c=28.0,
        stages=[LoadStage("klein", 400, 3000)])]
    return cfg


def _dispatch(action, payload, cfg, tmp_path, publisher=None, e3dc=None,
              schedule_runner=None):
    return m._dispatch_control(
        action, payload, config=cfg, publisher=publisher, e3dc=e3dc,
        config_path=str(tmp_path / "config.yaml"), schedule_runner=schedule_runner,
        find_load=lambda name: next(l for l in cfg.controllable_loads
                                    if l.name == name),
        load_params={"thermal": {"target_c": float}})


def test_recalc_sets_event_and_queues(tmp_path):
    # Der Laufzeitstatus ist prozessweit: ein Test davor im selben Worker
    # (test_runtime_status) laesst pending_recalc gesetzt - dann waere diese
    # Anforderung nicht mehr "frisch".
    m._runtime_update(state="ready", pending_recalc=False)
    cfg = _cfg(tmp_path)
    pub = _Pub()
    out = _dispatch("recalc", {}, cfg, tmp_path, publisher=pub)
    assert out["queued"] is True and out["runtime"]["pending_recalc"] is True
    assert pub.recalc_event.is_set()


def test_mode_sets_strategy_and_rejects_invalid(tmp_path):
    cfg = _cfg(tmp_path)
    out = _dispatch("mode", {"strategy": "peak"}, cfg, tmp_path)
    assert out == {"charge_strategy": "peak"}
    assert cfg.optimization.charge_strategy == "peak"
    with pytest.raises(ValueError):
        _dispatch("mode", {"strategy": "quatsch"}, cfg, tmp_path)


def test_e3dc_control_toggles_and_validates(tmp_path):
    cfg = _cfg(tmp_path)
    e3dc = _E3DC()
    out = _dispatch("e3dc_control", {"enabled": True}, cfg, tmp_path, e3dc=e3dc)
    assert out["enabled"] is True and e3dc.control_enabled_calls == [True]
    assert cfg.e3dc_rscp.control_enabled is True
    with pytest.raises(ValueError):                       # enabled kein bool
        _dispatch("e3dc_control", {"enabled": "ja"}, cfg, tmp_path, e3dc=e3dc)
    with pytest.raises(ValueError):                       # keine RSCP-Verbindung
        _dispatch("e3dc_control", {"enabled": True}, cfg, tmp_path, e3dc=None)


def test_load_toggle_and_param_whitelist(tmp_path):
    cfg = _cfg(tmp_path)
    pub = _Pub()
    out = _dispatch("load", {"name": "Pool", "enabled": False,
                             "params": {"target_c": 26.5}}, cfg, tmp_path,
                    publisher=pub)
    assert out["enabled"] is False and out["target_c"] == 26.5
    assert cfg.controllable_loads[0].enabled is False
    assert cfg.controllable_loads[0].target_c == 26.5
    with pytest.raises(ValueError):                       # Parameter nicht erlaubt
        _dispatch("load", {"name": "Pool", "params": {"loss_w_per_k": 400}},
                  cfg, tmp_path, publisher=pub)


def test_battery_requires_control_enabled_except_auto(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.e3dc_rscp.control_enabled = False
    e3dc = _E3DC()
    with pytest.raises(ValueError):                       # aus -> nur auto erlaubt
        _dispatch("battery", {"action": "discharge", "watts": 2000}, cfg,
                  tmp_path, e3dc=e3dc)
    out = _dispatch("battery", {"action": "auto"}, cfg, tmp_path, e3dc=e3dc)
    assert out["mode"] == "auto" and e3dc.manual_calls[-1][0] == "auto"


def test_unknown_action_raises_keyerror(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(KeyError):
        _dispatch("explode", {}, cfg, tmp_path)


def test_run_whatif_uses_snapshot_and_applies_overrides(tmp_path):
    import numpy as np
    import pandas as pd

    from ems.optimizer import OptimizerInputs
    cfg = _cfg(tmp_path)
    cfg.controllable_loads = []                       # Solve ohne Pool schlank halten
    cfg.optimization.charge_strategy = "auto"
    idx = pd.date_range("2026-06-10", periods=8, freq="15min", tz="Europe/Berlin")
    n = len(idx)
    inp = OptimizerInputs(
        index=idx, house_load_w=np.full(n, 400.0), pv_w=np.zeros(n),
        price_ct_kwh=np.full(n, 30.0), feedin_ct_kwh=np.full(n, 8.0),
        initial_house_soc_wh=cfg.house_battery.min_soc_wh)
    snap = {"inputs": inp, "config": cfg}
    out = m._run_whatif({"mode": "asap", "price_factor": 2.0}, snapshot=snap)
    assert out["mode"] == "asap" and out["price_factor"] == 2.0
    assert out["infeasible"] is False and "total_cost_eur" in out
    assert "grid_import_kwh" in out and "end_soc_percent" in out
    # ohne Produktivlauf -> klarer Fehler
    with pytest.raises(ValueError):
        m._run_whatif({}, snapshot={"inputs": None, "config": None})


def test_alert_event_sink_logs_and_dedupes(tmp_path):
    """Jeder Alarm (publish_alert) landet zusätzlich im Ereignis-Log; identische
    Meldungen (nur Zahlen abweichend) werden im Fenster nur einmal geloggt,
    andere Meldungen sofort."""
    from ems.local_history import read_dashboard_events
    cfg = _cfg(tmp_path)
    m._alert_event_last.clear()
    sink = m._make_alert_event_sink(cfg)
    sink("warning", "Ziel-SoC nicht erreichbar: 3.2 kWh fehlen.")
    sink("warning", "Ziel-SoC nicht erreichbar: 3.1 kWh fehlen.")   # nur Zahl -> dedupe
    sink("error", "E3DC-Steuer-Ausfall: Limit nicht übernommen")    # neue Meldung
    ev = read_dashboard_events(cfg.e3dc_rscp.history_db_path, "Europe/Berlin", 50)
    msgs = [e["message"] for e in ev]
    assert any("3.2 kWh" in x for x in msgs)
    assert not any("3.1 kWh" in x for x in msgs)          # unterdrückt
    assert any("Steuer-Ausfall" in x for x in msgs)
    assert all(e["kind"] == "alarm" for e in ev)
    assert {"warning", "error"} <= {e["level"] for e in ev}


def test_log_switching_events_logs_limit_value_changes(tmp_path):
    """Schalthandlungen loggen auch WERTänderungen einer laufenden Begrenzung
    (z.B. Peak-Shaping rampt das Ladelimit) - nicht nur an/aus."""
    import pandas as pd
    from ems.local_history import read_dashboard_events
    cfg = _cfg(tmp_path)
    m._last_switch_state.clear()
    m._last_switch_state.update(ctl=None, loads={})
    idx = pd.date_range("2026-07-24 12:00", periods=1, freq="15min",
                        tz="Europe/Berlin")

    def tbl(charge_lim, charge_w=0.0):
        return pd.DataFrame({
            "mode": ["auto"], "charge_limited": [charge_lim],
            "batt_charge_limit_w": [charge_w], "discharge_limited": [0],
            "batt_discharge_limit_w": [5000.0], "batt_grid_charge_w": [0.0],
            "batt_grid_discharge_w": [0.0]}, index=idx)

    m._log_switching_events(cfg, tbl(0), {})            # nicht begrenzt -> nichts
    m._log_switching_events(cfg, tbl(1, 3000), {})      # begrenzt -> 3000 W
    m._log_switching_events(cfg, tbl(1, 201), {})       # Wertänderung -> 201 W
    m._log_switching_events(cfg, tbl(1, 201), {})       # unverändert -> nichts
    m._log_switching_events(cfg, tbl(0), {})            # aufgehoben
    ev = read_dashboard_events(cfg.e3dc_rscp.history_db_path, "Europe/Berlin", 50)
    switch = [e["message"] for e in ev if e["kind"] == "switch"]
    joined = " | ".join(switch)
    assert len(switch) == 3
    assert "Laden begrenzt auf 3000 W" in joined
    assert "Laden begrenzt auf 201 W" in joined         # der zuvor fehlende Fall
    assert "Ladebegrenzung aufgehoben" in joined


def test_status_api_payload_status_and_events(tmp_path):
    from ems.local_history import write_dashboard_event
    cfg = _cfg(tmp_path)
    m._runtime_update(state="ready", pending_recalc=False)
    obj, code = m._status_api_payload("/api/status.json", cfg)
    assert code == 200 and obj["state"] == "ready" and "solver_running" in obj

    write_dashboard_event(cfg.e3dc_rscp.history_db_path, "recalc", "Test-Event")
    obj, code = m._status_api_payload("/api/events.json", cfg)
    assert code == 200 and any(e["message"] == "Test-Event" for e in obj["events"])

    assert m._status_api_payload("/index.html", cfg) is None   # kein Status-Pfad


def test_rate_limiter_sliding_window():
    """Höchstens max_events je window_s; danach erst wieder, wenn das Fenster
    weitergerückt ist. 0 = unbegrenzt."""
    rl = m._RateLimiter(2, window_s=60.0)
    assert rl.allow(1000.0) is True
    assert rl.allow(1000.5) is True
    assert rl.allow(1001.0) is False          # 3. innerhalb 60 s -> blockiert
    assert rl.allow(1061.0) is True           # erstes Ereignis aus dem Fenster
    assert m._RateLimiter(0).allow(5.0) is True    # 0 -> unbegrenzt
    assert all(m._RateLimiter(-1).allow(float(i)) for i in range(50))


def test_resolve_post_route_gating(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.dashboard.controls_enabled = True
    cfg.dashboard.ingest_enabled = True
    assert m._resolve_post_route("/api/control/mode", cfg) == ("control", "mode")
    assert m._resolve_post_route("/api/ingest/live", cfg) == ("ingest", "live")
    assert m._resolve_post_route("/api/whatif", cfg) == ("whatif",)
    # Gating: Steuerung/Ingest deaktiviert -> 403
    cfg.dashboard.controls_enabled = False
    assert m._resolve_post_route("/api/control/mode", cfg)[:2] == ("error", 403)
    assert m._resolve_post_route("/api/whatif", cfg)[:2] == ("error", 403)
    cfg.dashboard.ingest_enabled = False
    assert m._resolve_post_route("/api/ingest/live", cfg)[:2] == ("error", 403)
    # Ingest an, aber unbekannter Pfad -> 404
    cfg.dashboard.ingest_enabled = True
    assert m._resolve_post_route("/api/anderes", cfg)[:2] == ("error", 404)


def test_config_editor_routes_require_all_security_gates(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.dashboard.controls_enabled = True
    cfg.dashboard.config_editor_enabled = True
    cfg.dashboard.username = "admin"
    cfg.dashboard.password = "secret"
    assert m._resolve_post_route(
        "/api/config/validate", cfg) == ("config", "validate")
    assert m._resolve_post_route(
        "/api/config/save", cfg) == ("config", "save")
    assert m._resolve_get_route(
        "/config", cfg, has_schedule_runner=False) == ("config_page",)
    assert m._resolve_get_route(
        "/api/config.json", cfg, has_schedule_runner=False) == ("config_data",)

    cfg.dashboard.password = ""
    assert m._resolve_post_route(
        "/api/config/save", cfg)[:2] == ("error", 403)
    assert m._resolve_get_route(
        "/config", cfg, has_schedule_runner=False)[0] == "json"


def test_debug_snapshot_history_roundtrip_and_retention(tmp_path):
    """Rollierender Debug-Verlauf: schreiben, als Liste (neueste zuerst, mit
    infeasible/Verstoß-Markern) lesen, einen ÄLTEREN Lauf per generated-ts
    vollständig zurückholen und die Behaltemenge begrenzen."""
    from ems.local_history import (list_debug_snapshots, read_debug_snapshot,
                                   write_debug_snapshot)
    db = str(tmp_path / "h.sqlite")
    write_debug_snapshot(db, {"generated": "2026-07-27T06:00:00+00:00",
                              "status": "Optimal", "infeasible": False,
                              "inputs": {"pv_w": [1.0]}})
    write_debug_snapshot(db, {"generated": "2026-07-27T06:30:00+00:00",
                              "status": "Infeasible", "infeasible": True,
                              "infeasible_reason": "Pool no_grid_import",
                              "violations": [{"rule": "solver.infeasible"}],
                              "inputs": {"pv_w": [2.0, 3.0]}})
    lst = list_debug_snapshots(db, "Europe/Berlin")
    assert [s["generated"][11:16] for s in lst] == ["06:30", "06:00"]  # neueste zuerst
    assert lst[0]["infeasible"] and lst[0]["n_violations"] == 1
    assert lst[0]["reason"] == "Pool no_grid_import"
    # Ein ÄLTERER Lauf ist vollständig (inkl. Eingaben) wieder abrufbar.
    old = read_debug_snapshot(db, "2026-07-27T06:30:00+00:00")
    assert old["infeasible"] and old["inputs"]["pv_w"] == [2.0, 3.0]
    assert read_debug_snapshot(db)["generated"].endswith("06:30:00+00:00")  # ohne ts = neuester
    # Retention: nur die letzten `keep` behalten.
    for h in range(5):
        write_debug_snapshot(db, {"generated": f"2026-07-28T0{h}:00:00+00:00",
                                  "status": "Optimal"}, keep=3)
    assert len(list_debug_snapshots(db, "Europe/Berlin", limit=300)) == 3


def test_resolve_get_route_assets_live_status(tmp_path):
    cfg = _cfg(tmp_path)
    r = lambda p: m._resolve_get_route(p, cfg, has_schedule_runner=True)
    assert r("/manifest.webmanifest") == ("raw", "manifest")
    assert r("/app-icon.svg") == ("raw", "icon")
    assert r("/sw.js") == ("raw", "sw")
    assert r("/api/live.json") == ("live",)
    assert r("/api/status.json") == ("status", "/api/status.json")
    assert r("/version") == ("version",)
    assert r("/report.json") == ("file", "report")
    assert r("/api/debug-snapshots.json") == ("debug_list",)   # Verlauf-Auswahl
    assert r("/api/savings-history.json") == ("status", "/api/savings-history.json")
    assert r("/api/forecast-accuracy.json") == ("status", "/api/forecast-accuracy.json")
    assert r("/api/forecast-analysis.json") == ("status", "/api/forecast-analysis.json")
    assert r("/api/battery-health.json") == ("status", "/api/battery-health.json")
    assert r("/api/plan-value.json") == ("status", "/api/plan-value.json")
    assert r("/index.html") is None                       # -> statische Datei


def test_status_api_payload_observability(tmp_path):
    cfg = _cfg(tmp_path)
    obj, code = m._status_api_payload("/api/savings-history.json", cfg)
    assert code == 200 and obj["days"] == 0 and obj["total_saved_eur"] == 0.0
    obj, code = m._status_api_payload("/api/forecast-accuracy.json", cfg)
    assert code == 200 and "7d" in obj and "30d" in obj
    assert obj["7d"]["pv"]["n"] == 0 and obj["7d"]["load"]["n"] == 0
    assert obj["trend"] == []          # #3: Trend-Reihe (leer auf frischer DB)
    # Die API begrenzt den Tag auf die letzten 90 Tage. Ein fester Tag
    # (frueher der 28.07.2026) liess den Test ab dem 26.10.2026 scheitern.
    tag = (pd.Timestamp.now(tz=cfg.general.timezone)
           - pd.Timedelta(days=1)).date().isoformat()
    obj, code = m._status_api_payload(
        "/api/forecast-analysis.json", cfg, {"day": [tag]})
    assert code == 200 and obj["vintages"]["day"] == tag
    assert obj["heatmaps"]["pv"]["samples"] == 0
    obj, code = m._status_api_payload("/api/battery-health.json", cfg)
    assert code == 200 and obj["n"] == 0 and "cycles_equiv" in obj
    # Entscheidungsguete: auf frischer DB ohne Ist-Daten leer, aber nie ein Fehler.
    obj, code = m._status_api_payload("/api/plan-value.json", cfg)
    assert code == 200 and obj["timing"] == [] and obj["regret"] == []
    assert obj["regret_days"] == 0 and obj["discharge_score_percent"] is None


def test_resolve_get_route_battery_schedule_and_data_gating(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.dashboard.controls_enabled = False
    assert m._resolve_get_route("/api/battery-schedule.json", cfg,
                                has_schedule_runner=True) == (
        "json", {"status": "disabled"}, 403)
    cfg.dashboard.controls_enabled = True
    assert m._resolve_get_route("/api/battery-schedule.json", cfg,
                                has_schedule_runner=False) == (
        "json", {"status": "unavailable"}, 503)
    assert m._resolve_get_route("/api/battery-schedule.json", cfg,
                                has_schedule_runner=True) == ("schedule",)
    # api_data.json nur bei api_enabled
    cfg.dashboard.api_enabled = False
    assert m._resolve_get_route("/api/data.json", cfg,
                                has_schedule_runner=True) is None
    cfg.dashboard.api_enabled = True
    assert m._resolve_get_route("/api/data.json", cfg,
                                has_schedule_runner=True) == ("file", "data")


def test_status_api_payload_mode_comparison(tmp_path):
    cfg = _cfg(tmp_path)
    with m._runtime_lock:
        m._shadow_curves.update(generated=None, series=None)
    obj, code = m._status_api_payload("/api/mode-comparison.json", cfg)
    assert code == 503 and obj["status"] == "unavailable"
    with m._runtime_lock:
        m._shadow_curves.update(generated="2026-07-23T12:00:00+02:00",
                                series={"timestamp": [], "modes": {}})
    obj, code = m._status_api_payload("/api/mode-comparison.json", cfg)
    assert code == 200 and obj["series"] == {"timestamp": [], "modes": {}}


def test_static_serving_is_an_allowlist_not_a_blocklist():
    """Das Basisverzeichnis des HTTP-Servers ist das Arbeitsverzeichnis - dort
    liegen config.yaml mit allen Zugangsdaten und die History-Datenbank. Vorher
    lieferte SimpleHTTPRequestHandler jeden Pfad darin aus, bei leerem
    dashboard.password ohne Anmeldung."""
    from ems.main import static_asset_allowed
    datei = "dashboard_heute.html"
    for erlaubt in ("/dashboard_heute.html", "dashboard_heute.html",
                    "/plotly.min.js", "/plotly.min.js?v=3"):
        assert static_asset_allowed(erlaubt, datei), erlaubt
    for verboten in ("/config.yaml", "/config_overrides.yaml",
                     "/e3dc_history.sqlite", "/kalibrierung_profil.yaml",
                     "/../config.yaml", "/%2e%2e/config.yaml",
                     "/ems/config.py", "/backup/config.yaml", "/"):
        assert not static_asset_allowed(verboten, datei), verboten


def test_control_uses_the_wall_clock_slot_not_the_cycle_start(monkeypatch):
    """Ein Solve, der ueber die Slotgrenze laeuft, darf nicht den ABGELAUFENEN
    Slot kommandieren. Beobachtet am 17.08.2026: Zyklusbeginn 14:27:58, Solver
    351,9 s, Veroeffentlichung 14:33:51 mit dem Sollwert fuer 14:15 - der
    14:30-Slot mit 9,7 kW geplantem Netzladen bekam nie einen Befehl."""
    import pandas as pd
    from ems import main as _m
    from tests.test_synthetic import make_config
    cfg = make_config()
    tz = cfg.general.timezone
    plan_start = pd.Timestamp("2026-08-17 14:15", tz=tz)

    # Zyklus beginnt 14:15, der Solve laeuft bis 14:33 -> laufender Slot 14:30
    monkeypatch.setattr(_m, "_now_slot",
                        lambda _c: pd.Timestamp("2026-08-17 14:30", tz=tz))
    assert _m._control_slot(cfg, plan_start) == pd.Timestamp(
        "2026-08-17 14:30", tz=tz)

    # Normalfall: Zyklus schnell fertig, der Slot ist noch derselbe
    monkeypatch.setattr(_m, "_now_slot", lambda _c: plan_start)
    assert _m._control_slot(cfg, plan_start) == plan_start

    # Uhr laeuft nie zurueck: ein frueherer Wert darf den Planbeginn nicht
    # unterschreiten (der Plan hat davor keine Zeile)
    monkeypatch.setattr(_m, "_now_slot",
                        lambda _c: pd.Timestamp("2026-08-17 14:00", tz=tz))
    assert _m._control_slot(cfg, plan_start) == plan_start


def test_load_change_is_all_or_nothing(tmp_path):
    """Ein ungueltiger Parameter verwirft die GANZE Aenderung. Vorher wurden
    der Schalter und alle Parameter davor bereits gesetzt und ins Overlay
    geschrieben, bevor der Fehler kam (Pruefung 09.12.2026)."""
    cfg = _cfg(tmp_path)
    pub = _Pub()
    with pytest.raises(ValueError):
        _dispatch("load", {"name": "Pool", "enabled": False,
                           "params": {"target_c": 30.0, "bogus": 1}},
                  cfg, tmp_path, publisher=pub)
    ld = cfg.controllable_loads[0]
    assert ld.enabled is True and ld.target_c == 28.0
    assert pub.load_overrides == {}
    assert not (tmp_path / "config_overrides.yaml").exists()


def test_direct_battery_command_tells_the_schedule_runner():
    import inspect
    import ems.main as m

    class Link:
        def manual_power(self, action, watts=0.0, seconds=0.0):
            return {"mode": 0, "active": False}

    class Runner:
        def __init__(self):
            self.abgeloest = 0

        def superseded(self):
            self.abgeloest += 1
            return []

    cfg = make_config()
    cfg.e3dc_rscp.control_enabled = True
    runner = Runner()
    params = inspect.signature(m._dispatch_control).parameters
    kw = {name: None for name in params if name not in ("action", "payload")}
    kw.update(config=cfg, e3dc=Link(), schedule_runner=runner)
    m._dispatch_control("battery", {"action": "auto"}, **kw)
    assert runner.abgeloest == 1
