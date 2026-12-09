"""Dashboard-Server ueber echtes HTTP: Zugriffsschutz und Fehlerantworten.

Anlass ist die Sicherheitspruefung vom 09.12.2026. Die Routing-Entscheidungen
sind in tests/test_control_dispatch.py ohne Socket getestet; die Fehler hier
lagen aber gerade in dem Teil, den erst der laufende Server zeigt (HEAD am
Zugriffsschutz vorbei, abgebrochene Fehlerantworten, Bodys ohne Grenze,
ungepruefter Host-Header).
"""
from __future__ import annotations

import base64
import http.client
import json
import socket

import pytest

from ems import dashboard_server as ds
from ems.config import ControllableLoad, LoadStage
from tests.test_synthetic import make_config

AUTH = {"Authorization": "Basic " + base64.b64encode(b"u:p").decode()}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server(tmp_path, **dashboard):
    cfg = make_config()
    cfg.dashboard.output_path = str(tmp_path / "dashboard.html")
    cfg.dashboard.host = "127.0.0.1"
    cfg.dashboard.port = _free_port()
    cfg.dashboard.username, cfg.dashboard.password = "u", "p"
    cfg.dashboard.controls_enabled = True
    for key, value in dashboard.items():
        setattr(cfg.dashboard, key, value)
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "hist.sqlite")
    cfg.report.snapshot_path = str(tmp_path / "last_run_debug.json")
    cfg.controllable_loads = [ControllableLoad(
        name="Pool", type="thermal", enabled=True, target_c=28.0,
        stages=[LoadStage("klein", 400, 3000)])]
    (tmp_path / "dashboard.html").write_text("<html>ok</html>", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("geheim: 1\n", encoding="utf-8")
    srv = ds.start_dashboard_server(
        cfg, config_path=str(tmp_path / "config.yaml"))
    return cfg, srv


@pytest.fixture
def server(tmp_path):
    started = []

    def start(**dashboard):
        cfg, srv = _server(tmp_path, **dashboard)
        started.append(srv)
        return cfg

    yield start
    for srv in started:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
    # Der Laufzeitstatus ist prozessweit: ein POST /api/recalc liesse
    # pending_recalc fuer die naechsten Testmodule im selben Worker gesetzt.
    from ems import main as _main
    _main._runtime_update(state="ready", pending_recalc=False)


def _request(cfg, method, path, headers=None, body=None):
    con = http.client.HTTPConnection("127.0.0.1", cfg.dashboard.port, timeout=10)
    try:
        con.request(method, path, body=body, headers=headers or {})
        res = con.getresponse()
        return res.status, res.read()
    finally:
        con.close()


# --- HEAD darf nicht am Zugriffsschutz vorbei ------------------------------ #

def test_head_without_credentials_is_rejected(server):
    cfg = server()
    assert _request(cfg, "HEAD", "/config.yaml")[0] == 401
    assert _request(cfg, "HEAD", "/")[0] == 401


def test_head_only_answers_for_allowlisted_files(server):
    cfg = server()
    # Vorher: 200 samt Content-Length und Last-Modified fuer JEDE Datei im
    # Arbeitsverzeichnis - config.yaml, die Historie, Sicherungen.
    assert _request(cfg, "HEAD", "/config.yaml", AUTH)[0] == 404
    assert _request(cfg, "HEAD", "/hist.sqlite", AUTH)[0] == 404
    assert _request(cfg, "HEAD", "/", AUTH)[0] == 200
    assert _request(cfg, "HEAD", "/dashboard.html", AUTH)[0] == 200


# --- Fehlerantworten kommen an, auch mit Nicht-Latin-1-Zeichen -------------- #

def test_rate_limit_answers_429_instead_of_dropping_the_connection(server):
    cfg = server(control_rate_limit_per_min=1)
    assert _request(cfg, "POST", "/api/control/recalc", AUTH, b"{}")[0] == 200
    status, body = _request(cfg, "POST", "/api/control/recalc", AUTH, b"{}")
    assert status == 429
    assert "Zu viele Steuerbefehle –" in body.decode("utf-8")


def test_error_text_outside_latin1_still_reaches_the_client(server):
    cfg = server()
    payload = json.dumps({"name": "Pool–X"}).encode()
    status, body = _request(cfg, "POST", "/api/control/load", AUTH, payload)
    assert status == 400
    assert "Pool–X" in body.decode("utf-8")


def test_disabled_controls_answer_403_with_reason(server):
    cfg = server(controls_enabled=False)
    status, body = _request(cfg, "POST", "/api/control/recalc", AUTH, b"{}")
    assert status == 403
    assert "controls_enabled" in body.decode("utf-8")


# --- Request-Body: Groesse begrenzt, Laenge geprueft ------------------------ #

def test_oversized_body_is_rejected_before_reading(server):
    cfg = server()
    headers = {**AUTH, "Content-Length": str(64 * 1024 * 1024)}
    con = http.client.HTTPConnection("127.0.0.1", cfg.dashboard.port, timeout=10)
    try:
        # Nur die Kopfzeilen senden: der Server muss ablehnen, OHNE auf 64 MiB
        # zu warten (vorher las er alles in den Speicher).
        con.putrequest("POST", "/api/control/recalc")
        for key, value in headers.items():
            con.putheader(key, value)
        con.endheaders()
        assert con.getresponse().status == 413
    finally:
        con.close()


@pytest.mark.parametrize("length", ["-1", "abc"])
def test_invalid_content_length_is_rejected(server, length):
    cfg = server()
    con = http.client.HTTPConnection("127.0.0.1", cfg.dashboard.port, timeout=10)
    try:
        con.putrequest("POST", "/api/control/recalc")
        con.putheader("Authorization", AUTH["Authorization"])
        con.putheader("Content-Length", length)
        con.endheaders()
        assert con.getresponse().status == 400
    finally:
        con.close()


# --- Host-Header: Schutz gegen DNS-Rebinding -------------------------------- #

@pytest.mark.parametrize("host, erlaubt", [
    ("", True),                          # HTTP/1.0-Clients ohne Host
    ("127.0.0.1:8080", True),
    ("192.168.71.13", True),
    ("[fd00::1]:8080", True),
    ("localhost:80", True),
    ("raspberrypi", True),               # einteiliger Name: nur lokal aufloesbar
    ("ems.fritz.box", True),
    ("pi.schraml.local:80", True),
    ("EMS.LAN.", True),
    ("evil.example", False),
    ("evil.example:80", False),
    ("192.168.71.13.evil.example", False),
    ("localhost.evil.example", False),
])
def test_host_allowed(host, erlaubt):
    assert ds.host_allowed(host, ()) is erlaubt


def test_host_allowed_extra_names_and_wildcard():
    assert ds.host_allowed("ems.example.org:443", ("ems.example.org",))
    assert not ds.host_allowed("x.example.org", ("ems.example.org",))
    assert ds.host_allowed("irgendwas.example", ("*",))


def test_foreign_host_header_is_rejected(server):
    cfg = server()
    # DNS-Rebinding: der Browser spricht den Pi unter einem fremden Namen an.
    # Origin und Host stimmen dann ueberein, die CSRF-Pruefung greift nicht.
    fremd = {**AUTH, "Host": "evil.example", "Origin": "http://evil.example"}
    assert _request(cfg, "POST", "/api/control/recalc", fremd, b"{}")[0] == 403
    assert _request(cfg, "GET", "/api/status.json",
                    {**AUTH, "Host": "evil.example"})[0] == 403
    assert _request(cfg, "GET", "/api/status.json", AUTH)[0] == 200


def test_allowed_hosts_setting_admits_additional_names(server):
    cfg = server(allowed_hosts=["ems.example.org"])
    headers = {**AUTH, "Host": "ems.example.org"}
    assert _request(cfg, "GET", "/api/status.json", headers)[0] == 200


# --- Lastparameter aus dem Dashboard: nur endliche, plausible Werte --------- #

@pytest.mark.parametrize("typ, key, wert", [
    ("thermal", "target_c", float("nan")),
    ("thermal", "max_c", float("inf")),
    ("thermal", "min_c", -500.0),
    ("thermal", "surface_m2", -1.0),
    ("thermal", "solar_absorption", 1.5),
    ("thermal", "min_on_minutes", -5),
    ("deferrable", "power_w", float("nan")),
    ("deferrable", "power_w", -1000.0),
    ("deferrable", "runtime_minutes", 1e9),
    ("deferrable", "window_from_hour", 99),
    ("deferrable", "deadline_hours", float("nan")),
])
def test_load_param_casts_reject_implausible_values(typ, key, wert):
    with pytest.raises(ValueError):
        ds.LOAD_PARAMS[typ][key](wert)


def test_load_param_casts_keep_ordinary_values():
    assert ds.LOAD_PARAMS["thermal"]["target_c"]("28.5") == 28.5
    assert ds.LOAD_PARAMS["thermal"]["min_on_minutes"](60) == 60
    assert ds.LOAD_PARAMS["deferrable"]["window_to_hour"](24) == 24
    assert ds.LOAD_PARAMS["deferrable"]["power_profile_w"]([100, 0, 50]) == [
        100.0, 0.0, 50.0]


def test_nan_load_parameter_is_rejected_and_not_persisted(server, tmp_path):
    cfg = server()
    # json.loads nimmt das Literal NaN an; im Overlay gespeichert liess es
    # den Optimierer in JEDEM Zyklus scheitern (PulpError), auch nach Neustart.
    body = b'{"name": "Pool", "params": {"target_c": NaN}}'
    status, antwort = _request(cfg, "POST", "/api/control/load", AUTH, body)
    assert status == 400, antwort
    assert cfg.controllable_loads[0].target_c == 28.0
    assert not (tmp_path / "config_overrides.yaml").exists()


# --- Reste der Pruefung vom 09.12.2026 -------------------------------------- #

def _kopf(cfg, path="/", headers=None):
    con = http.client.HTTPConnection("127.0.0.1", cfg.dashboard.port, timeout=10)
    try:
        con.request("GET", path, headers=headers or {})
        res = con.getresponse()
        res.read()
        return res.status, {k.lower(): v for k, v in res.getheaders()}
    finally:
        con.close()


def _anmeldung(user, password):
    import base64
    return {"Authorization": "Basic " + base64.b64encode(
        f"{user}:{password}".encode()).decode()}


def test_responses_forbid_framing_by_other_sites(server):
    """Ohne den Kopf laesst sich das Dashboard unsichtbar in eine fremde Seite
    einbetten und der Nutzer zu Klicks auf die Steuerknoepfe verleiten."""
    cfg = server()
    status, kopf = _kopf(cfg, headers=_anmeldung("u", "p"))
    assert status == 200
    assert kopf.get("x-frame-options") == "SAMEORIGIN"
    assert kopf.get("x-content-type-options") == "nosniff"


def test_auth_throttle_blocks_after_repeated_failures():
    drossel = ds._AuthThrottle(max_failures=3, window_s=60.0)
    for t in (0.0, 1.0, 2.0):
        assert not drossel.blocked("10.0.0.5", t)
        drossel.failed("10.0.0.5", t)
    assert drossel.blocked("10.0.0.5", 3.0)
    assert not drossel.blocked("10.0.0.6", 3.0)        # andere Adresse frei
    assert not drossel.blocked("10.0.0.5", 63.0)       # Fenster abgelaufen


def test_auth_throttle_forgets_failures_after_success():
    drossel = ds._AuthThrottle(max_failures=3, window_s=60.0)
    drossel.failed("10.0.0.5", 0.0)
    drossel.failed("10.0.0.5", 1.0)
    drossel.succeeded("10.0.0.5")
    drossel.failed("10.0.0.5", 2.0)
    assert not drossel.blocked("10.0.0.5", 3.0)


def test_auth_throttle_stays_bounded():
    drossel = ds._AuthThrottle(max_failures=3, window_s=60.0, max_clients=50)
    for i in range(500):
        drossel.failed(f"10.0.{i // 250}.{i % 250}", float(i) / 100.0)
    assert len(drossel._failures) <= 50


def test_password_guessing_is_slowed_down_over_http(server):
    """Basic-Auth liess beliebig viele Versuche zu."""
    cfg = server()
    for _ in range(ds.AUTH_MAX_FAILURES):
        assert _kopf(cfg, headers=_anmeldung("u", "falsch"))[0] == 401
    assert _kopf(cfg, headers=_anmeldung("u", "falsch"))[0] == 429
    # Auch das richtige Passwort kommt waehrend der Sperre nicht durch -
    # sonst liefe das Raten einfach weiter.
    assert _kopf(cfg, headers=_anmeldung("u", "p"))[0] == 429


def test_requests_without_credentials_do_not_count_as_failures(server):
    """Der Browser fragt zuerst OHNE Anmeldung an und zeigt dann den Dialog."""
    cfg = server()
    for _ in range(ds.AUTH_MAX_FAILURES + 5):
        assert _kopf(cfg)[0] == 401
    assert _kopf(cfg, headers=_anmeldung("u", "p"))[0] == 200


def test_start_warns_when_controls_are_reachable_without_login(server, caplog):
    import logging
    with caplog.at_level(logging.WARNING):
        server(username="", password="")
    assert any("ohne Anmeldung" in r.getMessage() for r in caplog.records)


def test_start_does_not_warn_with_login(server, caplog):
    import logging
    with caplog.at_level(logging.WARNING):
        server()
    assert not any("ohne Anmeldung" in r.getMessage() for r in caplog.records)


def test_load_names_are_escaped_in_the_profile_panel():
    """x.name und x.reason kamen unescaped ins HTML der Lastprofil-Kacheln."""
    import inspect
    from ems import dashboard
    quelle = inspect.getsource(dashboard)
    assert "'<div class=\"l\">'+x.name+'</div>'" not in quelle
    assert "+(x.reason||'noch nichts gelernt')+" not in quelle
