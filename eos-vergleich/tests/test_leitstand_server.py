"""Vergleichsleitstand: Meldung von Lesefehlern, Lastschutz, Host-Pruefung, Zeitbezug.

Jeder Test stellt einen Fund der Pruefung vom 09.12.2026 nach. Gelesen werden
nur temporaere Dateien; HTTP laeuft gegen einen Server auf 127.0.0.1 mit
zufaelligem Port, die EOS-Abfragen sind ersetzt.
"""
import contextlib
import http.client
import importlib.util
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo


COMPARISON = Path(__file__).resolve().parents[1] / "comparison"
SPEC = importlib.util.spec_from_file_location(
    "leitstand_server", COMPARISON / "server.py"
)
SERVER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SERVER)

START = datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc)


def _micro_run(directory: str, start: datetime, soc: list[float], **inputs) -> Path:
    """Juengster MicroEMS-Lauf im Format von last_run_debug.json."""
    slots = len(soc)
    payload = {
        "generated": start.isoformat(),
        "status": "Optimal",
        "config": {"house_battery": {"capacity_wh": 10_000.0}},
        "inputs": {
            "index": [
                (start + timedelta(minutes=15 * i)).isoformat() for i in range(slots)
            ],
            "initial_house_soc_wh": 5_000.0,
            **inputs,
        },
        "plan": {
            "grid_import_w": [800.0] * slots,
            "grid_export_w": [0.0] * slots,
            "house_load_w": [800.0] * slots,
            "pv_w": [0.0] * slots,
            "price_ct_kwh": [30.0] * slots,
            "feedin_ct_kwh": [8.0] * slots,
            "house_soc_percent": soc,
            "slot_cost_ct": [6.0] * slots,
        },
    }
    path = Path(directory) / "last_run_debug.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _eos_solution(start: datetime, soc_factors: list[float]) -> dict:
    rows, predictions = {}, {}
    for index, soc in enumerate(soc_factors):
        stamp = (start + timedelta(hours=index)).isoformat()
        rows[stamp] = {
            "battery1_soc_factor": soc,
            "load_energy_wh": 1200.0,
            "grid_consumption_energy_wh": 1200.0,
            "grid_feedin_energy_wh": 0.0,
            "costs_amt": 0.4,
            "revenue_amt": 0.0,
            "losses_energy_wh": 0.0,
        }
        predictions[stamp] = {
            "pvforecast_ac_energy_wh": 0.0, "elec_price_amt_kwh": 0.3,
        }
    return {
        "generated_at": start.isoformat(),
        "solution": {"data": rows},
        "prediction": {"data": predictions},
    }


def _fake_eos(solution: dict):
    return lambda system: (solution, None, {"version": "test"}, False, None)


@contextlib.contextmanager
def _running_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), SERVER.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with mock.patch.object(SERVER.Handler, "log_message", lambda *a, **k: None):
            yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _get(port: int, path: str, host: str | None = None, method: str = "GET"):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.putrequest(method, path, skip_host=True)
        connection.putheader("Host", host or f"127.0.0.1:{port}")
        connection.endheaders()
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8", "replace")
    finally:
        connection.close()


class ServerTestCase(unittest.TestCase):
    def setUp(self):
        # Der Zwischenspeicher gehoert zum Modul; kein Test soll die Antwort
        # eines anderen sehen.
        getattr(SERVER, "_payload_cache", {}).clear()


class QualityReadErrorTest(ServerTestCase):
    NOW = datetime(2026, 8, 6, 12, tzinfo=ZoneInfo("Europe/Berlin"))

    def test_unlesbares_archiv_wird_gemeldet_statt_still_leer_zu_bleiben(self):
        # Ein Lesefehler sah aus wie "noch kein abgeschlossener Tag": der
        # Abschnitt blieb leer, ohne dass irgendwo ein Fehler stand.
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "forecast_history.sqlite"
            archive.write_bytes(b"das ist keine SQLite-Datei" * 64)
            quality = SERVER.build_forecast_quality(
                archive_db=archive, now=self.NOW, lookback_days=3,
            )

        self.assertEqual(quality["days"], [])
        self.assertEqual(len(quality["errors"]), 1, quality["errors"])
        self.assertIn("MicroEMS-Istwerte nicht lesbar", quality["errors"][0])
        self.assertIn("not a database", quality["errors"][0])

    def test_fehlendes_archiv_ist_kein_fehler(self):
        # Vor dem ersten Exportlauf gibt es die Datei schlicht nicht.
        with tempfile.TemporaryDirectory() as directory:
            quality = SERVER.build_forecast_quality(
                archive_db=Path(directory) / "fehlt.sqlite",
                now=self.NOW, lookback_days=3,
            )

        self.assertEqual((quality["days"], quality["errors"]), ([], []))

    def test_archiv_aus_der_zeit_vor_der_umstellung_ist_kein_fehler(self):
        # Direkt nach dem Update enthaelt das Archiv nur die EOS-Staende; die
        # Tabellen fuer Istwerte und MicroEMS-Fahrplaene legt erst der naechste
        # Exportlauf an. Das ist "noch keine Daten", kein Lesefehler.
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "forecast_history.sqlite"
            connection = sqlite3.connect(archive)
            connection.execute(
                "CREATE TABLE forecast_snapshots (system_id TEXT NOT NULL, "
                "issue_ts TEXT NOT NULL, payload BLOB NOT NULL, "
                "PRIMARY KEY(system_id, issue_ts))"
            )
            connection.commit()
            connection.close()
            quality = SERVER.build_forecast_quality(
                archive_db=archive, now=self.NOW, lookback_days=3,
            )
            micro = SERVER._read_micro_midnight_dispatch(
                archive, self.NOW.date(), ZoneInfo("Europe/Berlin"), problems := []
            )

        self.assertEqual((quality["days"], quality["errors"]), ([], []))
        self.assertEqual((micro, problems), ((None, {}), []))

    def test_leitstand_oeffnet_die_microems_historie_nicht_mehr(self):
        # Die Historie laeuft im WAL-Modus; unter ProtectSystem=strict kann der
        # Leitstand die Begleitdateien in /opt/ems nicht anlegen ("unable to
        # open database file", gemessen 09.12.2026). Er liest deshalb nur noch
        # das Vergleichsarchiv, das der Export fuellt.
        source = (COMPARISON / "server.py").read_text(encoding="utf-8")

        self.assertNotIn("e3dc_history", source)
        self.assertFalse(hasattr(SERVER, "MICROEMS_DB"))

    def test_lesefehler_der_auswertung_stehen_in_der_fehlerliste_des_leitstands(self):
        quality = {
            "lookbackDays": 14, "commonDays": 0, "comparisonReady": False,
            "winnerIds": [], "systems": [], "days": [],
            "errors": ["MicroEMS-Istwerte nicht lesbar (OperationalError)"],
        }
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(
                    SERVER, "MICROEMS_RUN", _micro_run(directory, START, [50.0] * 4)
                ), \
                mock.patch.object(SERVER, "EOS_SYSTEMS", ()), \
                mock.patch.object(SERVER, "build_forecast_quality", lambda: quality):
            payload = SERVER.build_payload()

        self.assertEqual(
            payload["errors"],
            ["Prognosegüte: MicroEMS-Istwerte nicht lesbar (OperationalError)"],
        )

    def test_oberflaeche_nennt_den_lesefehler_im_abschnitt_selbst(self):
        # Der Hinweis unten am Bildschirm verschwindet nach sechs Sekunden.
        app = (COMPARISON / "static" / "app.js").read_text(encoding="utf-8")

        self.assertIn("quality.errors", app)
        self.assertIn("Auswertung nicht möglich", app)


class PayloadCacheTest(ServerTestCase):
    def test_wiederholte_abrufe_rechnen_innerhalb_der_frist_nur_einmal(self):
        # Jeder Abruf kostete 6 EOS-Anfragen, 2 Dateischreibvorgaenge und rund
        # 1,5 s CPU - ohne Anmeldung, fuer jedes Geraet im Netz.
        built = []
        # Je Berechnung zwei Ablesungen (Pruefung, Stempel nach dem Rechnen),
        # je Treffer eine: 0/5 -> rechnen, 60 -> 55 s alt, 65 -> 60 s alt.
        clock = iter([0.0, 5.0, 60.0, 65.0, 70.0])

        def build():
            built.append(1)
            return {"n": len(built)}

        with mock.patch.object(SERVER, "build_payload", build):
            answers = [
                SERVER.cached_payload(now_fn=lambda: next(clock)) for _ in range(3)
            ]

        self.assertEqual(answers, [{"n": 1}, {"n": 1}, {"n": 2}])

    def test_fehlgeschlagene_berechnung_wird_nicht_zwischengespeichert(self):
        attempts = []

        def build():
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("EOS nicht erreichbar")
            return {"ok": True}

        with mock.patch.object(SERVER, "build_payload", build):
            with self.assertRaises(RuntimeError):
                SERVER.cached_payload()
            self.assertEqual(SERVER.cached_payload(), {"ok": True})

    def test_http_abrufe_teilen_sich_eine_berechnung(self):
        built = []
        with mock.patch.object(
            SERVER, "build_payload", lambda: built.append(1) or {"errors": []}
        ), _running_server() as port:
            statuses = [_get(port, "/api/comparison")[0] for _ in range(3)]

        self.assertEqual(statuses, [200, 200, 200])
        self.assertEqual(len(built), 1)


class HttpHardeningTest(ServerTestCase):
    def test_fremder_host_name_wird_abgelehnt(self):
        # DNS-Rebinding: eine fremde Webseite laesst ihren eigenen Namen auf
        # den Pi zeigen und liest den Leitstand ueber den Browser eines
        # Geraets im Heimnetz.
        with mock.patch.object(SERVER, "build_payload", lambda: {"errors": []}), \
                _running_server() as port:
            api = _get(port, "/api/comparison", host=f"evil.example.com:{port}")
            page = _get(port, "/", host="evil.example.com")
            head = _get(port, "/", host="evil.example.com", method="HEAD")

        self.assertEqual([api[0], page[0], head[0]], [403, 403, 403])
        self.assertNotIn("errors", api[1])

    def test_adressen_und_namen_des_eigenen_netzes_bleiben_erreichbar(self):
        with mock.patch.object(SERVER, "build_payload", lambda: {"errors": []}), \
                _running_server() as port:
            statuses = [
                _get(port, "/health", host=host)[0]
                for host in (
                    f"192.168.178.20:{port}", "[fd00::1]:8530", "homepi",
                    f"homepi.fritz.box:{port}", "localhost", "pi.schraml.local",
                )
            ]

        self.assertEqual(statuses, [200] * 6)

    def test_weitere_namen_lassen_sich_per_umgebungsvariable_erlauben(self):
        environment = {"EMS_COMPARE_ALLOWED_HOSTS": "ems.example.org, other.example"}
        with mock.patch.dict(os.environ, environment), _running_server() as port:
            allowed = _get(port, "/health", host="EMS.example.org:8530")[0]
            foreign = _get(port, "/health", host="evil.example.com")[0]

        self.assertEqual([allowed, foreign], [200, 403])

    def test_fehlerantwort_nennt_keine_pfade(self):
        def build():
            raise FileNotFoundError(2, "No such file", "/opt/ems/last_run_debug.json")

        with mock.patch.object(SERVER, "build_payload", build), \
                mock.patch("builtins.print"), _running_server() as port:
            status, body = _get(port, "/api/comparison")

        self.assertEqual(status, 500)
        self.assertNotIn("/opt/ems", body)
        self.assertIn("FileNotFoundError", body)

    def test_verbindungen_ohne_anfrage_laufen_in_eine_zeitgrenze(self):
        # Ohne Zeitgrenze haelt jede offene, stumme Verbindung dauerhaft einen
        # Thread des Dienstes.
        self.assertIsNotNone(SERVER.Handler.timeout)
        self.assertLessEqual(SERVER.Handler.timeout, 60)


class EosBatteryFlowTest(ServerTestCase):
    def _normalize(self, soc_factors, **kwargs):
        solution = _eos_solution(START, soc_factors)
        with mock.patch.object(SERVER, "load_eos", _fake_eos(solution)):
            return SERVER.normalize_eos(SERVER.EOS_SYSTEMS[0], **kwargs)

    def test_batteriefluss_steht_in_der_stunde_in_der_er_stattfindet(self):
        # EOS meldet den SoC zum BEGINN der Stunde. Der Hub von 50 auf 60 %
        # passiert also in der ersten Stunde - angezeigt wurde er in der
        # zweiten, die erste stand immer auf 0.
        system = self._normalize([0.5, 0.6, 0.6], battery_capacity_kwh=10.0)
        hourly = system["points"][::4]

        self.assertEqual([point["batteryKw"] for point in hourly], [1.0, 0.0, None])
        self.assertEqual(hourly[0]["intent"], "PV-Laden")
        self.assertNotEqual(hourly[1]["intent"], "PV-Laden")

    def test_batteriefluss_rechnet_mit_der_uebergebenen_kapazitaet(self):
        small = self._normalize([0.5, 0.6], battery_capacity_kwh=5.0)
        default = self._normalize([0.5, 0.6])

        self.assertEqual(small["points"][0]["batteryKw"], 0.5)
        self.assertEqual(default["points"][0]["batteryKw"], 2.06)

    def test_kapazitaet_kommt_aus_dem_microems_lauf(self):
        solution = _eos_solution(START, [0.5, 0.6])
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(
                    SERVER, "MICROEMS_RUN", _micro_run(directory, START, [50.0] * 8)
                ), \
                mock.patch.object(SERVER, "EOS_SYSTEMS", SERVER.EOS_SYSTEMS[:1]), \
                mock.patch.object(SERVER, "load_eos", _fake_eos(solution)), \
                mock.patch.object(
                    SERVER, "build_forecast_quality", lambda: {"errors": []}
                ):
            payload = SERVER.build_payload()

        # 10 kWh laut MicroEMS-Konfiguration, nicht die fest verdrahteten 20,6.
        self.assertEqual(payload["systems"][1]["points"][0]["batteryKw"], 1.0)


class MicroSocAxisTest(ServerTestCase):
    def test_soc_steht_am_slotbeginn_wie_bei_eos(self):
        # MicroEMS schreibt je Slot den SoC am ENDE des Slots, EOS den zum
        # Beginn der Stunde. Unverschoben lag die MicroEMS-Kurve einen Slot
        # zu frueh.
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            SERVER, "MICROEMS_RUN", _micro_run(directory, START, [60.0, 70.0, 80.0])
        ):
            system = SERVER.normalize_microems()

        self.assertEqual(
            [point["socPct"] for point in system["points"]], [50.0, 60.0, 70.0]
        )

    def test_ohne_bekannten_anfangsstand_bleibt_der_erste_punkt_leer(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            SERVER, "MICROEMS_RUN",
            _micro_run(directory, START, [60.0, 70.0], initial_house_soc_wh=None),
        ):
            system = SERVER.normalize_microems()

        self.assertEqual([point["socPct"] for point in system["points"]], [None, 60.0])


class CommonWindowTotalsTest(ServerTestCase):
    def _payload(self, micro_start, micro_slots, eos_hours):
        solution = _eos_solution(START, [0.5] * eos_hours)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(
                    SERVER, "MICROEMS_RUN",
                    _micro_run(directory, micro_start, [50.0] * micro_slots),
                ), \
                mock.patch.object(SERVER, "EOS_SYSTEMS", SERVER.EOS_SYSTEMS[:1]), \
                mock.patch.object(SERVER, "load_eos", _fake_eos(solution)), \
                mock.patch.object(
                    SERVER, "build_forecast_quality", lambda: {"errors": []}
                ):
            return SERVER.build_payload()

    def test_bilanz_summiert_alle_systeme_ueber_dasselbe_zeitfenster(self):
        # MicroEMS: 8 Slots ab 09:15. EOS: 2 Stunden ab 09:00. Gemeinsam sind
        # die 7 Viertelstunden 09:15-10:45 - die Tabelle heisst "gemeinsame
        # Betrachtung", summierte aber jedes System ueber seine eigenen Zeilen.
        payload = self._payload(START + timedelta(minutes=15), 8, 2)
        micro, eos = (system["totals"] for system in payload["systems"])

        self.assertEqual(payload["comparison"]["commonPoints"], 7)
        self.assertEqual(micro["importKwh"], 1.4)   # 7 x 0,2 kWh statt 8 x
        self.assertEqual(micro["loadKwh"], 1.4)
        self.assertEqual(micro["costEur"], 0.42)
        self.assertEqual(micro["netEur"], 0.42)
        self.assertEqual(eos["importKwh"], 2.1)     # 7 x 0,3 kWh statt 8 x
        self.assertEqual(eos["loadKwh"], 2.1)
        self.assertEqual(eos["netEur"], 0.7)

    def test_hilfsdaten_der_bilanz_stehen_nicht_in_der_antwort(self):
        payload = self._payload(START, 8, 2)

        for system in payload["systems"]:
            self.assertFalse([key for key in system if key.startswith("_")])

    def test_ohne_gemeinsame_zeitpunkte_bleibt_die_eigene_bilanz_stehen(self):
        payload = self._payload(START + timedelta(days=3), 8, 2)
        micro, eos = (system["totals"] for system in payload["systems"])

        self.assertEqual(payload["comparison"]["commonPoints"], 0)
        self.assertEqual(micro["importKwh"], 1.6)
        self.assertEqual(eos["importKwh"], 2.4)


if __name__ == "__main__":
    unittest.main()
