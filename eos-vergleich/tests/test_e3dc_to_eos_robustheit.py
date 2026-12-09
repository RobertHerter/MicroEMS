"""Robustheit des Exportlaufs: Abbruch, Sperre, Abfragefehler, Eingangsdaten.

Jeder Test stellt einen Fund der Pruefung vom 09.12.2026 nach. Gearbeitet wird
nur mit temporaeren Dateien und ersetzten Netzaufrufen - weder die echte
Historie noch eine EOS-Instanz noch die echte Sperrdatei werden beruehrt.
"""
import contextlib
import fcntl
import importlib.util
import io
import json
import signal
import sqlite3
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "e3dc_to_eos.py"
SPEC = importlib.util.spec_from_file_location("e3dc_to_eos_robustheit", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

RESTORE = [
    ("PUT", "/v1/config/ems/mode", "DISABLED"),
    ("PUT", "/v1/config/ems/interval", 900.0),
    ("PUT", "/v1/config/file", None),
]

# Laeuft als eigener Prozess: ein SIGTERM ohne Behandlung beendet den Prozess
# sofort - im Testprozess selbst waere damit die ganze Suite weg.
SIGTERM_DRIVER = """
import importlib.util, os, signal, sys
from contextlib import contextmanager

script, log_path, database = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("e3dc_to_eos", script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
log = open(log_path, "a", buffering=1)
polls = 0


def request_json(url, method, path, payload=None, timeout=30):
    global polls
    log.write(f"{method} {path} {payload!r}\\n")
    if method == "GET" and path == "/v1/config/ems":
        return {"mode": "DISABLED", "interval": 900.0}
    if method == "GET" and path.endswith("/solution"):
        polls += 1
        if polls == 2:
            # Erste Abfrage IN der Warteschleife: EOS steht auf OPTIMIZATION.
            os.kill(os.getpid(), signal.SIGTERM)
        return {"generated_at": "old"}
    return {}


@contextmanager
def lock(*args, **kwargs):
    yield kwargs.get("timeout")


module.request_json = request_json
module.put_series = lambda *args, **kwargs: None
module.optimization_lock = lock
sys.argv = ["e3dc_to_eos.py", "--db", database, "--measurements-only",
            "--optimize", "--optimization-timeout", "5"]
module.main()
"""


def _slot(now: datetime) -> datetime:
    return now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)


def _history(directory: str, actuals=(), issue: datetime | None = None,
             series: dict | None = None) -> Path:
    """Kleine Historie im Schema von MicroEMS (nur die gelesenen Tabellen)."""
    database = Path(directory) / "history.sqlite"
    connection = sqlite3.connect(database)
    connection.execute(
        "CREATE TABLE actuals (ts TEXT PRIMARY KEY, pv_w REAL, house_w REAL, "
        "grid_w REAL, battery_w REAL, soc REAL)"
    )
    connection.execute(
        "CREATE TABLE optimizer_forecast_snapshots "
        "(issue_ts TEXT PRIMARY KEY, payload BLOB NOT NULL)"
    )
    connection.executemany("INSERT INTO actuals VALUES(?,?,?,?,?,?)", list(actuals))
    if issue is not None:
        start = _slot(issue)
        payload = {
            "timestamps": [
                (start + timedelta(minutes=15 * index)).isoformat()
                for index in range(4)
            ],
            "series": series or {},
            "estimated": {},
        }
        connection.execute(
            "INSERT INTO optimizer_forecast_snapshots VALUES(?,?)",
            (issue.isoformat(), zlib.compress(json.dumps(payload).encode())),
        )
    connection.commit()
    connection.close()
    return database


def _series(**extra) -> dict:
    base = {
        "house_load_w": [500.0] * 4,
        "pv_w": [0.0] * 4,
        "price_ct_kwh": [30.0] * 4,
        "feedin_ct_kwh": [8.0] * 4,
    }
    base.update(extra)
    return base


class MainHarness(unittest.TestCase):
    """Laesst main() gegen eine temporaere Historie und ersetzte Netzaufrufe laufen."""

    def run_main(self, database: Path, *arguments: str):
        measurements: dict[str, dict[str, float]] = {}
        predictions: list[tuple[str, dict]] = []
        patches = (
            mock.patch.object(MODULE, "ensure_idle", lambda *a, **k: []),
            mock.patch.object(
                MODULE, "put_series",
                lambda url, key, values: measurements.__setitem__(key, dict(values)),
            ),
            mock.patch.object(
                MODULE, "put_prediction",
                lambda url, provider, payload: predictions.append((provider, payload)),
            ),
            mock.patch.object(
                sys, "argv", ["e3dc_to_eos.py", "--db", str(database), *arguments]
            ),
        )
        # main() haengt sich an SIGTERM; der Testprozess soll danach wieder
        # so reagieren wie vorher.
        previous = signal.getsignal(signal.SIGTERM)
        try:
            with contextlib.ExitStack() as stack:
                for patch in patches:
                    stack.enter_context(patch)
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                try:
                    MODULE.main()
                except BaseException as exc:  # auch SystemExit soll pruefbar sein
                    return measurements, predictions, exc
            return measurements, predictions, None
        finally:
            signal.signal(signal.SIGTERM, previous)


class SigtermTest(unittest.TestCase):
    def test_sigterm_im_wartelauf_stellt_eos_auf_disabled_zurueck(self):
        # systemd beendet den Lauf mit SIGTERM (Start-Timeout, stop, Neustart
        # von Docker). Python fuehrt ``finally`` dabei von sich aus NICHT aus:
        # EOS blieb auf OPTIMIZATION/60 s stehen.
        with tempfile.TemporaryDirectory() as directory:
            database = _history(directory)
            log = Path(directory) / "requests.log"
            driver = Path(directory) / "driver.py"
            driver.write_text(SIGTERM_DRIVER, encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(driver), str(SCRIPT), str(log), str(database)],
                capture_output=True, text=True, timeout=60,
            )
            lines = log.read_text(encoding="utf-8").splitlines()

        self.assertIn("PUT /v1/config/ems/mode 'OPTIMIZATION'", lines)
        self.assertEqual(lines[-3:], [
            "PUT /v1/config/ems/mode 'DISABLED'",
            "PUT /v1/config/ems/interval 900.0",
            "PUT /v1/config/file None",
        ], result.stderr)
        # Der Abbruch bleibt als Fehlschlag sichtbar (128 + SIGTERM).
        self.assertEqual(result.returncode, 143, result.stderr)


class RestoreTest(unittest.TestCase):
    def _request(self, calls, solutions, failing):
        def request(method, path, payload=None):
            calls.append((method, path, payload))
            if (method, path, payload) == failing:
                raise ConnectionError("EOS antwortet nicht")
            if method == "GET":
                return next(solutions)
            return {}
        return request

    def test_fehler_beim_zurueckstellen_verdeckt_den_eigentlichen_fehler_nicht(self):
        calls = []
        ticks = iter([0.0, 0.0, 20.0])
        request = self._request(
            calls, iter([{"generated_at": "old"}] * 3), RESTORE[0]
        )

        with self.assertRaises(TimeoutError) as caught:
            MODULE.run_optimization(
                "http://eos", timeout=10, poll_interval=0, request_fn=request,
                sleep_fn=lambda _: None, monotonic_fn=lambda: next(ticks),
            )

        self.assertIn("did not finish", str(caught.exception))

    def test_intervall_wird_auch_ohne_erfolgreichen_moduswechsel_zurueckgestellt(self):
        calls = []
        request = self._request(
            calls,
            iter([{"generated_at": "old"}, {"generated_at": "new"}]),
            RESTORE[0],
        )

        # Der Lauf selbst gelang; dass EOS nicht zurueckgestellt werden konnte,
        # muss trotzdem als Fehler herauskommen.
        with self.assertRaises(ConnectionError):
            MODULE.run_optimization(
                "http://eos", timeout=10, poll_interval=0, request_fn=request,
                sleep_fn=lambda _: None,
            )

        self.assertIn(RESTORE[1], calls)
        # Speichern wuerde den noch aktiven Modus OPTIMIZATION in die
        # Konfigurationsdatei schreiben - er ueberlebte dann jeden Neustart.
        self.assertNotIn(RESTORE[2], calls)


class PollingTest(unittest.TestCase):
    def test_einzelner_abfragefehler_beendet_das_warten_nicht(self):
        # EOS rechnet einkernig; ein 30-s-Timeout oder ein 5xx waehrend des
        # Genetiklaufs ist normal und kein Grund, mitten im Lauf abzubrechen.
        calls = []
        answers = iter([
            {"generated_at": "old"},
            urllib.error.URLError("timed out"),
            urllib.error.HTTPError("http://eos", 503, "busy", None, None),
            TimeoutError("timed out"),
            {"generated_at": "new"},
        ])

        def request(method, path, payload=None):
            calls.append((method, path, payload))
            if method != "GET":
                return {}
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        generated = MODULE.run_optimization(
            "http://eos", timeout=10, poll_interval=0, request_fn=request,
            sleep_fn=lambda _: None,
        )

        self.assertEqual(generated, "new")
        self.assertEqual(calls[-3:], RESTORE)

    def test_fehler_der_anfrage_selbst_bricht_weiter_sofort_ab(self):
        # Ein 400 wird durch Warten nicht besser (falscher Pfad, falsche
        # Konfiguration) - hier 10 Minuten zu warten verdeckte die Ursache.
        answers = iter([
            {"generated_at": "old"},
            urllib.error.HTTPError("http://eos", 400, "bad request", None, None),
        ])

        def request(method, path, payload=None):
            if method != "GET":
                return {}
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        with self.assertRaises(urllib.error.HTTPError):
            MODULE.run_optimization(
                "http://eos", timeout=10, poll_interval=0, request_fn=request,
                sleep_fn=lambda _: None,
            )


class LockTest(unittest.TestCase):
    def test_besetzte_sperre_wird_nicht_unbegrenzt_abgewartet(self):
        # Die Wartezeit lag ausserhalb des Optimierungsbudgets: haengt die
        # andere Instanz, wartete der Lauf bis systemd ihn beendete.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "optimization.lock"
            with path.open("w", encoding="utf-8") as holder:
                fcntl.flock(holder, fcntl.LOCK_EX)
                clock = iter([0.0, 0.0, 4.0, 11.0, 12.0])
                with self.assertRaises(TimeoutError):
                    with MODULE.optimization_lock(
                        path, timeout=10, sleep_fn=lambda _: None,
                        monotonic_fn=lambda: next(clock),
                    ):
                        self.fail("Sperre wurde trotz fremdem Halter vergeben")

    def test_freie_sperre_meldet_das_verbleibende_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "optimization.lock"
            clock = iter([100.0, 130.0])
            with MODULE.optimization_lock(
                path, timeout=600, sleep_fn=lambda _: None,
                monotonic_fn=lambda: next(clock),
            ) as remaining:
                self.assertEqual(remaining, 570.0)

    def test_ohne_zeitgrenze_bleibt_der_aufruf_wie_bisher(self):
        with tempfile.TemporaryDirectory() as directory:
            with MODULE.optimization_lock(Path(directory) / "x.lock") as remaining:
                self.assertIsNone(remaining)


class LockBudgetTest(MainHarness):
    def test_wartezeit_auf_die_sperre_zaehlt_gegen_das_optimierungsbudget(self):
        # Sonst gilt: bis zu 600 s warten + 600 s rechnen > TimeoutStartSec=900.
        seen = {}

        @contextlib.contextmanager
        def lock(*args, **kwargs):
            seen["lock_timeout"] = kwargs.get("timeout")
            yield 123.0

        def optimize(url, timeout=600, **kwargs):
            seen["run_timeout"] = timeout
            return "new"

        with tempfile.TemporaryDirectory() as directory:
            database = _history(directory)
            with mock.patch.object(MODULE, "optimization_lock", lock), \
                    mock.patch.object(MODULE, "run_optimization", optimize):
                _, _, error = self.run_main(
                    database, "--measurements-only", "--optimize",
                    "--optimization-timeout", "600",
                )

        self.assertIsNone(error)
        self.assertEqual(seen, {"lock_timeout": 600.0, "run_timeout": 123.0})


class ForecastImportTest(MainHarness):
    def test_fehlende_wetterreihen_brechen_den_import_nicht_ab(self):
        # MicroEMS archiviert Aussentemperatur und Strahlung nur, wenn es sie
        # hat (Wetterausfall, Anlage ohne thermische Lasten).
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            database = _history(directory, issue=now, series=_series())
            _, predictions, error = self.run_main(database)

        self.assertIsNone(error)
        self.assertEqual([provider for provider, _ in predictions], [
            "LoadImport", "PVForecastImport", "ElecPriceImport",
            "FeedInTariffImport",
        ])

    def test_einzelne_vorhandene_wetterreihe_wird_weiter_uebergeben(self):
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            database = _history(
                directory, issue=now, series=_series(ambient_temp_c=[4.0] * 4)
            )
            _, predictions, error = self.run_main(database)

        self.assertIsNone(error)
        weather = dict(predictions)["WeatherImport"]
        self.assertEqual(weather["weather_temp_air"], [4.0] * 4)
        self.assertNotIn("weather_ghi", weather)

    def test_veralteter_snapshot_wird_nicht_als_frische_prognose_importiert(self):
        # Schreibt MicroEMS keine Snapshots mehr, rechnete EOS-Import alle
        # 15 Minuten auf derselben alten Prognose weiter und archivierte das
        # Ergebnis als neuen Stand.
        issue = datetime.now(timezone.utc) - timedelta(hours=3)
        optimized = []
        with tempfile.TemporaryDirectory() as directory:
            database = _history(directory, issue=issue, series=_series())
            with mock.patch.object(
                MODULE, "run_optimization",
                lambda *a, **k: optimized.append(a) or "new",
            ):
                _, predictions, error = self.run_main(database, "--optimize")

        self.assertIsInstance(error, SystemExit)
        self.assertNotIn(error.code, (0, None))
        self.assertEqual(predictions, [])
        self.assertEqual(optimized, [])

    def test_alter_des_snapshots_ist_fuer_reine_messlaeufe_ohne_belang(self):
        issue = datetime.now(timezone.utc) - timedelta(hours=3)
        with tempfile.TemporaryDirectory() as directory:
            database = _history(directory, issue=issue, series=_series())
            _, predictions, error = self.run_main(database, "--measurements-only")

        self.assertIsNone(error)
        self.assertEqual(predictions, [])


class MeterReadingTest(MainHarness):
    def test_zaehlerstand_am_slotbeginn_enthaelt_den_slot_noch_nicht(self):
        # ``actuals`` fuehrt je Zeile das Mittel des Slots, der zum
        # Zeitstempel BEGINNT. Der Zaehlerstand zu diesem Zeitpunkt darf die
        # Energie dieses Slots noch nicht enthalten - sonst liegt jede
        # Viertelstunde in EOS 15 Minuten zu frueh.
        start = _slot(datetime.now(timezone.utc)) - timedelta(minutes=30)
        stamps = [(start + timedelta(minutes=15 * i)).isoformat() for i in range(2)]
        with tempfile.TemporaryDirectory() as directory:
            database = _history(directory, actuals=[
                (stamps[0], 0.0, 4000.0, 2000.0, 0.0, 50.0),
                (stamps[1], 0.0, 2000.0, -4000.0, 0.0, 50.0),
            ])
            measurements, _, error = self.run_main(database, "--measurements-only")

        self.assertIsNone(error)
        self.assertEqual(
            [measurements["e3dc-house-emr"][stamp] for stamp in stamps], [0.0, 1.0]
        )
        self.assertEqual(
            [measurements["e3dc-grid-import-emr"][stamp] for stamp in stamps],
            [0.0, 0.5],
        )
        self.assertEqual(
            [measurements["e3dc-grid-export-emr"][stamp] for stamp in stamps],
            [0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
