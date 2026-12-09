"""Vergleichsarchiv als einzige Quelle des Leitstands fuer Istwerte und Fahrplaene.

Der Leitstand kann die MicroEMS-Historie nicht oeffnen: sie laeuft im
WAL-Modus, und unter ProtectSystem=strict darf er die Begleitdateien in
/opt/ems nicht anlegen ("unable to open database file", gemessen 09.12.2026).
Der Export legt deshalb bei jedem Lauf ab, was der Leitstand braucht.

Gearbeitet wird nur mit temporaeren Dateien.
"""
import contextlib
import importlib.util
import io
import json
import os
import pwd
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
# Im Klon unter /opt/eos liegen die Skripte ebenfalls neben tests/.
SCRIPT = ROOT / "scripts" / "e3dc_to_eos.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


EXPORT = _load("e3dc_to_eos_archiv", SCRIPT)
SERVER = _load("leitstand_server_archiv", ROOT / "comparison" / "server.py")

TZ = ZoneInfo("Europe/Berlin")
UTC = timezone.utc
DAY = datetime(2026, 8, 5, tzinfo=TZ)


def _run_payload(start: datetime, grid_w: float = 1100.0, soc: float = 51.0) -> bytes:
    """Debug-Schnappschuss wie von MicroEMS: 96 Slots ab ``start``."""
    index = [(start + timedelta(minutes=15 * i)).isoformat() for i in range(96)]
    return zlib.compress(json.dumps({
        "generated": start.isoformat(),
        "status": "Optimal",
        "config": {"house_battery": {"capacity_wh": 20_600.0}},
        "inputs": {"index": index, "house_load_w": [500.0] * 96},
        "plan": {
            "grid_import_w": [grid_w] * 96,
            "grid_export_w": [0.0] * 96,
            "house_soc_percent": [soc] * 96,
            "pv_w": [0.0] * 96,
        },
    }).encode())


def _history(directory: str, actuals=(), runs=()) -> Path:
    """Historie im Schema von MicroEMS (nur die gelesenen Tabellen)."""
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
    connection.execute(
        "CREATE TABLE debug_snapshot (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "generated TEXT NOT NULL, status TEXT, infeasible INTEGER DEFAULT 0, "
        "reason TEXT, n_violations INTEGER DEFAULT 0, payload BLOB NOT NULL)"
    )
    connection.executemany("INSERT INTO actuals VALUES(?,?,?,?,?,?)", list(actuals))
    connection.executemany(
        "INSERT INTO debug_snapshot(generated,status,payload) VALUES(?,?,?)",
        list(runs),
    )
    connection.commit()
    connection.close()
    return database


def _rows(database: Path, sql: str) -> list[tuple]:
    connection = sqlite3.connect(database)
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


class _Recorder:
    """Reicht Abfragen durch und merkt sich, welche gestellt wurden."""

    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        self.calls: list[tuple[str, tuple]] = []

    def execute(self, sql: str, parameters=()):
        self.calls.append((sql, tuple(parameters)))
        return self.connection.execute(sql, parameters)


class ArchiveActualsTest(unittest.TestCase):
    NOW = datetime(2026, 8, 6, 12, tzinfo=UTC)

    def test_nachgezogene_slotmittel_ersetzen_den_frueheren_wert(self):
        # MicroEMS zieht die Leistung eines Slots bis zu eine Stunde lang auf
        # das Slotmittel nach - ein einmal kopierter Wert waere der alte.
        stamp = "2026-08-06T10:00:00+00:00"
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "comparison" / "forecast_history.sqlite"
            EXPORT.archive_leitstand_inputs(
                archive, [(stamp, 1000.0, 50.0)], {}, now=self.NOW
            )
            EXPORT.archive_leitstand_inputs(
                archive, [(stamp, 1200.0, 50.0)], {}, now=self.NOW
            )
            rows = _rows(archive, "SELECT ts,grid_w,soc FROM micro_actuals")

        self.assertEqual(rows, [(stamp, 1200.0, 50.0)])

    def test_zeilen_jenseits_der_aufbewahrung_werden_entfernt(self):
        old = (self.NOW - timedelta(days=40)).isoformat()
        recent = (self.NOW - timedelta(days=1)).isoformat()
        plan = ("2026-06-27T00:00:10+02:00", b"x")
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "forecast_history.sqlite"
            EXPORT.archive_leitstand_inputs(
                archive, [(old, 1.0, 1.0)], {"2026-06-27": plan},
                retention_days=120, now=self.NOW - timedelta(days=39),
            )
            EXPORT.archive_leitstand_inputs(
                archive, [(recent, 2.0, 2.0)], {"2026-08-05": plan},
                retention_days=30, now=self.NOW,
            )
            actuals = _rows(archive, "SELECT ts FROM micro_actuals")
            plans = _rows(archive, "SELECT day FROM micro_midnight_plans")

        self.assertEqual(actuals, [(recent,)])
        self.assertEqual(plans, [("2026-08-05",)])

    def test_der_erste_fahrplan_eines_tages_bleibt_stehen(self):
        # Beide Exportlaeufe (:00 und :01) legen denselben Tag ab; gewinnt
        # der zweite, haengt der bewertete Stand an der Reihenfolge.
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "forecast_history.sqlite"
            first = EXPORT.archive_leitstand_inputs(
                archive, [], {"2026-08-05": ("erster", b"a")}, now=self.NOW
            )
            second = EXPORT.archive_leitstand_inputs(
                archive, [], {"2026-08-05": ("zweiter", b"b")}, now=self.NOW
            )
            plans = _rows(archive, "SELECT day,generated,payload FROM micro_midnight_plans")

        self.assertEqual((first[1], second[1]), (1, 0))
        self.assertEqual(plans, [("2026-08-05", "erster", b"a")])

    def test_archivierte_eos_staende_bleiben_unberuehrt(self):
        slot = "2026-08-05T22:00:00+00:00"
        solution = {
            "generated_at": "2026-08-06T00:03:00+02:00",
            "prediction": {"data": {slot: {
                "pvforecast_ac_energy_wh": 1.0, "loadforecast_energy_wh": 1.0,
                "elec_price_amt_kwh": 0.1,
            }}},
            "solution": {"data": {slot: {
                "grid_consumption_energy_wh": 1.0, "grid_feedin_energy_wh": 0.0,
                "battery1_soc_factor": 0.5,
            }}},
        }
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "forecast_history.sqlite"
            EXPORT.archive_solution_forecast(
                archive, "eos_native", solution, retention_days=100_000
            )
            EXPORT.archive_leitstand_inputs(
                archive, [(slot, 1.0, 1.0)], {}, now=self.NOW
            )
            vintages = _rows(archive, "SELECT system_id FROM forecast_snapshots")

        self.assertEqual(vintages, [("eos_native",)])

    def test_zwei_gleichzeitige_laeufe_stoeren_sich_nicht(self):
        stamps = [
            (self.NOW - timedelta(minutes=15 * index)).isoformat() for index in range(200)
        ]
        failures: list[BaseException] = []

        def writer(grid_w: float, archive: Path) -> None:
            try:
                for _ in range(15):
                    EXPORT.archive_leitstand_inputs(
                        archive, [(stamp, grid_w, 50.0) for stamp in stamps],
                        {"2026-08-05": ("erster", b"a")}, now=self.NOW,
                    )
            except BaseException as exc:
                failures.append(exc)

        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "forecast_history.sqlite"
            threads = [
                threading.Thread(target=writer, args=(grid_w, archive))
                for grid_w in (1.0, 2.0)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=120)
            counts = _rows(
                archive,
                "SELECT (SELECT COUNT(*) FROM micro_actuals), "
                "(SELECT COUNT(*) FROM micro_midnight_plans)",
            )

        self.assertEqual(failures, [])
        self.assertEqual(counts, [(200, 1)])


class MidnightPlanSelectionTest(unittest.TestCase):
    def _runs(self) -> list[tuple[str, str, bytes]]:
        def run(moment: datetime, status: str = "Optimal", grid_w: float = 1100.0):
            return (moment.isoformat(), status, _run_payload(DAY, grid_w))

        return [
            run(DAY - timedelta(minutes=1)),
            run(DAY + timedelta(minutes=1), status="Infeasible"),
            # Derselbe Zeitpunkt wie 00:02 lokal, aber mit UTC-Versatz abgelegt.
            run((DAY + timedelta(minutes=2)).astimezone(UTC), grid_w=1234.0),
            run(DAY + timedelta(minutes=17)),
            run(DAY + timedelta(minutes=31)),
        ]

    def test_erster_optimaler_lauf_nach_lokaler_mitternacht_wird_gewaehlt(self):
        with tempfile.TemporaryDirectory() as directory:
            connection = sqlite3.connect(_history(directory, runs=self._runs()))
            plans = EXPORT.read_micro_midnight_plans(connection, [DAY.date()], TZ)
            connection.close()

        self.assertEqual(list(plans), ["2026-08-05"])
        generated, payload = plans["2026-08-05"]
        self.assertEqual(
            generated, (DAY + timedelta(minutes=2)).astimezone(UTC).isoformat()
        )
        plan = json.loads(zlib.decompress(payload))
        # Nur was der Leitstand auswertet - nicht der ganze Schnappschuss.
        self.assertEqual(sorted(plan), [
            "grid_export_w", "grid_import_w", "house_soc_percent", "timestamps",
        ])
        self.assertEqual(plan["grid_import_w"], [1234.0] * 96)
        self.assertEqual(plan["timestamps"][0], DAY.isoformat())

    def test_auswahl_ist_dieselbe_wie_bisher_im_leitstand(self):
        runs = self._runs()
        expected = SERVER._first_local_midnight_row(
            [(generated, payload) for generated, status, payload in runs
             if status == "Optimal"],
            DAY.date(), TZ,
        )
        with tempfile.TemporaryDirectory() as directory:
            connection = sqlite3.connect(_history(directory, runs=runs))
            plans = EXPORT.read_micro_midnight_plans(connection, [DAY.date()], TZ)
            connection.close()

        self.assertEqual(plans["2026-08-05"][0], expected[0])

    def test_tag_ohne_lauf_in_der_ersten_halben_stunde_bleibt_offen(self):
        runs = [((DAY + timedelta(minutes=45)).isoformat(), "Optimal", _run_payload(DAY))]
        with tempfile.TemporaryDirectory() as directory:
            connection = sqlite3.connect(_history(directory, runs=runs))
            plans = EXPORT.read_micro_midnight_plans(
                connection, [DAY.date(), DAY.date() - timedelta(days=1)], TZ
            )
            connection.close()

        self.assertEqual(plans, {})

    def test_nutzdaten_werden_nur_fuer_die_gewaehlten_laeufe_gelesen(self):
        # debug_snapshot haelt 1000 Laeufe mit je rund 11 kB. Die ganze
        # Tabelle bei jedem Lauf zu laden war der teure Teil im Leitstand.
        with tempfile.TemporaryDirectory() as directory:
            connection = sqlite3.connect(_history(directory, runs=self._runs()))
            recorder = _Recorder(connection)
            EXPORT.read_micro_midnight_plans(recorder, [DAY.date()], TZ)
            none_wanted = _Recorder(connection)
            EXPORT.read_micro_midnight_plans(none_wanted, [], TZ)
            connection.close()

        with_payload = [call for call in recorder.calls if "payload" in call[0]]
        self.assertEqual(len(with_payload), 1)
        self.assertEqual(len(with_payload[0][1]), 1)   # genau eine Zeile gebunden
        self.assertEqual(none_wanted.calls, [])

    def test_historie_ohne_fahrplantabelle_ist_kein_abbruch(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "alt.sqlite"
            connection = sqlite3.connect(database)
            connection.execute("CREATE TABLE actuals (ts TEXT PRIMARY KEY)")
            with contextlib.redirect_stdout(io.StringIO()):
                plans = EXPORT.read_micro_midnight_plans(connection, [DAY.date()], TZ)
            connection.close()

        self.assertEqual(plans, {})

    def test_unlesbarer_schnappschuss_wird_uebersprungen(self):
        runs = [((DAY + timedelta(minutes=2)).isoformat(), "Optimal", b"kein zlib")]
        with tempfile.TemporaryDirectory() as directory:
            connection = sqlite3.connect(_history(directory, runs=runs))
            with contextlib.redirect_stdout(io.StringIO()):
                plans = EXPORT.read_micro_midnight_plans(connection, [DAY.date()], TZ)
            connection.close()

        self.assertEqual(plans, {})


class ExportRunTest(unittest.TestCase):
    """main() gegen temporaere Historie und temporaeres Archiv, EOS ersetzt."""

    def _main(self, database: Path, archive: Path, *arguments: str) -> None:
        patches = (
            mock.patch.object(EXPORT, "ensure_idle", lambda *a, **k: []),
            mock.patch.object(EXPORT, "put_series", lambda *a, **k: None),
            mock.patch.object(EXPORT, "put_prediction", lambda *a, **k: None),
            mock.patch.object(sys, "argv", [
                "e3dc_to_eos.py", "--db", str(database), "--archive-db",
                str(archive), "--measurements-only", *arguments,
            ]),
        )
        previous = signal.getsignal(signal.SIGTERM)
        try:
            with contextlib.ExitStack() as stack:
                for patch in patches:
                    stack.enter_context(patch)
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                EXPORT.main()
        finally:
            signal.signal(signal.SIGTERM, previous)

    def _fixture(self, directory: str) -> tuple[Path, str, str, str]:
        now = datetime.now(UTC)
        slot = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
        recent = (slot - timedelta(minutes=15)).isoformat()
        outside = (slot - timedelta(days=EXPORT.LEITSTAND_ACTUALS_DAYS + 2)).isoformat()
        midnight = datetime.now(TZ).replace(hour=0, minute=0, second=0, microsecond=0)
        yesterday = midnight - timedelta(days=1)
        database = _history(
            directory,
            actuals=[
                (outside, 0.0, 500.0, 111.0, 0.0, 40.0),
                (recent, 0.0, 500.0, 750.0, 0.0, 61.0),
            ],
            runs=[
                ((yesterday + timedelta(minutes=1)).isoformat(), "Optimal",
                 _run_payload(yesterday)),
                ((yesterday + timedelta(minutes=16)).isoformat(), "Optimal",
                 _run_payload(yesterday, grid_w=9.0)),
            ],
        )
        return database, recent, str(yesterday.date()), (
            yesterday + timedelta(minutes=1)
        ).isoformat()

    def test_exportlauf_legt_istwerte_und_mitternachtsfahrplan_ab(self):
        with tempfile.TemporaryDirectory() as directory:
            database, recent, day, generated = self._fixture(directory)
            archive = Path(directory) / "comparison" / "forecast_history.sqlite"
            self._main(database, archive, "--archive-system", "eos_native")
            actuals = _rows(archive, "SELECT ts,grid_w,soc FROM micro_actuals")
            plans = _rows(archive, "SELECT day,generated FROM micro_midnight_plans")

        # Nur das Fenster des Leitstands (mit Reserve), nicht die ganze Historie.
        self.assertEqual(actuals, [(recent, 750.0, 61.0)])
        self.assertEqual(plans, [(day, generated)])

    def test_zweiter_lauf_liest_den_schon_abgelegten_tag_nicht_erneut(self):
        with tempfile.TemporaryDirectory() as directory:
            database, _, day, _ = self._fixture(directory)
            archive = Path(directory) / "forecast_history.sqlite"
            self._main(database, archive, "--archive-system", "eos_import")
            asked: list[list[date]] = []
            original = EXPORT.read_micro_midnight_plans

            def spy(connection, days, tz):
                asked.append(list(days))
                return original(connection, days, tz)

            with mock.patch.object(EXPORT, "read_micro_midnight_plans", spy):
                self._main(database, archive, "--archive-system", "eos_native")
            plans = _rows(archive, "SELECT day FROM micro_midnight_plans")

        self.assertEqual(plans, [(day,)])
        self.assertEqual(len(asked), 1)
        self.assertNotIn(date.fromisoformat(day), asked[0])

    def test_ohne_archive_system_wird_kein_archiv_angefasst(self):
        # Ein Handaufruf ohne --archive-system soll nicht nebenbei in das
        # Archiv des laufenden Vergleichs schreiben.
        with tempfile.TemporaryDirectory() as directory:
            database, *_ = self._fixture(directory)
            archive = Path(directory) / "forecast_history.sqlite"
            self._main(database, archive)

            self.assertFalse(archive.exists())

    def test_abgelegtes_fenster_deckt_das_guetefenster_des_leitstands(self):
        self.assertGreaterEqual(
            EXPORT.LEITSTAND_ACTUALS_DAYS, SERVER.QUALITY_LOOKBACK_DAYS + 2
        )


class EndToEndTest(unittest.TestCase):
    def test_leitstand_bewertet_aus_dem_archiv_was_der_export_abgelegt_hat(self):
        quarters = [DAY + timedelta(minutes=15 * index) for index in range(96)]
        with tempfile.TemporaryDirectory() as directory:
            history = _history(
                directory,
                actuals=[(stamp.astimezone(UTC).isoformat(), 0.0, 0.0, 1000.0, 0.0, 50.0)
                         for stamp in quarters],
                runs=[((DAY + timedelta(seconds=10)).isoformat(), "Optimal",
                       _run_payload(DAY))],
            )
            archive = Path(directory) / "forecast_history.sqlite"
            connection = sqlite3.connect(history)
            actuals = connection.execute("SELECT ts,grid_w,soc FROM actuals").fetchall()
            plans = EXPORT.read_micro_midnight_plans(connection, [DAY.date()], TZ)
            connection.close()
            EXPORT.archive_leitstand_inputs(
                archive, actuals, plans, now=datetime(2026, 8, 6, 12, tzinfo=TZ)
            )
            history.unlink()   # der Leitstand darf die Historie nicht brauchen

            quality = SERVER.build_forecast_quality(
                archive_db=archive, now=datetime(2026, 8, 6, 12, tzinfo=TZ),
                lookback_days=7, grid_reference_w=1000.0,
            )

        self.assertEqual(quality["errors"], [])
        self.assertEqual(quality["days"][0]["actualImportKwh"], 24.0)
        micro = quality["days"][0]["systems"]["microems"]
        self.assertEqual(
            (micro["available"], micro["hours"], micro["gridImportMaeKw"],
             micro["socMaePp"]),
            (True, 23, 0.1, 1.0),
        )


class LockFileTest(unittest.TestCase):
    def test_sperrdatei_liegt_im_schreibbaren_verzeichnis_des_exports(self):
        # /run/lock ist unter ProtectSystem=strict nicht beschreibbar, und dort
        # liegt nach der Umstellung noch die root-eigene Datei der alten Units.
        self.assertEqual(
            EXPORT.OPTIMIZATION_LOCK,
            Path("/opt/eos/comparison/optimization.lock"),
        )

    def test_fremde_nur_lesbare_sperrdatei_blockiert_den_lauf_nicht(self):
        # Laeuft nach install.sh noch einmal eine alte root-Unit mit dem neuen
        # Skript, legt sie die Sperrdatei als root an. Zum Sperren genuegt ein
        # lesender Zugriff - Schreibrecht zu verlangen liess den Dienstbenutzer
        # danach bei jedem Lauf scheitern.
        code = (
            "import importlib.util, sys\n"
            "from pathlib import Path\n"
            "spec = importlib.util.spec_from_file_location('e3dc_to_eos', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "with module.optimization_lock(Path(sys.argv[2]), timeout=1):\n"
            "    print('gesperrt')\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            os.chmod(directory, 0o755)
            script = Path(directory) / "e3dc_to_eos.py"
            shutil.copyfile(SCRIPT, script)
            lock = Path(directory) / "optimization.lock"
            lock.write_text("", encoding="utf-8")
            os.chmod(lock, 0o444)
            drop = {}
            if os.geteuid() == 0:
                # root darf alles; erst ein fremder Benutzer zeigt den Fehler.
                nobody = pwd.getpwnam("nobody")
                drop = {"user": nobody.pw_uid, "group": nobody.pw_gid, "extra_groups": []}
            result = subprocess.run(
                [os.path.realpath(sys.executable), "-I", "-c", code, str(script), str(lock)],
                capture_output=True, text=True, timeout=60, **drop,
            )

        self.assertEqual((result.returncode, result.stdout.strip()), (0, "gesperrt"),
                         result.stderr)


if __name__ == "__main__":
    unittest.main()
