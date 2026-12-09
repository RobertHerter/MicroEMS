"""Der Leitstand liest das Vergleichsarchiv als fremder Benutzer.

Er laeuft als eigener Systembenutzer (eos-leitstand) und hat weder auf
forecast_history.sqlite noch auf das Verzeichnis Schreibrecht, waehrend der
Export alle 15 Minuten hineinschreibt. Das geht nur mit dem Rollback-Journal:
im WAL-Modus muesste auch ein Leser die -shm-Datei neben dem Archiv anlegen.
Gemessen mit SQLite 3.46.1 (09.12.2026):

  Schreiber haelt RESERVED (offene Transaktion)   Leser liest den alten Stand
  Schreiber haelt EXCLUSIVE (Commit)              Leser wartet, dann "locked"
  Journal eines abgebrochenen Schreibers          "attempt to write a readonly
                                                   database", bis der naechste
                                                   Schreiber es zurueckrollt
  Archiv im WAL-Modus                             "attempt to write a readonly
                                                   database" - dauerhaft

Als root gestartet laufen die Leser hier als "nobody" (root darf alles und
zeigte den Fehler nicht); sonst als derselbe Benutzer mit mode=ro.
Gearbeitet wird nur mit temporaeren Dateien.
"""
import importlib.util
import json
import os
import pwd
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "e3dc_to_eos.py"
SERVER_SOURCE = ROOT / "comparison" / "server.py"
PYTHON = os.path.realpath(sys.executable)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


EXPORT = _load("e3dc_to_eos_fremdleser", SCRIPT)

TZ = ZoneInfo("Europe/Berlin")
DAY = datetime(2026, 8, 5, tzinfo=TZ)
NOW = datetime(2026, 8, 6, 12, 0, tzinfo=TZ)
SLOTS = 96

FOREIGN: dict = {}
if os.geteuid() == 0:
    _nobody = pwd.getpwnam("nobody")
    FOREIGN = {"user": _nobody.pw_uid, "group": _nobody.pw_gid, "extra_groups": []}

# Laedt die Kopie des Leitstands und liest einen Tag Istwerte - derselbe Weg
# wie im Dienst. argv: server.py, Archiv, Geduld in s ("-" = wie im Dienst),
# Anzahl Durchlaeufe. Vor dem ersten Lesen meldet er sich, damit der Test
# weiss, dass der Leser jetzt am Archiv steht.
READER = (
    "import importlib.util, json, sys, time\n"
    "from datetime import date, datetime\n"
    "from pathlib import Path\n"
    "from zoneinfo import ZoneInfo\n"
    "spec = importlib.util.spec_from_file_location('leitstand', sys.argv[1])\n"
    "server = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(server)\n"
    "if sys.argv[3] != '-':\n"
    "    server.ARCHIVE_BUSY_TIMEOUT_S = float(sys.argv[3])\n"
    "tz = ZoneInfo('Europe/Berlin')\n"
    "archive, problems, slots = Path(sys.argv[2]), [], []\n"
    "print('bereit', flush=True)\n"
    "started = time.monotonic()\n"
    "for _ in range(int(sys.argv[4])):\n"
    "    slots.append(server._read_actual_dispatch_day(\n"
    "        archive, date(2026, 8, 5), tz, problems)[1])\n"
    "    quality = server.build_forecast_quality(\n"
    "        archive_db=archive, now=datetime(2026, 8, 6, 12, 0, tzinfo=tz))\n"
    "    problems.extend(m for m in quality['errors'] if m not in problems)\n"
    "print(json.dumps({'slots': sorted(set(slots)), 'problems': problems,\n"
    "                  'seconds': time.monotonic() - started}))\n"
)

# Haelt eine Sperre auf dem Archiv, bis auf stdin eine Zeile kommt.
# argv: Archiv, BEGIN-Variante.
HOLDER = (
    "import sqlite3, sys\n"
    "connection = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
    "connection.execute('BEGIN ' + sys.argv[2])\n"
    "connection.execute(\"INSERT INTO micro_actuals VALUES('halter', 1.0, 2.0)\")\n"
    "print('gehalten', flush=True)\n"
    "sys.stdin.readline()\n"
    "connection.execute('COMMIT')\n"
)


def _actuals(grid_w: float = 1000.0) -> list[tuple[str, float, float]]:
    return [
        ((DAY + timedelta(minutes=15 * index)).astimezone(timezone.utc).isoformat(),
         grid_w, 50.0)
        for index in range(SLOTS)
    ]


@contextmanager
def _installation():
    """Archiv des Exports plus Leitstand-Kopie, fuer Fremde nur lesbar."""
    with tempfile.TemporaryDirectory() as directory:
        os.chmod(directory, 0o755)
        root = Path(directory)
        server = root / "server.py"
        shutil.copyfile(SERVER_SOURCE, server)
        os.chmod(server, 0o644)
        archive = root / "comparison" / "forecast_history.sqlite"
        archive.parent.mkdir(mode=0o755)
        previous = os.umask(0o022)   # UMask= der Export-Units
        try:
            EXPORT.archive_leitstand_inputs(archive, _actuals(), {}, now=NOW)
        finally:
            os.umask(previous)
        yield server, archive


def _start_reader(server: Path, archive: Path, patience: str = "-", rounds: int = 1):
    reader = subprocess.Popen(
        [PYTHON, "-I", "-c", READER, str(server), str(archive), patience, str(rounds)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **FOREIGN,
    )
    ready = reader.stdout.readline().strip()
    if ready != "bereit":
        reader.kill()
        raise AssertionError(reader.communicate()[1])
    return reader


def _finish(reader) -> dict:
    # Nicht communicate(): das liest am Dateideskriptor und damit am Puffer von
    # reader.stdout vorbei. Was _start_reader beim Lesen von "bereit" schon
    # mit eingelesen hat (ein schneller Leser ist dann laengst fertig), ginge
    # verloren.
    watchdog = threading.Timer(120, reader.kill)
    watchdog.start()
    try:
        out = reader.stdout.read()
        err = reader.stderr.read()
        reader.wait()
    finally:
        watchdog.cancel()
    if reader.returncode != 0:
        raise AssertionError(err)
    return json.loads(out)


def _read(server: Path, archive: Path, patience: str = "-") -> dict:
    return _finish(_start_reader(server, archive, patience))


@contextmanager
def _holding(archive: Path, mode: str):
    holder = subprocess.Popen(
        [PYTHON, "-I", "-c", HOLDER, str(archive), mode],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        if holder.stdout.readline().strip() != "gehalten":
            raise AssertionError(holder.communicate()[1])
        yield holder
    finally:
        if holder.poll() is None:
            holder.communicate("\n", timeout=60)


class JournalModeTest(unittest.TestCase):
    """Der Export legt das Archiv mit Rollback-Journal an, nicht im WAL-Modus."""

    def _mode(self, archive: Path) -> tuple[str, bytes, list[str]]:
        connection = sqlite3.connect(archive)
        try:
            mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        finally:
            connection.close()
        # Bytes 18/19 des Dateikopfs: 1 = Rollback-Journal, 2 = WAL. So laesst
        # sich der Modus des echten Archivs pruefen, ohne es zu oeffnen.
        header = archive.read_bytes()[18:20]
        return mode, header, sorted(path.name for path in archive.parent.iterdir())

    def test_archiv_der_istwerte_entsteht_mit_rollback_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "forecast_history.sqlite"
            EXPORT.archive_leitstand_inputs(archive, _actuals(), {}, now=NOW)
            state = self._mode(archive)

        self.assertEqual(state, ("delete", b"\x01\x01", ["forecast_history.sqlite"]))

    def test_archiv_der_eos_fahrplaene_entsteht_mit_rollback_journal(self):
        hour = "2026-08-05T00:00:00+02:00"
        solution = {
            "generated_at": "2026-08-05T00:01:00+02:00",
            "prediction": {"data": {hour: {
                "pvforecast_ac_energy_wh": 0.0, "loadforecast_energy_wh": 500.0,
                "elec_price_amt_kwh": 0.0003,
            }}},
            "solution": {"data": {hour: {
                "grid_consumption_energy_wh": 500.0, "grid_feedin_energy_wh": 0.0,
                "battery1_soc_factor": 0.5,
            }}},
        }
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "forecast_history.sqlite"
            inserted = EXPORT.archive_solution_forecast(archive, "eos_import", solution)
            state = self._mode(archive)

        self.assertEqual(inserted, 1)
        self.assertEqual(state, ("delete", b"\x01\x01", ["forecast_history.sqlite"]))

    def test_export_schaltet_nirgends_auf_wal(self):
        # journal_mode=WAL steht dauerhaft im Dateikopf: ein einziger Lauf
        # damit, und der Leitstand kaeme nicht mehr ans Archiv.
        source = SCRIPT.read_text(encoding="utf-8").lower()

        self.assertNotIn("journal_mode", source)

    def test_im_wal_modus_kaeme_der_fremde_leser_nicht_ans_archiv(self):
        # Die Gegenprobe - sie begruendet, warum der Modus festgehalten ist.
        if not FOREIGN:
            self.skipTest("braucht einen Leser ohne Schreibrecht (nur als root)")
        with _installation() as (server, archive):
            connection = sqlite3.connect(archive)
            connection.execute("PRAGMA journal_mode=WAL")
            connection.close()
            wal = _read(server, archive)
            connection = sqlite3.connect(archive)
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.close()
            rollback = _read(server, archive)

        self.assertEqual(wal["slots"], [0])
        self.assertIn("readonly database", " ".join(wal["problems"]))
        self.assertEqual((rollback["slots"], rollback["problems"]), ([SLOTS], []))


class ForeignReaderTest(unittest.TestCase):
    def test_leser_hat_kein_schreibrecht_und_liest_trotzdem(self):
        probe = (
            "import os, sys\n"
            "print(os.access(sys.argv[1], os.W_OK), os.access(os.path.dirname(sys.argv[1]), os.W_OK))\n"
        )
        with _installation() as (server, archive):
            rights = subprocess.run(
                [PYTHON, "-I", "-c", probe, str(archive)],
                capture_output=True, text=True, timeout=60, **FOREIGN,
            ).stdout.split()
            result = _read(server, archive)

        if FOREIGN:
            self.assertEqual(rights, ["False", "False"])
        self.assertEqual((result["slots"], result["problems"]), ([SLOTS], []))

    def test_offene_schreibtransaktion_stoert_den_leser_nicht(self):
        # Der Export sammelt seine Zeilen in einer Transaktion (RESERVED):
        # die Journaldatei liegt schon neben dem Archiv, der Leser sieht bis
        # zum Commit den alten Stand.
        with _installation() as (server, archive):
            with _holding(archive, "IMMEDIATE"):
                journal = Path(f"{archive}-journal")
                journal_mode = stat.S_IMODE(journal.stat().st_mode) if journal.exists() else None
                during = _read(server, archive)
            after = _read(server, archive)

        self.assertEqual(journal_mode, 0o644)   # SQLite gibt ihr die Rechte des Archivs
        self.assertEqual((during["slots"], during["problems"]), ([SLOTS], []))
        self.assertEqual((after["slots"], after["problems"]), ([SLOTS], []))
        self.assertLess(during["seconds"], 2.0)

    def test_leser_wartet_einen_commit_ab(self):
        # Faellt der Abruf genau in den Commit (EXCLUSIVE), wartet der Leser,
        # statt sofort "database is locked" zu melden.
        with _installation() as (server, archive):
            with _holding(archive, "EXCLUSIVE") as holder:
                reader = _start_reader(server, archive)
                with self.assertRaises(subprocess.TimeoutExpired):
                    reader.wait(timeout=0.6)    # er steht an der Sperre
                holder.communicate("\n", timeout=60)
                result = _finish(reader)

        self.assertEqual((result["slots"], result["problems"]), ([SLOTS], []))
        self.assertGreaterEqual(result["seconds"], 0.4)

    def test_zu_lange_sperre_gilt_nur_fuer_diesen_abruf(self):
        # Haelt ein Schreiber laenger als die Geduld des Lesers, endet DIESER
        # Abruf mit einer Meldung in der Fehlerliste - ohne Ausnahme und ohne
        # dass etwas haengen bleibt: der naechste Abruf liest wieder.
        with _installation() as (server, archive):
            with _holding(archive, "EXCLUSIVE"):
                blocked = _read(server, archive, patience="0.2")
            after = _read(server, archive, patience="0.2")

        self.assertEqual(blocked["slots"], [0])
        self.assertEqual(
            blocked["problems"],
            ["MicroEMS-Istwerte nicht lesbar (OperationalError: database is locked)"],
        )
        # 11 Zugriffe (einmal direkt, dann je Tag des Guetefensters) zu je
        # 0,2 s. Greift die Einstellung nicht, sind es 11 x 5 s.
        self.assertLess(blocked["seconds"], 15.0)
        self.assertEqual((after["slots"], after["problems"]), ([SLOTS], []))

    def test_leser_neben_laufendem_export_sieht_nie_einen_fehler(self):
        # Zwei echte Prozesse: der Export schreibt ununterbrochen (so oft
        # faellt im Betrieb kein Abruf in einen Commit), der Leitstand liest
        # ununterbrochen als fremder Benutzer.
        writer_code = (
            "import importlib.util, sys\n"
            "from datetime import datetime, timedelta, timezone\n"
            "from pathlib import Path\n"
            "spec = importlib.util.spec_from_file_location('e3dc_to_eos', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "start = datetime(2026, 8, 4, 22, 0, tzinfo=timezone.utc)\n"
            "now = datetime(2026, 8, 6, 10, 0, tzinfo=timezone.utc)\n"
            "stamps = [(start + timedelta(minutes=15 * i)).isoformat() for i in range(96)]\n"
            "runs = 0\n"
            "print('schreibt', flush=True)\n"
            "import select\n"
            "while not select.select([sys.stdin], [], [], 0)[0]:\n"
            "    module.archive_leitstand_inputs(\n"
            "        Path(sys.argv[2]), [(s, float(runs), 50.0) for s in stamps], {}, now=now)\n"
            "    runs += 1\n"
            "print(runs)\n"
        )
        with _installation() as (server, archive):
            writer = subprocess.Popen(
                [PYTHON, "-I", "-c", writer_code, str(SCRIPT), str(archive)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True,
            )
            try:
                self.assertEqual(writer.stdout.readline().strip(), "schreibt")
                result = _finish(_start_reader(server, archive, rounds=40))
            finally:
                out, err = writer.communicate("\n", timeout=120)

        self.assertEqual(writer.returncode, 0, err)
        self.assertGreater(int(out.strip()), 5)   # es wurde wirklich nebenher geschrieben
        self.assertEqual((result["slots"], result["problems"]), ([SLOTS], []))

    def test_abgebrochener_schreiber_sperrt_nur_bis_zum_naechsten_export(self):
        # Wird ein Export mitten im Schreiben hart beendet (SIGKILL, Strom
        # weg), bleibt sein Journal liegen. Zurueckrollen darf es nur, wer
        # schreiben darf: der Leitstand meldet "nicht lesbar", der naechste
        # Exportlauf raeumt beim Oeffnen auf.
        crash = (
            "import os, sqlite3, sys\n"
            "connection = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
            "connection.execute('PRAGMA cache_size=1')   # Seiten sofort in die Datei\n"
            "connection.execute('BEGIN')\n"
            "connection.execute(\n"
            "    \"INSERT INTO micro_actuals SELECT hex(randomblob(600)), 1.0, 2.0 FROM (\"\n"
            "    \"WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<3000) \"\n"
            "    \"SELECT i FROM n)\")\n"
            "os._exit(9)\n"
        )
        with _installation() as (server, archive):
            subprocess.run([PYTHON, "-I", "-c", crash, str(archive)], timeout=120)
            journal_left = Path(f"{archive}-journal").exists()
            broken = _read(server, archive)
            EXPORT.archive_leitstand_inputs(archive, _actuals(), {}, now=NOW)
            healed = _read(server, archive)

        self.assertTrue(journal_left)
        self.assertEqual(broken["slots"], [0])
        self.assertIn("nicht lesbar", " ".join(broken["problems"]))
        self.assertEqual((healed["slots"], healed["problems"]), ([SLOTS], []))


class ReaderHelperTest(unittest.TestCase):
    """Die Hilfsfunktionen dieses Tests selbst."""

    def test_ergebnis_eines_schon_fertigen_lesers_geht_nicht_verloren(self):
        # Bei einem unlesbaren Archiv ist der Leser in Millisekunden fertig.
        # Dann liegen "bereit" und das Ergebnis schon gemeinsam in der Pipe,
        # wenn _start_reader die erste Zeile liest - beide landen im Puffer
        # von reader.stdout. _finish muss das Ergebnis von dort holen.
        child = subprocess.Popen(
            [PYTHON, "-I", "-c", "print('bereit'); print('{\"slots\": [1]}')"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        child.wait(timeout=60)
        self.assertEqual(child.stdout.readline().strip(), "bereit")

        self.assertEqual(_finish(child), {"slots": [1]})


class UmaskTest(unittest.TestCase):
    """UMask=0022 der Export-Units: was dabei entsteht, und was nicht davon abhaengt."""

    CODE = (
        "import importlib.util, os, stat, sys\n"
        "from pathlib import Path\n"
        "os.umask(int(sys.argv[3], 8))\n"
        "spec = importlib.util.spec_from_file_location('e3dc_to_eos', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "root = Path(sys.argv[2])\n"
        "archive, lock = root / 'forecast_history.sqlite', root / 'optimization.lock'\n"
        "module.archive_leitstand_inputs(archive, [('2026-08-05T00:00:00+00:00', 1.0, 2.0)], {})\n"
        "with module.optimization_lock(lock, timeout=1):\n"
        "    print(oct(stat.S_IMODE(archive.stat().st_mode)),\n"
        "          oct(stat.S_IMODE(lock.stat().st_mode)), flush=True)\n"
        "    sys.stdin.readline()\n"
    )

    def _export(self, directory: str, umask: str):
        return subprocess.Popen(
            [PYTHON, "-I", "-c", self.CODE, str(SCRIPT), directory, umask],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

    def test_mit_0022_entsteht_das_archiv_fuer_den_leitstand_lesbar(self):
        with tempfile.TemporaryDirectory() as directory:
            export = self._export(directory, "0022")
            modes = export.stdout.readline().split()
            _, err = export.communicate("\n", timeout=60)

        self.assertEqual(export.returncode, 0, err)
        self.assertEqual(modes[0], "0o644")

    def test_mit_strengerer_maske_entstuende_es_nur_fuer_den_export(self):
        with tempfile.TemporaryDirectory() as directory:
            export = self._export(directory, "0077")
            modes = export.stdout.readline().split()
            _, err = export.communicate("\n", timeout=60)

        self.assertEqual(export.returncode, 0, err)
        self.assertEqual(modes[0], "0o600")

    def test_sperrdatei_sperrt_unter_jeder_maske(self):
        # Der Leitstand fasst die Sperrdatei nie an; fuer die beiden
        # Export-Units (derselbe Benutzer) genuegt lesender Zugriff. Die Maske
        # aendert nur ihre Rechte, nicht ob sie sperrt.
        for umask in ("0022", "0077"):
            with self.subTest(umask=umask), tempfile.TemporaryDirectory() as directory:
                lock = Path(directory) / "optimization.lock"
                export = self._export(directory, umask)
                try:
                    self.assertEqual(len(export.stdout.readline().split()), 2)
                    with self.assertRaises(TimeoutError):
                        with EXPORT.optimization_lock(lock, timeout=0.2, poll_interval=0.05):
                            pass
                finally:
                    _, err = export.communicate("\n", timeout=60)
                self.assertEqual(export.returncode, 0, err)
                with EXPORT.optimization_lock(lock, timeout=1, poll_interval=0.05) as left:
                    self.assertIsNotNone(left)


if __name__ == "__main__":
    unittest.main()
