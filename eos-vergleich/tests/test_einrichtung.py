"""Einrichtung des Vergleichs: Installer, Units und die einmaligen Konfigurationsskripte.

Jeder Test stellt einen Fund der Pruefung vom 09.12.2026 nach. install.sh wird
dabei nur GELESEN, nie ausgefuehrt; die Historie ist eine temporaere Datei.
"""
import importlib.util
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(
    (ROOT / "install.sh").exists(), "nur in der versionierten Quelle vorhanden"
)
class InstallLayoutTest(unittest.TestCase):
    def test_installer_legt_jedes_schreibbare_verzeichnis_der_unit_an(self):
        # systemd bricht mit 226/NAMESPACE ab, wenn ein ReadWritePaths-Ziel
        # fehlt - noch bevor server.py sein Verzeichnis selbst anlegen kann.
        # Auf einer frischen Installation startete der Leitstand deshalb nie.
        unit = (ROOT / "systemd" / "ems-comparison-dashboard.service").read_text(
            encoding="utf-8"
        )
        install = (ROOT / "install.sh").read_text(encoding="utf-8")
        created = " ".join(
            line for line in install.replace("\\\n", " ").splitlines()
            if line.lstrip().startswith("mkdir -p")
        )
        writable = [
            path
            for line in unit.splitlines() if line.startswith("ReadWritePaths=")
            for path in line.split("=", 1)[1].split()
        ]

        self.assertTrue(writable)
        for path in writable:
            self.assertTrue(path.startswith("/opt/eos/"), path)
            self.assertIn(f'"$EOS_DIR/{path.removeprefix("/opt/eos/")}"', created)


class QualityWindowTest(unittest.TestCase):
    def test_fenster_reicht_nicht_weiter_zurueck_als_die_microems_fahrplaene(self):
        # MicroEMS bewahrt die letzten 1000 Laeufe auf (write_debug_snapshot,
        # rund 10 Tage bei 96 Laeufen je Tag). Aeltere Tage koennen nie einen
        # MicroEMS-Mitternachtsfahrplan haben; die Anzeige nannte trotzdem
        # "14 Tage Fenster".
        server = _load("leitstand_server_fenster", ROOT / "comparison" / "server.py")

        self.assertLessEqual(server.QUALITY_LOOKBACK_DAYS * 96, 1000)


class AnnualLoadTest(unittest.TestCase):
    def setUp(self):
        try:
            self.module = _load(
                "configure_native_eos", ROOT / "scripts" / "configure_native_eos.py"
            )
        except ImportError as exc:  # pandas/yaml gibt es nur in der EMS-Umgebung
            self.skipTest(f"Abhaengigkeit fehlt: {exc}")

    def _annual(self, days: int) -> float:
        end = datetime(2026, 12, 1, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "history.sqlite"
            connection = sqlite3.connect(database)
            connection.execute(
                "CREATE TABLE house_load (ts TEXT PRIMARY KEY, w REAL NOT NULL)"
            )
            connection.executemany(
                "INSERT INTO house_load VALUES(?,?)",
                [((end - timedelta(minutes=15 * index)).isoformat(), 1000.0)
                 for index in range(days * 96)],
            )
            connection.commit()
            connection.close()
            with mock.patch.object(self.module, "MICROEMS_DB", database):
                return self.module.annual_house_energy_kwh()

    def test_kurze_historie_wird_auf_ein_jahr_hochgerechnet(self):
        # 30 Tage mit konstant 1 kW sind 720 kWh. Als "Jahresverbrauch"
        # uebergeben skalierte EOS sein Lastprofil auf ein Zwoelftel.
        self.assertEqual(self._annual(30), 8760.0)

    def test_volles_jahr_bleibt_die_gemessene_jahresenergie(self):
        self.assertEqual(self._annual(366), 8760.0)

    def test_leere_historie_ergibt_null(self):
        self.assertEqual(self._annual(0), 0.0)


if __name__ == "__main__":
    unittest.main()
