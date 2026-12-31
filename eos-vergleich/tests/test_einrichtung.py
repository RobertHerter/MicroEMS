"""Einrichtung des Vergleichs: Installer, Units und die einmaligen Konfigurationsskripte.

Jeder Test stellt einen Fund der Pruefung vom 09.12.2026 nach. install.sh
laeuft dabei nur gegen ein temporaeres Verzeichnis (EOS_DIR), nie gegen
/opt/eos; die Historie ist eine temporaere Datei.
"""
import importlib.util
import os
import pwd
import sqlite3
import stat
import subprocess
import sys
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

    def test_vorgaben_des_installers_sind_die_benutzer_der_units(self):
        # Sonst gehoeren die Daten nach dem Einspielen einem anderen Benutzer
        # als dem, unter dem der Dienst dann laeuft.
        install = (ROOT / "install.sh").read_text(encoding="utf-8")

        self.assertIn(
            f"DASHBOARD_USER=${{DASHBOARD_USER:-{_service(DASHBOARD_UNIT)['User'][0]}}}",
            install,
        )
        for name in EXPORT_UNITS:
            self.assertIn(
                f"SERVICE_USER=${{SERVICE_USER:-{_service(name)['User'][0]}}}", install
            )


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@unittest.skipUnless(
    (ROOT / "install.sh").exists(), "nur in der versionierten Quelle vorhanden"
)
class InstallRunTest(unittest.TestCase):
    """install.sh gegen ein temporaeres EOS_DIR."""

    ME = pwd.getpwuid(os.geteuid()).pw_name

    def _install(self, eos_dir: Path, user: str | None = None,
                 dashboard: str | None = None):
        environment = {**os.environ, "EOS_DIR": str(eos_dir),
                       "SERVICE_USER": user or self.ME,
                       "DASHBOARD_USER": dashboard or self.ME}
        return subprocess.run(
            ["sh", str(ROOT / "install.sh")], env=environment,
            capture_output=True, text=True, timeout=60,
        )

    def _old_layout(self, eos_dir: Path) -> None:
        """Zustand vor der Umstellung: alles nur fuer den Eigentuemer lesbar."""
        for name in ("scripts", "comparison", "comparison/snapshots"):
            (eos_dir / name).mkdir(mode=0o700)
        for name in ("scripts/e3dc_to_eos.py", "comparison/server.py",
                     "comparison/snapshots/eos_import.json",
                     "comparison/forecast_history.sqlite",
                     "comparison/forecast_history.sqlite-journal",
                     "comparison/optimization.lock"):
            (eos_dir / name).write_text("alt", encoding="utf-8")
            os.chmod(eos_dir / name, 0o600)

    def test_code_ist_danach_fuer_den_dienstbenutzer_lesbar(self):
        # /opt/eos/scripts und /opt/eos/comparison waren root 700/600: der
        # Benutzer ems konnte weder das Exportskript noch den Leitstand lesen.
        with tempfile.TemporaryDirectory() as directory:
            eos_dir = Path(directory)
            self._old_layout(eos_dir)
            result = self._install(eos_dir)
            modes = {
                name: _mode(eos_dir / name) for name in (
                    "scripts", "comparison", "comparison/static",
                    "scripts/e3dc_to_eos.py", "comparison/server.py",
                    "comparison/static/app.js", "eos-e3dc-export.service",
                )
            }
            script = (eos_dir / "scripts" / "e3dc_to_eos.py").read_text(encoding="utf-8")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(modes, {
            "scripts": 0o755, "comparison": 0o755, "comparison/static": 0o755,
            "scripts/e3dc_to_eos.py": 0o644, "comparison/server.py": 0o644,
            "comparison/static/app.js": 0o644, "eos-e3dc-export.service": 0o644,
        })
        self.assertIn("archive_leitstand_inputs", script)

    def test_daten_bleiben_unveraendert(self):
        with tempfile.TemporaryDirectory() as directory:
            eos_dir = Path(directory)
            self._old_layout(eos_dir)
            result = self._install(eos_dir)
            data = {
                name: (eos_dir / "comparison" / name).read_text(encoding="utf-8")
                for name in ("forecast_history.sqlite", "snapshots/eos_import.json")
            }

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(data.values()), {"alt"})

    def test_unbekannter_dienstbenutzer_bricht_vor_dem_kopieren_ab(self):
        with tempfile.TemporaryDirectory() as directory:
            eos_dir = Path(directory)
            result = self._install(eos_dir, user="gibt-es-nicht-9f3a")
            copied = list(eos_dir.iterdir())

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("gibt-es-nicht-9f3a", result.stderr)
        self.assertEqual(copied, [])

    @unittest.skipIf(os.geteuid() == 0, "root darf den Eigentuemer immer setzen")
    def test_fremder_dienstbenutzer_ohne_root_bricht_vor_dem_kopieren_ab(self):
        # Sonst scheiterte erst das chown - nach dem Kopieren, mit halb
        # gesetzten Rechten.
        with tempfile.TemporaryDirectory() as directory:
            eos_dir = Path(directory)
            result = self._install(eos_dir, user="root")
            copied = list(eos_dir.iterdir())

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("root", result.stderr)
        self.assertEqual(copied, [])

    def test_fehlender_leitstand_benutzer_bricht_mit_dem_passenden_befehl_ab(self):
        # Das Skript legt keinen Benutzer an; es sagt, wie man ihn anlegt -
        # und zwar bevor irgendetwas kopiert oder umgehaengt ist.
        with tempfile.TemporaryDirectory() as directory:
            eos_dir = Path(directory)
            result = self._install(eos_dir, dashboard="gibt-es-nicht-7c1e")
            copied = list(eos_dir.iterdir())

        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            "useradd --system --no-create-home --shell /usr/sbin/nologin "
            "gibt-es-nicht-7c1e", result.stderr,
        )
        self.assertEqual(copied, [])

    def test_archiv_und_journal_sind_danach_fuer_andere_lesbar(self):
        # Der Leitstand liest das Archiv als fremder Benutzer. SQLite prueft
        # beim Oeffnen auch eine vorhandene Journaldatei - ist sie nicht
        # lesbar, scheitert schon das Lesen.
        with tempfile.TemporaryDirectory() as directory:
            eos_dir = Path(directory)
            self._old_layout(eos_dir)
            result = self._install(eos_dir)
            modes = {
                name: _mode(eos_dir / "comparison" / name) & 0o444
                for name in ("forecast_history.sqlite", "forecast_history.sqlite-journal")
            }
            lock = _mode(eos_dir / "comparison" / "optimization.lock")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(modes.values()), {0o444})
        self.assertEqual(lock, 0o600)   # die Sperrdatei bleibt, wie sie war

    @unittest.skipUnless(os.geteuid() == 0, "Eigentuemerwechsel geht nur als root")
    def test_als_root_bekommt_jeder_dienst_nur_was_er_braucht(self):
        export_user = pwd.getpwnam("nobody")
        try:
            dashboard_user = pwd.getpwnam("daemon")
        except KeyError:
            self.skipTest("zweiter unprivilegierter Benutzer (daemon) fehlt")

        def probe(user, code: str, *arguments: str):
            return subprocess.run(
                [os.path.realpath(sys.executable), "-I", "-c", code, *arguments],
                capture_output=True, text=True, timeout=60,
                user=user.pw_uid, group=user.pw_gid, extra_groups=[],
            )

        with tempfile.TemporaryDirectory() as directory:
            os.chmod(directory, 0o755)
            eos_dir = Path(directory)
            self._old_layout(eos_dir)
            # Ein Skript, das (etwa nach einem chown -R) dem Dienstbenutzer
            # gehoert, koennte dieser umschreiben.
            for name in ("scripts", "scripts/e3dc_to_eos.py"):
                os.chown(eos_dir / name, export_user.pw_uid, export_user.pw_gid)
            result = self._install(eos_dir, user="nobody", dashboard="daemon")
            owners = {
                name: (eos_dir / name).stat().st_uid for name in (
                    "comparison", "comparison/forecast_history.sqlite",
                    "comparison/forecast_history.sqlite-journal",
                    "comparison/optimization.lock",
                    "comparison/snapshots", "comparison/snapshots/eos_import.json",
                    "scripts", "scripts/e3dc_to_eos.py", "comparison/server.py",
                    "comparison/static", "comparison/static/app.js",
                )
            }
            for name in ("forecast_history.sqlite", "forecast_history.sqlite-journal"):
                (eos_dir / "comparison" / name).unlink()   # Platzhalter, kein SQLite
            # Export: das eingespielte Skript laden, ins Archiv schreiben,
            # sperren - aber das Skript nicht aendern.
            export = probe(export_user, (
                "import importlib.util, os, sys\n"
                "from pathlib import Path\n"
                "os.umask(0o022)   # UMask= der Export-Units\n"
                "root = Path(sys.argv[1])\n"
                "script = root / 'scripts' / 'e3dc_to_eos.py'\n"
                "spec = importlib.util.spec_from_file_location('e3dc_to_eos', script)\n"
                "module = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(module)\n"
                "module.archive_leitstand_inputs(\n"
                "    root / 'comparison' / 'forecast_history.sqlite',\n"
                "    [('2026-12-09T08:00:00+00:00', 1.0, 2.0)], {})\n"
                "with module.optimization_lock(root / 'comparison' / 'optimization.lock', timeout=1):\n"
                "    pass\n"
                "try:\n"
                "    open(script, 'a').close()\n"
                "except PermissionError:\n"
                "    print('skript geschuetzt')\n"
            ), str(eos_dir))
            # Leitstand: Archiv lesen, Snapshots schreiben - sonst nichts.
            dashboard = probe(dashboard_user, (
                "import sqlite3, sys\n"
                "from pathlib import Path\n"
                "comparison = Path(sys.argv[1]) / 'comparison'\n"
                "archive = comparison / 'forecast_history.sqlite'\n"
                "connection = sqlite3.connect(f'file:{archive}?mode=ro', uri=True)\n"
                "print(connection.execute('SELECT COUNT(*) FROM micro_actuals').fetchone()[0])\n"
                "connection.close()\n"
                "(comparison / 'snapshots' / 'eos_import.json').write_text('neu')\n"
                "for target in (comparison / 'fremd.txt', archive, comparison / 'server.py'):\n"
                "    try:\n"
                "        open(target, 'a').close()\n"
                "        print('schreibbar', target.name)\n"
                "    except PermissionError:\n"
                "        pass\n"
            ), str(eos_dir))

        self.assertEqual(result.returncode, 0, result.stderr)
        export_uid, dashboard_uid = export_user.pw_uid, dashboard_user.pw_uid
        self.assertEqual(owners, {
            "comparison": export_uid,
            "comparison/forecast_history.sqlite": export_uid,
            "comparison/forecast_history.sqlite-journal": export_uid,
            "comparison/optimization.lock": export_uid,
            "comparison/snapshots": dashboard_uid,
            "comparison/snapshots/eos_import.json": dashboard_uid,
            "scripts": 0, "scripts/e3dc_to_eos.py": 0, "comparison/server.py": 0,
            "comparison/static": 0, "comparison/static/app.js": 0,
        })
        self.assertEqual((export.returncode, export.stdout.strip()),
                         (0, "skript geschuetzt"), export.stderr)
        self.assertEqual((dashboard.returncode, dashboard.stdout.strip()),
                         (0, "1"), dashboard.stderr)

    def test_installer_fasst_systemd_nicht_an(self):
        # Units kopieren, daemon-reload und Neustarts bleiben Handarbeit zur
        # richtigen Zeit (nie mitten in einem Exportlauf).
        commands = [
            line for line in
            (ROOT / "install.sh").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "echo"))
        ]

        for forbidden in ("systemctl", "/etc/systemd", "docker"):
            self.assertFalse([line for line in commands if forbidden in line])


def _service(name: str) -> dict[str, list[str]]:
    """[Service]-Abschnitt einer Unit: Schluessel -> alle Werte, Listen zerlegt."""
    settings: dict[str, list[str]] = {}
    section = ""
    for raw in (ROOT / "systemd" / name).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("["):
            section = line
        elif section == "[Service]" and "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            settings.setdefault(key, []).extend(
                [value] if key in ("ExecStart", "Environment") else value.split()
            )
    return settings


EXPORT_UNITS = ("eos-e3dc-export.service", "eos-native-e3dc-export.service")
DASHBOARD_UNIT = "ems-comparison-dashboard.service"


@unittest.skipUnless(
    (ROOT / "systemd").is_dir(), "nur in der versionierten Quelle vorhanden"
)
class UnitHardeningTest(unittest.TestCase):
    def test_kein_dienst_laeuft_mehr_als_root(self):
        # Die Export-Units starteten alle 15 Minuten als root einen
        # Interpreter aus /opt/ems/.venv - das gehoert dem Benutzer ems. Wer
        # dort Code unterbringt, war damit binnen einer Viertelstunde root.
        users = {DASHBOARD_UNIT: "eos-leitstand", **dict.fromkeys(EXPORT_UNITS, "ems")}
        for name, user in users.items():
            service = _service(name)
            with self.subTest(unit=name):
                self.assertEqual(service.get("User"), [user])
                self.assertEqual(service.get("Group"), [user])
                self.assertEqual(service.get("NoNewPrivileges"), ["yes"])
                self.assertEqual(service.get("ProtectSystem"), ["strict"])
                self.assertEqual(service.get("ProtectHome"), ["yes"])
                self.assertEqual(service.get("PrivateTmp"), ["yes"])

    def test_export_beschreibt_nur_historienverzeichnis_und_vergleichsarchiv(self):
        export = _load("e3dc_to_eos_units", ROOT / "scripts" / "e3dc_to_eos.py")
        for name in EXPORT_UNITS:
            writable = _service(name).get("ReadWritePaths", [])
            with self.subTest(unit=name):
                # /opt/ems: SQLite muss fuer die WAL-Historie die -shm-Datei
                # neben der Datenbank anlegen duerfen, auch zum blossen Lesen.
                self.assertEqual(sorted(writable), ["/opt/ems", "/opt/eos/comparison"])
                self.assertIn(str(export.DEFAULT_DB.parent), writable)
                self.assertIn(str(export.DEFAULT_FORECAST_ARCHIVE.parent), writable)
                # Beide Units sperren dieselbe Datei, und sie liegt dort, wo
                # der Dienstbenutzer sie anlegen darf.
                self.assertIn(str(export.OPTIMIZATION_LOCK.parent), writable)

    def test_beide_export_units_starten_dasselbe_skript(self):
        for name in EXPORT_UNITS:
            (command,) = _service(name)["ExecStart"]
            with self.subTest(unit=name):
                self.assertTrue(command.startswith(
                    "/opt/ems/.venv/bin/python /opt/eos/scripts/e3dc_to_eos.py "
                ))
                self.assertIn("--archive-system", command)

    def test_leitstand_laeuft_nicht_als_benutzer_des_ems(self):
        # config.yaml gehoert ems (600). InaccessiblePaths allein haelt nur bis
        # zum naechsten Speichern der Konfiguration: MicroEMS ersetzt die
        # Datei, und die neue ist im laufenden Dienst wieder sichtbar. Vor
        # einem fremden Benutzer schuetzen die Dateirechte - dauerhaft.
        dashboard = _service(DASHBOARD_UNIT)["User"]

        for name in EXPORT_UNITS:
            self.assertNotEqual(_service(name)["User"], dashboard)
        self.assertNotIn(dashboard, (["ems"], ["root"]))

    def test_export_legt_dateien_fuer_den_leitstand_lesbar_an(self):
        # Der Leitstand liest das Archiv als fremder Benutzer; mit einer
        # strengeren Maske entstuende es als 600.
        for name in EXPORT_UNITS:
            with self.subTest(unit=name):
                self.assertEqual(_service(name).get("UMask"), ["0022"])

    def test_leitstand_schreibt_nur_snapshots_und_sieht_die_ems_konfiguration_nicht(self):
        service = _service(DASHBOARD_UNIT)

        self.assertEqual(
            service.get("ReadWritePaths"), ["/opt/eos/comparison/snapshots"]
        )
        # Mit "-": die Overrides-Datei gibt es nicht auf jeder Anlage, und ein
        # fehlender Pfad liesse die Unit sonst mit 226/NAMESPACE scheitern.
        self.assertEqual(sorted(service.get("InaccessiblePaths", [])), [
            "-/opt/ems/config.yaml", "-/opt/ems/config_overrides.yaml",
        ])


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

    def test_tarif_nimmt_erst_ab_dem_stichtag_die_neuen_werte(self):
        tariff = {"markup_ct_kwh": 2.05, "vat_percent": 19.0, "periods": [
            {"valid_from": "2027-01-01", "markup_ct_kwh": 2.09}]}
        heute = datetime(2026, 12, 31).date()
        self.assertEqual(self.module.tariff_today(tariff, heute)["markup_ct_kwh"], 2.05)
        neu = self.module.tariff_today(tariff, heute + timedelta(days=1))
        self.assertEqual((neu["markup_ct_kwh"], neu["vat_percent"]), (2.09, 19.0))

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
