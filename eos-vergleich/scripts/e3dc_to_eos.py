#!/usr/bin/env python3
"""Export MicroEMS' read-only E3DC history into EOS measurements."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import zlib
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator
from zoneinfo import ZoneInfo


DEFAULT_DB = Path("/opt/ems/e3dc_history.sqlite")
DEFAULT_URL = "http://127.0.0.1:8513"
DEFAULT_FORECAST_ARCHIVE = Path("/opt/eos/comparison/forecast_history.sqlite")
# Neben dem Archiv statt in /run/lock: die Units laufen ohne root unter
# ProtectSystem=strict und duerfen nur dieses Verzeichnis beschreiben. Der
# feste Pfad haengt bewusst nicht an --archive-db - beide Instanzen muessen
# dieselbe Datei sperren.
OPTIMIZATION_LOCK = Path("/opt/eos/comparison/optimization.lock")
# Der Leitstand bewertet die letzten QUALITY_LOOKBACK_DAYS (10) Tage und kann
# die Historie nicht selbst oeffnen (WAL + ProtectSystem=strict). Jeder Lauf
# legt deshalb dieses Fenster mit Reserve im Vergleichsarchiv ab.
LEITSTAND_ACTUALS_DAYS = 14
DEFAULT_TIMEZONE = "Europe/Berlin"


def request_json(
    url: str, method: str, path: str, payload: Any = None, timeout: float = 30
) -> dict:
    data = None if method == "GET" else (
        b"" if payload is None else json.dumps(payload).encode()
    )
    request = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    return json.loads(body) if body else {}


def solution_generated_at(
    url: str, request_fn: Callable[[str, str, Any], dict]
) -> str | None:
    try:
        solution = request_fn("GET", "/v1/energy-management/optimization/solution", None)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    return solution.get("generated_at")


def _utc_iso(raw: str) -> str:
    return datetime.fromisoformat(raw.replace("Z", "+00:00")).astimezone(
        timezone.utc
    ).isoformat()


def archive_solution_forecast(
    database: Path,
    system_id: str,
    solution: dict,
    retention_days: int = 120,
) -> int:
    """Persist compact immutable EOS inputs and dispatch plan for later scoring."""
    issue_raw = solution.get("generated_at")
    prediction_rows = solution.get("prediction", {}).get("data", {})
    solution_rows = solution.get("solution", {}).get("data", {})
    if not issue_raw or not prediction_rows or not solution_rows:
        raise ValueError("EOS solution has no generated_at, prediction, or plan data")

    def numeric(value: Any, multiplier: float = 1.0) -> float | None:
        try:
            return float(value) * multiplier
        except (TypeError, ValueError):
            return None

    timestamps: list[str] = []
    pv_wh: list[float | None] = []
    load_wh: list[float | None] = []
    price_ct_kwh: list[float | None] = []
    grid_import_wh: list[float | None] = []
    grid_export_wh: list[float | None] = []
    grid_net_wh: list[float | None] = []
    soc_pct: list[float | None] = []
    for timestamp in sorted(prediction_rows, key=_utc_iso):
        row = prediction_rows[timestamp]
        plan = solution_rows.get(timestamp, {})
        timestamps.append(_utc_iso(timestamp))
        pv_wh.append(numeric(row.get("pvforecast_ac_energy_wh")))
        load_wh.append(numeric(row.get("loadforecast_energy_wh")))
        price_ct_kwh.append(numeric(row.get("elec_price_amt_kwh"), 100.0))
        imported = numeric(plan.get("grid_consumption_energy_wh"))
        exported = numeric(plan.get("grid_feedin_energy_wh"))
        grid_import_wh.append(imported)
        grid_export_wh.append(exported)
        grid_net_wh.append(
            None if imported is None or exported is None else imported - exported
        )
        soc_factor = next(
            (numeric(value) for key, value in plan.items()
             if key.endswith("_soc_factor") and "battery" in key),
            None,
        )
        soc_pct.append(None if soc_factor is None else round(soc_factor * 100.0, 6))

    payload = zlib.compress(json.dumps({
        "timestamps": timestamps,
        "pv_wh": pv_wh,
        "load_wh": load_wh,
        "price_ct_kwh": price_ct_kwh,
        "grid_import_wh": grid_import_wh,
        "grid_export_wh": grid_export_wh,
        "grid_net_wh": grid_net_wh,
        # EOS reports battery SoC at the beginning of each hour.
        "soc_pct": soc_pct,
    }, separators=(",", ":"), allow_nan=False).encode("utf-8"), level=6)
    issue = _utc_iso(str(issue_raw))
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database, timeout=30)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS forecast_snapshots ("
        "system_id TEXT NOT NULL, issue_ts TEXT NOT NULL, payload BLOB NOT NULL, "
        "PRIMARY KEY(system_id, issue_ts))"
    )
    cursor = connection.execute(
        "INSERT OR IGNORE INTO forecast_snapshots(system_id,issue_ts,payload) "
        "VALUES(?,?,?)",
        (system_id, issue, sqlite3.Binary(payload)),
    )
    cutoff = (datetime.now(timezone.utc) - timedelta(
        days=max(1, int(retention_days))
    )).isoformat()
    connection.execute("DELETE FROM forecast_snapshots WHERE issue_ts < ?", (cutoff,))
    connection.commit()
    inserted = int(cursor.rowcount > 0)
    connection.close()
    return inserted


def _parse_utc(raw: Any) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def read_micro_midnight_plans(
    connection: Any, days: Iterable[date], tz: ZoneInfo
) -> dict[str, tuple[str, bytes]]:
    """Return per local day the first MicroEMS plan issued 00:00-00:30.

    Dieselbe Auswahl wie im Leitstand (_first_local_midnight_row): der
    frueheste optimale Lauf der ersten halben Stunde, unabhaengig davon, mit
    welchem Zeitversatz ``generated`` abgelegt ist. Zuerst werden nur die
    Zeitstempel gelesen und die Nutzdaten danach allein fuer die gewaehlten
    Laeufe - debug_snapshot haelt 1000 Laeufe mit je rund 11 kB, und gesucht
    wird in aller Regel genau ein Tag. Abgelegt wird nur, was der Leitstand
    auswertet; ``house_soc_percent`` bleibt wie in MicroEMS der Stand am ENDE
    des Slots.
    """
    wanted = {day.isoformat(): day for day in days}
    if not wanted:
        return {}
    try:
        runs = connection.execute(
            "SELECT rowid, generated FROM debug_snapshot WHERE status='Optimal'"
        ).fetchall()
    except sqlite3.OperationalError as exc:
        # Aeltere Historie ohne die Tabelle: dann gibt es schlicht keine
        # MicroEMS-Fahrplaene - kein Grund, den Messwertexport abzubrechen.
        print(f"No MicroEMS midnight plans available: {exc}")
        return {}
    first: dict[str, tuple[datetime, int, str]] = {}
    for rowid, generated in runs:
        issued = _parse_utc(generated)
        if issued is None:
            continue
        local = issued.astimezone(tz)
        key = local.date().isoformat()
        if key not in wanted or (local.hour, local.minute) >= (0, 30):
            continue
        if key not in first or issued < first[key][0]:
            first[key] = (issued, rowid, generated)
    plans: dict[str, tuple[str, bytes]] = {}
    for key, (_, rowid, generated) in sorted(first.items()):
        row = connection.execute(
            "SELECT payload FROM debug_snapshot WHERE rowid=?", (rowid,)
        ).fetchone()
        try:
            snapshot = json.loads(zlib.decompress(row[0]).decode("utf-8"))
            compact = {
                "timestamps": snapshot["inputs"]["index"],
                "grid_import_w": snapshot["plan"]["grid_import_w"],
                "grid_export_w": snapshot["plan"]["grid_export_w"],
                "house_soc_percent": snapshot["plan"]["house_soc_percent"],
            }
        except (KeyError, TypeError, ValueError, zlib.error) as exc:
            print(f"MicroEMS midnight plan {generated} is unreadable: {exc!r}")
            continue
        plans[key] = (generated, zlib.compress(
            json.dumps(compact, separators=(",", ":")).encode("utf-8"), level=6
        ))
    return plans


LEITSTAND_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS micro_actuals ("
    "ts TEXT PRIMARY KEY, grid_w REAL, soc REAL)",
    "CREATE TABLE IF NOT EXISTS micro_midnight_plans ("
    "day TEXT PRIMARY KEY, generated TEXT NOT NULL, payload BLOB NOT NULL)",
)


def archived_plan_days(database: Path) -> set[str]:
    """Local days whose MicroEMS midnight plan is already in the archive."""
    if not database.exists():
        return set()
    connection = sqlite3.connect(database, timeout=30)
    try:
        return {row[0] for row in connection.execute(
            "SELECT day FROM micro_midnight_plans"
        )}
    except sqlite3.OperationalError:   # Archiv aus der Zeit vor dieser Tabelle
        return set()
    finally:
        connection.close()


def archive_leitstand_inputs(
    database: Path,
    actuals: Iterable[tuple[str, Any, Any]],
    plans: dict[str, tuple[str, bytes]],
    retention_days: int = 120,
    now: datetime | None = None,
) -> tuple[int, int]:
    """Store what the dashboard needs from the MicroEMS history.

    ``actuals`` sind (ts, grid_w, soc) mit dem Zeitstempel unveraendert aus
    der Historie. Sie werden ERSETZT: MicroEMS zieht die Leistung eines Slots
    bis zu eine Stunde lang auf das Slotmittel nach. Der Fahrplan eines Tages
    wird dagegen nur einmal abgelegt und nie ueberschrieben - beide
    Exportlaeufe (Import-Instanz :00, native Instanz :01) schreiben in dieselbe
    Datei, und der bewertete Stand darf nicht an ihrer Reihenfolge haengen.
    Alles in EINER Transaktion; SQLite laesst den jeweils anderen Lauf bis zu
    30 s warten statt zu scheitern.
    """
    current = now or datetime.now(timezone.utc)
    cutoff = current.astimezone(timezone.utc) - timedelta(days=max(1, int(retention_days)))
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database, timeout=30)
    try:
        with connection:
            for statement in LEITSTAND_SCHEMA:
                connection.execute(statement)
            stored = connection.executemany(
                "INSERT INTO micro_actuals(ts,grid_w,soc) VALUES(?,?,?) "
                "ON CONFLICT(ts) DO UPDATE SET grid_w=excluded.grid_w, soc=excluded.soc",
                list(actuals),
            ).rowcount
            added = 0
            for day, (generated, payload) in plans.items():
                added += connection.execute(
                    "INSERT OR IGNORE INTO micro_midnight_plans(day,generated,payload) "
                    "VALUES(?,?,?)",
                    (day, generated, sqlite3.Binary(payload)),
                ).rowcount
            connection.execute(
                "DELETE FROM micro_actuals WHERE ts < ?", (cutoff.isoformat(),)
            )
            connection.execute(
                "DELETE FROM micro_midnight_plans WHERE day < ?",
                (cutoff.date().isoformat(),),
            )
    finally:
        connection.close()
    return max(0, stored), added


@contextmanager
def optimization_lock(
    path: Path = OPTIMIZATION_LOCK,
    timeout: float | None = None,
    poll_interval: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> Iterator[float | None]:
    """Serialize both EOS instances; yield the seconds left of ``timeout``.

    Ohne ``timeout`` wartete der Lauf unbegrenzt auf die andere Instanz - und
    zwar AUSSERHALB des Optimierungsbudgets: bis zu 600 s Warten plus 600 s
    eigene Optimierung liegen ueber ``TimeoutStartSec=900`` der Units, systemd
    beendete den Lauf dann mitten in der Optimierung. Mit ``timeout`` zaehlt
    die Wartezeit gegen dasselbe Budget; der Aufrufer bekommt den Rest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # Nur lesend oeffnen (und anlegen, falls sie fehlt): flock braucht kein
    # Schreibrecht. Mit "w" scheiterte der Dienstbenutzer an einer Sperrdatei,
    # die eine noch als root laufende Unit angelegt hat.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_CREAT, 0o644)) as lock_file:
        remaining: float | None = None
        if timeout is None:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        else:
            started = monotonic_fn()
            while True:
                try:
                    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except BlockingIOError:
                    acquired = False
                waited = monotonic_fn() - started
                if acquired:
                    remaining = max(0.0, timeout - waited)
                    break
                if waited >= timeout:
                    raise TimeoutError(
                        f"EOS optimization lock {path} still held after "
                        f"{timeout:.0f}s"
                    )
                sleep_fn(poll_interval)
        try:
            yield remaining
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _exit_on_sigterm(signum: int, frame: Any) -> None:
    # Weitere SIGTERM duerfen das gerade laufende Zurueckstellen nicht erneut
    # unterbrechen; systemd schickt nach TimeoutStopSec ohnehin SIGKILL.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def restore_idle(request_fn: Callable[[str, str, Any], dict]) -> list[Exception]:
    """Put EOS back to DISABLED/900 s; return what could not be done.

    Die Schritte haengen nicht aneinander: scheitert der Moduswechsel (EOS
    rechnet einkernig, 30 s Timeout), wird das Pruefintervall trotzdem
    zurueckgestellt - EOS optimiert dann wenigstens nicht mehr im Minutentakt.
    Gespeichert wird nur, wenn beides gelang: die Konfigurationsdatei enthaelt
    bis dahin den sicheren Stand, und ein Speichern mit noch aktivem
    OPTIMIZATION schriebe genau den Zustand fest, den ensure_idle() beim
    naechsten Lauf reparieren muss.
    """
    errors: list[Exception] = []
    for path, payload in (
        ("/v1/config/ems/mode", "DISABLED"),
        ("/v1/config/ems/interval", 900.0),
    ):
        try:
            request_fn("PUT", path, payload)
        except Exception as exc:
            errors.append(exc)
    if not errors:
        try:
            request_fn("PUT", "/v1/config/file", None)
        except Exception as exc:
            errors.append(exc)
    return errors


def run_optimization(
    url: str,
    timeout: float = 600,
    poll_interval: float = 5,
    request_fn: Callable[[str, str, Any], dict] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> str:
    """Run one automatic EOS optimization and always restore safe disabled mode."""
    url = url.rstrip("/")
    if request_fn is None:
        request_fn = lambda method, path, payload=None: request_json(
            url, method, path, payload, timeout=30
        )
    previous = solution_generated_at(url, request_fn)
    completed = False
    try:
        request_fn("PUT", "/v1/config/ems/interval", 60.0)
        request_fn("PUT", "/v1/config/ems/mode", "OPTIMIZATION")
        deadline = monotonic_fn() + timeout
        last_error: Exception | None = None
        while monotonic_fn() < deadline:
            try:
                generated = solution_generated_at(url, request_fn)
            except OSError as exc:
                # Timeouts, Verbindungsfehler und HTTP-Fehler kommen von urllib
                # alle als OSError. Waehrend des einkernigen Genetiklaufs sind
                # ein 30-s-Timeout oder ein 5xx normal: weiter warten, statt
                # mitten im Lauf auf DISABLED zu schalten und den Stand zu
                # verlieren. Ein 4xx wird durch Warten nicht besser.
                if isinstance(exc, urllib.error.HTTPError) and exc.code < 500:
                    raise
                last_error = exc
            else:
                if generated is not None and generated != previous:
                    completed = True
                    return generated
            sleep_fn(poll_interval)
        raise TimeoutError(
            f"EOS optimization at {url} did not finish within {timeout:.0f}s"
            + (f" (last polling error: {last_error})" if last_error else "")
        )
    finally:
        restore_errors = restore_idle(request_fn)
        for error in restore_errors:
            print(f"WARNING: EOS idle state not restored: {error!r}", file=sys.stderr)
        # Nur melden, wenn der Lauf sonst gelungen waere: ein Fehler beim
        # Zurueckstellen darf die eigentliche Ursache (Timeout, Abbruch) nicht
        # verdecken.
        if restore_errors and completed:
            raise restore_errors[0]


def ensure_idle(
    url: str,
    request_fn: Callable[[str, str, Any], dict] | None = None,
    pv_provider: str | None = None,
) -> list[str]:
    """Force the safe idle state before a run and return what was repaired.

    run_optimization() restores DISABLED/900 s in its ``finally`` block, but that
    cannot run when the EOS container dies mid-run. EOS then persists
    OPTIMIZATION/60 s, optimizes every minute without PV data and resets the PV
    provider to its demo default, so every later import fails with HTTP 400
    (2026-11-06 until 2026-11-14 on the import instance). Checking at the START of
    each run makes the next run repair such a leftover by itself.
    """
    url = url.rstrip("/")
    if request_fn is None:
        request_fn = lambda method, path, payload=None: request_json(
            url, method, path, payload, timeout=30
        )
    repaired: list[str] = []
    ems = request_fn("GET", "/v1/config/ems", None) or {}
    if ems.get("mode") != "DISABLED":
        request_fn("PUT", "/v1/config/ems/mode", "DISABLED")
        repaired.append(f"ems.mode {ems.get('mode')!r} -> 'DISABLED'")
    if ems.get("interval") != 900.0:
        request_fn("PUT", "/v1/config/ems/interval", 900.0)
        repaired.append(f"ems.interval {ems.get('interval')!r} -> 900.0")
    if pv_provider is not None:
        current = request_fn("GET", "/v1/config/pvforecast/provider", None)
        if current != pv_provider:
            request_fn("PUT", "/v1/config/pvforecast/provider", pv_provider)
            repaired.append(f"pvforecast.provider {current!r} -> {pv_provider!r}")
    if repaired:
        request_fn("PUT", "/v1/config/file", None)
    return repaired


def put_series(url: str, key: str, values: dict[str, float]) -> None:
    if not values:
        return
    payload = json.dumps({"data": values, "dtype": "float64", "tz": "UTC"}).encode()
    request = urllib.request.Request(
        f"{url}/v1/measurement/series?key={key}",
        data=payload,
        method="PUT",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"EOS returned HTTP {response.status} for {key}")


def put_prediction(url: str, provider: str, payload: dict) -> None:
    request = urllib.request.Request(
        f"{url}/v1/prediction/import/{provider}",
        data=json.dumps(payload, allow_nan=False).encode(),
        method="PUT",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError(f"EOS returned HTTP {response.status} for {provider}")


def refresh_predictions(url: str) -> None:
    request = urllib.request.Request(
        f"{url}/v1/prediction/update?force_update=false&force_enable=false",
        data=b"",
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        if response.status != 200:
            raise RuntimeError(f"EOS returned HTTP {response.status} for prediction refresh")


def latest_optimizer_forecast(connection: sqlite3.Connection) -> tuple[str, dict] | None:
    row = connection.execute(
        "SELECT issue_ts, payload FROM optimizer_forecast_snapshots "
        "ORDER BY issue_ts DESC LIMIT 1"
    ).fetchone()
    if not row:
        return None
    return row[0], json.loads(zlib.decompress(row[1]).decode("utf-8"))


def forecast_age_minutes(issue_time: str, now: datetime | None = None) -> float | None:
    """Age of a MicroEMS snapshot; None if its timestamp cannot be read."""
    try:
        issued = datetime.fromisoformat(str(issue_time).replace("Z", "+00:00"))
    except ValueError:
        return None
    if issued.tzinfo is None:
        issued = issued.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    return (current - issued).total_seconds() / 60.0


def main() -> None:
    # Python fuehrt ``finally`` bei SIGTERM von sich aus nicht aus. systemd
    # beendet den Lauf aber genau so (Start-Timeout, stop, Neustart von Docker
    # ueber Requires=) - EOS blieb dann auf OPTIMIZATION/60 s stehen. Als
    # SystemExit laeuft das Zurueckstellen in run_optimization() mit.
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--hours", type=int, default=24 * 30,
                        help="Number of 15-minute slots to export (default: 30 days).")
    parser.add_argument("--measurements-only", action="store_true",
                        help="Do not import MicroEMS forecast series.")
    parser.add_argument("--refresh-predictions", action="store_true",
                        help="Ask EOS to refresh its configured native providers afterwards.")
    parser.add_argument("--optimize", action="store_true",
                        help="Run one EOS optimization and restore DISABLED mode afterwards.")
    parser.add_argument("--optimization-timeout", type=float, default=600,
                        help="Maximum seconds to wait for the shared lock and "
                             "a new EOS solution.")
    parser.add_argument("--max-forecast-age-minutes", type=float, default=60,
                        help="Abort instead of importing a MicroEMS forecast "
                             "snapshot older than this (0 disables the check).")
    parser.add_argument("--archive-system",
                        help="System id used to archive compact forecast vintages.")
    parser.add_argument("--archive-db", type=Path, default=DEFAULT_FORECAST_ARCHIVE,
                        help="SQLite archive for EOS forecast vintages.")
    parser.add_argument("--archive-retention-days", type=int, default=120,
                        help="Retention for compact EOS forecast vintages.")
    parser.add_argument("--timezone", default=DEFAULT_TIMEZONE,
                        help="Local timezone that defines the midnight plan of a day.")
    args = parser.parse_args()

    since = (datetime.now(timezone.utc) - timedelta(hours=args.hours)).isoformat()
    # Nur die Laeufe der Units (mit --archive-system) fuellen das Archiv des
    # Leitstands; ein Handaufruf soll nicht nebenbei hineinschreiben.
    local_zone = ZoneInfo(args.timezone)
    today = datetime.now(local_zone).date()
    archived_days = archived_plan_days(args.archive_db) if args.archive_system else set()
    missing_days = [
        day for day in (
            today - timedelta(days=offset)
            for offset in range(LEITSTAND_ACTUALS_DAYS + 1)
        )
        if args.archive_system and day.isoformat() not in archived_days
    ]
    connection = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    rows = connection.execute(
        "SELECT ts, pv_w, house_w, grid_w, battery_w, soc FROM actuals "
        "ORDER BY ts"
    ).fetchall()
    forecast = latest_optimizer_forecast(connection)
    midnight_plans = read_micro_midnight_plans(connection, missing_days, local_zone)
    connection.close()

    if args.archive_system:
        # Vor allem, was EOS betrifft: Istwerte und Fahrplaene sollen auch dann
        # beim Leitstand ankommen, wenn EOS gerade nicht erreichbar ist.
        window_start = (
            datetime.now(timezone.utc) - timedelta(days=LEITSTAND_ACTUALS_DAYS)
        ).isoformat()
        stored, added = archive_leitstand_inputs(
            args.archive_db,
            [(row[0], row[3], row[5]) for row in rows if row[0] >= window_start],
            midnight_plans,
            retention_days=args.archive_retention_days,
        )
        print(
            f"Archived {stored} MicroEMS actual rows and {added} new midnight "
            "plan(s) for the comparison dashboard."
        )

    columns = {
        # MicroEMS: + = charge. EOS: + = discharge.
        "battery1-power-3-phase-sym-w": 4,
        "battery1-soc-factor": 5,
    }
    series: dict[str, dict[str, float]] = {key: {} for key in columns}
    meters = {
        "e3dc-house-emr": 0.0,
        "e3dc-pv-emr": 0.0,
        "e3dc-grid-import-emr": 0.0,
        "e3dc-grid-export-emr": 0.0,
    }
    meter_series: dict[str, dict[str, float]] = {key: {} for key in meters}
    for row in rows:
        timestamp = row[0].replace(" ", "T")
        # E3DC history is a 15-minute mean-power series. Convert it to EOS'
        # required cumulative kWh meter readings before filtering export rows.
        # Jede Zeile steht unter dem BEGINN ihres Slots (MicroEMS zieht die
        # Leistungen dort auf das Slotmittel nach, settle_actual_slots). Der
        # Zaehlerstand zu diesem Zeitpunkt enthaelt die Energie dieses Slots
        # also noch nicht: erst ablegen, dann aufsummieren. Andersherum lag
        # jede Viertelstunde in EOS 15 Minuten zu frueh.
        if row[0] >= since:
            for key, value in meters.items():
                meter_series[key][timestamp] = value
        for key, watts in (
            ("e3dc-house-emr", row[2]),
            ("e3dc-pv-emr", row[1]),
            ("e3dc-grid-import-emr", max(float(row[3] or 0.0), 0.0)),
            ("e3dc-grid-export-emr", max(-float(row[3] or 0.0), 0.0)),
        ):
            if watts is not None:
                meters[key] += float(watts) / 4000.0
        if row[0] < since:
            continue
        for key, index in columns.items():
            value = row[index]
            if value is not None:
                series[key][timestamp] = (-float(value) if index == 4 else
                                          float(value) / 100.0 if index == 5 else float(value))

    # Repair a leftover OPTIMIZATION mode (and, on the import instance, the PV
    # provider) from an earlier run that could not restore the idle state.
    repaired = ensure_idle(
        args.url,
        pv_provider=None if args.measurements_only or not forecast
        else "PVForecastImport",
    )
    if repaired:
        print("Repaired EOS idle state: " + "; ".join(repaired))

    exported_rows = len(next(iter(series.values()), {}))
    for key, values in series.items():
        put_series(args.url.rstrip("/"), key, values)
    for key, values in meter_series.items():
        put_series(args.url.rstrip("/"), key, values)

    forecast_rows = 0
    if forecast and not args.measurements_only:
        issue_time, payload = forecast
        # Schreibt MicroEMS keine Snapshots mehr, ist der juengste beliebig
        # alt. EOS-Import rechnete darauf alle 15 Minuten weiter und
        # archivierte das Ergebnis als frischen Stand - im Leitstand nicht zu
        # erkennen. Lieber sichtbar scheitern; die Messwerte sind da schon
        # uebertragen.
        age = forecast_age_minutes(issue_time)
        if (
            args.max_forecast_age_minutes > 0
            and age is not None
            and age > args.max_forecast_age_minutes
        ):
            raise SystemExit(
                f"MicroEMS forecast snapshot {issue_time} is {age:.0f} min old "
                f"(limit {args.max_forecast_age_minutes:.0f} min); "
                "not importing it and not optimizing."
            )
        timestamps = payload["timestamps"]
        values = payload["series"]
        common = {
            "start_datetime": timestamps[0],
            "interval": "15 minutes",
        }
        put_prediction(args.url.rstrip("/"), "LoadImport", {
            **common,
            "loadforecast_power_w": values["house_load_w"],
        })
        put_prediction(args.url.rstrip("/"), "PVForecastImport", {
            **common,
            "pvforecast_ac_power": values["pv_w"],
            # MicroEMS liefert eine an der AC-Seite verwendbare Gesamtprognose.
            # EOS benötigt zusätzlich DC; ohne getrennte Messgröße identisch setzen.
            "pvforecast_dc_power": values["pv_w"],
        })
        put_prediction(args.url.rstrip("/"), "ElecPriceImport", {
            **common,
            # MicroEMS ct/kWh -> EOS EUR/Wh.
            "elecprice_marketprice_wh": [
                None if value is None else float(value) / 100_000.0
                for value in values["price_ct_kwh"]
            ],
        })
        put_prediction(args.url.rstrip("/"), "FeedInTariffImport", {
            **common,
            "feed_in_tariff_wh": [
                None if value is None else float(value) / 100_000.0
                for value in values["feedin_ct_kwh"]
            ],
        })
        # MicroEMS archiviert Aussentemperatur und Strahlung nur, wenn es sie
        # hat (Wetterausfall, Anlage ohne thermische Lasten). Ein fester
        # Zugriff brach hier mit KeyError ab - nach dem Import von Last, PV
        # und Preis, aber vor Optimierung und Archiv.
        weather = {
            key: values[name]
            for key, name in (
                ("weather_temp_air", "ambient_temp_c"),
                ("weather_ghi", "solar_w_m2"),
            )
            if values.get(name) is not None
        }
        if weather:
            put_prediction(args.url.rstrip("/"), "WeatherImport", {**common, **weather})
        else:
            print("MicroEMS forecast has no weather series; WeatherImport skipped.")
        forecast_rows = len(timestamps)
        print(f"Imported MicroEMS forecast {issue_time} with {forecast_rows} 15-minute rows.")

    if args.refresh_predictions:
        refresh_predictions(args.url.rstrip("/"))
        print("Refreshed EOS native prediction providers.")

    print(f"Exported {exported_rows} E3DC 15-minute measurement rows to EOS.")

    if args.optimize:
        with optimization_lock(timeout=args.optimization_timeout) as remaining:
            generated = run_optimization(
                args.url.rstrip("/"),
                timeout=args.optimization_timeout if remaining is None else remaining,
            )
            if args.archive_system:
                solution = request_json(
                    args.url.rstrip("/"), "GET",
                    "/v1/energy-management/optimization/solution", timeout=30,
                )
                inserted = archive_solution_forecast(
                    args.archive_db,
                    args.archive_system,
                    solution,
                    retention_days=args.archive_retention_days,
                )
                print(
                    f"Archived {args.archive_system} forecast vintage "
                    f"{generated} ({'new' if inserted else 'existing'})."
                )
        print(f"Generated fresh EOS optimization solution {generated}.")


if __name__ == "__main__":
    main()
