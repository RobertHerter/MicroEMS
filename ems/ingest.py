"""Externe Einspeisung von Live- und Historienwerten (REST-Ingest).

Ermöglicht den Betrieb OHNE RSCP/InfluxDB: ein externes System schickt die sonst
vom E3DC/InfluxDB kommenden Werte per HTTP POST /api/ingest/<kind> in den lokalen
Speicher. Live-Werte liegen in einem In-Memory-Cache (run_once liest ihn als
Ersatz für e3dc.read_live), Historien gehen direkt in die lokale SQLite.

Payload je kind (JSON):
  live         {"soc_percent":.., "pv_w":.., "house_load_w":.., "grid_w":.., "battery_w":..}
  house_load   {"values": {"<UTC-ISO>": <W>, ...}}
  temperature  {"values": {"<UTC-ISO>": <°C>, ...}}
  spot         {"values": {"<UTC-ISO>": <ct/kWh netto>, ...}}
  actuals      {"values": {"<ISO>": {"pv_w":..,"house_w":..,"grid_w":..,"battery_w":..,"soc":..}}}
  pv_forecast  {"source":"extern", "issue_time":"<ISO>",
                "values": {"<ISO>": {"pv_w":..,"pv10_w":..,"pv90_w":..}}}
Zeitstempel werden auf UTC-ISO normalisiert (naiv -> als UTC interpretiert).

Alles wird VOR dem ersten Schreibzugriff geprueft: endliche Zahlen in
plausiblen Bereichen, Zeitstempel in der Naehe der Gegenwart, eigene
Quellennamen. ``json.loads`` nimmt die Literale NaN und Infinity an; SQLite
bindet NaN als NULL, und ein Textwert in einer Zahlenspalte liess spaeter
jeden Leser scheitern.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time

import pandas as pd

from . import local_history

log = logging.getLogger("ems.ingest")

_lock = threading.Lock()
_live: dict = {}
_LIVE_KEYS = ("soc_percent", "pv_w", "house_load_w", "grid_w", "battery_w")

KINDS = ("live", "house_load", "temperature", "spot", "actuals", "pv_forecast")


# Plausible Bereiche je Groesse. Bewusst weit - sie sollen Unsinn abfangen,
# nicht Anlagen einschraenken.
MAX_POWER_W = 1_000_000.0
TEMP_RANGE_C = (-60.0, 60.0)
SPOT_RANGE_CT = (-1000.0, 10000.0)
# Zeitstempel: Historie darf nachgeliefert werden, aber nicht beliebig weit.
MAX_PAST = pd.Timedelta(days=3660)
MAX_FUTURE = pd.Timedelta(days=15)
_SOURCE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
_RESERVED_SOURCES = ("pvlib", "solcast", "ensemble", "blend")


def _num(value, low: float, high: float, name: str) -> float:
    """Endliche Zahl im Bereich, sonst ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"{name}: Zahl erwartet")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: Zahl erwartet, bekommen {value!r}") from None
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(
            f"{name}: {value!r} liegt nicht in {low:g}..{high:g}")
    return number


def _power(value, name: str) -> float:
    return _num(value, -MAX_POWER_W, MAX_POWER_W, name)


def set_live(d: dict) -> None:
    if not isinstance(d, dict):
        raise ValueError("JSON-Objekt erwartet")
    clean = {}
    for k in _LIVE_KEYS:
        if d.get(k) is None:
            continue
        clean[k] = (_num(d[k], 0.0, 100.0, k) if k == "soc_percent"
                    else _power(d[k], k))
    with _lock:
        _live.clear()
        _live.update(clean)
        _live["_ts"] = time.monotonic()


def get_live(max_age_s: float = 1800.0):
    """Zuletzt eingespeiste Live-Werte (oder None, wenn keine/zu alt)."""
    with _lock:
        if not _live or (time.monotonic() - _live.get("_ts", 0.0) > max_age_s):
            return None
        return {k: v for k, v in _live.items() if k != "_ts"}


def _utc_iso(ts, future: pd.Timedelta = MAX_FUTURE) -> str:
    """Zeitstempel als UTC-ISO; ValueError, wenn er nicht lesbar ist oder
    weit ausserhalb der Gegenwart liegt."""
    if isinstance(ts, str) and not ts.strip():
        raise ValueError("Zeitstempel fehlt")
    try:
        t = pd.Timestamp(ts)
        if pd.isna(t):
            raise ValueError
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        t = t.tz_convert("UTC")
    except Exception:
        raise ValueError(f"Zeitstempel nicht lesbar: {ts!r}") from None
    now = pd.Timestamp.now(tz="UTC")
    if not now - MAX_PAST <= t <= now + future:
        raise ValueError(
            f"Zeitstempel {ts!r} liegt zu weit von der Gegenwart entfernt")
    return t.isoformat()


def _mapping(payload) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("JSON-Objekt erwartet")
    values = payload.get("values", payload)
    if not isinstance(values, dict):
        raise ValueError("'values' muss eine Zuordnung Zeit -> Wert sein")
    return values


def _values(payload, low: float, high: float, name: str) -> dict:
    return {_utc_iso(k): _num(x, low, high, name)
            for k, x in _mapping(payload).items() if x is not None}


def _reserved_sources(config) -> set:
    names = set(_RESERVED_SOURCES)
    solcast = getattr(config, "solcast", None)
    for site in (getattr(solcast, "sources", None) or []):
        rid = getattr(site, "resource_id", None)
        if rid:
            names.add(str(rid).lower())
    return names


def _source(config, payload: dict) -> str:
    """Quellenname einer eingespeisten PV-Prognose.

    Die Quellen des EMS selbst sind tabu: sonst ueberschreibt ein Client die
    Cache-Zeilen, die der Optimierer bis zur naechsten Aktualisierung liest."""
    src = str(payload.get("source", "extern"))
    if not _SOURCE_RE.match(src):
        raise ValueError("source: 1-40 Zeichen aus A-Z, a-z, 0-9, _ . -")
    if src.lower().startswith("pvmodel") or src.lower() in _reserved_sources(config):
        raise ValueError(f"source {src!r} ist eine interne Quelle des EMS")
    return src


def ingest(config, kind: str, payload: dict) -> str:
    """Einen Ingest-Aufruf verarbeiten. Rückgabe: kurze Status-Meldung.
    Wirft KeyError bei unbekanntem kind, ValueError bei ungueltigen Daten."""
    db = config.e3dc_rscp.history_db_path
    if kind == "live":
        set_live(payload)
        return f"live aktualisiert ({', '.join(sorted(k for k in payload if k in _LIVE_KEYS))})"
    if kind == "house_load":
        return (f"{local_history.write_house_load(db, _values(payload, -MAX_POWER_W, MAX_POWER_W, 'house_load'))}"
                " Fenster")
    if kind == "temperature":
        return f"{local_history.write_temperature(db, _values(payload, *TEMP_RANGE_C, 'temperature'))} Werte"
    if kind == "spot":
        return f"{local_history.write_spot(db, _values(payload, *SPOT_RANGE_CT, 'spot'))} Werte"
    if kind == "actuals":
        if not isinstance(payload, dict):
            raise ValueError("JSON-Objekt erwartet")
        rows = payload.get("values", {}) or {}
        if not isinstance(rows, dict):
            raise ValueError("'values' muss eine Zuordnung Zeit -> Zeile sein")

        def feld(r, name, *keys, soc=False):
            for key in keys:
                if r.get(key) is not None:
                    return (_num(r[key], 0.0, 100.0, name) if soc
                            else _power(r[key], name))
            return None
        # Erst ALLE Zeilen pruefen und wandeln, dann schreiben.
        clean = []
        for ts, r in rows.items():
            if not isinstance(r, dict):
                raise ValueError(f"actuals[{ts!r}]: Objekt erwartet")
            clean.append((_utc_iso(ts), {
                "pv_w": feld(r, "pv_w", "pv_w"),
                "house_load_w": feld(r, "house_w", "house_w", "house_load_w"),
                "grid_w": feld(r, "grid_w", "grid_w"),
                "battery_w": feld(r, "battery_w", "battery_w"),
                "soc_percent": feld(r, "soc", "soc", "soc_percent", soc=True)}))
        for key, live in clean:
            local_history.write_actuals(db, key, live)
        return f"{len(clean)} Ist-Zeilen"
    if kind == "pv_forecast":
        if not isinstance(payload, dict):
            raise ValueError("JSON-Objekt erwartet")
        src = _source(config, payload)
        values = payload.get("values", {}) or {}
        if not isinstance(values, dict):
            raise ValueError("'values' muss eine Zuordnung Zeit -> Werte sein")
        m = {}
        for ts, r in values.items():
            if isinstance(r, (list, tuple)):
                if len(r) < 3:
                    raise ValueError(f"pv_forecast[{ts!r}]: drei Werte erwartet")
                trio = (r[0], r[1], r[2])
            elif isinstance(r, dict):
                if r.get("pv_w") is None:
                    raise ValueError(f"pv_forecast[{ts!r}]: pv_w fehlt")
                trio = (r["pv_w"], r.get("pv10_w", r["pv_w"]),
                        r.get("pv90_w", r["pv_w"]))
            else:
                raise ValueError(f"pv_forecast[{ts!r}]: Objekt oder Liste erwartet")
            m[_utc_iso(ts)] = tuple(
                _num(x, 0.0, MAX_POWER_W, "pv_forecast") for x in trio)
        # Der Stand einer Prognose liegt nie in der Zukunft (5 min Uhrentoleranz).
        issue_time = pd.Timestamp(_utc_iso(
            payload.get("issue_time") or pd.Timestamp.now(tz="UTC"),
            future=pd.Timedelta(minutes=5)))
        n = local_history.write_pv_forecast(db, src, m)
        archived = local_history.write_pv_forecast_archive(
            db, src, issue_time, m)
        return f"{n} Werte, {archived} Zukunftswerte archiviert"
    raise KeyError(kind)
