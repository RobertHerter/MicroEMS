"""Optionale direkte RSCP-Anbindung des E3DC-Hauskraftwerks.

RSCP ist das (AES-verschlüsselte) Binärprotokoll des E3DC. Statt es selbst zu
implementieren, kapselt dieses Modul die etablierte Bibliothek ``pye3dc``
(``pip install pye3dc``) hinter einer schlanken, für dieses EMS passenden
Schnittstelle:

  * read_live()             – aktuelle Werte (SoC, PV, Last, Netz, Akku)
  * read_house_load_15min() – 15-min-Hauslast (Energiebilanz) für die Historie
  * apply_control()         – Steuerung: Netzladen/-entladen (Mode 3/4, mit
                              10-s-Watchdog) bzw. Lade-/Entlade-Limits

ALLES OPTIONAL und per config.e3dc_rscp abschaltbar (Default aus). Ist die
Bibliothek nicht installiert oder die Verbindung nicht möglich, wird das ruhig
geloggt und der bisherige Weg (InfluxDB lesen, MQTT/Homey steuern) läuft weiter.

Verifiziert gegen echte Hardware (pye3dc 0.10):
  * poll(): production.solar(+add)=PV, consumption.house=Last,
    consumption.battery=Akku (+Laden), production.grid=Netz (+Bezug).
  * EMS_REQ_SET_POWER-Modi (Referenz RSCP-MQTT-Bridge, an Hardware verifiziert):
    0=auto, 1=idle, 2=discharge, 3=charge(PV), 4=grid_charge. Wert = Leistung
    in W (Gesamt; PV zuerst, Netz für den Rest). Watchdog: ~alle 5 s neu senden,
    sonst fällt der E3DC nach 10 s auf auto zurück. Anlaufzeit bis ~30 s.
    Verifiziert: Mode 4 Netzladen @8 kW (Netzbezug), Mode 2 Entladen @3 kW
    (Akku -3 kW, Export).
  * apply_control(): Netzladen -> Mode 4, Netz-Entladen -> Mode 2 (nur bei
    allow_grid_discharge). Reine Lade-/Entlade-BEGRENZUNG über set_power_limits
    (persistent, kein Watchdog) – NICHT über die Modi.
  * Steuerung NUR mit control_enabled: true – sie greift real in den Speicher ein.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from collections import deque
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .time_utils import floor_time, ambiguous_wall_time

from .config import Config

log = logging.getLogger("ems.rscp")

WATCHDOG_RESEND_S = 5.0   # < 10 s E3DC-Watchdog
# Gueltigkeit eines Optimierer-Befehls in Vielfachen des Zyklusintervalls
# (+ Karenz). Kommt so lange kein neuer Befehl (Zyklen scheitern, Plan
# unzulaessig), faellt die Steuerung von selbst auf Automatik zurueck, statt
# z. B. ein Netzladen unbegrenzt weiterzusenden.
BEFEHL_GUELTIG_ZYKLEN = 2.0
BEFEHL_KARENZ_S = 120.0
# Scheitert die Freigabe nach einem Befehlsablauf, wird sie in diesem Abstand
# wiederholt - Limits und PV-Grenze haben am E3DC keinen eigenen Watchdog.
ABLAUF_WIEDERHOLUNG_S = 60.0
# Nach einem Moduswechsel braucht der E3DC, bis der Akku folgt. Am 09.11.2026
# stand er nach dem Netzladebefehl (165 W bzw. 155 W, SoC 0 %) noch rund 60 s
# bei -12 W und schwankte danach bis etwa 170 s zwischen -324 und +228 W, bevor
# er gleichmaessig lud. Genau in dieser Zeit scheiterten einzelne Watchdog-
# Sendungen, und die Wirkungspruefung sah keinen Ladestrom: zwei FEHLERalarme
# fuer eine Steuerung, die funktionierte. In der Anlaufzeit wird eine Panne nur
# protokolliert; scheitern die Sendungen danach weiter und widerspricht der
# Fluss, alarmiert der Watchdog wie bisher.
WATCHDOG_ANLAUF_S = 240.0
# Die Wirkungspruefung mittelt den Akkufluss ueber dieses Fenster. Bei kleinen
# Sollwerten schwankt er stark: am 09.11. lud der Akku im Mittel mit ~140 W
# (Soll 165 W), einzelne 5-s-Werte lagen aber bei 72 W - unter der halben
# Sollleistung.
AKKUFLUSS_FENSTER_S = 60.0
# Ab diesem mittleren Akkufluss gilt ein Lade-/Entlademodus als wirksam, auch
# wenn die halbe Sollleistung noch nicht erreicht ist. Der E3DC faehrt das
# Netzladen nur mit ~1 kW/min hoch: am 10.11. (5319 W Soll) und 11.11.2026
# (5754 W) lud der Akku 4 min nach dem Befehl erst mit 2,5 bzw. 3,0 kW,
# gleichmaessig steigend - und beide Male ging ein FEHLERalarm raus. Faellt die
# Steuerung wirklich aus, kehrt der E3DC nach 10 s in den Automatikmodus zurueck;
# ohne PV entlaedt der Akku dann oder steht, statt mit 500 W zu laden.
WIRKSAM_AB_W = 500.0


def rscp_ursache(exc: BaseException) -> str:
    """Fehlertext samt eigentlicher Ursache.

    pye3dc wiederholt jede Anfrage dreimal und meldet danach nur "Max retries
    reached" - ob die Verbindung riss oder der E3DC die Anfrage mit einem
    RSCP-Fehlercode (z.B. RSCP_ERR_AGAIN) ablehnte, steht nur in der
    vorangegangenen Ausnahme. Python haengt sie als ``__context__`` an.
    """
    teile = [str(exc) or type(exc).__name__]
    ursache = exc.__cause__ or exc.__context__
    gesehen = {id(exc)}
    while ursache is not None and id(ursache) not in gesehen:
        gesehen.add(id(ursache))
        text = str(ursache)
        teile.append(f"{type(ursache).__name__}: {text}" if text
                     else type(ursache).__name__)
        ursache = ursache.__cause__ or ursache.__context__
    return " <- ".join(teile)


class E3DCLink:
    """Dünne, defensive Kapsel um pye3dc (lokale RSCP-Verbindung)."""

    def __init__(self, config: Config):
        self.cfg = config
        self.rc = config.e3dc_rscp
        self._e3dc = None
        self._live_cache: Optional[dict] = None
        # Alle RSCP-I/O über eine Verbindung -> mit Lock serialisieren
        # (Watchdog-Thread und Hauptthread greifen sonst gleichzeitig zu).
        self._lock = threading.Lock()
        # Watchdog-Steuerung (Mode 3/4 alle 5 s neu senden)
        self._wd_thread: Optional[threading.Thread] = None
        self._wd_stop = threading.Event()
        self._wd_mode = 0
        self._wd_value = 0
        # Verfallszeit (monotone Zeit) des letzten Optimierer-Befehls; None =
        # kein befristeter Befehl aktiv (auto ohne Limits oder Handbetrieb).
        self._befehl_bis: Optional[float] = None
        # Ein Befehlsablauf ist gemeldet, die Freigabe aber noch nicht
        # gelungen: Wiederholungen laufen dann ohne weiteren Alarm.
        self._ablauf_offen = False
        # (monotone Zeit, Akku-W) der letzten Live-Lesungen - für die
        # gemittelte Wirkungsprüfung des Watchdogs.
        self._akkufluss: deque = deque(maxlen=64)
        # Persistente Lade-/Entlade-Begrenzung aktiv? (EMS_POWER_LIMITS_USED).
        # Anders als Mode 3/4 hat sie KEINEN E3DC-Watchdog -> beim Beenden/Absturz
        # ausdrücklich freigeben, sonst bleibt der Akku unbegrenzt gedrosselt.
        # Bedeutet "am Geraet MOEGLICHERWEISE aktiv": das Flag steigt schon vor
        # dem Senden und faellt erst nach einer gelungenen Freigabe - "Max
        # retries reached" kommt auch bei Befehlen, die laengst wirken.
        self._limits_active = False
        # Auto-Rücksetz-Timer für manuelles Laden/Entladen (Dashboard).
        self._manual_timer: Optional[threading.Timer] = None
        # Handbetrieb hat bis zum Ablauf Vorrang vor dem normalen Optimierer-
        # Sollwert. RLock schützt Timer-, Scheduler- und Hauptthread gegeneinander.
        self._manual_lock = threading.RLock()
        self._manual_active = False
        self._manual_action: Optional[str] = None
        self._manual_until: Optional[float] = None
        self._last_control_status: Optional[dict] = None
        self._alarm_callback = None
        self._last_watchdog_alarm = 0.0
        self._watchdog_failed = False
        self._curtailment_active = False
        self._curtailment_baseline_percent: Optional[float] = None
        # Statischer Nennwert aus BAT_SPECIFICATION. Er dient ausschließlich
        # der Diagnose und darf die effektive Modellkapazität nicht ersetzen.
        self._specified_capacity_wh_cache: Optional[float] = None

    # ------------------------------------------------------------------ #
    def _connect(self):
        if self._e3dc is not None:
            return self._e3dc
        from e3dc import E3DC  # lazy: nur wenn wirklich genutzt
        cfg_extra = {}
        # pye3dc erwartet für CONNECT_LOCAL: username/password (Portal-Login),
        # ipAddress und key (RSCP-Passwort, im E3DC unter Einstellungen gesetzt).
        self._e3dc = E3DC(
            E3DC.CONNECT_LOCAL,
            username=self.rc.username,
            password=self.rc.password,
            ipAddress=self.rc.host,
            key=self.rc.key,
            configuration=cfg_extra,
        )
        log.info("RSCP-Verbindung zum E3DC (%s) aufgebaut.", self.rc.host)
        return self._e3dc

    def close(self) -> None:
        # Watchdog stoppen und – falls Steuerung aktiv war – auf auto zurück,
        # damit der Akku nach dem Beenden nicht in einem Manuell-Modus hängt.
        if self._manual_timer is not None:
            self._manual_timer.cancel()
            self._manual_timer = None
        # Reihenfolge wie in set_control_enabled: ERST dem Watchdog den Modus
        # nehmen, dann stoppen, dann auto senden. Sonst kann ein Durchlauf, der
        # den Modus schon gelesen hat, ihn nach dem Auto-Befehl erneut senden.
        prior_mode = self._wd_mode
        self._wd_mode, self._wd_value = 0, 0
        self._wd_stop.set()
        if self._wd_thread is not None:
            self._wd_thread.join(timeout=2)
            self._wd_thread = None
        try:
            if self._e3dc is not None and prior_mode != 0:
                self._set_power(0, 0)
        except Exception as exc:  # pragma: no cover
            log.warning("RSCP: Akkumodus beim Beenden nicht zurueckgesetzt (%s) - der E3DC faellt nach ~10 s selbst auf auto.", exc)
        # Persistente Lade-/Entlade-Limits ausdrücklich freigeben – sie haben
        # keinen E3DC-Watchdog und blieben sonst nach dem Beenden unbegrenzt aktiv
        # (EMS_POWER_LIMITS_USED = false). Bewusst NUR an _limits_active gekoppelt,
        # NICHT an control_enabled: schlug eine Freigabe beim Deaktivieren fehl
        # (control_enabled bereits False, _limits_active aber noch True), müssen
        # die Limits hier trotzdem gelöst werden – sonst blieben sie für immer aktiv.
        try:
            if self._e3dc is not None and self._limits_active:
                self._set_limits(False)
                log.info("RSCP: Lade-/Entlade-Limits beim Beenden freigegeben "
                         "(EMS_POWER_LIMITS_USED=false).")
        except Exception as exc:  # pragma: no cover
            log.warning("RSCP: Lade-/Entlade-Limits beim Beenden nicht freigegeben (%s).", exc)
        # PV-Derating ist persistent. Auch bei Fehlern in der restlichen
        # Steuerung beim sauberen Beenden immer auf den gemerkten Normalwert.
        try:
            # Nur an _curtailment_active gekoppelt (wie die Limits): wurde der
            # Schalter zur Laufzeit abgestellt, bliebe die Grenze sonst stehen.
            if self._e3dc is not None and self._curtailment_active:
                self._set_derate_percent(self._normal_derate_percent())
                self._curtailment_active = False
                self._merker_loeschen()
                log.info("RSCP: PV-Abregelung beim Beenden aufgehoben.")
        except Exception as exc:  # pragma: no cover
            log.warning("RSCP: PV-Abregelung beim Beenden nicht aufhebbar (%s).", exc)
        try:
            if self._e3dc is not None and hasattr(self._e3dc, "disconnect"):
                self._e3dc.disconnect()
        except Exception as exc:  # pragma: no cover
            log.debug("RSCP-Verbindung nicht sauber getrennt: %s", exc)
        self._e3dc = None

    # ------------------------------------------------------------------ #
    @staticmethod
    def _number(value) -> Optional[float]:
        """RSCP-Zahlen defensiv normalisieren; Fehler-/NaN-Werte werden None."""
        try:
            value = float(value)
            return value if pd.notna(value) else None
        except (TypeError, ValueError):
            return None

    @classmethod
    def _select_operational_soc(cls, ems_soc, battery: dict) -> tuple[
            Optional[float], str]:
        """BAT_RSOC bevorzugen, sofern Wert und Bezugsverhältnis plausibel sind.

        BAT_RSOC ist der feine operative SoC. Das Verhältnis aus
        BAT_USABLE_REMAINING_CAPACITY/BAT_USABLE_CAPACITY ist eine unabhängige
        Plausibilisierung aus derselben RSCP-Antwort. Fehlen diese Werte, muss
        BAT_RSOC zur ganzzahligen EMS-Sicht passen; andernfalls bleibt
        EMS_BAT_SOC der sichere Fallback.
        """
        ems = cls._number(ems_soc)
        rsoc = cls._number(battery.get("soc_float"))
        ems_ok = ems is not None and 0.0 <= ems <= 100.0
        rsoc_ok = rsoc is not None and 0.0 <= rsoc <= 100.0
        usable = cls._number(battery.get("usable_capacity_ah"))
        remaining = cls._number(battery.get("usable_remaining_capacity_ah"))
        ratio_ok = False
        if (rsoc_ok and usable is not None and usable > 0.0
                and remaining is not None and 0.0 <= remaining <= usable * 1.01):
            ratio = 100.0 * remaining / usable
            ratio_ok = abs(rsoc - ratio) <= 0.5
        agrees = ems_ok and rsoc_ok and abs(rsoc - ems) <= 1.5
        if rsoc_ok and (ratio_ok or agrees or not ems_ok):
            return rsoc, "BAT_RSOC"
        if ems_ok:
            return ems, "EMS_BAT_SOC"
        return None, "unavailable"

    @staticmethod
    def _read_battery_state(e) -> dict:
        """Feine SoC-/Kapazitätswerte ohne den teuren DCB-Komplettabruf lesen."""
        from e3dc._rscpLib import rscpFindTagIndex
        from e3dc._rscpTags import RscpTag, RscpType

        req = e.sendRequest((RscpTag.BAT_REQ_DATA, RscpType.Container, [
            (RscpTag.BAT_INDEX, RscpType.Uint16, 0),
            (RscpTag.BAT_REQ_RSOC, RscpType.NoneType, None),
            (RscpTag.BAT_REQ_RSOC_REAL, RscpType.NoneType, None),
            (RscpTag.BAT_REQ_USABLE_CAPACITY, RscpType.NoneType, None),
            (RscpTag.BAT_REQ_USABLE_REMAINING_CAPACITY,
             RscpType.NoneType, None),
            (RscpTag.BAT_REQ_FCC, RscpType.NoneType, None),
            (RscpTag.BAT_REQ_RC, RscpType.NoneType, None),
            (RscpTag.BAT_REQ_MODULE_VOLTAGE, RscpType.NoneType, None),
            (RscpTag.BAT_REQ_CURRENT, RscpType.NoneType, None),
        ]), keepAlive=True)

        def value(tag):
            return E3DCLink._number(rscpFindTagIndex(req, tag))

        return {
            "soc_float": value(RscpTag.BAT_RSOC),
            "rsoc_real_percent": value(RscpTag.BAT_RSOC_REAL),
            "usable_capacity_ah": value(RscpTag.BAT_USABLE_CAPACITY),
            "usable_remaining_capacity_ah":
                value(RscpTag.BAT_USABLE_REMAINING_CAPACITY),
            "full_charge_capacity_ah": value(RscpTag.BAT_FCC),
            "remaining_capacity_ah": value(RscpTag.BAT_RC),
            "battery_voltage_v": value(RscpTag.BAT_MODULE_VOLTAGE),
            "battery_current_a": value(RscpTag.BAT_CURRENT),
        }

    def _map_live(self, poll: dict, battery: Optional[dict] = None) -> dict:
        """pye3dc.poll() -> interne Einheiten (W, %).
        Gegen echte Hardware (pye3dc 0.10) verifiziert:
          production.solar (+ .add) = PV, consumption.house = Hauslast,
          consumption.battery = Akku (+ = Laden, - = Entladen),
          production.grid = Netz (+ = Bezug, - = Einspeisung).
        Zentralisiert, damit Abweichungen je Modell/Version hier korrigierbar."""
        prod = poll.get("production", {}) or {}
        cons = poll.get("consumption", {}) or {}
        gs = float(self.rc.grid_sign)
        bs = float(self.rc.batt_sign)
        grid = prod.get("grid")
        batt = cons.get("battery")
        pv = (prod.get("solar") or 0.0) + (prod.get("add") or 0.0)
        battery = dict(battery or {})
        ems_soc = self._number(poll.get("stateOfCharge"))
        soc, source = self._select_operational_soc(ems_soc, battery)
        battery.update({
            "soc_percent": soc,
            "soc_ems_percent": ems_soc,
            "soc_source": source,
            "specified_capacity_wh": self._specified_capacity_wh_cache,
            "pv_w": pv,
            "house_load_w": cons.get("house"),
            "grid_w": (gs * grid if grid is not None else None),
            "battery_w": (bs * batt if batt is not None else None),
            "wallbox_w": cons.get("wallbox"),
        })
        return battery

    def read_live(self, force: bool = False) -> Optional[dict]:
        """Aktuelle Werte (gecacht je Zyklus). None bei Fehler."""
        if self._live_cache is not None and not force:
            return self._live_cache
        try:
            with self._lock:
                e = self._connect()
                poll = e.poll()
                try:
                    battery = self._read_battery_state(e)
                except Exception as exc:
                    # Der etablierte EMS_BAT_SOC-Pfad muss bei einem älteren
                    # Batteriecontroller oder einzelnen Tagfehlern weiterlaufen.
                    log.debug("RSCP BAT_RSOC nicht lesbar – nutze EMS_BAT_SOC (%s).",
                              exc)
                    battery = {}
            self._live_cache = self._map_live(poll, battery)
            self._merke_akkufluss(self._live_cache.get("battery_w"))
            return self._live_cache
        except Exception as exc:
            log.warning("RSCP read_live fehlgeschlagen (%s).", exc)
            return None

    def read_strings(self) -> dict:
        """DC-Leistung je PV-Strang, ``{Index: Watt}``. Leer, wenn das Geraet
        keine Strangwerte liefert.

        ``poll()`` fasst alle Straenge zu einem Wert zusammen
        (``production.solar``). Getrennt sind sie nur ueber die PVI-Daten zu
        bekommen - und erst getrennt lassen sich Ausrichtung und Neigung je Feld
        bestimmen. Aus der Summenkurve ist das unterbestimmt: sechs Parameter
        gegen eine Kurve, jeder Tag liefert eine andere Geometrie.

        Kostet einen eigenen RSCP-Aufruf (~60 ms), deshalb NICHT im 5-s-Takt des
        Watchdogs aufrufen.
        """
        try:
            with self._lock:
                daten = self._connect().get_pvis_data(keepAlive=True)
        except Exception as exc:
            log.debug("RSCP-Strangwerte nicht lesbar (%s).", exc)
            return {}
        out: dict = {}
        for pvi in (daten if isinstance(daten, list) else [daten]):
            if not isinstance(pvi, dict):
                continue
            for key, wert in (pvi.get("strings") or {}).items():
                try:
                    index, leistung = int(key), float(wert.get("power"))
                except (TypeError, ValueError, AttributeError):
                    continue
                if np.isfinite(leistung):
                    out[index] = out.get(index, 0.0) + leistung
        return out

    def read_system_limits(self) -> dict:
        """Statische Anlagengrenzen vom E3DC (einmalig beim Start) – nur die
        verlässlichen W-Werte aus get_system_info/get_power_settings. Die
        Kapazitätsfelder aus get_battery_data sind mehrdeutig (Ah/kWh) und
        werden bewusst NICHT verwendet. Rückgabe: {config-Feld: W}."""
        with self._lock:
            e = self._connect()
            info = e.get_system_info() or {}
            ps = e.get_power_settings() or {}
            cap = self._specified_capacity_wh(e)
            self._specified_capacity_wh_cache = cap
        out: dict = {}
        if cap:
            out["capacity_wh"] = cap
        if info.get("maxAcPower"):
            out["inverter_max_ac_power_w"] = float(info["maxAcPower"])
        if info.get("maxBatChargePower"):
            out["max_charge_w"] = float(info["maxBatChargePower"])
        if info.get("maxBatDischargePower"):
            out["max_discharge_w"] = float(info["maxBatDischargePower"])
        if ps.get("dischargeStartPower") is not None:
            out["min_discharge_w"] = float(ps["dischargeStartPower"])
        return out

    @staticmethod
    def _specified_capacity_wh(e):
        """Nominale Akkukapazität (Wh) aus BAT_SPECIFICATION -> BAT_SPECIFIED_CAPACITY.
        Verlässlich in Wh; die usable-Felder aus get_battery_data sind Ah-basiert
        und daher mehrdeutig. None bei Fehler."""
        try:
            from e3dc._rscpLib import rscpFindTag, rscpFindTagIndex
            from e3dc._rscpTags import RscpTag, RscpType
            req = e.sendRequest((RscpTag.BAT_REQ_DATA, RscpType.Container, [
                (RscpTag.BAT_INDEX, RscpType.Uint16, 0),
                (RscpTag.BAT_REQ_SPECIFICATION, RscpType.NoneType, None),
            ]), keepAlive=True)
            spec = rscpFindTag(req, "BAT_SPECIFICATION")
            cap = float(rscpFindTagIndex(spec, "BAT_SPECIFIED_CAPACITY"))
            return cap if cap > 0 else None
        except Exception:
            return None

    @staticmethod
    def _house_load_w(x: dict) -> float:
        """Hauslast (W) aus den Energie-Aggregaten eines 15-min-Fensters.
        Energiebilanz (Wh/15min -> W, *4):
          Last = PV + Akku-Entladung + Netzbezug - Akku-Ladung - Einspeisung.
        (Gegen InfluxDB verifiziert: Bias ~-44 W, Fenster-MAE ~520 W - mittelt
        sich in der Ähnliche-Tage-Prognose heraus.)"""
        wh = (x.get("solarProduction", 0.0) + x.get("bat_power_out", 0.0)
              + x.get("grid_power_out", 0.0) - x.get("bat_power_in", 0.0)
              - x.get("grid_power_in", 0.0))
        return max(0.0, wh * 4.0)

    def read_house_load_15min(self, start, end) -> Dict[str, float]:
        """15-min-Hauslast (W) je Fenster in [start, end) als {UTC-ISO -> W}.
        Ein RSCP-Aufruf je 15-min-Fenster -> Zeitraum bewusst begrenzen
        (Backfill: eigenes Skript; zyklisch: nur wenige Fenster)."""
        out: Dict[str, float] = {}
        tz = self.cfg.general.timezone
        t = floor_time(start, "15min")
        end = floor_time(end, "15min")
        # In Ortszeit iterieren (tz-aware sicherstellen), damit die DST-korrekte
        # Verschiebung je Slot bestimmt werden kann.
        t = (t.tz_localize(tz) if t.tz is None else t.tz_convert(tz))
        end = (end.tz_localize(tz) if end.tz is None else end.tz_convert(tz))
        while t < end:
            # Die Wandzeit-API hat keinen Offset/Fold-Parameter. Beide
            # 02-Uhr-Stunden wuerden dieselbe Abfrage erzeugen; keine Energie
            # doppelt als zwei verschiedene UTC-Fenster verbuchen.
            if ambiguous_wall_time(t):
                log.debug("RSCP Hauslast %s: doppelte Ortszeit nicht eindeutig lesbar.", t)
                t += pd.Timedelta(minutes=15)
                continue
            # Die E3DC-Historien-DB (get_db_data_timestamp) liegt in ORTSZEIT: sie
            # interpretiert den übergebenen Epoch als lokale Wandzeit. Ein echter
            # UTC-Epoch liefert das Fenster daher um den Zeitzonen-Offset verschoben
            # (im Sommer +2 h) -> Verbrauchsspitzen landen 2 h zu spät. Korrektur:
            # den Offset aufaddieren (DST-sicher via utcoffset). Der Speicher-
            # Schlüssel bleibt die ECHTE UTC-Zeit des Slots.
            local_epoch = int(t.timestamp() + t.utcoffset().total_seconds())
            try:
                with self._lock:
                    e = self._connect()
                    d = e.get_db_data_timestamp(
                        startTimestamp=local_epoch, timespanSeconds=900,
                        keepAlive=True)
            except Exception as exc:  # pragma: no cover
                log.debug("RSCP Hauslast %s nicht lesbar (%s).", t, exc)
                t += pd.Timedelta(minutes=15)
                continue
            if d:
                w = self._house_load_w(d)
                # Unfertige E3DC-Aggregate können eine negative Bilanz liefern,
                # die _house_load_w defensiv zu 0 begrenzt. Ein echter Haushalt
                # hat hier keine exakt 0 W; nicht persistieren, sondern beim
                # überlappenden Folgelauf mit dem finalen Wert nachholen.
                if w > 0.0:
                    out[t.tz_convert("UTC").isoformat()] = w
                else:
                    log.debug("RSCP Hauslast %s noch unplausibel (%.0f W) – "
                              "wird später erneut gelesen.", t, w)
            t += pd.Timedelta(minutes=15)
        return out

    def read_energy_15min(self, start, end) -> Dict[str, dict]:
        """Gemessene 15-min-Energieaggregate je Fenster in [start, end) als
        {UTC-ISO -> {pv_wh, load_wh, bat_in_wh, bat_out_wh, grid_import_wh,
        grid_export_wh}}. Grundlage der Ersparnis-Gegenprüfung gegen die echten
        Zählerwerte (savings_check.py). Ein RSCP-Aufruf je Fenster -> Zeitraum
        begrenzen. Vorzeichen wie in _house_load_w: grid_power_out=Netzbezug,
        grid_power_in=Einspeisung, bat_power_in=Laden, bat_power_out=Entladen."""
        out: Dict[str, dict] = {}
        tz = self.cfg.general.timezone
        t = floor_time(start, "15min")
        end = floor_time(end, "15min")
        t = (t.tz_localize(tz) if t.tz is None else t.tz_convert(tz))
        end = (end.tz_localize(tz) if end.tz is None else end.tz_convert(tz))
        while t < end:
            if ambiguous_wall_time(t):
                log.debug("RSCP Energie %s: doppelte Ortszeit nicht eindeutig lesbar.", t)
                t += pd.Timedelta(minutes=15)
                continue
            local_epoch = int(t.timestamp() + t.utcoffset().total_seconds())
            try:
                with self._lock:
                    e = self._connect()
                    d = e.get_db_data_timestamp(
                        startTimestamp=local_epoch, timespanSeconds=900,
                        keepAlive=True)
            except Exception as exc:  # pragma: no cover
                log.debug("RSCP Energie %s nicht lesbar (%s).", t, exc)
                t += pd.Timedelta(minutes=15)
                continue
            if d:
                pv = float(d.get("solarProduction", 0.0))
                bat_in = float(d.get("bat_power_in", 0.0))
                bat_out = float(d.get("bat_power_out", 0.0))
                grid_imp = float(d.get("grid_power_out", 0.0))
                grid_exp = float(d.get("grid_power_in", 0.0))
                load = pv + bat_out + grid_imp - bat_in - grid_exp
                # Unfertige Aggregate liefern eine unplausible (negative) Bilanz;
                # überspringen und beim überlappenden Folgelauf nachholen.
                if load > 0.0:
                    out[t.tz_convert("UTC").isoformat()] = {
                        "pv_wh": pv, "load_wh": load, "bat_in_wh": bat_in,
                        "bat_out_wh": bat_out, "grid_import_wh": grid_imp,
                        "grid_export_wh": grid_exp}
            t += pd.Timedelta(minutes=15)
        return out

    def read_energy_total(self, start, end) -> Optional[dict]:
        """Summierte E3/DC-Zaehlerenergie fuer einen Zeitraum in Wh.

        Anders als ``read_energy_15min`` ist dafuer nur ein RSCP-Aufruf noetig;
        ideal fuer die laufend aktualisierten Tageswerte im Dashboard.
        """
        tz = self.cfg.general.timezone
        start = pd.Timestamp(start)
        end = pd.Timestamp(end)
        start = (start.tz_localize(tz) if start.tz is None else start.tz_convert(tz))
        end = (end.tz_localize(tz) if end.tz is None else end.tz_convert(tz))
        span = max(1, int((end - start).total_seconds()))
        local_epoch = int(start.timestamp() + start.utcoffset().total_seconds())
        try:
            with self._lock:
                e = self._connect()
                d = e.get_db_data_timestamp(
                    startTimestamp=local_epoch, timespanSeconds=span,
                    keepAlive=True)
        except Exception as exc:  # pragma: no cover
            log.debug("RSCP Tagesenergie nicht lesbar (%s).", exc)
            return None
        if not d:
            return None
        pv = float(d.get("solarProduction", 0.0) or 0.0)
        bat_in = float(d.get("bat_power_in", 0.0) or 0.0)
        bat_out = float(d.get("bat_power_out", 0.0) or 0.0)
        grid_imp = float(d.get("grid_power_out", 0.0) or 0.0)
        grid_exp = float(d.get("grid_power_in", 0.0) or 0.0)
        balance_load = pv + bat_out + grid_imp - bat_in - grid_exp
        reported_load = float(d.get("consumption", 0.0) or 0.0)
        load = reported_load if reported_load > 0.0 else balance_load
        residual = (balance_load - reported_load
                    if reported_load > 0.0 else None)
        # DC-PV-/Batteriezähler und AC-Haus-/Netzzähler schließen wegen der
        # Wechselrichterverluste nicht exakt. Bis 5 % des Energiedurchsatzes
        # gelten daher als plausibel; größere Abweichungen weisen auf fehlende
        # oder inkonsistente Aggregate hin.
        scale = max(1000.0, abs(pv) + abs(grid_imp) + abs(bat_out))
        balance_ok = (abs(residual) <= max(250.0, 0.05 * scale)
                      if residual is not None else None)
        return {"pv_wh": pv, "load_wh": max(0.0, load),
                "bat_in_wh": bat_in, "bat_out_wh": bat_out,
                "grid_import_wh": grid_imp, "grid_export_wh": grid_exp,
                "balance_load_wh": max(0.0, balance_load),
                "balance_residual_wh": residual, "balance_ok": balance_ok,
                "start": start.isoformat(), "end": end.isoformat()}

    def set_control_enabled(self, enabled: bool) -> dict:
        """Automatische RSCP-Steuerung sicher ein-/ausschalten.

        Beim Ausschalten werden laufende Watchdog-Modi und persistente
        SmartPower-Limits sofort freigegeben, bevor das Laufzeitflag faellt.
        """
        enabled = bool(enabled)
        if enabled:
            self.rc.control_enabled = True
            return {"enabled": True, "released": False,
                    "message": "Automatische E3/DC-Steuerung ist aktiviert."}
        with self._manual_lock:
            if self._manual_timer is not None:
                self._manual_timer.cancel()
                self._manual_timer = None
            self._manual_active = False
            self._manual_action = None
            self._manual_until = None
            prior_mode = self._wd_mode
            # Reihenfolge ist sicherheitskritisch: erst den Modus auf auto setzen
            # UND den Watchdog stoppen, DANN den Auto-Befehl senden. Sonst kann
            # der Watchdog-Loop einen kurz zuvor gelesenen Manuell-Modus (z.B.
            # Entladen) nach dem Umschalten erneut senden -> der Akku liefe bis
            # zu einem Resend-Intervall (~10 s) nach dem Ausschalten weiter.
            self._wd_mode, self._wd_value = 0, 0
            self._wd_stop.set()
            if self._wd_thread is not None:
                self._wd_thread.join(timeout=2)
                self._wd_thread = None
            wd_released = False
            if prior_mode != 0:
                self._set_power(0, 0)          # als letzter Befehl -> auto
                wd_released = True
            rc = self._set_limits(False)
            for _ in range(2):                 # Freigabe hat keinen Watchdog:
                if rc != -1:                   # bei Fehler erneut versuchen
                    break
                rc = self._set_limits(False)
            released = wd_released or (rc != -1)
            self._befehl_bis = None
            if self._curtailment_active:
                # Sonst bliebe die Grenze bis zum Dienstende stehen: nach dem
                # Abschalten ruft niemand mehr apply_pv_curtailment auf.
                self._abregelung_loesen("Abschalten der Steuerung")
            verification = self._verify_limits(
                False, self.cfg.house_battery.max_dc_charge_w,
                self.cfg.house_battery.max_discharge_w, "disabled", force=True)
            self.rc.control_enabled = False
            if verification.get("ok") is not True:
                # Frueher blieb es bei "close() gibt sie beim Beenden frei" -
                # also womoeglich Wochen spaeter. Der Watchdog-Thread versucht
                # die Freigabe jetzt weiter (siehe _pruefe_ablauf).
                self._limits_active = True
                self._ablauf_offen = True
                self._befehl_bis = time.monotonic() + ABLAUF_WIEDERHOLUNG_S
                self._ensure_watchdog()
                log.warning("RSCP: Steuerung deaktiviert, aber Limit-Freigabe "
                            "NICHT bestätigt – wird alle %.0f s erneut versucht.",
                            ABLAUF_WIEDERHOLUNG_S)
        confirmed = verification.get("ok") is True
        message = ("E3/DC-Steuerung deaktiviert; Limits bestätigt freigegeben."
                   if confirmed else
                   "E3/DC-Steuerung deaktiviert, aber Freigabe nicht bestätigt.")
        return {"enabled": False, "released": released,
                "verified": confirmed, "control_status": verification,
                "message": message}

    # ---- Steuerung ---------------------------------------------------- #
    def _set_power(self, mode: int, value: int) -> None:
        """Roh-Befehl EMS_REQ_SET_POWER (verifiziert: 0=auto, 1=idle, 2=Entladen,
        3=Laden (PV), 4=Netzladen; Wert = Gesamt-Leistung, PV zuerst, Netz für den Rest)."""
        from e3dc._rscpTags import RscpTag, RscpType
        with self._lock:
            e = self._connect()
            e.sendRequest((RscpTag.EMS_REQ_SET_POWER, RscpType.Container, [
                (RscpTag.EMS_REQ_SET_POWER_MODE, RscpType.UChar8, int(mode)),
                (RscpTag.EMS_REQ_SET_POWER_VALUE, RscpType.Int32, int(value))]),
                keepAlive=True)

    def _set_limits(self, enable: bool, max_charge=None, max_discharge=None) -> int:
        """Persistente SmartPower-Lade-/Entlade-BEGRENZUNG.

        enable=True setzt zugleich EMS_POWER_LIMITS_USED=true – ohne dieses Flag
        ignoriert der E3DC die gesetzten Max-Werte. enable=False gibt die Grenzen
        wieder frei (EMS_POWER_LIMITS_USED=false). Es gibt KEINEN Watchdog wie bei
        Mode 3/4: die Grenze bleibt bis zum ausdrücklichen Zurücksetzen aktiv
        (deshalb Freigabe in close()). Rückgabe von pye3dc: 0=ok, 1=Wert
        angepasst (nicht-optimal), -1=Fehler."""
        previous_active = self._limits_active
        if enable:
            # VOR dem Senden: wirft der Aufruf, kann das Limit trotzdem am
            # Geraet stehen. Befehlsablauf und close() geben es nur frei, wenn
            # dieses Flag gesetzt ist.
            self._limits_active = True
        with self._lock:
            e = self._connect()
            rc = e.set_power_limits(
                enable=bool(enable),
                max_charge=(int(max_charge) if enable else None),
                max_discharge=(int(max_discharge) if enable else None),
                keepAlive=True)
        rc = 0 if rc is None else int(rc)
        if not enable:
            # Nur eine BESTAETIGTE Freigabe loescht das Flag.
            self._limits_active = (False if rc != -1 else previous_active)
        if enable and rc == -1:
            log.warning("RSCP: Lade-/Entlade-Limit vom E3DC NICHT übernommen "
                        "(EMS_POWER_LIMITS_USED) – Begrenzung greift evtl. nicht.")
        return rc

    def release_stale_limits(self) -> dict:
        """Beim Dienststart: Limits freigeben, die ein Vorgaenger hinterliess.

        Nach SIGKILL, Stromausfall oder einem Watchdog-Abbruch von systemd
        stehen die SmartPower-Limits des alten Prozesses noch am E3DC. Der neue
        Prozess beginnt mit ``_limits_active = False`` - Befehlsablauf und
        ``close()`` sehen sie also nicht, und kommt kein Zyklus bis zur
        Steuerung (Plan unzulaessig, Zyklus scheitert), bleiben sie stehen.

        Nur mit eingeschalteter Steuerung: sonst gehoert das Geraet nicht dem
        EMS. Rueckgabe ``found``: True/False, None = nicht geprueft."""
        if not self.rc.control_enabled:
            return {"found": None, "released": False}
        with self._manual_lock:
            if not self.rc.control_enabled or self._manual_active:
                return {"found": None, "released": False}
            try:
                actual = self.read_control_limits()
            except Exception as exc:
                log.warning("RSCP: Limits beim Start nicht lesbar (%s) - ein "
                            "Rest des Vorgaengers bliebe unbemerkt.",
                            rscp_ursache(exc))
                return {"found": None, "released": False}
            if not actual["power_limits_used"]:
                return {"found": False, "released": False}
            self._limits_active = True
            released = False
            try:
                released = self._set_limits(False) != -1
            except Exception as exc:
                log.warning("RSCP: Limits des Vorgaengers nicht freigegeben "
                            "(%s).", rscp_ursache(exc))
            if released:
                log.warning(
                    "RSCP: beim Start aktive SmartPower-Limits vorgefunden "
                    "(Laden≤%s W, Entladen≤%s W) und freigegeben - Rest eines "
                    "nicht sauber beendeten Laufs.",
                    actual.get("max_charge_w"), actual.get("max_discharge_w"))
            else:
                # Der Watchdog-Thread versucht es weiter (siehe _pruefe_ablauf).
                self._ablauf_offen = True
                self._befehl_bis = time.monotonic() + ABLAUF_WIEDERHOLUNG_S
                self._ensure_watchdog()
            return {"found": True, "released": released, "actual": actual}

    def read_control_limits(self) -> dict:
        """Die aktuell am E3DC wirksamen SmartPower-Limits zurücklesen."""
        with self._lock:
            e = self._connect()
            settings = e.get_power_settings(keepAlive=True) or {}
        return {
            "power_limits_used": bool(settings.get("powerLimitsUsed")),
            "max_charge_w": (None if settings.get("maxChargePower") is None
                             else float(settings["maxChargePower"])),
            "max_discharge_w": (None if settings.get("maxDischargePower") is None
                                else float(settings["maxDischargePower"])),
        }

    # ---- Merker der PV-Abregelung ------------------------------------- #
    # Die PV-Grenze steht dauerhaft am E3DC. Nach einem harten Prozessende
    # (SIGKILL, Stromausfall, Watchdog-Abbruch) beginnt der neue Prozess mit
    # _curtailment_active = False - und merkte sich den liegengebliebenen
    # Wert beim ersten Zugriff sogar als "Normalwert". Am Geraet ist ein Rest
    # des EMS nicht von einer fremden Grenze (70-%-Regel des Installateurs) zu
    # unterscheiden; das kann nur ein Merker auf der Platte.
    def _merker_pfad(self) -> Optional[str]:
        return getattr(self.rc, "curtailment_state_path", None) or None

    def _merker_setzen(self, normal_percent: float) -> None:
        pfad = self._merker_pfad()
        if not pfad:
            return
        try:
            verzeichnis = os.path.dirname(os.path.abspath(pfad)) or "."
            fd, tmp = tempfile.mkstemp(prefix=".e3dc_abregelung-",
                                       suffix=".tmp", dir=verzeichnis)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump({"active": True,
                               "baseline_percent": float(normal_percent),
                               "ts": pd.Timestamp.now(tz="UTC").isoformat()},
                              fh)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, pfad)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
        except Exception as exc:
            log.warning("RSCP: Merker der PV-Abregelung nicht schreibbar (%s) "
                        "- nach einem harten Prozessende bliebe die Grenze "
                        "unbemerkt.", exc)

    def _merker_loeschen(self) -> None:
        pfad = self._merker_pfad()
        if not pfad:
            return
        try:
            os.unlink(pfad)
        except FileNotFoundError:
            pass
        except OSError as exc:
            log.warning("RSCP: Merker der PV-Abregelung nicht loeschbar (%s).",
                        exc)

    def adopt_stale_curtailment(self) -> dict:
        """Beim Dienststart: eine PV-Grenze uebernehmen, die ein nicht sauber
        beendeter Vorgaenger gesetzt hat. Sie gilt dann als aktiv und wird vom
        naechsten Zyklus, vom Befehlsablauf oder von ``close()`` aufgehoben.

        Rueckgabe ``found``: True/False, None = nicht geprueft."""
        pfad = self._merker_pfad()
        if (not pfad or not self.rc.control_enabled
                or not self.rc.curtailment_control_enabled):
            return {"found": None}
        try:
            with open(pfad, encoding="utf-8") as fh:
                merker = json.load(fh)
        except FileNotFoundError:
            return {"found": False}
        except (OSError, ValueError) as exc:
            log.warning("RSCP: Merker der PV-Abregelung nicht lesbar (%s).", exc)
            return {"found": False}
        if not (isinstance(merker, dict) and merker.get("active")):
            return {"found": False}
        try:
            normal = float(merker.get("baseline_percent"))
        except (TypeError, ValueError):
            normal = float(self.rc.curtailment_normal_percent)
        if not 0.0 <= normal <= 100.0:
            normal = float(self.rc.curtailment_normal_percent)
        with self._manual_lock:
            self._curtailment_baseline_percent = normal
            self._curtailment_active = True
            self._frist_sichern()
        log.warning("RSCP: PV-Abregelung eines nicht sauber beendeten Laufs "
                    "vorgefunden (gesetzt %s) - wird auf %.0f %% "
                    "zurückgenommen.", merker.get("ts"), normal)
        return {"found": True, "baseline_percent": normal}

    def read_curtailment(self) -> dict:
        """Aktuelle PV-Abregelgrenze direkt vom E3DC zurücklesen."""
        from e3dc._rscpTags import RscpTag
        with self._lock:
            e = self._connect()
            percent = float(e.sendRequestTag(
                RscpTag.EMS_REQ_DERATE_AT_PERCENT_VALUE, keepAlive=True))
            power = float(e.sendRequestTag(
                RscpTag.EMS_REQ_DERATE_AT_POWER_VALUE, keepAlive=True))
            peak = float(e.sendRequestTag(
                RscpTag.EMS_REQ_INSTALLED_PEAK_POWER, keepAlive=True))
            active = bool(e.sendRequestTag(
                RscpTag.EMS_REQ_IS_PV_DERATING, keepAlive=True))
        return {"percent": percent * 100.0, "power_w": power,
                "installed_peak_w": peak, "active": active}

    def _normal_derate_percent(self) -> float:
        value = (self._curtailment_baseline_percent
                 if self._curtailment_baseline_percent is not None
                 else float(self.rc.curtailment_normal_percent))
        return max(0.0, min(100.0, value))

    def _set_derate_percent(self, percent: float) -> None:
        """Persistente E3DC-PV-Grenze schreiben (Protokollwert 0..1)."""
        from e3dc._rscpTags import RscpTag, RscpType
        value = max(0.0, min(100.0, float(percent))) / 100.0
        with self._lock:
            e = self._connect()
            e.sendRequest((RscpTag.EMS_REQ_SET_DERATE_PERCENT,
                           RscpType.Float32, value), keepAlive=True)

    def _curtailment_inverter_handled(self, row) -> bool:
        """Wird die geplante Abregelung ohnehin PHYSISCH vom Wechselrichter
        erledigt – also ohne steuerbaren Aktor? Zwei Fälle (wie in
        executability.py): (a) inhärentes WR-Clipping oberhalb der AC-Nenn-
        leistung (PV kann gar nicht voll umgewandelt werden), (b) statische
        Einspeisegrenze erreicht (der Limiter kappt bis auf max_export_w). Dann
        ist die Abregelung automatisch und KEIN Steuer-Ausfall."""
        curt = max(0.0, float(row.get("pv_curtail_w", 0.0) or 0.0))
        pv = max(0.0, float(row.get("pv_w", 0.0) or 0.0))
        inherent_clip = max(0.0, pv - float(self.cfg.inverter.max_ac_power_w))
        if curt <= inherent_clip + 5.0:
            return True
        cap = self.cfg.inverter.max_export_w
        if cap is not None:
            export = max(0.0, float(row.get("grid_export_w", 0.0) or 0.0))
            if export >= float(cap) - 5.0:
                return True
        return False

    def apply_pv_curtailment(self, row) -> dict:
        """Plan-Abregelung real setzen, zurücklesen und außerhalb des Slots lösen."""
        # Unter derselben Sperre wie set_control_enabled: sonst setzt ein
        # Zyklus, der den Schalter vor dem Abschalten las, die Grenze danach
        # noch - und niemand hebt sie mehr auf.
        with self._manual_lock:
            return self._apply_pv_curtailment(row)

    def _apply_pv_curtailment(self, row) -> dict:
        requested_w = max(0.0, float(row.get("pv_curtail_w", 0.0)))
        if (requested_w > 5.0 and self.rc.curtailment_control_enabled
                and not self.rc.control_enabled):
            # Eine NEUE Grenze nur mit eingeschalteter Steuerung; das Aufheben
            # einer bestehenden (requested_w = 0) bleibt immer moeglich.
            return self._control_status(
                None, "disabled", "pv_curtailment",
                "E3DC-Steuerung ist deaktiviert.")
        if not self.rc.curtailment_control_enabled:
            if requested_w > 5.0 and not self._curtailment_inverter_handled(row):
                return self._control_status(
                    False, "curtailment_unavailable", "pv_curtailment",
                    "PV-Abregelung geplant, aber E3DC-Abregelsteuerung ist deaktiviert.",
                    expected={"curtail_w": round(requested_w)})
            return self._control_status(
                None, "not_required", "pv_curtailment",
                "Keine aktive PV-Abregelung erforderlich (WR erledigt sie physisch)."
                if requested_w > 5.0 else
                "Keine aktive PV-Abregelung erforderlich.")
        if requested_w <= 5.0 and not self._curtailment_active:
            return self._control_status(
                None, "not_required", "pv_curtailment",
                "Keine aktive PV-Abregelung erforderlich.")
        try:
            before = self.read_curtailment()
            if self._curtailment_baseline_percent is None:
                # Nur einen plausiblen ungedrosselten Zustand als Baseline
                # merken; eine bereits extern gesetzte Grenze nicht überschreiben.
                configured = float(self.rc.curtailment_normal_percent)
                self._curtailment_baseline_percent = (
                    before["percent"] if not before["active"] else configured)
            normal = self._normal_derate_percent()
            if requested_w <= 5.0:
                target = normal
            else:
                peak_w = before.get("installed_peak_w") or 0.0
                if peak_w <= 0.0:
                    raise RuntimeError("installierte PV-Spitzenleistung nicht lesbar")
                # available_w = freizugebende PV-Leistung, aus der PROGNOSE-PV des
                # Plans (row["pv_w"]) - nicht aus der Momentanmessung. Bewusst:
                # das Derating-Cap wird jeden Zyklus (~15 min) mit frischer
                # Prognose neu gesetzt, was Prognosefehler eng begrenzt; die
                # Momentan-PV wäre sub-slot-verrauscht und würde das Cap
                # zappeln lassen. Weicht die Ist-PV stark ab, korrigiert der
                # nächste Zyklus - Restdivergenz ist auf ein Slotintervall begrenzt.
                available_w = max(0.0, float(row.get("pv_w", 0.0)) - requested_w)
                target = min(normal, 100.0 * available_w / peak_w)
            tolerance = max(
                0.0, float(self.rc.curtailment_verify_tolerance_percent))
            if target < normal - tolerance:
                # VOR dem Schreiben: stirbt der Prozess danach hart, weiss
                # der naechste trotzdem, dass die Grenze vom EMS stammt.
                self._merker_setzen(normal)
            self._set_derate_percent(target)
            after = self.read_curtailment()
            if abs(after["percent"] - target) > tolerance:
                # Zustand unklar: beim naechsten Mal wieder aufheben.
                self._curtailment_active = True
                return self._control_status(
                    False, "curtailment_mismatch", "pv_curtailment",
                    f"PV-Grenze Soll {target:.1f} %, Ist {after['percent']:.1f} %.",
                    expected={"percent": round(target, 2)}, actual=after)
            self._curtailment_active = target < normal - tolerance
            if not self._curtailment_active:
                self._merker_loeschen()
            return self._control_status(
                True, "curtailment_confirmed", "pv_curtailment",
                f"E3DC bestätigt PV-Grenze {after['percent']:.1f} %.",
                expected={"percent": round(target, 2)}, actual=after)
        except Exception as exc:
            # NICHT auf False: hierher kommt nur, wer eine Grenze setzen oder
            # aufheben wollte. Ob sie am Geraet steht, ist jetzt unbekannt
            # ("Max retries" auch bei angekommenen Befehlen, gescheiterte
            # Kontroll-Lesung). Mit False gaeben der naechste Zyklus, der
            # Befehlsablauf und close() sie nie wieder frei - die PV bliebe
            # still gedrosselt.
            self._curtailment_active = True
            return self._control_status(
                False, "curtailment_write_failed", "pv_curtailment",
                f"E3DC-PV-Abregelung fehlgeschlagen: {exc}",
                expected={"curtail_w": round(requested_w)})

    def _control_status(self, ok, state: str, mode: str, message: str,
                        expected=None, actual=None) -> dict:
        status = {
            "ok": ok, "state": state, "mode": mode, "message": message,
            "expected": expected or {}, "actual": actual or {},
            "checked_at": pd.Timestamp.now(tz="UTC").isoformat(),
        }
        self._last_control_status = status
        return status

    def _verify_limits(self, enabled: bool, max_charge: float,
                       max_discharge: float, mode: str,
                       force: bool = False) -> dict:
        expected = {
            "power_limits_used": bool(enabled),
            "max_charge_w": round(float(max_charge)),
            "max_discharge_w": round(float(max_discharge)),
        }
        if not self.rc.verify_control and not force:
            return self._control_status(
                None, "unverified", mode, "Befehl gesendet; Rücklesung deaktiviert.",
                expected=expected)
        tolerance = max(0.0, float(self.rc.control_verify_tolerance_w))
        actual, problems, last_exc = None, [], None
        # Direkt nach EMS_REQ_SET_POWER_SETTINGS liefert manche E3DC-Firmware
        # für wenige 100 ms noch powerLimitsUsed vom vorherigen Zustand. Bis zu
        # vier kurze Rücklesungen vermeiden diesen falschen Ausfallalarm, ohne
        # echte Schreib-/Übernahmefehler zu verdecken.
        for attempt in range(4):
            try:
                candidate = self.read_control_limits()
                candidate_problems = []
                if candidate["power_limits_used"] != bool(enabled):
                    candidate_problems.append(
                        f"Limit-Aktivierung Soll {enabled}, Ist "
                        f"{candidate['power_limits_used']}")
                if enabled:
                    for key, label in (("max_charge_w", "Laden"),
                                       ("max_discharge_w", "Entladen")):
                        value = candidate.get(key)
                        if value is None or abs(value - expected[key]) > tolerance:
                            candidate_problems.append(
                                f"{label} Soll {expected[key]:.0f} W, Ist "
                                f"{'unbekannt' if value is None else f'{value:.0f} W'}")
                actual, problems, last_exc = candidate, candidate_problems, None
                if not problems:
                    if attempt:
                        log.info("RSCP-Rücklesung nach %d Wiederholung(en) bestätigt.",
                                 attempt)
                    break
            except Exception as exc:
                last_exc = exc
            if attempt < 3:
                time.sleep(0.25)
        if actual is None:
            return self._control_status(
                False, "readback_failed", mode,
                f"E3DC-Limits konnten nicht zurückgelesen werden: {last_exc}",
                expected=expected)
        if problems:
            return self._control_status(
                False, "mismatch", mode, "; ".join(problems),
                expected=expected, actual=actual)
        if enabled:
            message = (f"E3DC bestätigt Laden≤{actual['max_charge_w']:.0f} W "
                       f"und Entladen≤{actual['max_discharge_w']:.0f} W.")
        else:
            message = "E3DC bestätigt: SmartPower-Limits sind freigegeben."
        return self._control_status(
            True, "confirmed", mode, message, expected=expected, actual=actual)

    def last_control_status(self) -> Optional[dict]:
        """Letztes Ergebnis der Schreib-/Rücklesekontrolle."""
        return dict(self._last_control_status) if self._last_control_status else None

    def set_alarm_callback(self, callback) -> None:
        """Alarmziel für asynchrone Watchdog-Ausfälle (z.B. MQTT) setzen."""
        self._alarm_callback = callback

    def _mode_effective(self, mode: int, value: int) -> bool:
        """Wirkt der gesetzte Modus noch? Gemessen am AKKUFLUSS, nicht am
        Sendeerfolg.

        Am 17.08.2026 quittierte der E3DC beim Netzladen (Mode 4) einzelne
        Watchdog-Sendungen mit "Max retries reached" - um 15:05 viermal in Folge,
        also ueber 30 s -, waehrend der Akku durchgehend mit dem Sollwert lud
        (+9516 W bei 9484 W Soll, ueber Minuten belegt). Ein fehlgeschlagener
        Sendeversuch ist damit KEIN Steuerausfall, und ein Fehleralarm darauf ist
        ein Fehlalarm. Erst wenn der Fluss dem gesetzten Modus widerspricht - oder
        gar nicht lesbar ist - ist die Steuerung wirklich weg.
        """
        try:
            live = self.read_live(force=True)
        except Exception:
            live = None
        # Der Verlauf zuerst: lehnt der E3DC eine Sendung ab (ALREADY_IN_USE),
        # scheitert oft auch die Lesung direkt danach. Das ist kein Beleg fuer
        # einen Ausfall, solange die letzten 60 s den Modus zeigen.
        batt = self._mittlerer_akkufluss()
        if batt is None:
            if not live or live.get("battery_w") is None:
                return False
            batt = float(live["battery_w"])
        schwelle = min(0.5 * abs(float(value)), WIRKSAM_AB_W)
        if mode == 1:                                   # halten
            return abs(batt) <= max(100.0, 0.1 * abs(float(value)))
        if mode == 2:                                   # entladen
            return batt <= -schwelle
        if mode in (3, 4):                              # laden (PV bzw. Netz)
            return batt >= schwelle
        return False

    def _merke_akkufluss(self, battery_w, jetzt: Optional[float] = None) -> None:
        if battery_w is None:
            return
        try:
            wert = float(battery_w)
        except (TypeError, ValueError):
            return
        verlauf = getattr(self, "_akkufluss", None)
        if verlauf is not None:
            verlauf.append((time.monotonic() if jetzt is None else jetzt, wert))

    def _mittlerer_akkufluss(self, jetzt: Optional[float] = None) -> Optional[float]:
        """Mittlerer Akkufluss der Live-Lesungen im Fenster, None ohne Werte."""
        jetzt = time.monotonic() if jetzt is None else jetzt
        werte = [w for t, w in list(getattr(self, "_akkufluss", ()))
                 if 0.0 <= jetzt - t <= AKKUFLUSS_FENSTER_S]
        return float(np.mean(werte)) if werte else None

    def _watchdog_loop(self) -> None:
        """Sendet aktiven Modus alle ~5 s neu (E3DC-Watchdog 10 s). Bei auto still."""
        gesehen, seit = None, time.monotonic()
        while not self._wd_stop.wait(WATCHDOG_RESEND_S):
            try:
                self._pruefe_ablauf()
            except Exception as exc:  # pragma: no cover - Schleife muss leben
                log.warning("RSCP: Ablaufprüfung fehlgeschlagen (%s).", exc)
            mode, value = self._wd_mode, self._wd_value
            if mode != gesehen:                 # Moduswechsel: Anlauf beginnt
                gesehen, seit = mode, time.monotonic()
            if mode in (1, 2, 3, 4):
                self._watchdog_senden(mode, value, time.monotonic() - seit)

    def _abregelung_loesen(self, anlass: str) -> bool:
        """Eine aktive PV-Abregelung auf den Normalwert zuruecksetzen."""
        try:
            # Direkt wie in close(): unabhaengig davon, ob die Abregel-
            # steuerung inzwischen per Config/Overlay abgeschaltet wurde.
            self._set_derate_percent(self._normal_derate_percent())
            self._curtailment_active = False
            self._merker_loeschen()
            log.info("RSCP: PV-Abregelung bei %s aufgehoben.", anlass)
            return True
        except Exception as exc:
            log.warning("RSCP: PV-Abregelung bei %s nicht gelöst (%s).",
                        anlass, rscp_ursache(exc))
            return False

    def _befehl_gueltigkeit_s(self) -> float:
        intervall = float(getattr(self.cfg.general, "run_interval_minutes", 15)
                          or 15) * 60.0
        return BEFEHL_GUELTIG_ZYKLEN * intervall + BEFEHL_KARENZ_S

    def _befristen(self, jetzt: Optional[float] = None) -> None:
        """Den soeben gesetzten Optimierer-Befehl befristen."""
        jetzt = time.monotonic() if jetzt is None else jetzt
        self._befehl_bis = jetzt + self._befehl_gueltigkeit_s()
        self._ablauf_offen = False

    def _frist_sichern(self) -> None:
        """Nach einem GESCHEITERTEN Befehl: steht am Geraet moeglicherweise
        etwas Dauerhaftes und laeuft keine Frist, eine setzen. Eine laufende
        Frist bleibt - sie zaehlt ab dem letzten gelungenen Befehl."""
        if self._befehl_bis is not None:
            return
        if (self._wd_mode != 0 or self._limits_active
                or self._curtailment_active):
            self._befristen()
            self._ensure_watchdog()

    def _pruefe_ablauf(self, jetzt: Optional[float] = None,
                       jetzt_wall: Optional[float] = None) -> Optional[str]:
        """Verfallene Eingriffe zuruecknehmen. Rueckgabe: was verfiel.

        1. Handbetrieb, dessen Ruecksetz-Timer nicht (mehr) existiert - etwa
           weil der erste Sendeversuch scheiterte - endet an ``_manual_until``.
        2. Ein Optimierer-Befehl ohne Nachfolger (Zyklen scheitern oder der
           Plan ist unzulaessig) endet nach ``_befehl_gueltigkeit_s``: Modus
           auf auto, persistente Limits frei. Ohne das lud der Akku nach einem
           Netzlade-Slot weiter, bis wieder ein Zyklus gelang."""
        jetzt = time.monotonic() if jetzt is None else jetzt
        jetzt_wall = time.time() if jetzt_wall is None else jetzt_wall
        with self._manual_lock:
            if self._manual_active:
                bis = self._manual_until
                if bis is not None and jetzt_wall > bis + 2 * WATCHDOG_RESEND_S:
                    log.warning("RSCP: Handbetrieb ueberfaellig (Ruecksetz-Timer "
                                "fehlt) - wird jetzt beendet.")
                    if self._manual_timer is not None:
                        self._manual_timer.cancel()
                    self._manual_revert()
                    return "manual"
                return None
            bis = self._befehl_bis
            if bis is None or jetzt <= bis:
                return None
            self._befehl_bis = None
            mode = self._wd_mode
            limits = bool(getattr(self, "_limits_active", False))
            abregelung = bool(getattr(self, "_curtailment_active", False))
            if mode == 0 and not limits and not abregelung:
                return None
            self._wd_mode, self._wd_value = 0, 0
            try:
                if mode != 0:
                    self._set_power(0, 0)
            except Exception as exc:
                # Ohne Watchdog-Sendung faellt das E3DC nach 10 s selbst auf auto.
                log.warning("RSCP: auto nach Befehlsablauf nicht gesendet (%s).",
                            rscp_ursache(exc))
            # Limits und PV-Grenze haben am E3DC KEINEN Watchdog. Scheitert
            # ihre Freigabe, wird sie wiederholt - frueher war die Frist dann
            # schon geloescht, und die Meldung behauptete trotzdem "zurueck
            # auf Automatik".
            offen = []
            if limits:
                try:
                    if self._set_limits(False) == -1:
                        raise RuntimeError("vom E3DC abgelehnt")
                except Exception as exc:
                    offen.append("Lade-/Entlade-Limits")
                    log.warning("RSCP: Limits nach Befehlsablauf nicht "
                                "freigegeben (%s).", rscp_ursache(exc))
            if abregelung and not self._abregelung_loesen("Befehlsablauf"):
                offen.append("PV-Abregelung")
            wiederholung = bool(getattr(self, "_ablauf_offen", False))
            self._ablauf_offen = bool(offen)
            if offen:
                self._befehl_bis = jetzt + ABLAUF_WIEDERHOLUNG_S
            if wiederholung and offen:
                return "command"            # schon gemeldet, weiter versuchen
            if wiederholung:
                stufe = "info"
                text = ("E3DC: Limits und PV-Grenze nach dem Befehlsablauf "
                        "jetzt freigegeben - Speicher zurück auf Automatik.")
            elif offen:
                stufe = "error"
                text = ("E3DC-Steuerbefehl abgelaufen: seit %.0f min kein "
                        "neuer Sollwert vom Optimierer - %s nicht freigegeben, "
                        "neuer Versuch alle %.0f s."
                        % (self._befehl_gueltigkeit_s() / 60.0,
                           " und ".join(offen), ABLAUF_WIEDERHOLUNG_S))
            else:
                stufe = "warning"
                text = ("E3DC-Steuerbefehl abgelaufen: seit %.0f min kein "
                        "neuer Sollwert vom Optimierer - Speicher zurück auf "
                        "Automatik."
                        % (self._befehl_gueltigkeit_s() / 60.0))
            (log.info if stufe == "info" else log.warning)("RSCP: %s", text)
        if self._alarm_callback:
            try:
                self._alarm_callback(stufe, text)
            except Exception as exc:  # pragma: no cover
                log.debug("Alarm zum Befehlsablauf nicht gesendet (%s).", exc)
        return "command"

    def _watchdog_senden(self, mode: int, value: int,
                         seit_wechsel_s: float) -> None:
        """Eine Watchdog-Sendung. Alarm nur, wenn die Steuerung wirklich weg ist:
        Sendung gescheitert, Anlaufzeit vorbei und der Akkufluss widerspricht."""
        try:
            self._set_power(mode, value)
            if self._watchdog_failed and self._alarm_callback:
                self._alarm_callback(
                    "info", "E3DC-Steuer-Watchdog wiederhergestellt.")
            self._watchdog_failed = False
            return
        except Exception as exc:
            ursache = rscp_ursache(exc)
        if self._mode_effective(mode, value):
            # Sendung gescheitert, Modus wirkt trotzdem: kein Alarm.
            log.debug("RSCP-Watchdog-Sendung fehlgeschlagen (%s), der Modus %d "
                      "wirkt aber weiter - kein Steuerausfall.", ursache, mode)
            return
        if seit_wechsel_s < WATCHDOG_ANLAUF_S:
            log.warning("RSCP-Watchdog-Sendung fehlgeschlagen (%s), %.0f s nach "
                        "dem Wechsel auf Modus %d - der E3DC laeuft noch an, "
                        "noch kein Alarm.", ursache, seit_wechsel_s, mode)
            return
        log.warning("RSCP-Watchdog-Sendung fehlgeschlagen (%s).", ursache)
        status = self._control_status(
            False, "watchdog_failed", f"mode_{mode}",
            f"E3DC-Steuer-Watchdog ausgefallen: {ursache}",
            expected={"mode": mode, "power_w": value})
        self._watchdog_failed = True
        now = time.time()
        repeat_s = max(60.0, float(self.rc.control_alarm_repeat_minutes) * 60.0)
        if self._alarm_callback and now - self._last_watchdog_alarm >= repeat_s:
            self._alarm_callback("error", status["message"])
            self._last_watchdog_alarm = now

    def _ensure_watchdog(self) -> None:
        if self._wd_thread is None or not self._wd_thread.is_alive():
            self._wd_stop.clear()
            self._wd_thread = threading.Thread(target=self._watchdog_loop,
                                               name="rscp-watchdog", daemon=True)
            self._wd_thread.start()

    def manual_power(self, action: str, watts: float = 0.0,
                     seconds: float = 900.0) -> dict:
        """Manuelles Laden/Entladen vom Dashboard (expliziter Nutzer-Eingriff).

        action: "charge"/"grid_charge" (Mode 4, Netzladen), "pv_charge"
        (Mode 3, Laden), "discharge" (Mode 2), "idle" (Mode 1) oder
        "auto"/"stop" (Mode 0). Läuft über den 10-s-Watchdog und setzt sich nach
        `seconds` selbst auf auto zurück; stirbt der Prozess, fällt der E3DC nach
        10 s ohnehin auf auto (Fail-safe). GREIFT REAL IN DEN SPEICHER EIN – läuft
        bewusst auch ohne control_enabled (nur über das Dashboard-Opt-in erreichbar).
        Rückgabe: {mode, watts, seconds}."""
        with self._manual_lock:
            hb = self.cfg.house_battery
            mode = {"charge": 4, "grid_charge": 4, "pv_charge": 3,
                    "discharge": 2, "idle": 1,
                    "auto": 0, "stop": 0}.get(action)
            if mode is None:
                raise ValueError(
                    f"Unbekannte Aktion: {action!r} "
                    "(charge|grid_charge|pv_charge|discharge|idle|auto)")
            cap = hb.max_dc_charge_w if mode in (3, 4) else \
                (hb.max_discharge_w if mode == 2 else 0.0)
            val = int(max(0.0, min(float(watts or 0.0), float(cap))))
            if self._manual_timer is not None:
                self._manual_timer.cancel()
                self._manual_timer = None
            if mode == 0:
                self._manual_active = False
                self._manual_action = None
                self._manual_until = None
                self._wd_mode, self._wd_value = 0, 0
                try:
                    self._set_power(0, 0)
                except Exception as exc:  # pragma: no cover
                    log.warning("RSCP: Auto-Rücksetzen fehlgeschlagen (%s).", exc)
                log.info("RSCP: manueller Eingriff beendet -> auto.")
                return {"mode": 0, "watts": 0, "seconds": 0,
                        "active": False}
            secs = float(seconds)
            if not np.isfinite(secs) or secs < 0.0:
                # Frueher wurde daraus stillschweigend "unbefristet".
                raise ValueError(
                    f"Ungültige Dauer: {seconds!r} s (erwartet >= 0, endlich)")
            self._set_limits(False)                   # etwaige Limits raus
            self._manual_active = True
            self._manual_action = action
            self._manual_until = time.time() + secs if secs > 0 else None
            self._befehl_bis = None                   # Handbetrieb befristet selbst
            self._wd_mode, self._wd_value = mode, val
            self._ensure_watchdog()
            # Ruecksetz-Timer VOR dem Senden: scheitert der erste Sendeversuch
            # ("Max retries" in der Hochlaufphase), traegt der Watchdog den
            # Modus trotzdem weiter - dann muss das Ende schon feststehen.
            if secs > 0:
                self._manual_timer = threading.Timer(secs, self._manual_revert)
                self._manual_timer.daemon = True
                self._manual_timer.start()
            self._set_power(mode, val)
            log.info("RSCP: manuelles %s %d W für %.0f min (Mode %d).",
                     action, val, secs / 60.0, mode)
            return {"mode": mode, "watts": val, "seconds": secs,
                    "active": True, "until_epoch": self._manual_until}

    def manual_status(self) -> dict:
        """Thread-sicherer Zustand für Dashboard und Ablaufsteuerung."""
        with self._manual_lock:
            return {"active": self._manual_active,
                    "action": self._manual_action,
                    "mode": self._wd_mode if self._manual_active else 0,
                    "watts": self._wd_value if self._manual_active else 0,
                    "until_epoch": self._manual_until}

    def _manual_revert(self) -> None:
        with self._manual_lock:
            self._manual_timer = None
            self._manual_active = False
            self._manual_action = None
            self._manual_until = None
            self._wd_mode, self._wd_value = 0, 0
            try:
                self._set_power(0, 0)
                log.info("RSCP: manueller Eingriff abgelaufen -> auto.")
            except Exception as exc:  # pragma: no cover
                log.warning("RSCP: Auto-Rücksetzen nach Ablauf fehlgeschlagen (%s).", exc)

    def apply_control(self, row) -> dict:
        """Plan-Slot -> E3DC-Steuerung. Nur mit control_enabled=true.
        Aktives Netzladen/-entladen über Mode 3/4 (mit 10-s-Watchdog);
        reine Lade-/Entlade-BEGRENZUNG über persistente Limits (kein Watchdog).
        GREIFT REAL IN DEN SPEICHER EIN."""
        if not self.rc.control_enabled:
            return self._control_status(
                None, "disabled", "off", "E3DC-Steuerung ist deaktiviert.")
        with self._manual_lock:
            if not self.rc.control_enabled:
                # Noch einmal UNTER der Sperre: set_control_enabled(False)
                # haelt sie 0,3-3 s. Ein Zyklus, der den Schalter davor las,
                # sendete sonst danach noch Mode 4 - bei "Steuerung aus".
                return self._control_status(
                    None, "disabled", "off", "E3DC-Steuerung ist deaktiviert.")
            if self._manual_active:
                log.debug("RSCP: Optimierer-Sollwert ausgesetzt – Handbetrieb aktiv.")
                return self._control_status(
                    None, "manual", "manual",
                    "Optimierer-Steuerung durch Handbetrieb ausgesetzt.")
            hb = self.cfg.house_battery
            gc = float(row.get("batt_grid_charge_w", 0.0))
            gd = float(row.get("batt_grid_discharge_w", 0.0))
            # Welcher Schritt scheiterte, und traegt der Watchdog schon den NEUEN
            # Sollwert? Beides entscheidet, ob ein Fehlschlag ein Ausfall ist.
            schritt, bewaffnet = "Befehl vorbereiten", None
            try:
                if gc > 5.0:
                    # Netzladen: Mode 4 (grid_charge), Wert = Gesamt-Ladeleistung
                    # (PV zuerst, Netz für den Rest). Verifiziert @8 kW.
                    total = round(float(row.get("batt_dc_charge_w", 0.0)) + gc)
                    schritt = "Limits freigeben"
                    if self._set_limits(False) == -1:  # Limits aus, Mode regelt
                        raise RuntimeError("Freigabe der SmartPower-Limits abgelehnt")
                    self._wd_mode, self._wd_value = 4, total
                    self._befristen()
                    self._ensure_watchdog()
                    bewaffnet = (4, total)
                    schritt = "Mode 4 senden"
                    self._set_power(4, total)
                    log.info("RSCP: Netzladen aktiv, Mode 4, %d W (Watchdog).",
                             total)
                    schritt = "Rücklesen"
                    return self._verify_limits(
                        False, hb.max_dc_charge_w, hb.max_discharge_w,
                        "grid_charge")
                elif gd > 5.0 and self.cfg.optimization.allow_grid_discharge:
                    # Netz-Entladen: Mode 2 (discharge), Wert = Entladeleistung.
                    val = round(float(row.get("batt_discharge_w", 0.0)))
                    schritt = "Limits freigeben"
                    if self._set_limits(False) == -1:
                        raise RuntimeError("Freigabe der SmartPower-Limits abgelehnt")
                    self._wd_mode, self._wd_value = 2, val
                    self._befristen()
                    self._ensure_watchdog()
                    bewaffnet = (2, val)
                    schritt = "Mode 2 senden"
                    self._set_power(2, val)
                    log.info("RSCP: Netz-Entladen aktiv, Mode 2, %d W (Watchdog).",
                             val)
                    schritt = "Rücklesen"
                    return self._verify_limits(
                        False, hb.max_dc_charge_w, hb.max_discharge_w,
                        "grid_discharge")
                else:
                    # auto + persistente Lade-/Entlade-Limits gemäß Plan
                    auto_hinweis = None
                    if self._wd_mode != 0:
                        self._wd_mode, self._wd_value = 0, 0
                        schritt = "auf auto zurücksetzen"
                        try:
                            self._set_power(0, 0)    # aktiv auf auto zurück
                        except Exception as exc:
                            # Kein Ausfall: der Watchdog ist schon abgestellt,
                            # und ohne seine Sendung faellt das E3DC nach 10 s
                            # von selbst auf auto (Fail-safe). Am 02.10.2026
                            # 14:31 folgte der Akku danach exakt dem
                            # Ueberschuss. Frueher brach der Zweig hier ab, und
                            # die Grenzen des Slots wurden gar nicht gesetzt.
                            auto_hinweis = (
                                "auf auto zurücksetzen fehlgeschlagen "
                                f"({rscp_ursache(exc)}); "
                                "ohne Watchdog fällt das E3DC nach 10 s von "
                                "selbst auf auto")
                            log.warning("RSCP: %s.", auto_hinweis)
                    cl = float(row.get("batt_charge_limit_w", hb.max_dc_charge_w))
                    dl = float(row.get("batt_discharge_limit_w", hb.max_discharge_w))
                    limited = (cl < hb.max_dc_charge_w - 1
                               or dl < hb.max_discharge_w - 1)
                    schritt = "Limits setzen"
                    if self._set_limits(limited, cl, dl) == -1:
                        raise RuntimeError("Setzen der SmartPower-Limits abgelehnt")
                    if limited or self._curtailment_active:
                        # Auch persistente Limits und eine gesetzte PV-
                        # Abregelung verfallen: der Watchdog-Thread prueft
                        # die Frist (sendet bei auto nichts).
                        self._befristen()
                        self._ensure_watchdog()
                    else:
                        self._befehl_bis = None
                        self._ablauf_offen = False
                    log.debug("RSCP: auto, Limit aktiv=%s "
                              "(Laden≤%.0f, Entladen≤%.0f).", limited, cl, dl)
                    schritt = "Rücklesen"
                    status = self._verify_limits(limited, cl, dl, "limits")
                    if auto_hinweis:
                        status["message"] = f"{status['message']} ({auto_hinweis})"
                    (log.info if status.get("ok") else log.warning)(
                        "RSCP-Rücklesekontrolle: %s", status["message"])
                    return status
            except Exception as exc:
                # Am 24.09.2026 um 15:01 scheiterte "Mode 4 senden" mit "Max
                # retries reached" und loeste einen FEHLERalarm aus - waehrend der
                # Watchdog den neuen Sollwert (1338 W) schon hatte und ihn Sekunden
                # spaeter sendete; der Akku lud danach mit 1150-1330 W. Dasselbe
                # Kriterium wie beim Watchdog selbst (17.08.): nicht der
                # Sendeerfolg zaehlt, sondern ob der Akkufluss widerspricht. Das
                # gilt aber nur, wenn der Watchdog den NEUEN Befehl traegt -
                # scheitert schon die Freigabe, beweist ein laufender Fluss nichts.
                ursache = rscp_ursache(exc)
                # Ein gescheiterter Befehl kann trotzdem am Geraet stehen.
                # Ohne Frist gaebe ihn niemand frei, solange die folgenden
                # Zyklen nicht bis hierher kommen.
                self._frist_sichern()
                if bewaffnet is not None and self._mode_effective(*bewaffnet):
                    log.warning(
                        "RSCP: %s fehlgeschlagen (%s); der Watchdog trägt den "
                        "neuen Sollwert Mode %d, %d W, der Akkufluss bestätigt "
                        "ihn - kein Steuerausfall.", schritt, ursache, *bewaffnet)
                    return self._control_status(
                        None, "watchdog_carries", f"mode_{bewaffnet[0]}",
                        f"{schritt} fehlgeschlagen ({ursache}); der Watchdog trägt "
                        f"den neuen Sollwert, der Akkufluss bestätigt ihn.",
                        expected={"mode": bewaffnet[0], "power_w": bewaffnet[1]})
                log.warning("RSCP-Steuerung fehlgeschlagen beim Schritt "
                            "'%s' (%s).", schritt, ursache)
                return self._control_status(
                    False, "write_failed", "control",
                    f"E3DC-Steuerbefehl fehlgeschlagen ({schritt}): {ursache}")
