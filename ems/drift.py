"""Predicted-vs-Actual-Drift: vergleicht den prognostizierten Haus-SoC-Verlauf
mit dem tatsächlich gemessenen und meldet systematische Abweichung.

Modell gegen Realität: Jeder Zyklus sichert seinen Sollfahrplan lokal
(``execution_plan``) und - sofern konfiguriert - zusätzlich nach ems_prediction.
Für vergangene Slots steht dort die Prognose, die zu jenem Zeitpunkt für den
(damals aktuellen) Slot galt. Der Vergleich mit dem echten battery_soc deckt
Modellfehler auf, die kein einzelner Plan zeigt: falsche Wirkungsgrade, Standby,
Kapazitätsalterung, nicht ausgeführte Sollwerte.

Kennzahl je Lauf: MAE über das Fenster (Prozentpunkte SoC), nach ems_drift
geschrieben. Übersteigt sie den Schwellwert -> Warnung (ems/alert).
Kein harter Eingriff: reines Monitoring.

WICHTIG - was dieser Vergleich NICHT findet: jeder Zyklus rechnet seine Prognose
neu ab dem GEMESSENEN SoC. Der Fehler je Punkt bleibt damit klein, auch wenn ein
Modellparameter systematisch daneben liegt; er summiert sich in dieser Kennzahl
nie auf. Ein zu hoher Entladewirkungsgrad (0.93 statt real 0.79) erzeugte hier
0,7 pp MAE und blieb monatelang unbemerkt, obwohl der Plan über eine Nacht um
zweistellige Prozentpunkte danebenlag.

Deshalb prüft ``check_energy_model`` zusätzlich die BILANZ statt der Kurve: wie
viel SoC eine ans Haus gelieferte kWh real kostet, verglichen mit dem
konfigurierten Wirkungsgrad. Dieser Vergleich ist gegen die Neuberechnung
immun und schlägt binnen ein, zwei Tagen an.
"""
from __future__ import annotations

import logging
from datetime import timedelta
from typing import Optional

import pandas as pd

from .config import Config
from .quality import (BIAS_CONVENTION, bias_direction, enough,
                      guard_report, planned_soc_on_measurement_axis,
                      shortfall_note)

log = logging.getLogger("ems.drift")

# Entprellung der Lastprognose-Warnung: zuletzt gemeldete Stufe (Vielfaches der
# Schwelle) je History-Datenbank, None = kein Alarm. Bewusst auf MODULEBENE:
# main legt den DriftMonitor in jedem Zyklus neu an - ein Instanzattribut waere
# bei jeder Pruefung wieder leer, die Warnung kaeme jedes Mal erneut und die
# Entwarnung nie.
_LOAD_BIAS_LEVELS: dict = {}


class DriftMonitor:
    def __init__(self, config: Config):
        self.cfg = config
        self.window_h = float(getattr(config.monitoring, "drift_window_hours", 12.0))
        self.alert_pp = float(getattr(config.monitoring, "drift_alert_percent", 8.0))
        self.eff_days = float(getattr(
            config.monitoring, "efficiency_window_days", 7.0))
        self.eff_alert = float(getattr(
            config.monitoring, "efficiency_alert_percent", 6.0))
        self.ac_days = float(getattr(
            config.monitoring, "ac_charge_window_days", 30.0))
        self.exec_days = float(getattr(
            config.monitoring, "execution_bias_window_days", 7.0))
        self.exec_alert_w = float(getattr(
            config.monitoring, "execution_bias_alert_w", 50.0))
        self.load_days = float(getattr(
            config.monitoring, "load_bias_window_days", 7.0))
        self.load_alert_w = float(getattr(
            config.monitoring, "load_bias_alert_w", 100.0))
        self.load_op_days = float(getattr(
            config.monitoring, "load_bias_operative_days", 2.0))
        # Die Entprellung der Lastprognose-Warnung liegt in _LOAD_BIAS_LEVELS
        # (Modulebene), nicht hier - die Instanz lebt nur einen Zyklus.

    def _planned_soc(self, repo, start, end) -> Optional[pd.Series]:
        """Geplanter SoC-Verlauf je Slot - bevorzugt aus der lokalen SQLite.

        Der Sollfahrplan in ``execution_plan`` enthaelt dieselbe Groesse wie
        ``predicted_state.house_soc_percent`` in der InfluxDB, hat ihr gegenueber
        aber zwei Vorteile: er ist auch OHNE InfluxDB da (sonst fiel diese
        Pruefung im Standalone-Betrieb stillschweigend aus), und seine
        Jahrgangsdisziplin ist strenger - ein bereits begonnener Slot wird nur
        beim ersten Lauf INNERHALB des Slots festgeschrieben, ein spaeteres
        Recalc ersetzt das damalige Soll nicht rueckwirkend.
        """
        from .local_history import read_execution_plan_range
        frame = read_execution_plan_range(self.cfg.e3dc_rscp.history_db_path,
                                          start, end, self.cfg.general.timezone)
        if frame is not None and not frame.empty \
                and "house_soc_percent" in frame.columns:
            series = pd.to_numeric(frame["house_soc_percent"],
                                   errors="coerce").dropna()
            if not series.empty:
                return series
        # Fallback fuer Anlagen ohne lokalen Sollfahrplan (z.B. reiner
        # Influx-Betrieb oder die ersten Zyklen nach einem frischen Setup).
        return repo.read_slots_output("predicted_state", "house_soc_percent",
                                      start, end)

    def check(self, repo, now: pd.Timestamp) -> Optional[float]:
        """Vergleicht Prognose- und Ist-SoC im zurückliegenden Fenster.
        Rückgabe: MAE in Prozentpunkten, oder None (zu wenig Daten)."""
        if not (repo.signal_available("battery_soc")
                or self.cfg.e3dc_rscp.history_source):
            return None
        start = now - timedelta(hours=self.window_h)
        try:
            from .local_history import read_actual_signal
            actual = read_actual_signal(self.cfg, repo, "battery_soc",
                                        start, now).dropna()
            pred = self._planned_soc(repo, start, now)
        except Exception as exc:  # pragma: no cover
            log.warning("Drift-Check nicht möglich (%s).", exc)
            return None
        if pred is None or pred.empty or actual.empty:
            return None
        # Slotende-Plan gegen Slotanfang-Messung waere um einen Slot versetzt
        # und blaehte MAE wie Bias auf - und daran haengt hier eine Schwelle.
        pred = planned_soc_on_measurement_axis(
            pred, self.cfg.general.slot_minutes)
        df = pd.DataFrame({"pred": pred, "act": actual}).dropna()
        if len(df) < 4:
            return None
        err = (df["pred"] - df["act"])
        mae = float(err.abs().mean())
        bias = float(err.mean())
        try:
            repo.write_frame("drift", pd.DataFrame(
                {"soc_mae_pp": [round(mae, 3)], "soc_bias_pp": [round(bias, 3)],
                 "n": [len(df)]}, index=[now]))
        except Exception as exc:  # pragma: no cover
            log.warning("Drift-Kennzahl konnte nicht geschrieben werden (%s).", exc)
        log.info("SoC-Drift (Prognose-Ist): MAE %.1f pp, Bias %+.1f pp (%d Slots).",
                 mae, bias, len(df))
        return mae

    def check_ac_charge_model(self, now: pd.Timestamp) -> Optional[dict]:
        """AC-Ladewirkungsgrad (Netz -> Speicher) gegen den Modellwert pruefen.

        Der Wert entscheidet jede Netzlade-Arbitrage. Gemessen wird der Sprung
        der E3DC-Hauslast in Netzladeslots (siehe ems/battery_calibration.py);
        die Karte zeigt "sammelt", solange zu wenige Slots vorliegen. Eigenes
        Fenster (``ac_charge_window_days``, Standard 30 Tage): Netzladen ist
        selten, in 7 Tagen kamen oft keine 4 brauchbaren Slots zusammen.
        """
        from .battery_calibration import fit_ac_charge_efficiency
        from .local_history import read_actual

        hb = self.cfg.house_battery
        db = self.cfg.e3dc_rscp.history_db_path
        tz = self.cfg.general.timezone
        start = now - timedelta(days=self.ac_days)
        try:
            frame = pd.DataFrame({
                "battery_w": read_actual(db, "battery_w", start, now, tz),
                "soc": read_actual(db, "soc", start, now, tz),
                "grid_w": read_actual(db, "grid_w", start, now, tz),
                "house_w": read_actual(db, "house_w", start, now, tz),
                "pv_w": read_actual(db, "pv_w", start, now, tz)})
            fit = fit_ac_charge_efficiency(frame, self.cfg.general.dt_hours,
                                          hb.charge_efficiency)
        except Exception as exc:  # pragma: no cover
            log.debug("AC-Ladewirkungsgrad nicht pruefbar (%s).", exc)
            return None
        gemessen = fit.get("efficiency")
        model = float(hb.eff_ac_charge)
        if gemessen is None:
            # Karte trotzdem zeigen, wie bei den anderen Werten im
            # Sammelzustand: dass der Modellwert eine ANNAHME ist, ist die
            # wichtigere Information als sein Zahlenwert.
            return {"measured": None, "model": round(model, 3),
                    "windows": fit.get("n_slots", 0),
                    "hours": fit.get("hours", 0.0),
                    "window_days": round(float(self.ac_days), 1),
                    "evaluated_at": pd.Timestamp(now).isoformat(),
                    "collecting": True, "alert": False}
        deviation = 100.0 * (gemessen - model) / max(1e-6, model)
        out = {"measured": gemessen, "model": round(model, 3),
               "deviation_percent": round(deviation, 1),
               "windows": fit.get("n_slots", 0), "hours": fit.get("hours", 0.0),
               "inverter_efficiency": fit.get("inverter_efficiency"),
               "grid_kwh": fit.get("grid_kwh"),
               "dispersion": fit.get("dispersion"),
               "window_days": round(float(self.ac_days), 1),
               "threshold_percent": round(float(self.eff_alert), 1),
               "evaluated_at": pd.Timestamp(now).isoformat(),
               "alert": abs(deviation) > self.eff_alert}
        if out["alert"]:
            log.warning(
                "AC-Ladewirkungsgrad: gemessen %.3f gegen Modell %.3f "
                "(%+.1f %%, %d Netzladeslots / %.1f h). Jede Netzlade-Arbitrage "
                "haengt daran - house_battery.ac_charge_efficiency in config.yaml "
                "pruefen.", gemessen, model, deviation,
                out["windows"], float(out["hours"] or 0.0))
        return out

    def check_energy_model(self, now: pd.Timestamp) -> Optional[dict]:
        """Entladewirkungsgrad aus den Ist-Werten gegen den Modellwert prüfen.

        Gemessen wird über zusammenhängende Entladephasen (siehe
        ``ems/battery_calibration.py``) - je Slot ginge es nicht, weil der SoC
        nur in ganzen Prozent gemeldet wird.

        Rückgabe: Kennzahlen inkl. ``deviation_percent`` (relativ) und
        ``alert`` (bool), oder None bei zu dünner Stichprobe.
        """
        from .battery_calibration import fit_discharge_efficiency
        from .local_history import read_actual

        hb = self.cfg.house_battery
        db = self.cfg.e3dc_rscp.history_db_path
        tz = self.cfg.general.timezone
        start = now - timedelta(days=self.eff_days)
        try:
            frame = pd.DataFrame({
                "battery_w": read_actual(db, "battery_w", start, now, tz),
                "soc": read_actual(db, "soc", start, now, tz)})
            fit = fit_discharge_efficiency(
                frame, hb.capacity_wh, self.cfg.general.dt_hours,
                float(getattr(self.cfg.optimization,
                              "standby_discharge_w", 0.0)))
        except Exception as exc:  # pragma: no cover
            log.warning("Wirkungsgrad-Prüfung nicht möglich (%s).", exc)
            return None
        if not fit.usable:
            return None
        model = float(hb.discharge_efficiency)
        deviation = 100.0 * (fit.efficiency - model) / max(1e-6, model)
        out = {"measured": fit.efficiency, "model": round(model, 3),
               "deviation_percent": round(deviation, 1),
               "windows": fit.n_windows, "hours": fit.hours,
               "window_days": round(float(self.eff_days), 1),
               "threshold_percent": round(float(self.eff_alert), 1),
               "evaluated_at": pd.Timestamp(now).isoformat(),
               "guard": guard_report("discharge_efficiency", fit.n_windows,
                                     detail=f"{fit.hours} h ausgewertet"),
               "alert": abs(deviation) > self.eff_alert}
        # Nur die Abweichung ist interessant - im Normalfall still bleiben,
        # sonst geht die Meldung im Log unter.
        if out["alert"]:
            log.warning(
                "Entladewirkungsgrad: gemessen %.3f gegen Modell %.3f "
                "(%+.1f %%, %d Phasen / %.0f h). Der geplante SoC-Verlauf "
                "läuft dadurch systematisch weg - "
                "'python -m ems.battery_calibration --apply' führt ihn nach.",
                fit.efficiency, model, deviation, fit.n_windows, fit.hours)
        else:
            log.info("Entladewirkungsgrad: gemessen %.3f gegen Modell %.3f "
                     "(%+.1f %%).", fit.efficiency, model, deviation)
        return out

    def check_execution_bias(self, now: pd.Timestamp) -> Optional[dict]:
        """Einseitige Abweichung vom ausfuehrbaren Befehlsrahmen aufsummieren.

        Der Ausführungs-Audit prüft je Slot gegen die gereifte Zählerenergie -
        Zeitbezug korrekt, aber er summiert NICHT auf. Ein Versatz von wenigen
        Watt je Slot bleibt unter jeder Einzelschwelle und ist über eine Woche
        trotzdem kWh. Alarm gibt es nur, wenn der Versatz nennenswert UND
        einseitig ist (Rauschen wechselt das Vorzeichen).
        """
        from .local_history import read_execution_audits
        from .execution import battery_execution_deviation

        try:
            rows = read_execution_audits(
                self.cfg.e3dc_rscp.history_db_path,
                limit=int(self.exec_days * 24 * 60
                          / max(1, self.cfg.general.slot_minutes)) + 50)
        except Exception as exc:  # pragma: no cover
            log.warning("Ausführungs-Bias nicht prüfbar (%s).", exc)
            return None
        cutoff = now - timedelta(days=self.exec_days)
        values, raw_values = [], []
        for row in rows or []:
            # Nur zählerbasierte Prüfungen: die Live-Variante mittelt ~1 min
            # und gegen einen 15-min-Sollwert gestellt streut sie um ±1 kW -
            # das wäre Rauschen, kein Versatz.
            if str(row.get("state", "")) not in (
                    "ok", "deviation", "forecast_deviation", "device_error"):
                continue
            try:
                ts = pd.Timestamp(row.get("ts"))
                if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
                if ts < cutoff or ts >= now:
                    continue
                dev = battery_execution_deviation(
                    row.get("planned") or {}, row.get("actual") or {},
                    self.cfg.house_battery.min_soc_percent)
                if dev is None:
                    continue
                values.append(dev)
                raw = (row.get("deviations") or {}).get("battery_w")
                if raw is not None and pd.notna(raw):
                    raw_values.append(float(raw))
            except Exception:      # einzelne kaputte Zeile ignorieren
                continue
        if not enough("drift_window", len(values)):
            log.debug("Ausfuehrungs-Versatz: %s", shortfall_note(
                "drift_window", len(values)))
            return None
        arr = pd.Series(values, dtype="float64")
        # Der MEDIAN entscheidet, nicht der Mittelwert: die Verteilung hat einen
        # schweren Rand (einzelne Slots weichen um >800 W ab). Der Mittelwert
        # meldete dadurch -67 W, obwohl die Anlage typischerweise auf -12 W
        # genau folgt. Beides wird ausgegeben, alarmiert wird auf dem Median.
        median_w = float(arr.median())
        mean_w = float(arr.mean())
        nonzero = arr[arr.abs() > 1.0]
        share = (float((nonzero > 0).mean()) if len(nonzero) else 0.5)
        one_sided = max(share, 1.0 - share)
        out = {"median_w": round(median_w, 1), "mean_w": round(mean_w, 1),
               "basis": "command_envelope",
               "raw_median_w": (round(float(pd.Series(raw_values).median()), 1)
                                if raw_values else None),
               "kwh_per_day": round(median_w * 24.0 / 1000.0, 2),
               "same_sign_share": round(one_sided, 2), "n": len(values),
               "window_days": round(float(self.exec_days), 1),
               "threshold_w": round(float(self.exec_alert_w), 1),
               "evaluated_at": pd.Timestamp(now).isoformat(),
               "guard": guard_report("execution_bias", len(values)),
               "alert": bool(abs(median_w) > self.exec_alert_w
                             and one_sided >= 0.65)}
        if out["alert"]:
            log.warning(
                "Ausführungs-Versatz: Median %+.0f W über %d Slots "
                "(%.0f %% gleiches Vorzeichen) = %+.2f kWh/Tag. Die Anlage "
                "weicht systematisch vom ausführbaren Befehlsrahmen ab.",
                median_w, len(values), 100.0 * one_sided, out["kwh_per_day"])
        else:
            log.info("Ausführungs-Versatz: Median %+.0f W, Mittel %+.0f W "
                     "(%d Slots, %.0f %% gleiches Vorzeichen).",
                     median_w, mean_w, len(values), 100.0 * one_sided)
        return out

    def check_load_bias(self, now: pd.Timestamp) -> Optional[dict]:
        """Einseitigen Fehler der Hauslastprognose aufsummieren.

        Zwei Staende, weil sie Verschiedenes aussagen:

        * **operativ** - der Stand, der im jeweiligen Slot wirklich galt (mit
          Nowcast-Korrektur). Das ist die Prognose, die den Akku gefuehrt hat,
          und **nur sie loest aus**.
        * **Tagesstart** - der 00:00-Stand, als Kontext. Er treibt die
          naechtliche SoC-Planung, korrigiert sich aber durch die Neuplanung
          alle 15 min weitgehend weg.

        Gemessen am 31.08.2026 ueber 14 Tage, warum die Trennung noetig ist:
        der 00:00-Stand hatte +129 W Bias und 34,0 % WAPE, der operative -21 W
        und 28,2 %; nachts +183 gegen +24 W. Der Alarm feuerte also wochenlang
        auf einer Groesse, die nichts steuert - und schickte die Ursachensuche
        ins Modell, wo die Korrekturkette bereits sauber arbeitete.
        """
        from .local_history import (read_base_house_load,
                                    read_optimizer_forecast_asof)

        def _ist(von, bis):
            """Gemessene GRUNDLAST - die Groesse, die die Prognose vorhersagt.

            Gegen die rohe Hauslast gemessen zaehlt jeder Poolbetrieb als
            Prognosefehler: in der Nacht zum 01.09.2026 waren es -708 W gegen
            die rohe Last und -149 W gegen die Grundlast.
            """
            return read_base_house_load(
                db, getattr(self.cfg, "controllable_loads", None), von, bis, tz,
                self.cfg.general.slot_minutes)

        db = self.cfg.e3dc_rscp.history_db_path
        tz = self.cfg.general.timezone
        deltas, stamps = [], []
        # KALENDERtage, nicht 24-h-Schritte: an der Zeitumstellung hat ein Tag
        # 23 bzw. 25 h. Mit festen 24 h verrutschten danach alle Tagesfenster
        # um eine Stunde - der Stand "00:00" waere dann der von 23:00 bzw. 01:00.
        ein_tag = pd.DateOffset(days=1)
        end = pd.Timestamp(now).tz_convert(tz)
        day = end.normalize() - pd.DateOffset(days=int(self.load_days))
        while day < end:
            nxt = min(day + ein_tag, end)
            try:
                _issue, frame = read_optimizer_forecast_asof(db, day, day,
                                                             nxt, tz)
                if frame is None or frame.empty \
                        or "house_load_w" not in frame:
                    day = day + ein_tag
                    continue
                actual = _ist(day, nxt)
                fc = pd.to_numeric(frame["house_load_w"], errors="coerce")
                common = actual.index.intersection(fc.index)
                for ts in common:
                    a, p = float(actual.loc[ts]), float(fc.loc[ts])
                    if pd.notna(a) and pd.notna(p):
                        # Projektkonvention (ems/quality.bias_w): Prognose - Ist,
                        # positiv = Modell sagt zu VIEL voraus. Vorher stand hier
                        # a - p; dasselbe Vorzeichen bedeutete damit in dieser
                        # Datei das Gegenteil von check() oben.
                        deltas.append(p - a)
                        stamps.append(ts)
            except Exception as exc:  # pragma: no cover
                log.debug("Lastprognose-Bias %s nicht lesbar (%s).", day, exc)
            day = day + ein_tag
        if not enough("drift_window", len(deltas)):
            log.debug("Lastprognose-Bias: %s", shortfall_note(
                "drift_window", len(deltas)))
            return None

        # Operativer Stand: je Slot der Archivstand, der zu dessen Beginn galt.
        # Ein Zugriff pro Slot (gemessen 4,9 ms), deshalb ein kuerzeres Fenster.
        schritt = pd.Timedelta(minutes=self.cfg.general.slot_minutes)
        op_deltas, op_stamps = [], []
        op_start = end - pd.Timedelta(days=self.load_op_days)
        try:
            op_ist = _ist(op_start, end)
        except Exception as exc:  # pragma: no cover
            log.debug("Ist-Hauslast fuer den operativen Stand fehlt (%s).", exc)
            op_ist = pd.Series(dtype="float64")
        for ts in op_ist.index:
            a = float(op_ist.loc[ts])
            if not pd.notna(a):
                continue
            try:
                _i, fr = read_optimizer_forecast_asof(db, ts, ts, ts + schritt, tz)
            except Exception:
                continue
            if fr is None or fr.empty or "house_load_w" not in fr:
                continue
            p = pd.to_numeric(fr["house_load_w"], errors="coerce")
            if p.empty or not pd.notna(p.iloc[0]):
                continue
            op_deltas.append(float(p.iloc[0]) - a)
            op_stamps.append(ts)
        if op_deltas:
            op_arr = pd.Series(op_deltas, index=pd.DatetimeIndex(op_stamps),
                               dtype="float64")
            op_median = float(op_arr.median())
            op_share = float((op_arr > 0).mean())
            op_sided = max(op_share, 1.0 - op_share)
            op_night = op_arr.between_time("00:00", "05:59")
            op_night_w = (float(op_night.median()) if len(op_night) >= 24
                          else None)
            op_night_sided = (max(float((op_night > 0).mean()),
                                  1.0 - float((op_night > 0).mean()))
                              if len(op_night) >= 24 else 0.0)
        else:
            op_arr = None
            op_median = op_night_w = None
            op_sided = op_night_sided = 0.0
        arr = pd.Series(deltas, index=pd.DatetimeIndex(stamps),
                        dtype="float64")
        # Median wie beim Ausfuehrungs-Versatz: einzelne Lastspitzen (Herd,
        # Wallbox) sind kein Prognosefehler, ein verschobener Sockel schon.
        median_w = float(arr.median())
        share = float((arr > 0).mean())
        one_sided = max(share, 1.0 - share)
        # Ein Sockelfehler trifft oft nur die NACHT (Grundlast-Zerlegung) und
        # verschwindet im Tagesmedian: gemessen +374 W nachts, aber nur +62 W
        # ueber den ganzen Tag. Deshalb das Nachtfenster eigens bewerten - dort
        # entscheidet sich, ob der Akku bis zum Morgen reicht.
        night = arr.between_time("00:00", "05:59")
        night_w = float(night.median()) if len(night) >= 24 else None
        night_sided = (max(float((night > 0).mean()),
                           1.0 - float((night > 0).mean()))
                       if len(night) >= 24 else 0.0)
        # Ausgeloest wird ueber die NACHT, nicht ueber den Gesamtmedian.
        #
        # Gemessen am 09.08.2026 ueber acht Tage: Gesamtmedian +134 W (Alarm),
        # Nacht +68 W (unauffaellig) - bei einer Tagesstreuung von -454 bis
        # +176 W. Der Gesamtmedian meldete damit ein Rauschen als Befund, und
        # der Hinweistext schickte zur Ursachensuche ausgerechnet in die Nacht,
        # die in Ordnung war.
        #
        # Nachts entscheidet sich, ob der Akku bis zum Morgen reicht; tagsuebre
        # deckt die PV den Fehler ohnehin. Der Tagesmedian bleibt in der
        # Ausgabe stehen - als Information, nicht als Ausloeser.
        # AUSGELOEST wird ueber den OPERATIVEN Stand - er hat den Akku gefuehrt.
        # Der Tagesstart-Stand bleibt in der Ausgabe, aber als Kontext: er
        # korrigiert sich durch die Neuplanung alle 15 min weitgehend weg.
        # Ohne operative Paare (frisches System, leeres Archiv) faellt der
        # Ausloeser auf den Tagesstart zurueck - lieber grob warnen als still
        # bleiben.
        hat_operativ = op_arr is not None and len(op_arr) >= 24
        loes_median = op_median if hat_operativ else median_w
        loes_night = op_night_w if hat_operativ else night_w
        loes_night_sided = op_night_sided if hat_operativ else night_sided
        day_trigger = False
        day_bias_w = (loes_median if loes_median is not None
                      and abs(loes_median) > self.load_alert_w else None)
        night_trigger = (loes_night is not None
                         and abs(loes_night) > self.load_alert_w
                         and loes_night_sided >= 0.65)
        disaggregation = bool(getattr(
            self.cfg.forecast, "disaggregate_controllable_loads", False))
        diagnostic = (
            "Grundlastbereinigung ist aktiv; verbleibenden "
            "Sockel-/Nacht-Bias prüfen"
            if disaggregation else
            "Grundlastmodell und steuerbare Lasten prüfen")
        out = {"median_w": round(median_w, 1),
               "mean_w": round(float(arr.mean()), 1),
               "night_median_w": (None if night_w is None
                                  else round(night_w, 1)),
               # Auf den AUSLOESER bezogen, sonst widersprechen sich Zahl und
               # Klartext (gemessen: Tagesstart +159 W "zu hoch", operativ
               # -14 W "zu niedrig").
               "kwh_per_day": round(
                   (loes_median if loes_median is not None else median_w)
                   * 24.0 / 1000.0, 2),
               "same_sign_share": round(one_sided, 2), "n": len(deltas),
               "window_days": int(self.load_days),
               # Operativer Stand: der Ausloeser. Getrennt gefuehrt, damit die
               # Anzeige nicht zwei Groessen in einen Wert mischt.
               "operative_median_w": (None if op_median is None
                                      else round(op_median, 1)),
               "operative_night_median_w": (None if op_night_w is None
                                            else round(op_night_w, 1)),
               "operative_n": (0 if op_arr is None else int(len(op_arr))),
               "operative_window_days": round(float(self.load_op_days), 1),
               "operative_same_sign_share": round(op_sided, 2),
               "alert_basis": ("operativ" if hat_operativ
                               else "Tagesstart (kein operativer Stand)"),
               "threshold_w": round(float(self.load_alert_w), 1),
               "evaluated_at": pd.Timestamp(now).isoformat(),
               # Nur bei Alarm aussagekraeftig: ohne Ausloeser waere "Gesamt"
               # im Dashboard als Gesamt-Alarm missverstaendlich.
               "alert_scope": (
                   "Tag und Nacht" if day_trigger and night_trigger
                   else "Nacht" if night_trigger
                   else "Gesamt" if day_trigger else None),
               # Vorzeichen nach Projektkonvention (ems/quality.bias_w):
               # Prognose minus Ist, positiv = Modell sagt zu viel voraus. Die
               # Richtung kommt im Klartext mit, damit Anzeigen sie nicht selbst
               # aus dem Vorzeichen ableiten muessen.
               "sign_convention": BIAS_CONVENTION,
               "direction": bias_direction(
                   loes_median if loes_median is not None else median_w),
               "diagnostic": diagnostic,
               "day_bias_w": (None if day_bias_w is None
                              else round(day_bias_w, 1)),
               "guard": guard_report(
                   "load_bias", len(deltas), skipped=0,
                   detail=("Nachtfenster geprueft" if night_w is not None
                           else "Nachtfenster zu duenn - kein Ausloeser")),
               "alert": bool(day_trigger or night_trigger)}
        # Entprellen: der Check laeuft hoechstens stuendlich (main drosselt die
        # Bilanzpruefungen), aber auf einer in jedem Zyklus NEU angelegten
        # Instanz. Ohne Gedaechtnis ausserhalb der Instanz wiederholte er
        # dieselbe Warnung endlos, bis sie niemand mehr las. Gemeldet wird nur
        # der Wechsel - und die Entwarnung ebenso, damit ein stilles
        # Verschwinden nicht mit "noch offen" verwechselt wird.
        stufe = None if not out["alert"] else int(
            abs(loes_night if loes_night is not None else (loes_median or 0.0))
            // max(1.0, self.load_alert_w))
        neu_melden = stufe != _LOAD_BIAS_LEVELS.get(db)
        _LOAD_BIAS_LEVELS[db] = stufe
        if not out["alert"]:
            if neu_melden:
                log.info("Lastprognose-Versatz wieder im Rahmen (operativ "
                         "nachts %+.0f W, Schwelle %.0f W; Tagesstart %+.0f W).",
                         loes_night if loes_night is not None else 0.0,
                         self.load_alert_w,
                         night_w if night_w is not None else 0.0)
            return out
        if not neu_melden:
            return out
        if out["alert"]:
            log.warning(
                "Lastprognose-Versatz im OPERATIVEN Stand: Median %+.0f W über "
                "%d Slots (%.0f %% gleiches Vorzeichen). Die Prognose, die den "
                "Akku fuehrt, liegt systematisch %s. %s.",
                loes_median if loes_median is not None else 0.0,
                out["operative_n"] or len(deltas),
                100.0 * (op_sided if hat_operativ else one_sided),
                "zu hoch" if (loes_median or 0.0) > 0 else "zu niedrig",
                diagnostic)
            if loes_night is not None:
                log.warning("  operativ nachts (00-06 Uhr): %+.0f W",
                            loes_night)
            # Tagesstart als Kontext: weicht er stark ab, ist die Ursache die
            # Tagesplanung, nicht die laufende Fuehrung.
            log.warning("  Tagesstart-Stand zum Vergleich: Median %+.0f W, "
                        "nachts %s (%d Slots, %d Tage).", median_w,
                        "-" if night_w is None else f"{night_w:+.0f} W",
                        len(deltas), int(self.load_days))
        else:
            log.info("Lastprognose-Versatz: Median %+.0f W, nachts %s (%d "
                     "Slots, %.0f %% gleiches Vorzeichen).", median_w,
                     "-" if night_w is None else f"{night_w:+.0f} W",
                     len(deltas), 100.0 * one_sided)
        return out
