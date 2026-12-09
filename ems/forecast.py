"""Hausverbrauchs-Prognose per Ähnliche-Tage-Mittelung.

Für jeden zukünftigen 15-min-Slot werden aus der Historie die Werte des
gleichen Tagesslots gesammelt und nach Ähnlichkeit gewichtet gemittelt.
Ähnlichkeits-Kriterien: gleicher Wochentag, gleicher Tagestyp
(Werktag/Wochenende/Feiertag), gleicher Monat, gleiche Jahreszeit.

Ist für einen Slot zu wenig Historie vorhanden, greift eine Fallback-Kaskade
(nur Tagesslot -> Gesamtmittel).
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .config import Config

log = logging.getLogger("ems.forecast")

# Zwischenspeicher für trainierte ML-Modelle je Trainingsdaten-Fingerprint.
# run_once ruft forecast() mehrfach pro Zyklus mit DERSELBEN Historie auf
# (Haupt-Prognose + Dashboard) - so wird nur einmal trainiert statt mehrfach.
_ML_CACHE: dict = {}
# Haupt-Thread (Zyklus) und Schatten-Thread (load_models) teilen den Cache.
_ML_CACHE_LOCK = threading.Lock()


def _season(month: np.ndarray) -> np.ndarray:
    """Meteorologische Jahreszeit: 0=Winter,1=Frühling,2=Sommer,3=Herbst."""
    return ((month % 12) // 3).astype(int)


def _daytype(weekday: np.ndarray, is_holiday: np.ndarray) -> np.ndarray:
    """0=Werktag, 1=Wochenende, 2=Feiertag."""
    dt = np.where(weekday >= 5, 1, 0)
    dt = np.where(is_holiday, 2, dt)
    return dt.astype(int)


class LoadForecaster:
    def __init__(self, config: Config):
        self.cfg = config
        self.fc = config.forecast
        self.slot_minutes = config.general.slot_minutes
        self.slots_per_day = 24 * config.general.slots_per_hour
        self._holidays = self._build_holidays()
        # Stunden-Korrekturprofil (Ist/Prognose je Stunde, aus der wöchentlichen
        # Kalibrierung, out-of-sample). Ersetzt den GLOBALEN correction_factor,
        # wenn vorhanden: der Pauschalfaktor hebt alle Stunden gleich an, die
        # Unterprognose ist aber stundenabhängig (Herd-Spitzen 06/17 Uhr werden
        # am stärksten unterschätzt). None = Fallback auf correction_factor.
        self.load_hourly = None
        try:
            if config.calibration.enabled:
                from .calibration import load_profile
                prof = load_profile(config.calibration.pv_profile) or {}
                lh = prof.get("load_hourly")
                if isinstance(lh, dict) and lh:
                    self.load_hourly = {int(k): float(v) for k, v in lh.items()}
        except Exception:   # pragma: no cover - Profil ist optional
            self.load_hourly = None
        self._uncertainty_status = {
            "slots": 0, "daytype_season": 0, "temperature": 0,
            "fallback": 0,
        }

    def uncertainty_summary(self) -> str:
        """Kurze Diagnose des zuletzt erzeugten Lastbandes."""
        status = self._uncertainty_status
        slots = int(status.get("slots", 0))
        if not slots:
            return "konditionales p10–p90-Band wartet auf Daten"
        parts = [
            f"konditionales p10–p90-Band: "
            f"{int(status.get('daytype_season', 0))}/{slots} Tagtyp/Saison"
        ]
        temperature = int(status.get("temperature", 0))
        if temperature:
            parts.append(f"{temperature}/{slots} temperaturgeführt")
        fallback = int(status.get("fallback", 0))
        if fallback:
            parts.append(f"{fallback}/{slots} Slot-Fallback")
        return " · ".join(parts)

    def _build_holidays(self):
        import holidays

        subdiv = self.cfg.general.holiday_subdivision
        try:
            return holidays.country_holidays(
                self.cfg.general.holiday_country,
                subdiv=subdiv,
                years=range(datetime.now().year - 5, datetime.now().year + 2),
            )
        except Exception as exc:  # pragma: no cover
            log.warning("Feiertage konnten nicht geladen werden (%s) – ignoriere Feiertage.", exc)
            return {}

    # ------------------------------------------------------------------ #
    def _features(self, index: pd.DatetimeIndex) -> pd.DataFrame:
        local = index.tz_convert(self.cfg.general.timezone)
        slot_of_day = (local.hour * 60 + local.minute) // self.slot_minutes
        weekday = local.weekday.values
        dates = local.normalize()
        is_holiday = np.array([d.date() in self._holidays for d in dates])
        month = local.month.values
        return pd.DataFrame(
            {
                "slot_of_day": np.asarray(slot_of_day, dtype=int),
                "weekday": weekday.astype(int),
                "is_holiday": is_holiday,
                "daytype": _daytype(weekday, is_holiday),
                "month": month.astype(int),
                "season": _season(month),
            },
            index=index,
        )

    def _forecast_ml(self, history, hist_feat, fut_feat, future_index,
                     hist_pv, fut_pv) -> np.ndarray:
        """ML-Prognose (HistGradientBoostingRegressor) mit PV- und 7-Tage-Lag-
        Feature. Wirft bei fehlendem sklearn / untauglichen Daten -> der Aufrufer
        fällt dann auf 'similar_days' zurück. Modell wird je Trainingsdaten-
        Fingerprint gecacht (mehrere forecast()-Aufrufe pro Zyklus)."""
        from sklearn.ensemble import HistGradientBoostingRegressor

        if len(fut_feat) == 0:          # leerer Horizont (z.B. Intraday ohne Ist)
            return np.empty(0, dtype=float)

        hist_feat, fut_feat = hist_feat.copy(), fut_feat.copy()
        # Feature: PV-Prognose (Helligkeits-/Aktivitäts-Proxy)
        hist_feat["pv"] = (pd.Series(hist_pv).reindex(history.index).values
                           if hist_pv is not None else np.nan)
        fut_feat["pv"] = (pd.Series(fut_pv).reindex(future_index).values
                          if fut_pv is not None else np.nan)
        # Feature: 7-Tage-Lag PER ZEITSTEMPEL (lückenrobust; positionsbasiertes
        # shift wäre bei fehlenden Slots - z.B. lokale house_load - falsch, und
        # inkonsistent zum Serving-Pfad).
        lag_td = pd.Timedelta(days=7)
        hist_feat["lag_7d"] = history.reindex(history.index - lag_td).values
        fut_feat["lag_7d"] = history.reindex(future_index - lag_td).values
        # Features: Kühl-/Heizlast aus der Temperatur. Die MOMENTAN-Temperatur
        # allein bildet Klimaanlage/Heizung schlecht ab: Kühl-Last springt erst
        # oberhalb einer Schwelle an (cdh) und hängt am WÄRMESTAU mehrerer
        # heißer Tage (temp_24h = rollierendes 24-h-Mittel; der dritte
        # Hitzetag kühlt anders als der erste). Symmetrisch hdh für Heizen.
        # Aus derselben Temp-Quelle für Training UND Zukunft abgeleitet
        # (Serving-Konsistenz); NaN verkraftet HGBR nativ.
        if "temp" in hist_feat.columns and hist_feat["temp"].notna().any():
            # Auf UTC normalisieren: gemischte Zeitzonen ergäben beim concat
            # einen Object-Index, an dem rolling("24h") scheitert.
            h_idx = history.index.tz_convert("UTC")
            f_idx = future_index.tz_convert("UTC")
            all_temp = pd.concat([
                pd.Series(hist_feat["temp"].values, index=h_idx),
                pd.Series(fut_feat["temp"].values, index=f_idx),
            ]).sort_index()
            all_temp = all_temp[~all_temp.index.duplicated()]
            roll = all_temp.rolling("24h", min_periods=4).mean()
            for f, idx_ in ((hist_feat, h_idx), (fut_feat, f_idx)):
                t = all_temp.reindex(idx_).values
                f["cdh"] = np.clip(t - 24.0, 0.0, None)     # Kühlgrad (Klima)
                f["hdh"] = np.clip(12.0 - t, 0.0, None)     # Heizgrad
                f["temp_24h"] = roll.reindex(idx_).values   # Wärmestau

        drop_cols = [c for c in ("value", "recency") if c in hist_feat.columns]
        X_train = hist_feat.drop(columns=drop_cols)
        # komplett-NaN-Spalten entfernen (z.B. fehlende Temp/PV -> HGBR-Fehler)
        nan_cols = X_train.columns[X_train.isna().all()].tolist()
        if nan_cols:
            X_train = X_train.drop(columns=nan_cols)
        y_train = hist_feat["value"].values
        w_train = hist_feat["recency"].values if "recency" in hist_feat.columns else None

        valid = ~np.isnan(y_train)
        if not valid.all():
            X_train, y_train = X_train[valid], y_train[valid]
            if w_train is not None:
                w_train = w_train[valid]
        if len(X_train) == 0 or len(X_train.columns) == 0:
            raise ValueError("keine tauglichen ML-Trainingsdaten")

        # Die Trainingsgewichte gehoeren IN den Fingerabdruck: sie sind kein
        # Merkmal (X_train), veraendern das Modell aber. Ohne sie liefert der
        # Cache bei gleicher Historie das alte Modell zurueck - eine Aenderung
        # von half_life_days (auch per Overlay zur Laufzeit) waere dann still
        # wirkungslos.
        fp = (len(X_train), tuple(X_train.columns), str(X_train.index[0]),
              str(X_train.index[-1]), round(float(np.nansum(y_train)), 3),
              None if w_train is None else round(float(np.nansum(w_train)), 6))
        with _ML_CACHE_LOCK:
            cached = _ML_CACHE.pop(fp, None)
            if cached is not None:
                # Treffer ans Ende: abgeraeumt wird das am laengsten UNGENUTZTE
                # Modell, nicht das aelteste. Der ML-Kandidat liest jeden
                # Zyklus dasselbe Tagesmodell, die Intraday-Korrektur legt
                # jeden Zyklus ein neues an (Historie um einen Slot gewachsen)
                # - nach Einfuege-Reihenfolge flog das Tagesmodell deshalb
                # jeden vierten Zyklus heraus und wurde im Haupt-Thread vor dem
                # Solver neu trainiert (nachgestellt mit den Daten vom
                # 08.12.2026: 02:15 und 03:15 UTC je 2,5-3,5 s auf einem Kern).
                _ML_CACHE[fp] = cached
        if cached is not None:
            model, train_cols = cached
        else:
            cat = [X_train.columns.get_loc(c) for c in
                   ("slot_of_day", "weekday", "is_holiday", "daytype", "month", "season")
                   if c in X_train.columns]
            model = HistGradientBoostingRegressor(categorical_features=cat,
                                                  max_iter=150, random_state=42)
            model.fit(X_train, y_train, sample_weight=w_train)
            train_cols = list(X_train.columns)
            with _ML_CACHE_LOCK:
                _ML_CACHE[fp] = (model, train_cols)
                while len(_ML_CACHE) > 4:          # nur die letzten paar behalten
                    _ML_CACHE.pop(next(iter(_ML_CACHE)))
        return model.predict(fut_feat.reindex(columns=train_cols))

    def forecast(
        self,
        history: pd.Series,
        start: datetime,
        horizon_slots: int,
        clip_min=0.0,
        apply_correction: bool = True,
        hist_temp: "pd.Series | None" = None,
        fut_temp: "pd.Series | None" = None,
        hist_pv: "pd.Series | None" = None,
        fut_pv: "pd.Series | None" = None,
    ) -> pd.Series:
        """Ähnliche-Tage-Prognose für `horizon_slots` ab `start`.

        Generisch nutzbar: für Verbrauch (W, clip_min=0, mit Korrekturfaktor) und
        für den Strompreis (clip_min=None, ohne Korrekturfaktor – Preise können
        negativ sein), wenn Folgetag-Werte noch fehlen.
        history: Werte auf Slot-Raster, tz-aware Index.
        """
        freq = f"{self.slot_minutes}min"
        future_index = pd.date_range(
            start=pd.Timestamp(start).tz_convert("UTC").floor(freq),
            periods=horizon_slots,
            freq=freq,
            tz="UTC",
        )

        history = history.dropna()
        if history.empty:
            log.warning("Keine Historie für Prognose – gebe 0 zurück.")
            return pd.Series(0.0, index=future_index.tz_convert(self.cfg.general.timezone))

        hist_feat = self._features(history.index)
        hist_feat["value"] = history.values

        # Temperatur (optional) an Historie/Zukunft anhängen
        w_tp = float(getattr(self.fc, "weight_same_temp", 0.0) or 0.0)
        sigma = float(getattr(self.fc, "temp_sigma", 4.0) or 4.0)
        use_temp = w_tp > 0 and hist_temp is not None and fut_temp is not None
        if hist_temp is not None:
            hist_feat["temp"] = pd.Series(hist_temp).reindex(history.index).values
        else:
            hist_feat["temp"] = np.nan
        fut_temp_arr = (pd.Series(fut_temp).reindex(future_index).values
                        if fut_temp is not None else np.full(len(future_index), np.nan))

        # Rezenz-Gewichtung: jüngere Historie zählt mehr (exponentieller Abfall
        # mit Halbwertszeit half_life_days). So schlagen Verhaltensänderungen
        # (neue Geräte, Wärmepumpe, Homeoffice) zeitnah durch, statt dass ein
        # Tag von vor 2 Jahren gleich viel wiegt wie letzte Woche. 0 = aus.
        hl = float(getattr(self.fc, "half_life_days", 0.0) or 0.0)
        if hl > 0:
            age_days = np.maximum(
                (pd.Timestamp(start).tz_convert("UTC") - history.index.tz_convert("UTC"))
                .total_seconds() / 86400.0, 0.0)
            hist_feat["recency"] = np.power(0.5, np.asarray(age_days) / hl)
        else:
            hist_feat["recency"] = 1.0

        fut_feat = self._features(future_index)
        # Temperatur immer als Feature führen, wenn geliefert (NaN sonst):
        # use_temp/weight_same_temp steuert nur die similar_days-GEWICHTUNG -
        # der ML-Pfad braucht die Zukunfts-Temperatur unabhängig davon
        # (Klima-/Heizlast via cdh/hdh/temp_24h in _forecast_ml).
        fut_feat["temp"] = fut_temp_arr

        method = getattr(self.fc, "method", "similar_days")
        preds = None
        if method == "ml":
            try:
                preds = self._forecast_ml(history, hist_feat, fut_feat,
                                          future_index, hist_pv, fut_pv)
            except ImportError:
                log.error("scikit-learn nicht installiert - Fallback auf 'similar_days'.")
            except Exception as exc:
                log.error("ML-Prognose fehlgeschlagen (%s) - Fallback auf 'similar_days'.",
                          exc, exc_info=True)

        if preds is None:
            # Vorberechnung: Historie nach Tagesslot gruppieren (dict of DataFrames)
            groups = {sod: grp for sod, grp in hist_feat.groupby("slot_of_day")}
            overall_mean = float(history.mean())

            w_wd = self.fc.weight_same_weekday
            w_dt = self.fc.weight_same_daytype
            w_mo = self.fc.weight_same_month
            w_se = self.fc.weight_same_season

            preds = np.empty(len(fut_feat), dtype="float64")
            for i, (_, f) in enumerate(fut_feat.iterrows()):
                grp = groups.get(int(f["slot_of_day"]))
                if grp is None or len(grp) < 1:
                    preds[i] = overall_mean
                    continue

                # Basisgewicht 1 + Zuschläge für Übereinstimmungen
                w = np.ones(len(grp))
                w += w_wd * (grp["weekday"].values == f["weekday"])
                w += w_dt * (grp["daytype"].values == f["daytype"])
                w += w_mo * (grp["month"].values == f["month"])
                w += w_se * (grp["season"].values == f["season"])
                # Rezenz multiplikativ (1.0, falls half_life_days = 0)
                w = w * grp["recency"].values

                # Temperatur-Ähnlichkeit: Tage mit ähnlicher Temperatur höher gewichten
                if use_temp:
                    tf = fut_temp_arr[i]
                    th = grp["temp"].values
                    if np.isfinite(tf):
                        gk = np.exp(-((th - tf) ** 2) / (2.0 * sigma * sigma))
                        gk = np.where(np.isnan(th), 0.0, gk)  # fehlende Temp -> neutral
                        w = w * (1.0 + w_tp * gk)

                vals = grp["value"].values
                # Fallback: zu wenig "ähnliche" Stichproben -> reines Slot-Mittel
                strongly_similar = (grp["daytype"].values == f["daytype"])
                if strongly_similar.sum() < self.fc.min_samples:
                    preds[i] = float(np.average(vals, weights=w))
                else:
                    sw = w * (1 + 2 * strongly_similar)  # ähnliche Tage stärker gewichten
                    preds[i] = float(np.average(vals, weights=sw))

        # Korrektur aus der Kalibrierung (nur Verbrauch): bevorzugt das
        # STUNDEN-Profil (Ist/Prognose je Stunde, out-of-sample gelernt);
        # ohne Profil der globale correction_factor. Nie beides - das wäre
        # eine Doppel-Korrektur.
        if apply_correction:
            if self.load_hourly:
                hours = future_index.tz_convert(self.cfg.general.timezone).hour
                preds = preds * np.array([self.load_hourly.get(int(h), 1.0)
                                          for h in hours])
            else:
                preds = preds * float(getattr(self.fc, "correction_factor", 1.0))
        result = pd.Series(preds, index=future_index)
        if clip_min is not None:
            result = result.clip(lower=clip_min)
        return result.tz_convert(self.cfg.general.timezone)

    def uncertainty_band(self, history: pd.Series, point: pd.Series,
                         hist_temp: "pd.Series | None" = None,
                         fut_temp: "pd.Series | None" = None,
                         ) -> tuple[pd.Series, pd.Series]:
        """Empirisches P10/P90-Band um eine fertige Lastprognose.

        Verwendet die relative Streuung desselben Tagesslots aus vergleichbaren
        historischen Tagen. Damit bleiben Kalibrierung und Intraday-Korrektur
        des Punktwerts erhalten, während die reale Lastvariabilität sichtbar
        wird. Bei ausreichender Datenbasis werden gleicher Tagtyp, Saison und
        eine ähnliche Außentemperatur bevorzugt. Fehlen für eine Bedingung
        genügend Werte, fällt die Auswahl stufenweise auf Tagtyp und zuletzt
        den reinen Tagesslot zurück; die Punktprognose liegt immer im Band.
        """
        p = pd.Series(point, dtype="float64")
        self._uncertainty_status = {
            "slots": int(len(p)), "daytype_season": 0, "temperature": 0,
            "fallback": 0,
        }
        if p.empty or not self.fc.load_uncertainty_enabled:
            return p.copy(), p.copy()
        hist = pd.Series(history, dtype="float64").dropna()
        hist = hist[hist > 0.0]
        if hist.empty:
            return p.copy(), p.copy()
        hf = self._features(hist.index)
        hf["value"] = hist.values
        ff = self._features(p.index)
        low_q = self.fc.load_uncertainty_low_quantile
        high_q = self.fc.load_uncertainty_high_quantile
        min_n = max(3, self.fc.load_uncertainty_min_samples)
        hist_temp_values = (
            pd.Series(hist_temp, dtype="float64").reindex(hist.index)
            if hist_temp is not None else None)
        fut_temp_values = (
            pd.Series(fut_temp, dtype="float64").reindex(p.index)
            if fut_temp is not None else None)
        if hist_temp_values is not None:
            hf["temp"] = hist_temp_values.values
        temp_window = max(0.5, float(getattr(self.fc, "temp_sigma", 4.0)))
        lows, highs = [], []
        groups = {int(k): g for k, g in hf.groupby("slot_of_day")}
        for i, (_, future) in enumerate(ff.iterrows()):
            grp = groups.get(int(future["slot_of_day"]), hf)
            preferred = grp[(grp["daytype"] == future["daytype"])
                            & (grp["season"] == future["season"])]
            if len(preferred) >= min_n:
                self._uncertainty_status["daytype_season"] += 1
            else:
                preferred = grp[grp["daytype"] == future["daytype"]]
            if len(preferred) < min_n:
                preferred = grp
                self._uncertainty_status["fallback"] += 1
            if (fut_temp_values is not None and "temp" in preferred
                    and pd.notna(fut_temp_values.iloc[i])):
                close = preferred[
                    preferred["temp"].notna()
                    & ((preferred["temp"] - float(
                        fut_temp_values.iloc[i])).abs() <= temp_window)
                ]
                if len(close) >= min_n:
                    preferred = close
                    self._uncertainty_status["temperature"] += 1
            vals = preferred["value"].to_numpy(dtype=float)
            center = float(np.median(vals)) if len(vals) else float("nan")
            if not np.isfinite(center) or center <= 1e-9:
                lo_ratio = hi_ratio = 1.0
            else:
                ratios = vals / center
                lo_ratio = float(np.clip(np.quantile(ratios, low_q), 0.1, 1.0))
                hi_ratio = float(np.clip(np.quantile(ratios, high_q), 1.0, 5.0))
            value = max(0.0, float(p.iloc[i]))
            lows.append(min(value, value * lo_ratio))
            highs.append(max(value, value * hi_ratio))
        return (pd.Series(lows, index=p.index, name="house_load_p10_w"),
                pd.Series(highs, index=p.index, name="house_load_p90_w"))


def intraday_ratio(actual: pd.Series, predicted: pd.Series,
                   min_mean: float = 0.0, min_samples: int = 4,
                   max_factor: float = 1.5, robust: bool = False,
                   min_slot_value: float = 0.0, return_details: bool = False):
    """Ist/Prognose-Verhältnis über das jüngste Zeitfenster.

    Fängt Tagesabweichungen (Besuch, Homeoffice, Wetter), die das
    Ähnliche-Tage-Modell nicht sehen kann. None, wenn zu wenig Daten oder die
    Prognose zu klein für ein stabiles Verhältnis ist (z.B. PV nachts).
    Das Ergebnis ist auf [1/max_factor, max_factor] begrenzt.
    """
    all_df = pd.DataFrame({"a": actual, "p": predicted}).dropna()
    eligible = ((all_df["a"] >= min_slot_value)
                & (all_df["p"] >= min_slot_value)
                & (all_df["p"] > 1e-9))
    df = all_df[eligible]
    details = {"observations": all_df.assign(eligible=eligible.astype(int)),
               "samples": int(len(all_df)), "used_samples": int(len(df)),
               "actual_mean_w": None, "predicted_mean_w": None,
               "raw_ratio": None, "clipped_ratio": None}
    ratio = None
    if len(df) >= min_samples:
        mean_a, mean_p = float(df["a"].mean()), float(df["p"].mean())
        details["actual_mean_w"], details["predicted_mean_w"] = mean_a, mean_p
        if mean_p > min_mean and mean_a >= 0.0:
            # Median der Slot-Verhältnisse ist gegen einzelne Herd-/Boiler-
            # Spitzen und kurze Wolken deutlich robuster als das Summenverhältnis.
            raw = (float((df["a"] / df["p"]).median())
                   if robust else mean_a / mean_p)
            ratio = float(np.clip(raw, 1.0 / max_factor, max_factor))
            details["raw_ratio"], details["clipped_ratio"] = raw, ratio
    return (ratio, details) if return_details else ratio


def stabilize_intraday_ratio(ratio, previous: float = 1.0,
                             deadband: float = 0.10,
                             max_step: float = 0.10):
    """Totzone und maximale Faktoränderung je Rechenlauf anwenden.

    ``None`` bleibt None (z.B. PV nachts). Innerhalb 1±deadband wird neutral auf
    1 gezielt; außerhalb nähert sich der angewandte Faktor höchstens um
    ``max_step`` je Lauf. So kann ein einzelnes Fenster keinen harten Sprung
    von 1.0 auf 1.5 auslösen.
    """
    if ratio is None:
        return None
    target = 1.0 if abs(float(ratio) - 1.0) <= max(0.0, deadband) else float(ratio)
    prev = float(previous)
    step = max(0.0, float(max_step))
    if step == 0.0:
        return target
    return float(np.clip(target, prev - step, prev + step))


def intraday_factor_series(ratio, index: pd.DatetimeIndex, now,
                           decay_hours: float = 6.0,
                           max_slots: int | None = None,
                           slot_minutes: int = 15,
                           per_hour: "dict | None" = None,
                           timezone: str = "UTC") -> pd.Series:
    """Korrekturfaktor je Zukunfts-Slot: volle Korrektur jetzt, exponentiell
    abklingend mit der Lead-Time (Halbwertszeit decay_hours).

    ``max_slots`` begrenzt die Korrektur hart auf den operativen Nahbereich.
    Das ist für PV wichtig: aktuelles Wolkenrauschen ist für die nächsten
    Minuten nützlich, darf aber weiter entfernte Solcast-/pvlib-Werte nicht
    verbiegen. Ohne Grenze bleibt das bisherige Verhalten für die Hauslast.

    ``per_hour`` (Stunde -> Restverhältnis) mischt ein REGIMEGLEICHES Fenster
    dazu: dasselbe Zeitfenster der Vortage statt der letzten Stunden. Das
    3-h-Fenster ist regimeblind - es misst um 05:45 die ruhige Nacht und trägt
    den Faktor in die Morgenrampe. Gemessen über vier 14-Tage-Fenster
    (31.08.2026), WAPE morgens 05-10 Uhr:

        nur 3 h        22,6 / 23,4 / 23,0 / 22,3 %
        nur Vortage    20,1 / 22,2 / 24,4 / 25,2 %   (gesamt schlechter!)
        geometrisch    20,6 / 22,3 / 22,4 / 21,7 %   <- in allen vier besser

    Deshalb das geometrische Mittel und nicht das eine oder andere: allein
    verliert jedes Fenster in mindestens einem Zeitraum. Der 3-h-Anteil klingt
    weiter ab (er ist eine Momentaufnahme), der Vortagesanteil bleibt - er ist
    ein kurzfristiges Stundenprofil und damit ueber den Horizont gueltig.
    """
    if ratio is None and not per_hour:
        return pd.Series(1.0, index=index)
    lead_h = np.maximum(
        (index - pd.Timestamp(now)).total_seconds() / 3600.0, 0.0)
    w = np.power(0.5, np.asarray(lead_h) / max(decay_hours, 0.1))
    if max_slots is not None:
        horizon_h = max(0, int(max_slots)) * max(1, int(slot_minutes)) / 60.0
        raw_lead_h = np.asarray(
            (index - pd.Timestamp(now)).total_seconds() / 3600.0)
        w = np.where((raw_lead_h >= 0.0) & (raw_lead_h < horizon_h), w, 0.0)
    skalar = 1.0 + ((float(ratio) - 1.0) * w if ratio is not None else 0.0)
    if not per_hour:
        return pd.Series(skalar, index=index)
    stunden = index.tz_convert(timezone).hour if index.tz is not None \
        else index.hour
    stunde_faktor = np.array([float(per_hour.get(int(h), 1.0))
                              for h in stunden], dtype="float64")
    # Geometrisches Mittel: bei lead 0 genau die gemessene Mischung, bei
    # grossem lead bleibt die Wurzel des Stundenanteils (der Momentanteil ist
    # dann abgeklungen).
    return pd.Series(np.sqrt(np.maximum(skalar, 1e-6) * stunde_faktor),
                     index=index)


def dampen_estimated(price: pd.Series, estimated: pd.Series,
                     damping: float) -> pd.Series:
    """Geschätzte (unsichere) Preis-Slots zur Mitte stauchen.

    p' = m + (p - m) * (1 - damping), m = Mittel der geschätzten Slots.
    Echte Börsenpreise bleiben unverändert. Verhindert, dass der Optimierer
    auf prognostizierte Preistäler/-spitzen, die es real evtl. nicht gibt,
    harte Entscheidungen (Netzladen, Arbitrage) baut.
    """
    if damping <= 0.0:
        return price
    est = estimated.reindex(price.index).fillna(False).astype(bool)
    if not est.any():
        return price
    m = float(price[est].mean())
    out = price.copy()
    out[est] = m + (price[est] - m) * (1.0 - float(damping))
    return out


def load_history(repo, config: Config, now: datetime) -> pd.Series:
    """Lädt die Verbrauchs-Historie über den konfigurierten Zeitraum.

    Quelle: standardmäßig InfluxDB (house_consumption). Ist
    e3dc_rscp.history_source aktiv, kommt sie aus der lokalen SQLite (per RSCP
    aus dem E3DC gefüllt) - Schritt Richtung Standalone.

    fill=False: Datenlücken bleiben NaN und werden von der Prognose übersprungen,
    statt als interpolierte Kunstwerte in die Ähnliche-Tage-Mittelung einzugehen.
    """
    start = now - timedelta(days=config.forecast.lookback_days)
    if config.e3dc_rscp.history_source:
        from .local_history import read_house_load
        s = read_house_load(config.e3dc_rscp.history_db_path, start, now,
                            config.general.timezone)
    else:
        s = repo.read_slots("house_consumption", start, now, fill=False)
    # 0/negative Leistung ist bei einem ganzen Haus kein valider Messwert,
    # sondern typischerweise eine unfertige Bilanz oder Datenlücke.
    return s.where(s > 0.0)
