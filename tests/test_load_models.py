import numpy as np
import pandas as pd
import pytest

from ems import load_models
from ems.config import ControllableLoad, LoadStage
from ems.forecast import LoadForecaster
from ems.local_history import (read_base_house_load,
                               read_controllable_load_power,
                               read_live_slot_averages, read_load_stage_power,
                               write_house_load, write_live_sample,
                               write_load_feedback)
from tests.test_synthetic import make_config


TZ = "Europe/Berlin"


def test_live_samples_are_time_weighted_into_slots(tmp_path):
    path = str(tmp_path / "history.sqlite")
    start = pd.Timestamp("2026-07-27 10:00", tz=TZ)
    for seconds in range(0, 306, 5):
        write_live_sample(path, start + pd.Timedelta(seconds=seconds), {
            "house_load_w": 1000.0 + seconds,
            "pv_w": 2000.0,
            "grid_w": -500.0,
            "battery_w": 500.0,
            "wallbox_w": 0.0,
        })
    frame = read_live_slot_averages(
        path, start, start + pd.Timedelta(minutes=15), TZ, 15,
        min_coverage_seconds=180, max_gap_seconds=10)
    # Linearer Verlauf 1000..1305 W über 305 s -> Mittel 1152,5 W.
    assert frame.loc[start, "house_w"] == pytest.approx(1152.5, abs=0.1)
    assert frame.loc[start, "pv_w"] == pytest.approx(2000.0)


def test_live_samples_do_not_bridge_large_gaps(tmp_path):
    path = str(tmp_path / "history.sqlite")
    start = pd.Timestamp("2026-07-27 10:00", tz=TZ)
    write_live_sample(path, start, {"house_load_w": 1000.0})
    write_live_sample(
        path, start + pd.Timedelta(minutes=5), {"house_load_w": 1000.0})
    frame = read_live_slot_averages(
        path, start, start + pd.Timedelta(minutes=15), TZ, 15,
        min_coverage_seconds=30, max_gap_seconds=10)
    assert frame.empty or frame["house_w"].dropna().empty


def test_deferrable_power_feedback_is_read_for_dashboard(tmp_path):
    path = str(tmp_path / "history.sqlite")
    ts = pd.Timestamp("2026-07-27 10:00", tz=TZ)
    write_load_feedback(path, ts, "Waschmaschine", "__load__", {
        "on": True, "power_w": 1842.0, "fresh": True, "age_seconds": 1.0,
    })

    power = read_load_stage_power(
        path, "Waschmaschine", ["__load__"], ts,
        ts + pd.Timedelta(minutes=15), TZ)

    assert power["__load__"].loc[ts] == 1842.0


def test_controllable_feedback_is_removed_from_base_history(tmp_path):
    cfg = make_config()
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "history.sqlite")
    cfg.forecast.disaggregation_min_samples = 3
    cfg.controllable_loads = [
        ControllableLoad(
            name="Pool", type="thermal", enabled=True,
            stages=[LoadStage(
                "WP", power_w=1000.0, heat_w=4000.0,
                feedback_topic="pool/wp/on")])
    ]
    start = pd.Timestamp("2026-07-20 00:00", tz=TZ)
    index = pd.date_range(start, periods=4 * 96, freq="15min")
    embedded = pd.Series(
        np.where(index.hour == 10, 1000.0, 0.0), index=index)
    history = pd.Series(1500.0, index=index) + embedded
    # Drei vollständige Rückmeldungstage reichen für das Erwartungsprofil.
    for ts in index[index < start + pd.Timedelta(days=3)]:
        on = ts.hour == 10
        write_load_feedback(
            cfg.e3dc_rscp.history_db_path, ts, "Pool", "WP", {
                "on": on, "power_w": 1000.0 if on else 0.0,
                "fresh": True, "age_seconds": 0.0,
            })
    forecaster = LoadForecaster(cfg)
    training, evaluation, diag = load_models.disaggregate(
        cfg, forecaster, history, index[-1] + pd.Timedelta(minutes=15))
    assert training[index.hour == 10].median() == pytest.approx(1500.0)
    assert evaluation.notna().sum() == 3 * 96
    assert evaluation.dropna().median() == pytest.approx(1500.0)
    assert diag["sources"] == ["Pool/WP"]


def test_shared_power_topic_is_subtracted_only_once(tmp_path):
    """Ein gemeinsamer Pool-Zähler wird für mehrere Schwellwert-Stufen
    abonniert, ist energetisch aber genau eine Messquelle."""
    cfg = make_config()
    path = str(tmp_path / "history.sqlite")
    cfg.e3dc_rscp.history_db_path = path
    cfg.controllable_loads = [ControllableLoad(
        name="Pool", type="thermal", enabled=True,
        stages=[
            LoadStage("groß", 660, 3000, power_topic="pool/total-power"),
            LoadStage("klein", 400, 1500, power_topic="pool/total-power"),
        ])]
    start = pd.Timestamp("2026-07-27 10:00", tz=TZ)
    for quarter, power in enumerate((0.0, 620.0, 1120.0, 400.0)):
        stamp = start + pd.Timedelta(minutes=15 * quarter)
        for stage in ("groß", "klein"):
            write_load_feedback(path, stamp, "Pool", stage, {
                "on": power > 10.0, "power_w": power,
                "fresh": True, "age_seconds": 0.0})
    measured, complete, labels = read_controllable_load_power(
        path, cfg.controllable_loads, start,
        start + pd.Timedelta(hours=1), TZ, 15)
    assert complete.all()
    assert measured.to_list() == [0.0, 620.0, 1120.0, 400.0]
    assert labels == [
        "Pool/groß + Pool/klein (gemeinsame Leistung)"]


def test_deferrable_power_feedback_is_removed_from_base_history(tmp_path):
    cfg = make_config()
    path = str(tmp_path / "history.sqlite")
    cfg.e3dc_rscp.history_db_path = path
    cfg.controllable_loads = [ControllableLoad(
        name="Waschmaschine", type="deferrable", enabled=True,
        power_w=2000.0, runtime_minutes=60,
        power_topic="washer/power")]
    start = pd.Timestamp("2026-07-27 10:00", tz=TZ)
    index = pd.date_range(start, periods=8, freq="15min")
    embedded = pd.Series(
        [1800.0, 1800.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=index)
    history = pd.Series(900.0, index=index) + embedded
    for stamp, power in embedded.items():
        write_load_feedback(path, stamp, "Waschmaschine", "__load__", {
            "on": power > 10.0, "power_w": power,
            "fresh": True, "age_seconds": 0.0})
    training, evaluation, diag = load_models.disaggregate(
        cfg, LoadForecaster(cfg), history,
        index[-1] + pd.Timedelta(minutes=15))
    assert training.to_list() == pytest.approx([900.0] * len(index))
    assert evaluation.dropna().to_list() == pytest.approx(
        [900.0] * len(index))
    assert diag["sources"] == ["Waschmaschine"]


def test_ensemble_weights_prefer_better_model_after_six_folds():
    cfg = make_config()
    cfg.forecast.load_ensemble_min_folds = 6
    rows = []
    for day in range(6):
        for lead in (1.0, 8.0, 30.0):
            rows.append({
                "fold": f"2026-07-{day + 1:02d}", "lead_h": lead,
                "bucket": load_models._bucket_name(
                    lead, cfg.forecast.load_ensemble_horizon_hours),
                "actual": 1000.0, "similar_days": 1020.0, "ml": 1400.0,
            })
    weights, diagnostics = load_models._learn_ensemble(
        cfg, pd.DataFrame(rows))
    assert all(item["learned"] for item in diagnostics.values())
    assert all(value["similar_days"] > value["ml"]
               for value in weights.values())


def test_temperature_residual_requires_and_improves_real_folds():
    cfg = make_config()
    cfg.forecast.temperature_residual_min_folds = 6
    cfg.forecast.temperature_residual_min_samples = 24
    rows = []
    for day in range(6):
        for quarter in range(8):
            temp = 22.0 + quarter
            base = 1000.0
            rows.append({
                "fold": f"2026-07-{day + 1:02d}", "actual": base
                        + 80.0 * (temp - 20.0),
                "base": base, "temp": temp, "temp_24h": temp - 1.0,
            })
    model, diag = load_models._learn_temperature(
        cfg, pd.DataFrame(rows))
    assert diag["learned"]
    point = pd.Series(
        1000.0, index=pd.date_range(
            "2026-07-27 10:00", periods=8, freq="15min", tz=TZ))
    temp = pd.Series(np.linspace(24.0, 28.0, 8), index=point.index)
    corrected, delta = load_models.apply_temperature_residual(
        point, temp, model, 0.35)
    assert corrected.iloc[-1] > point.iloc[-1]
    assert delta.max() <= 350.0 + 1e-9


def test_measurement_beats_the_projected_profile(monkeypatch):
    """Wo die Last GEMESSEN wurde, muss die Messung abgezogen werden - nicht das
    Erwartungsprofil. Vorher wurde ueberall das Profil abgezogen, auch auf
    Slots mit exakter Rueckmeldung, an denen die Last nachweislich stillstand:
    die Nachtprognose lag dadurch bei 400 W statt real 1200 W.
    """
    import pandas as pd

    from ems import load_models as lm
    from ems.config import ControllableLoad, LoadStage
    from ems.forecast import LoadForecaster
    from tests.test_synthetic import make_config

    cfg = make_config()
    cfg.forecast.disaggregate_controllable_loads = True
    cfg.forecast.disaggregation_project_unmeasured = False
    cfg.controllable_loads = [ControllableLoad(
        name="Pool", type="thermal", enabled=True, target_c=28.0,
        stages=[LoadStage("klein", 400, 1000,
                          power_topic="homie/pool/power")])]
    idx = pd.date_range("2026-07-20", periods=96, freq="15min",
                        tz=cfg.general.timezone)
    total = pd.Series(1200.0, index=idx)          # echte Hauslast
    measured = pd.Series(0.0, index=idx)          # Pumpe stand still
    complete = pd.Series(True, index=idx)

    monkeypatch.setattr(lm, "read_controllable_load_power",
                        lambda *a, **k: (measured, complete, ["Pool/klein"]))
    # Profil, das faelschlich 800 W erwartet - darf hier nichts abziehen.
    monkeypatch.setattr(lm, "_embedded_profile",
                        lambda *a, **k: pd.Series(800.0, index=idx))
    training, evaluation, diag = lm.disaggregate(
        cfg, LoadForecaster(cfg), total, idx[-1])
    assert training.median() == pytest.approx(1200.0)
    assert diag["coverage_percent"] == pytest.approx(100.0)



def test_abgeschaltete_last_bleibt_aus_der_grundlast(tmp_path):
    """Der Ein/Aus-Schalter darf die Messhistorie nicht umdeuten.

    Der Pool wird im Dashboard abgeschaltet (Saisonende). Seine 178,6 kWh aus
    dem Sommer blieben damit als Grundlast in der Trainingshistorie stehen -
    die Prognose sagte Poolbetrieb voraus, der nie wieder stattfand.
    """
    path = str(tmp_path / "history.sqlite")
    pool = ControllableLoad(
        name="Pool", type="thermal", enabled=False,
        stages=[LoadStage("WP", power_w=1000.0, heat_w=4000.0,
                          control_topic="pool/wp/set",
                          power_topic="pool/wp/power")])
    start = pd.Timestamp("2026-07-27 10:00", tz=TZ)
    for quarter, power in enumerate((0.0, 1000.0, 1000.0, 0.0)):
        write_load_feedback(path, start + pd.Timedelta(minutes=15 * quarter),
                            "Pool", "WP", {"on": power > 10.0,
                                           "power_w": power, "fresh": True,
                                           "age_seconds": 0.0})
    measured, complete, labels = read_controllable_load_power(
        path, [pool], start, start + pd.Timedelta(hours=1), TZ, 15)

    assert labels == ["Pool/WP"]
    assert measured.to_list() == [0.0, 1000.0, 1000.0, 0.0]
    assert complete.all()


def test_last_ohne_schaltkanal_zaehlt_zur_grundlast(tmp_path):
    """Die Waschmaschinen haben absichtlich kein control_topic.

    Das EMS misst sie nur; sie laufen unabhaengig weiter. Wuerde ihre Energie
    abgezogen, saehe die Prognose sie nie - und der Optimierer plant sie auch
    nicht ein, weil sie abgeschaltet sind.
    """
    path = str(tmp_path / "history.sqlite")
    waschmaschine = ControllableLoad(
        name="Waschmaschine", type="deferrable", enabled=False,
        power_w=2000.0, runtime_minutes=60, power_topic="washer/power")
    start = pd.Timestamp("2026-07-27 10:00", tz=TZ)
    for quarter, power in enumerate((0.0, 1800.0, 1800.0, 0.0)):
        write_load_feedback(path, start + pd.Timedelta(minutes=15 * quarter),
                            "Waschmaschine", "__load__",
                            {"on": power > 50.0, "power_w": power,
                             "fresh": True, "age_seconds": 0.0})
    measured, _complete, labels = read_controllable_load_power(
        path, [waschmaschine], start, start + pd.Timedelta(hours=1), TZ, 15)

    assert labels == []
    assert measured.eq(0.0).all()


def test_grundlast_folgt_dem_schaltkanal(tmp_path):
    """Gegenprobe auf der Ebene, die Waechter und Archiv benutzen."""
    path = str(tmp_path / "history.sqlite")
    start = pd.Timestamp("2026-07-27 10:00", tz=TZ)
    for quarter in range(4):
        stamp = start + pd.Timedelta(minutes=15 * quarter)
        write_load_feedback(path, stamp, "Pool", "WP",
                            {"on": True, "power_w": 1000.0, "fresh": True,
                             "age_seconds": 0.0})
    write_house_load(path, {stamp.tz_convert("UTC").isoformat(): 1500.0
                            for stamp in pd.date_range(start, periods=4,
                                                       freq="15min")})
    pool = ControllableLoad(
        name="Pool", type="thermal", enabled=False,
        stages=[LoadStage("WP", power_w=1000.0, heat_w=4000.0,
                          control_topic="pool/wp/set",
                          power_topic="pool/wp/power")])
    basis = read_base_house_load(path, [pool], start,
                                 start + pd.Timedelta(hours=1), TZ, 15)

    assert basis.dropna().eq(500.0).all()


def test_temperatur_residual_meldet_sammeln_und_verwerfen_getrennt():
    """"52/6 Tage" las sich wie ein Fortschrittsbalken, war aber ein Urteil."""
    zustand = load_models._STATUS
    vorher = dict(zustand)
    try:
        zustand.update({"disaggregation": {}, "ensemble": {}, "temperature": {
            "enabled": True, "learned": False, "folds": 3, "min_folds": 6}})
        assert "sammelt 3/6 Tage" in load_models.status_summary()

        zustand["temperature"] = {
            "enabled": True, "learned": False, "folds": 52, "min_folds": 6,
            "mae_before_w": 396.9, "mae_after_w": 395.4}
        assert "verworfen (nur 0.4 % besser)" in load_models.status_summary()

        zustand["temperature"] = {
            "enabled": True, "learned": True, "folds": 52, "min_folds": 6}
        assert "Temperatur-Residual aktiv" in load_models.status_summary()
    finally:
        zustand.clear()
        zustand.update(vorher)


def _residual_archive(tmp_path, wechsel_vor_tagen: int, alt: dict, neu: dict,
                      roh_w: float = 800.0, tage: int = 12):
    """Zwoelf Tagessnapshots (Basis = Rohprognose x damaliges Profil) bei 2 °C;
    das Profil wechselt ``wechsel_vor_tagen`` vor ``now``. Ist = Rohprognose."""
    from ems.local_history import (write_calibration_snapshot,
                                   write_optimizer_forecast_archive)
    cfg = make_config()
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "history.sqlite")
    cfg.forecast.temperature_residual_min_folds = 6
    cfg.forecast.temperature_residual_min_samples = 24
    now = pd.Timestamp("2026-11-15 00:00", tz=TZ)
    wechsel = now - pd.Timedelta(days=wechsel_vor_tagen)
    start = now - pd.Timedelta(days=tage)
    path = cfg.e3dc_rscp.history_db_path
    write_calibration_snapshot(
        path, start - pd.Timedelta(days=7), {}, {"load_hourly": alt})
    write_calibration_snapshot(path, wechsel, {}, {"load_hourly": neu})
    for tag in range(tage):
        issue = start + pd.Timedelta(days=tag, minutes=5)
        index = pd.date_range(
            issue.floor("15min"), periods=96, freq="15min", tz=TZ)
        profil = neu if issue >= wechsel else alt
        faktor = np.array([profil.get(int(h), 1.0) for h in index.hour])
        write_optimizer_forecast_archive(path, issue, {
            "house_load_w": pd.Series(roh_w * faktor, index=index),
            "house_load_base_w": pd.Series(roh_w * faktor, index=index),
            "ambient_temp_c": pd.Series(2.0, index=index),
        })
    actual = pd.Series(
        roh_w, index=pd.date_range(start, now, freq="15min", inclusive="left"))
    return cfg, now, actual


def _residual_delta(cfg, rows, basis_w: float = 800.0):
    model, _ = load_models._learn_temperature(cfg, rows)
    point = pd.Series(basis_w, index=pd.date_range(
        "2026-11-15 00:00", periods=8, freq="15min", tz=TZ))
    temp = pd.Series(2.0, index=pd.date_range(
        "2026-11-14 00:00", periods=200, freq="15min", tz=TZ))
    _, delta = load_models.apply_temperature_residual(point, temp, model, 0.35)
    return delta


def test_residual_traegt_den_fehler_des_alten_profils_nicht_weiter(tmp_path):
    """Profilwechsel mitten im Lernfenster: das alte Profil lag 25 % zu hoch,
    das neue trifft. Neun von zwoelf Lerntagen stammen noch vom alten - ihr
    Fehler (-200 W) gehoert dem alten Profil und darf nicht von der Basis mit
    dem neuen abgezogen werden (Nacht 14./15.11.2026: -90 W von einer
    treffenden Basis)."""
    alt = {h: 1.25 for h in range(24)}
    neu = {h: 1.0 for h in range(24)}
    cfg, now, actual = _residual_archive(tmp_path, 3, alt, neu)

    # Bisheriges Verhalten (ohne Kenntnis des Profils): der Altfehler landet
    # im Kaeltekoeffizienten und zieht die neue, treffende Basis herunter.
    rows_alt, _ = load_models._collect_archive_rows(cfg, now, actual)
    assert _residual_delta(cfg, rows_alt).mean() < -100.0

    rows, _ = load_models._collect_archive_rows(cfg, now, actual, neu)
    assert rows["base"].to_numpy() == pytest.approx(800.0)
    assert _residual_delta(cfg, rows).abs().max() < 1.0


def test_residual_rechnet_nur_die_geaenderten_stunden_um(tmp_path):
    alt = {h: 1.0 for h in range(24)}
    neu = dict(alt)
    neu[3] = 0.8                               # nur 03 Uhr wurde gesenkt
    cfg, now, actual = _residual_archive(tmp_path, 3, alt, neu, tage=8)
    rows, _ = load_models._collect_archive_rows(cfg, now, actual, neu)
    stunde = pd.DatetimeIndex(rows["target"]).hour
    assert rows.loc[stunde == 3, "base"].to_numpy() == pytest.approx(640.0)
    assert rows.loc[stunde != 3, "base"].to_numpy() == pytest.approx(800.0)


def test_residual_ohne_bekanntes_altprofil_bleibt_unveraendert(tmp_path):
    """Kein Archivstand vor dem Snapshot oder einer ohne Stundenprofil: der
    damalige Faktor ist unbekannt - nichts erfinden, Zeile unveraendert."""
    from ems.local_history import connect
    alt = {h: 1.25 for h in range(24)}
    neu = {h: 1.0 for h in range(24)}
    cfg, now, actual = _residual_archive(tmp_path, 3, alt, neu)
    unveraendert, _ = load_models._collect_archive_rows(cfg, now, actual)

    con = connect(cfg.e3dc_rscp.history_db_path)
    con.execute("UPDATE calibration_history SET profile_json='{}'")
    con.commit()
    con.close()
    rows, _ = load_models._collect_archive_rows(cfg, now, actual, neu)
    assert rows["base"].to_numpy() == pytest.approx(
        unveraendert["base"].to_numpy())

    con = connect(cfg.e3dc_rscp.history_db_path)
    con.execute("DELETE FROM calibration_history")
    con.commit()
    con.close()
    rows, _ = load_models._collect_archive_rows(cfg, now, actual, neu)
    assert rows["base"].to_numpy() == pytest.approx(
        unveraendert["base"].to_numpy())


def test_analyse_lernt_nach_einem_profilwechsel_sofort_neu(monkeypatch):
    """Das Profil gehoert in den Cache-Schluessel der Analyse."""
    cfg = make_config()
    now = pd.Timestamp("2026-11-15 00:00", tz=TZ)
    gesehen = []

    def sammeln(config, jetzt, actual, load_hourly=None):
        gesehen.append(load_hourly)
        return pd.DataFrame(), 0

    monkeypatch.setattr(load_models, "_collect_archive_rows", sammeln)
    monkeypatch.setitem(load_models._ANALYSIS_CACHE, "key", None)
    monkeypatch.setitem(load_models._ANALYSIS_CACHE, "value", None)
    status = dict(load_models._STATUS)
    try:
        actual = pd.Series([1.0, 2.0])
        load_models.analyze(cfg, now, actual, load_hourly={0: 1.0})
        load_models.analyze(cfg, now, actual, load_hourly={0: 1.0})
        load_models.analyze(cfg, now, actual, load_hourly={0: 0.9})
    finally:
        load_models._STATUS.clear()
        load_models._STATUS.update(status)
    assert gesehen == [{0: 1.0}, {0: 0.9}]


# --- ML-Kandidat ueber den taeglichen Stichzeitwechsel -------------------- #

def _ml_zyklus(cfg, verlauf, jetzt):
    """Ein Zyklus wie in run_once: Kandidaten rechnen, danach (hinter dem
    Solver) das wartende Schattenmodell trainieren. Die Historie reicht wie im
    Betrieb nur bis 75 Minuten vor ``jetzt`` (history_settle_minutes)."""
    import threading

    historie = verlauf[verlauf.index <= jetzt - pd.Timedelta(minutes=75)]
    kandidaten = load_models.candidate_forecasts(
        LoadForecaster(cfg), historie, jetzt, 96)
    load_models.start_pending_ml_training()
    for thread in threading.enumerate():
        if thread.name == "ems-load-ml-shadow":
            thread.join()
    return kandidaten


@pytest.fixture
def ml_schatten(monkeypatch):
    """Sauberer Schattenmodell-Zustand und ein Zaehler der Trainingslaeufe je
    Thread."""
    import threading

    import sklearn.ensemble

    from ems import forecast as fc_mod

    echt = sklearn.ensemble.HistGradientBoostingRegressor
    laeufe = []

    class Zaehlend(echt):
        def fit(self, *args, **kwargs):
            laeufe.append(threading.current_thread().name)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(sklearn.ensemble, "HistGradientBoostingRegressor",
                        Zaehlend)

    def leeren():
        fc_mod._ML_CACHE.clear()
        load_models._ML_PENDING.clear()
        load_models._ML_TRAINING.clear()
        load_models._ML_READY.clear()
        getattr(load_models, "_ML_LAST", {}).clear()

    leeren()
    cfg = make_config()
    cfg.forecast.method = "ml"
    cfg.forecast.weight_same_temp = 0.0
    cfg.forecast.half_life_days = 0.0
    cfg.forecast.load_ensemble_enabled = True
    cfg.forecast.load_ensemble_ml_lookback_days = 30
    cfg.calibration.enabled = False
    index = pd.date_range("2026-10-20 00:00", "2026-12-04 00:00", freq="15min",
                          tz="UTC", inclusive="left").tz_convert(TZ)
    stunde = index.hour
    verlauf = pd.Series(
        np.where((stunde >= 8) & (stunde < 20), 800.0, 200.0), index=index)
    yield cfg, verlauf, laeufe
    leeren()


@pytest.mark.slow
def test_ml_kandidat_bleibt_ueber_den_stichzeitwechsel_verfuegbar(ml_schatten):
    """Der ML-Kandidat darf nachts nicht fuer fuenf Zyklen verschwinden.

    Mit jedem Zyklus nach der taeglichen Stichzeit (00:00 UTC) kommt noch ein
    Slot von davor in die Historie (history_settle_minutes), der
    Bereitschaftsschluessel wechselt also fuenfmal. Bis das Modell zur neuen
    Datenbasis fertig ist, rechnet das zuletzt fertige weiter. Im Archiv
    28.07.-09.12.2026 fehlte der Kandidat in 134 von 135 Naechten genau fuenf
    Staende lang (01:00-02:00 MEZ, im Sommer 00:00-01:00 MESZ); ``combine``
    lieferte dort reines similar_days, obwohl ``forecast.method`` "ml" ist.
    """
    cfg, verlauf, laeufe = ml_schatten
    vortag = pd.Timestamp("2026-12-02 12:00", tz="UTC").tz_convert(TZ)
    # Kaltstart: der erste Zyklus hat noch kein Modell, der zweite schon.
    assert "ml" not in _ml_zyklus(cfg, verlauf, vortag)
    assert "ml" in _ml_zyklus(cfg, verlauf, vortag + pd.Timedelta(minutes=15))
    fehlend = []
    stichzeit = pd.Timestamp("2026-12-03 00:00", tz="UTC").tz_convert(TZ)
    for schritt in range(-1, 7):            # 23:45 bis 01:30 UTC
        jetzt = stichzeit + pd.Timedelta(minutes=15 * schritt)
        if "ml" not in _ml_zyklus(cfg, verlauf, jetzt):
            fehlend.append(jetzt.tz_convert("UTC").strftime("%H:%M"))
    assert fehlend == [], f"ML-Kandidat fehlt in den Zyklen {fehlend} UTC"
    # Trainiert wird weiterhin nur hinter dem Solver, nie im Zyklus selbst.
    assert "MainThread" not in laeufe, laeufe


@pytest.mark.slow
def test_ml_kandidat_nutzt_kein_veraltetes_modell(ml_schatten):
    """Weiterverwendet wird nur ein Modell, dessen Historie den 7-Tage-Lag des
    Horizonts noch traegt: nach mehreren Tagen ohne fertiges Training faellt
    der Kandidat wie bisher aus, statt mit leerem Lag zu rechnen."""
    cfg, verlauf, _ = ml_schatten
    start = pd.Timestamp("2026-11-25 12:00", tz="UTC").tz_convert(TZ)
    _ml_zyklus(cfg, verlauf, start)
    assert "ml" in _ml_zyklus(cfg, verlauf, start + pd.Timedelta(minutes=15))
    spaeter = start + pd.Timedelta(days=7)
    assert "ml" not in _ml_zyklus(cfg, verlauf, spaeter)
    assert "ml" in _ml_zyklus(cfg, verlauf, spaeter + pd.Timedelta(minutes=15))
