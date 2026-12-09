"""Tests der RSCP-Anbindung mit gemocktem E3DC-Client (kein pye3dc/Hardware)."""
from __future__ import annotations

from ems.rscp import E3DCLink
from tests.test_synthetic import make_config


def test_house_history_refresh_window_waits_and_overlaps():
    import pandas as pd
    from ems.main import _house_history_refresh_window
    now = pd.Timestamp("2026-07-16 15:30", tz="Europe/Berlin")
    last = now - pd.Timedelta(minutes=15)  # möglicherweise unreifer Nullwert
    start, end = _house_history_refresh_window(now, last, 15, 60, 3)
    assert end == now - pd.Timedelta(minutes=60)
    assert start == end - pd.Timedelta(hours=3)


def test_house_history_refresh_window_initial_read_is_one_day():
    import pandas as pd
    from ems.main import _house_history_refresh_window
    now = pd.Timestamp("2026-07-16 15:37", tz="Europe/Berlin")
    start, end = _house_history_refresh_window(now, None, 15, 60, 3)
    assert end == pd.Timestamp("2026-07-16 14:30", tz="Europe/Berlin")
    assert end - start == pd.Timedelta(days=1)


class FakeE3DC:
    # Struktur wie pye3dc 0.10 poll() gegen echte Hardware verifiziert:
    # Akku steht unter consumption.battery (+ = Laden), PV unter production.solar.
    def __init__(self):
        self.limits = None
        self.limit_calls = []          # Verlauf aller set_power_limits(enable=…)
        self.limits_rc = 0             # Rückgabecode (0=ok, 1=angepasst, -1=Fehler)
        self.last_power = None
        self.power_calls = []
        self.derate_percent = 1.0
        self.derate_write_error = None
        self.battery_data_error = None
        self.battery_data = {
            "BAT_RSOC": 63.4,
            "BAT_RSOC_REAL": 67.0,
            "BAT_USABLE_CAPACITY": 24.5,
            "BAT_USABLE_REMAINING_CAPACITY": 15.533,
            "BAT_FCC": 25.9,
            "BAT_RC": 17.35,
            "BAT_MODULE_VOLTAGE": 700.0,
            "BAT_CURRENT": 1.28,
            "BAT_SPECIFIED_CAPACITY": 22344.0,
        }
        self._poll = {
            "stateOfCharge": 63.0,
            "production": {"solar": 4200.0, "add": 0.0, "grid": -1500.0},
            "consumption": {"house": 1800.0, "wallbox": 0.0, "battery": 900.0},
        }

    def poll(self):
        return self._poll

    def get_db_data_timestamp(self, startTimestamp, timespanSeconds, keepAlive=False):
        self.last_db_ts = startTimestamp
        # Energie Wh je 15-min-Fenster (konstant für den Test):
        # Last = solar + bat_out + grid_in(import) - bat_in - grid_out(export)
        #      = 500 + 300 + 250 - 100 - 50 = 900 Wh -> *4 = 3600 W
        return {"solarProduction": 500.0, "bat_power_out": 300.0,
                "grid_power_out": 250.0, "bat_power_in": 100.0,
                "grid_power_in": 50.0, "stateOfCharge": 50.0}

    def get_system_info(self):
        return {"model": "S10X", "maxAcPower": 12000,
                "maxBatChargePower": 12480, "maxBatDischargePower": 12120}

    def get_power_settings(self, keepAlive=False):
        limits = self.limits or {}
        return {
            "dischargeStartPower": 100, "powerSaveEnabled": True,
            "powerLimitsUsed": bool(limits.get("enable", False)),
            "maxChargePower": limits.get("max_charge", 12480),
            "maxDischargePower": limits.get("max_discharge", 12120),
        }

    def set_power_limits(self, enable=None, max_charge=None, max_discharge=None,
                         keepAlive=False):
        self.limits = {"enable": enable, "max_charge": max_charge,
                       "max_discharge": max_discharge}
        self.limit_calls.append(bool(enable))
        return self.limits_rc

    def sendRequest(self, req, retries=3, keepAlive=False):
        # Erwartet SET_POWER-Container -> Mode/Value mitschreiben
        tag, typ, val = req
        from e3dc._rscpTags import RscpTag, RscpType
        if tag == RscpTag.BAT_REQ_DATA:
            if self.battery_data_error is not None:
                raise self.battery_data_error
            requested = {item[0] for item in val}
            response = []
            if RscpTag.BAT_REQ_SPECIFICATION in requested:
                response.append((RscpTag.BAT_SPECIFICATION.name, "Container", [
                    (RscpTag.BAT_SPECIFIED_CAPACITY.name, "Float32",
                     self.battery_data["BAT_SPECIFIED_CAPACITY"]),
                ]))
            mapping = {
                RscpTag.BAT_REQ_RSOC: RscpTag.BAT_RSOC,
                RscpTag.BAT_REQ_RSOC_REAL: RscpTag.BAT_RSOC_REAL,
                RscpTag.BAT_REQ_USABLE_CAPACITY: RscpTag.BAT_USABLE_CAPACITY,
                RscpTag.BAT_REQ_USABLE_REMAINING_CAPACITY:
                    RscpTag.BAT_USABLE_REMAINING_CAPACITY,
                RscpTag.BAT_REQ_FCC: RscpTag.BAT_FCC,
                RscpTag.BAT_REQ_RC: RscpTag.BAT_RC,
                RscpTag.BAT_REQ_MODULE_VOLTAGE: RscpTag.BAT_MODULE_VOLTAGE,
                RscpTag.BAT_REQ_CURRENT: RscpTag.BAT_CURRENT,
            }
            for request_tag, response_tag in mapping.items():
                if request_tag in requested:
                    response.append((
                        response_tag.name, "Float32",
                        self.battery_data[response_tag.name]))
            return (RscpTag.BAT_DATA.name, "Container", response)
        if tag == RscpTag.EMS_REQ_SET_DERATE_PERCENT:
            if self.derate_write_error:
                raise self.derate_write_error
            self.derate_percent = float(val)
            return (tag, RscpType.Float32, self.derate_percent)
        rec = {}
        if isinstance(val, list):
            for c in val:
                ct, cty, cv = c
                rec[getattr(ct, "name", str(ct))] = cv
        self.last_power = (rec.get("EMS_REQ_SET_POWER_MODE"),
                           rec.get("EMS_REQ_SET_POWER_VALUE"))
        self.power_calls.append(self.last_power)
        return (RscpTag.EMS_SET_POWER, RscpType.Uint32, rec.get("EMS_REQ_SET_POWER_VALUE", 0))

    def sendRequestTag(self, tag, retries=3, keepAlive=False):
        from e3dc._rscpTags import RscpTag
        return {
            RscpTag.EMS_REQ_DERATE_AT_PERCENT_VALUE: self.derate_percent,
            RscpTag.EMS_REQ_DERATE_AT_POWER_VALUE: 16400.0 * self.derate_percent,
            RscpTag.EMS_REQ_INSTALLED_PEAK_POWER: 16400,
            RscpTag.EMS_REQ_IS_PV_DERATING: self.derate_percent < 0.999,
        }[tag]


def _link(**rscp):
    cfg = make_config()
    for k, v in rscp.items():
        setattr(cfg.e3dc_rscp, k, v)
    link = E3DCLink(cfg)
    link._e3dc = FakeE3DC()          # echten Verbindungsaufbau umgehen
    return cfg, link


def test_read_live_mapping():
    cfg, link = _link()
    live = link.read_live()
    assert live["soc_percent"] == 63.4
    assert live["soc_source"] == "BAT_RSOC"
    assert live["soc_ems_percent"] == 63.0
    assert live["rsoc_real_percent"] == 67.0
    assert live["usable_capacity_ah"] == 24.5
    assert live["usable_remaining_capacity_ah"] == 15.533
    assert live["full_charge_capacity_ah"] == 25.9
    assert live["remaining_capacity_ah"] == 17.35
    assert live["battery_voltage_v"] == 700.0
    assert live["battery_current_a"] == 1.28
    assert live["pv_w"] == 4200.0
    assert live["house_load_w"] == 1800.0
    assert live["grid_w"] == -1500.0     # grid_sign 1.0
    assert live["battery_w"] == 900.0


def test_pv_curtailment_is_written_verified_and_restored():
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    fake = link._e3dc
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    assert status["ok"] is True
    assert status["actual"]["percent"] == 25.0
    assert link._curtailment_active is True
    link.close()
    assert fake.derate_percent == 1.0
    assert link._e3dc is None


def test_pv_curtailment_write_failure_is_reported():
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    link._e3dc.derate_write_error = RuntimeError("not authorized")
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    assert status["ok"] is False
    assert status["state"] == "curtailment_write_failed"


def test_pv_curtailment_unavailable_without_control():
    """Abregelung UNTER dem WR-Clipping (echter Aktor nötig), aber
    Abregelsteuerung deaktiviert -> als Ausfall gemeldet (nicht still ignoriert)."""
    cfg, link = _link(curtailment_control_enabled=False)
    # PV knapp über AC-Nennleistung, aber viel mehr Abregelung verlangt als das
    # physische Clipping hergibt -> das bräuchte einen Aktor.
    pv = cfg.inverter.max_ac_power_w + 300.0
    status = link.apply_pv_curtailment({"pv_w": pv, "pv_curtail_w": 4100})
    assert status["ok"] is False and status["state"] == "curtailment_unavailable"


def test_pv_curtailment_inherent_clip_is_not_a_failure():
    """Fehlalarm-Fix: ohne Aktor ist eine Abregelung, die nur das physische
    WR-Clipping (PV über AC-Nennleistung) darstellt, KEIN Steuer-Ausfall – der
    Wechselrichter erledigt das automatisch (Akku 100 %, Peak, PV-Spitze)."""
    cfg, link = _link(curtailment_control_enabled=False)
    max_ac = cfg.inverter.max_ac_power_w
    status = link.apply_pv_curtailment(
        {"pv_w": max_ac + 3000.0, "pv_curtail_w": 3000.0})
    assert status["state"] == "not_required" and status["ok"] is None


def test_pv_curtailment_not_required_is_noop():
    """Keine Abregelung geplant und keine aktive Grenze -> No-op ohne Alarm."""
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 0.0})
    assert status["state"] == "not_required" and status["ok"] is None
    assert link._curtailment_active is False


def test_pv_curtailment_readback_mismatch_is_reported():
    """Bleibt der zurückgelesene Derate-Wert vom Soll entfernt (Schreiben ohne
    Wirkung), wird das als curtailment_mismatch gemeldet."""
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    from e3dc._rscpTags import RscpTag
    orig = link._e3dc.sendRequest

    def stuck(req, retries=3, keepAlive=False):
        if req[0] == RscpTag.EMS_REQ_SET_DERATE_PERCENT:
            return None                       # Schreiben ohne Wirkung
        return orig(req, retries=retries, keepAlive=keepAlive)
    link._e3dc.sendRequest = stuck
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    assert status["ok"] is False and status["state"] == "curtailment_mismatch"


def test_read_energy_total_flags_implausible_balance():
    """Weicht die gemeldete Last stark von der Energiebilanz ab, ist die
    Zählerlage unplausibel (balance_ok=False)."""
    _cfg, link = _link()
    original = link._e3dc.get_db_data_timestamp

    def with_bad_consumption(*args, **kwargs):
        data = original(*args, **kwargs)
        data["consumption"] = 100.0            # Bilanz wäre 900 Wh -> Rest 800
        return data

    link._e3dc.get_db_data_timestamp = with_bad_consumption
    import pandas as pd
    data = link.read_energy_total(
        pd.Timestamp("2026-07-22 00:00", tz="Europe/Berlin"),
        pd.Timestamp("2026-07-22 12:00", tz="Europe/Berlin"))
    assert data["balance_ok"] is False
    assert data["balance_residual_wh"] == 800.0


def test_read_live_sign_flip_and_cache():
    cfg, link = _link(grid_sign=-1.0, batt_sign=-1.0)
    live = link.read_live()
    assert live["grid_w"] == 1500.0
    assert live["battery_w"] == -900.0
    # Cache: zweiter Aufruf ohne force liefert dasselbe Objekt
    assert link.read_live() is live


def test_read_live_graceful_failure():
    cfg, link = _link()

    class Boom:
        def poll(self):
            raise RuntimeError("keine Verbindung")
    link._e3dc = Boom()
    assert link.read_live() is None


def test_read_live_falls_back_to_ems_soc_when_battery_tags_fail():
    _cfg, link = _link()
    link._e3dc.battery_data_error = RuntimeError("Tag nicht unterstützt")
    live = link.read_live()
    assert live["soc_percent"] == 63.0
    assert live["soc_source"] == "EMS_BAT_SOC"


def test_read_live_rejects_unverified_divergent_bat_rsoc():
    _cfg, link = _link()
    link._e3dc.battery_data["BAT_RSOC"] = 80.0
    # Kapazitätsverhältnis bleibt bei 63,4 % und entlarvt den Ausreißer.
    live = link.read_live()
    assert live["soc_percent"] == 63.0
    assert live["soc_source"] == "EMS_BAT_SOC"


def test_read_live_uses_validated_bat_rsoc_if_ems_soc_is_spurious_zero():
    _cfg, link = _link()
    link._e3dc._poll["stateOfCharge"] = 0.0
    live = link.read_live()
    assert live["soc_percent"] == 63.4
    assert live["soc_source"] == "BAT_RSOC"


def test_read_energy_total_uses_single_aggregate_and_balances_load():
    _cfg, link = _link()
    import pandas as pd
    data = link.read_energy_total(
        pd.Timestamp("2026-07-22 00:00", tz="Europe/Berlin"),
        pd.Timestamp("2026-07-22 12:00", tz="Europe/Berlin"))
    assert data["pv_wh"] == 500.0
    assert data["grid_import_wh"] == 250.0
    assert data["grid_export_wh"] == 50.0
    assert data["bat_in_wh"] == 100.0
    assert data["bat_out_wh"] == 300.0
    assert data["load_wh"] == 900.0


def test_dashboard_control_toggle_releases_limits_before_disabling():
    cfg, link = _link(control_enabled=True)
    link._limits_active = True
    result = link.set_control_enabled(False)
    assert result["enabled"] is False
    assert result["released"] is True
    assert cfg.e3dc_rscp.control_enabled is False
    assert link._e3dc.limit_calls[-1] is False
    assert result["verified"] is True
    assert result["control_status"]["ok"] is True

    result = link.set_control_enabled(True)
    assert result["enabled"] is True
    assert cfg.e3dc_rscp.control_enabled is True


def test_dashboard_control_toggle_reports_limits_still_active():
    cfg, link = _link(control_enabled=True)
    link._e3dc.get_power_settings = lambda keepAlive=False: {
        "powerLimitsUsed": True, "maxChargePower": 1200,
        "maxDischargePower": 1400,
    }
    result = link.set_control_enabled(False)
    assert result["enabled"] is False
    assert result["verified"] is False
    assert result["control_status"]["state"] == "mismatch"
    assert cfg.e3dc_rscp.control_enabled is False


def test_close_frees_limits_after_failed_disable_release():
    """S1: schlägt die Limit-Freigabe beim Deaktivieren fehl, bleibt
    _limits_active True und control_enabled fällt trotzdem auf False. close()
    MUSS die Limits dann anhand von _limits_active (nicht control_enabled)
    freigeben – sonst blieben sie dauerhaft aktiv."""
    cfg, link = _link(control_enabled=True)
    link._limits_active = True
    link._e3dc.limits_rc = -1                 # E3DC verweigert die Freigabe
    result = link.set_control_enabled(False)
    assert result["enabled"] is False
    assert cfg.e3dc_rscp.control_enabled is False
    assert link._limits_active is True        # nicht bestätigt -> bleibt aktiv
    fake = link._e3dc
    link._e3dc.limits_rc = 0                   # jetzt akzeptiert der E3DC die Freigabe
    link.close()
    assert fake.limit_calls[-1] is False       # beim Beenden doch freigegeben
    assert link._limits_active is False


def test_disable_stops_watchdog_and_sends_auto_last():
    """S2: beim Ausschalten wird der Watchdog gestoppt und auto als LETZTER
    Befehl gesendet – kein bereits gelesener Manuell-Modus darf danach noch
    einmal nachgesendet werden."""
    cfg, link = _link(control_enabled=True)
    link.manual_power("discharge", watts=2000, seconds=900)   # Mode 2, Watchdog an
    assert link._wd_thread is not None and link._wd_mode == 2
    link.set_control_enabled(False)
    assert link._wd_thread is None             # Watchdog gestoppt
    assert link._wd_mode == 0
    assert link._e3dc.power_calls[-1] == (0, 0)  # letzter Befehl = auto


def test_read_energy_total_validates_reported_consumption():
    _cfg, link = _link()
    original = link._e3dc.get_db_data_timestamp

    def with_consumption(*args, **kwargs):
        data = original(*args, **kwargs)
        data["consumption"] = 850.0
        return data

    link._e3dc.get_db_data_timestamp = with_consumption
    import pandas as pd
    data = link.read_energy_total(
        pd.Timestamp("2026-07-22 00:00", tz="Europe/Berlin"),
        pd.Timestamp("2026-07-22 12:00", tz="Europe/Berlin"))
    assert data["load_wh"] == 850.0
    assert data["balance_residual_wh"] == 50.0
    assert data["balance_ok"] is True


def test_control_disabled_is_noop():
    cfg, link = _link(control_enabled=False)
    link.apply_control({"batt_charge_limit_w": 1000, "batt_discharge_limit_w": 1000})
    assert link._e3dc.limits is None and not link._e3dc.power_calls


def test_control_grid_charge_uses_mode4():
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery
    link.apply_control({"batt_grid_charge_w": 3000, "batt_dc_charge_w": 2000,
                        "batt_ac_charge_w": 3000, "batt_grid_discharge_w": 0,
                        "batt_charge_limit_w": hb.max_dc_charge_w,
                        "batt_discharge_limit_w": hb.max_discharge_w})
    # Mode 4 (grid_charge), Wert = dc+gc = 5000; Limits deaktiviert (Mode regelt)
    fake = link._e3dc
    assert fake.last_power == (4, 5000)
    assert fake.limits["enable"] is False
    link.close()   # Watchdog stoppen, zurück auf auto (Mode 0)
    assert fake.power_calls[-1][0] == 0


def test_control_limit_uses_power_limits_not_mode3():
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery
    # Ladelimit < Hardware-Max, kein Netzladen -> auto + persistentes Limit,
    # KEIN Mode-3-Befehl.
    status = link.apply_control({
        "batt_charge_limit_w": 1200, "batt_grid_charge_w": 0,
        "batt_discharge_limit_w": hb.max_discharge_w,
        "batt_grid_discharge_w": 0})
    assert link._e3dc.limits["enable"] is True
    assert link._e3dc.limits["max_charge"] == 1200
    assert not link._e3dc.power_calls        # kein SET_POWER/Mode 3
    assert status["ok"] is True
    assert status["actual"]["max_charge_w"] == 1200


def test_control_limit_readback_mismatch_is_failure():
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery
    link._e3dc.get_power_settings = lambda keepAlive=False: {
        "powerLimitsUsed": True, "maxChargePower": 2500,
        "maxDischargePower": hb.max_discharge_w,
    }
    status = link.apply_control({
        "batt_charge_limit_w": 1200, "batt_grid_charge_w": 0,
        "batt_discharge_limit_w": hb.max_discharge_w,
        "batt_grid_discharge_w": 0})
    assert status["ok"] is False and status["state"] == "mismatch"
    assert "Laden Soll 1200 W, Ist 2500 W" in status["message"]


def test_control_limit_readback_retries_transient_device_state(monkeypatch):
    import ems.rscp as rscp
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery
    calls = []

    def settings(keepAlive=False):
        calls.append(1)
        return {
            "powerLimitsUsed": len(calls) > 1,
            "maxChargePower": 1200,
            "maxDischargePower": hb.max_discharge_w,
        }

    monkeypatch.setattr(rscp.time, "sleep", lambda _seconds: None)
    link._e3dc.get_power_settings = settings
    status = link.apply_control({
        "batt_charge_limit_w": 1200, "batt_grid_charge_w": 0,
        "batt_discharge_limit_w": hb.max_discharge_w,
        "batt_grid_discharge_w": 0})
    assert status["ok"] is True
    assert len(calls) == 2


def test_control_limit_readback_failure_is_alarm_state():
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery

    def fail(keepAlive=False):
        raise RuntimeError("RSCP nicht erreichbar")

    link._e3dc.get_power_settings = fail
    status = link.apply_control({
        "batt_charge_limit_w": 1200, "batt_grid_charge_w": 0,
        "batt_discharge_limit_w": hb.max_discharge_w,
        "batt_grid_discharge_w": 0})
    assert status["ok"] is False and status["state"] == "readback_failed"
    assert "nicht zurückgelesen" in status["message"]


def test_control_alarm_is_throttled_and_recovery_is_reported():
    import ems.main as main
    cfg = make_config()
    cfg.e3dc_rscp.control_alarm_repeat_minutes = 60

    class Publisher:
        def __init__(self):
            self.alerts = []

        def publish_alert(self, level, message):
            self.alerts.append((level, message))

    pub = Publisher()
    main._control_alarm.update(failed=False, key=None, last=0.0)
    failed = {"ok": False, "state": "mismatch", "message": "Limit falsch"}
    main._publish_control_alarm(pub, cfg, failed)
    main._publish_control_alarm(pub, cfg, failed)
    assert len(pub.alerts) == 1 and pub.alerts[0][0] == "error"
    main._publish_control_alarm(
        pub, cfg, {"ok": True, "state": "confirmed", "message": "bestätigt"})
    assert pub.alerts[-1][0] == "info"
    assert "wieder bestätigt" in pub.alerts[-1][1]


def test_control_grid_discharge_uses_mode2():
    """Netz-Entladen -> Mode 2 (discharge), Wert = Entladeleistung."""
    cfg, link = _link(control_enabled=True)
    cfg.optimization.allow_grid_discharge = True
    hb = cfg.house_battery
    link.apply_control({"batt_grid_charge_w": 0, "batt_grid_discharge_w": 3000,
                        "batt_discharge_w": 3000,
                        "batt_charge_limit_w": hb.max_dc_charge_w,
                        "batt_discharge_limit_w": hb.max_discharge_w})
    assert link._e3dc.last_power == (2, 3000)
    assert link._e3dc.limits["enable"] is False


def test_control_grid_discharge_blocked_when_not_allowed():
    """Ohne allow_grid_discharge kein Mode 2 (fällt auf auto/Limits)."""
    cfg, link = _link(control_enabled=True)
    cfg.optimization.allow_grid_discharge = False
    hb = cfg.house_battery
    link.apply_control({"batt_grid_charge_w": 0, "batt_grid_discharge_w": 3000,
                        "batt_discharge_w": 3000,
                        "batt_charge_limit_w": hb.max_dc_charge_w,
                        "batt_discharge_limit_w": hb.max_discharge_w})
    assert all(m != 2 for m, _ in link._e3dc.power_calls)


def test_control_free_running_disables_limit():
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery
    link.apply_control({"batt_charge_limit_w": hb.max_dc_charge_w,
                        "batt_discharge_limit_w": hb.max_discharge_w,
                        "batt_grid_charge_w": 0, "batt_grid_discharge_w": 0})
    assert link._e3dc.limits["enable"] is False


def test_close_releases_active_power_limits():
    """Persistente Lade-/Entlade-Limits haben keinen Watchdog -> close() muss sie
    ausdrücklich freigeben (EMS_POWER_LIMITS_USED=false), sonst bleibt der Akku
    nach dem Beenden unbegrenzt gedrosselt."""
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery
    link.apply_control({"batt_charge_limit_w": 1200, "batt_grid_charge_w": 0,
                        "batt_discharge_limit_w": hb.max_discharge_w,
                        "batt_grid_discharge_w": 0})
    fake = link._e3dc                                # close() setzt _e3dc = None
    assert fake.limits["enable"] is True and link._limits_active
    link.close()
    assert fake.limit_calls[-1] is False            # Freigabe beim Beenden
    assert link._limits_active is False


def test_close_without_active_limit_leaves_limits_untouched():
    """Lief der E3DC frei (kein Limit aktiv), gibt close() nichts frei."""
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery
    link.apply_control({"batt_charge_limit_w": hb.max_dc_charge_w,
                        "batt_discharge_limit_w": hb.max_discharge_w,
                        "batt_grid_charge_w": 0, "batt_grid_discharge_w": 0})
    fake = link._e3dc                                # close() setzt _e3dc = None
    calls_before = list(fake.limit_calls)            # [False] (Frei-Lauf)
    assert not link._limits_active
    link.close()
    assert fake.limit_calls == calls_before          # close() fügt nichts hinzu


def test_set_limits_flags_rejected_limit(caplog):
    """Lehnt der E3DC das Limit ab (rc=-1), wird gewarnt statt still zu scheitern."""
    import logging
    cfg, link = _link(control_enabled=True)
    link._e3dc.limits_rc = -1
    with caplog.at_level(logging.WARNING, logger="ems.rscp"):
        rc = link._set_limits(True, 1200, 3000)
    assert rc == -1
    assert any("NICHT übernommen" in r.message for r in caplog.records)


def test_manual_power_charge_and_revert():
    """Dashboard-Handeingriff: charge -> Mode 4 mit Wert; _manual_revert -> auto."""
    cfg, link = _link(control_enabled=False)   # manuell wirkt auch ohne control_enabled
    res = link.manual_power("charge", 3000.0, seconds=0)   # kein Timer
    assert res["mode"] == 4 and res["watts"] == 3000
    assert link._e3dc.last_power == (4, 3000)
    assert link._e3dc.limits["enable"] is False            # etwaige Limits raus
    link._manual_revert()
    assert link._e3dc.last_power == (0, 0)


def test_manual_power_discharge_clamped_and_auto():
    cfg, link = _link(control_enabled=False)
    hb = cfg.house_battery
    link.manual_power("discharge", 1e9, seconds=0)         # über Grenze -> geclampt
    m, v = link._e3dc.last_power
    assert m == 2 and v == int(hb.max_discharge_w)
    link.manual_power("auto")
    assert link._e3dc.last_power == (0, 0)


def test_manual_power_pv_charge_and_idle_modes():
    _cfg, link = _link(control_enabled=False)
    assert link.manual_power("pv_charge", 2400, seconds=0)["mode"] == 3
    assert link._e3dc.last_power == (3, 2400)
    assert link.manual_power("idle", 9999, seconds=0)["mode"] == 1
    assert link._e3dc.last_power == (1, 0)
    link.manual_power("auto")


def test_manual_power_rejects_unknown_action():
    import pytest
    _cfg, link = _link(control_enabled=False)
    with pytest.raises(ValueError):
        link.manual_power("bogus", 1000)


def test_manual_power_has_priority_over_optimizer_control():
    """Ein laufender Handplan darf vom 15-min-Optimierer nicht beendet werden."""
    cfg, link = _link(control_enabled=True)
    link.manual_power("charge", 3000, seconds=0)
    before = list(link._e3dc.power_calls)

    link.apply_control({"batt_grid_charge_w": 0,
                        "batt_grid_discharge_w": 0,
                        "batt_charge_limit_w": cfg.house_battery.max_dc_charge_w,
                        "batt_discharge_limit_w": cfg.house_battery.max_discharge_w})

    assert link._e3dc.power_calls == before
    assert link.manual_status()["active"] is True
    link.manual_power("auto")


def test_house_load_15min_balance_and_keys():
    import pandas as pd
    cfg, link = _link()
    start = pd.Timestamp("2026-07-01 10:00", tz="Europe/Berlin")
    end = start + pd.Timedelta(hours=1)
    data = link.read_house_load_15min(start, end)
    assert len(data) == 4                       # 4 Fenster
    # Bilanz 900 Wh -> 3600 W
    assert all(abs(v - 3600.0) < 1e-6 for v in data.values())
    # Schlüssel = UTC-ISO
    assert all(k.endswith("+00:00") for k in data)


def test_house_load_15min_queries_local_time():
    """Regression: die E3DC-Historien-DB liegt in ORTSZEIT. read_house_load_15min
    muss den Slot als lokale Wandzeit abfragen (echter UTC-Epoch + Offset), sonst
    landen die Verbrauchswerte um den Zeitzonen-Offset verschoben (Sommer +2 h)."""
    import pandas as pd
    cfg, link = _link()
    start = pd.Timestamp("2026-07-01 06:00", tz="Europe/Berlin")   # Sommer, +2 h
    link.read_house_load_15min(start, start + pd.Timedelta(minutes=15))
    # erwartet: 06:00 Wandzeit als UTC interpretiert = 06:00Z-Epoch
    expected = int(pd.Timestamp("2026-07-01 06:00", tz="UTC").timestamp())
    assert link._e3dc.last_db_ts == expected, \
        "get_db_data_timestamp nicht mit lokaler Wandzeit abgefragt (Offset fehlt)"
    # Speicher-Schlüssel bleibt die ECHTE UTC-Zeit (04:00Z)
    data = link.read_house_load_15min(start, start + pd.Timedelta(minutes=15))
    assert list(data.keys())[0].startswith("2026-07-01T04:00:00")


def test_repeated_hour_is_not_read_twice_as_different_energy():
    import pandas as pd
    cfg, link = _link()
    start = pd.Timestamp("2026-10-24T23:45Z").tz_convert("Europe/Berlin")
    end = pd.Timestamp("2026-10-25T02:15Z").tz_convert("Europe/Berlin")
    expected = {"2026-10-24T23:45:00+00:00", "2026-10-25T02:00:00+00:00"}
    for reader in (link.read_house_load_15min, link.read_energy_15min):
        assert set(reader(start, end)) == expected


def test_house_load_15min_skips_unfinished_zero_balance():
    """Unfertige E3DC-Fenster dürfen keine dauerhaften 0-Werte erzeugen."""
    import pandas as pd
    cfg, link = _link()
    link._e3dc.get_db_data_timestamp = lambda **kwargs: {
        "solarProduction": 100.0, "bat_power_out": 0.0,
        "grid_power_out": 0.0, "bat_power_in": 500.0,
        "grid_power_in": 0.0}
    start = pd.Timestamp("2026-07-01 06:00", tz="Europe/Berlin")
    assert link.read_house_load_15min(
        start, start + pd.Timedelta(minutes=15)) == {}


def test_actuals_roundtrip_and_routing(tmp_path):
    import pandas as pd
    from ems.local_history import (write_actuals, read_actual, read_actual_signal)
    cfg = make_config()
    cfg.e3dc_rscp.history_db_path = str(tmp_path / "h.sqlite")
    tz = "Europe/Berlin"
    t0 = pd.Timestamp("2026-07-01 12:00", tz=tz)
    for i in range(4):
        write_actuals(cfg.e3dc_rscp.history_db_path, t0 + pd.Timedelta(minutes=15*i),
                      {"pv_w": 1000 + i, "house_load_w": 500 + i, "grid_w": -100 - i,
                       "battery_w": 600 + i, "soc_percent": 50 + i})
    s = read_actual(cfg.e3dc_rscp.history_db_path, "pv_w", t0,
                    t0 + pd.Timedelta(hours=1), tz)
    assert len(s) == 4 and s.iloc[0] == 1000 and str(s.index.tz) == tz

    class Repo:  # InfluxDB darf im Standalone nicht angefragt werden
        def read_slots(self, *a, **k):
            raise AssertionError("InfluxDB nicht nutzen, wenn history_source")

    cfg.e3dc_rscp.history_source = True
    g = read_actual_signal(cfg, Repo(), "grid_power", t0,
                           t0 + pd.Timedelta(hours=1))
    assert g.iloc[0] == -100
    # nicht-natives Signal (Preis) geht weiter an die InfluxDB
    import pytest
    with pytest.raises(AssertionError):
        read_actual_signal(cfg, Repo(), "electricity_price", t0, t0)


def test_battery_diagnostics_are_archived(tmp_path):
    import pandas as pd
    from ems.local_history import read_battery_diagnostics, write_actuals

    db = str(tmp_path / "h.sqlite")
    ts = pd.Timestamp("2026-07-30 12:15", tz="Europe/Berlin")
    write_actuals(db, ts, {
        "soc_percent": 68.2, "soc_ems_percent": 68.0,
        "rsoc_real_percent": 70.0, "usable_capacity_ah": 24.56,
        "usable_remaining_capacity_ah": 16.76,
        "full_charge_capacity_ah": 25.9, "remaining_capacity_ah": 18.1,
        "battery_voltage_v": 703.0, "battery_current_a": 2.59,
        "specified_capacity_wh": 22344.0, "soc_source": "BAT_RSOC",
    })
    row = read_battery_diagnostics(db, limit=1)[0]
    assert row["soc_operational"] == 68.2
    assert row["soc_ems"] == 68.0
    assert row["rsoc_real"] == 70.0
    assert row["usable_capacity_ah"] == 24.56
    assert row["usable_remaining_capacity_ah"] == 16.76
    assert row["full_charge_capacity_ah"] == 25.9
    assert row["remaining_capacity_ah"] == 18.1
    assert row["voltage_v"] == 703.0
    assert row["current_a"] == 2.59
    assert row["specified_capacity_wh"] == 22344.0
    assert row["soc_source"] == "BAT_RSOC"


def test_local_history_roundtrip(tmp_path):
    import pandas as pd
    from ems.local_history import (write_house_load, read_house_load,
                                   last_timestamp, count)
    db = str(tmp_path / "h.sqlite")
    tz = "Europe/Berlin"
    idx = pd.date_range("2026-07-01 00:00", periods=8, freq="15min", tz=tz)
    mapping = {t.tz_convert("UTC").isoformat(): 1000.0 + i * 10
               for i, t in enumerate(idx)}
    assert write_house_load(db, mapping) == 8
    assert count(db) == 8
    s = read_house_load(db, idx[0], idx[-1] + pd.Timedelta(minutes=15), tz)
    assert len(s) == 8 and str(s.index.tz) == tz
    assert s.iloc[0] == 1000.0 and s.iloc[-1] == 1070.0
    assert last_timestamp(db).tz_convert(tz) == idx[-1]
    # UPSERT: gleicher Slot überschreibt
    write_house_load(db, {idx[0].tz_convert("UTC").isoformat(): 5.0})
    assert count(db) == 8
    assert read_house_load(db, idx[0], idx[1], tz).iloc[0] == 5.0


def test_read_system_limits_maps_device_fields():
    """Auto-Auslesen: Anlagengrenzen plus nomineller Diagnosewert."""
    _cfg, link = _link(enabled=True)
    lim = link.read_system_limits()
    assert lim == {
        "capacity_wh": 22344.0,
        "inverter_max_ac_power_w": 12000.0,
        "max_charge_w": 12480.0,
        "max_discharge_w": 12120.0,
        "min_discharge_w": 100.0,
    }
    live = link.read_live(force=True)
    assert live["specified_capacity_wh"] == 22344.0


def test_apply_system_limits_keeps_effective_battery_capacity():
    from ems.main import _apply_system_limits
    cfg = make_config()
    cap_before = cfg.house_battery.capacity_wh
    _apply_system_limits(cfg, {
        "capacity_wh": 22344.0, "inverter_max_ac_power_w": 12000.0,
        "max_charge_w": 12480.0, "max_discharge_w": 12120.0, "min_discharge_w": 100.0})
    # Der E3DC-Wert ist die nominelle BAT_SPECIFIED_CAPACITY; der Optimierer
    # braucht die konfigurierte effektive Kapazität seiner SoC-Bilanz.
    assert cfg.house_battery.capacity_wh == cap_before
    assert cfg.inverter.max_ac_power_w == 12000.0
    assert cfg.house_battery.max_discharge_w == 12120.0
    assert cfg.house_battery.max_charge_w == 12480.0
    assert cfg.optimization.min_discharge_w == 100.0


def test_apply_system_limits_leaves_unlisted_fields():
    from ems.main import _apply_system_limits
    cfg = make_config()
    cap_before = cfg.house_battery.capacity_wh
    _apply_system_limits(cfg, {"min_discharge_w": 100.0})   # nur min_discharge
    assert cfg.optimization.min_discharge_w == 100.0
    assert cfg.house_battery.capacity_wh == cap_before      # Rest unberührt


def test_failed_watchdog_send_is_no_alarm_while_the_mode_still_works():
    """Am 17.08.2026 quittierte der E3DC beim Netzladen einzelne
    Watchdog-Sendungen mit "Max retries reached" - viermal in Folge, also ueber
    30 s -, waehrend der Akku durchgehend mit dem Sollwert lud (+9516 W bei
    9484 W Soll). Vier MQTT-FEHLERalarme fuer eine nachweislich funktionierende
    Steuerung sind ein Fehlalarm; entscheidend ist der Akkufluss."""
    from ems.rscp import E3DCLink
    link = E3DCLink.__new__(E3DCLink)          # ohne Verbindungsaufbau

    def live(werte):
        link.read_live = lambda force=False: werte

    # Netzladen (Mode 4) mit 9484 W Soll: Akku laedt -> Modus wirkt
    live({"battery_w": 9516.0})
    assert link._mode_effective(4, 9484) is True
    # PV-Laden genauso
    assert link._mode_effective(3, 9484) is True
    # Akku entlaedt stattdessen -> Widerspruch
    live({"battery_w": -2000.0})
    assert link._mode_effective(4, 9484) is False
    # halten: Fluss muss nahe null sein
    live({"battery_w": 30.0})
    assert link._mode_effective(1, 0) is True
    live({"battery_w": -3000.0})
    assert link._mode_effective(1, 0) is False
    # entladen
    live({"battery_w": -2500.0})
    assert link._mode_effective(2, 3000) is True
    live({"battery_w": 0.0})
    assert link._mode_effective(2, 3000) is False
    # keine Livewerte lesbar -> nicht bestaetigt, Alarm bleibt zulaessig
    live(None)
    assert link._mode_effective(4, 9484) is False
    live({"battery_w": None})
    assert link._mode_effective(4, 9484) is False

    def kaputt(force=False):
        raise ConnectionError("nicht erreichbar")
    link.read_live = kaputt
    assert link._mode_effective(4, 9484) is False


def _netzladen_zeile(hb, netz=690, dc=648):
    return {"batt_grid_charge_w": netz, "batt_dc_charge_w": dc,
            "batt_ac_charge_w": netz, "batt_grid_discharge_w": 0,
            "batt_charge_limit_w": hb.max_dc_charge_w,
            "batt_discharge_limit_w": hb.max_discharge_w}


def _scheitert_einmal(link, modus):
    echt = link._set_power

    def set_power(mode, value):
        if mode == modus and not getattr(set_power, "gescheitert", False):
            set_power.gescheitert = True
            raise RuntimeError("Max retries reached")
        return echt(mode, value)
    link._set_power = set_power


def test_gescheiterter_befehl_ist_kein_ausfall_wenn_der_watchdog_ihn_traegt():
    """24.09.2026 15:01:30: "RSCP-Steuerung fehlgeschlagen (Max retries
    reached)" und ein FEHLERalarm "E3DC-Steuer-Ausfall". Der neue Sollwert
    (690 W Netz + 648 W PV = 1338 W) lag da schon beim Watchdog, der ihn alle
    5 s neu sendet; im 5-s-Raster lud der Akku ab 15:01:57 mit 1150-1330 W -
    also mit dem NEUEN Wert, nicht mit dem alten (1629 W). Dieselbe Sorte
    Fehlalarm wie beim Watchdog selbst (17.08.), nur im Hauptbefehl."""
    cfg, link = _link(control_enabled=True)
    _scheitert_einmal(link, 4)
    link.read_live = lambda force=False: {"battery_w": 1265.0}

    status = link.apply_control(_netzladen_zeile(cfg.house_battery))

    assert status["ok"] is not False           # kein Fehleralarm, kein Banner
    assert status["state"] == "watchdog_carries"
    assert (link._wd_mode, link._wd_value) == (4, 1338)
    assert "Mode 4 senden" in status["message"]
    link.close()


def test_gescheiterter_befehl_bleibt_ausfall_wenn_der_akkufluss_widerspricht():
    cfg, link = _link(control_enabled=True)
    _scheitert_einmal(link, 4)
    link.read_live = lambda force=False: {"battery_w": -900.0}   # entlaedt

    status = link.apply_control(_netzladen_zeile(cfg.house_battery))

    assert status["ok"] is False
    assert status["state"] == "write_failed"
    assert "Mode 4 senden" in status["message"]
    link.close()


def test_scheitert_die_freigabe_traegt_der_watchdog_den_befehl_nicht():
    """Scheitert schon der erste Schritt, hat der Watchdog den neuen Sollwert
    noch nicht - ein laufender Akkufluss beweist dann nichts ueber DIESEN
    Befehl. Das bleibt ein echter Ausfall."""
    cfg, link = _link(control_enabled=True)

    def freigabe_kaputt(enable, max_charge=None, max_discharge=None):
        raise RuntimeError("Max retries reached")
    link._set_limits = freigabe_kaputt
    link.read_live = lambda force=False: {"battery_w": 1265.0}

    status = link.apply_control(_netzladen_zeile(cfg.house_battery))

    assert status["ok"] is False
    assert "Limits freigeben" in status["message"]
    assert link._wd_mode == 0                  # nicht bewaffnet
    link.close()


def _auto_zeile(hb, laden=None, entladen=None):
    return {"batt_grid_charge_w": 0, "batt_dc_charge_w": 0,
            "batt_ac_charge_w": 0, "batt_grid_discharge_w": 0,
            "batt_charge_limit_w": laden if laden is not None else hb.max_dc_charge_w,
            "batt_discharge_limit_w": (entladen if entladen is not None
                                       else hb.max_discharge_w)}


def test_gescheitertes_zuruecksetzen_auf_auto_ist_kein_ausfall():
    """02.10.2026 14:31:25: nach einem Netzlade-Slot (Mode 4) scheiterte "auf
    auto zuruecksetzen" mit "Max retries reached" - FEHLERalarm. Der Watchdog
    war da schon abgestellt; ohne seine Sendung faellt das E3DC nach 10 s von
    selbst auf auto (Fail-safe). Ab 14:32:06 folgte der Akku exakt dem
    Ueberschuss (1656-1698 W gegen 1650-1703 W, Netz +-16 W)."""
    cfg, link = _link(control_enabled=True)
    link._wd_mode, link._wd_value = 4, 1084          # voriger Slot: Netzladen
    _scheitert_einmal(link, 0)

    status = link.apply_control(_auto_zeile(cfg.house_battery))

    assert status["ok"] is not False                 # kein Fehleralarm
    assert link._wd_mode == 0                         # Watchdog sendet nicht mehr
    assert "auf auto zurücksetzen" in status["message"]
    link.close()


def test_nach_gescheitertem_zuruecksetzen_werden_die_grenzen_trotzdem_gesetzt():
    """Bisher brach der Zweig an dieser Stelle ab - die Lade-/Entladegrenzen des
    Slots wurden gar nicht gesetzt. Am 02.10. waren volle Grenzen geplant, das
    fiel nicht auf; eine Begrenzung nach dem Netzladen waere still verloren."""
    cfg, link = _link(control_enabled=True)
    hb = cfg.house_battery
    link._wd_mode, link._wd_value = 4, 1084
    _scheitert_einmal(link, 0)

    status = link.apply_control(_auto_zeile(hb, laden=2000))

    fake = link._e3dc
    assert fake.limits["enable"] is True
    assert fake.limits["max_charge"] == 2000
    assert status["ok"] is True                       # Grenzen bestaetigt
    link.close()


def _max_retries(code="RSCP_ERR_AGAIN"):
    """So meldet pye3dc eine abgelehnte Anfrage: CommunicationError mit dem
    RSCP-Fehlercode, nach drei Wiederholungen ueberdeckt von SendError."""
    from e3dc._e3dc import SendError
    from e3dc._e3dc_rscp_local import CommunicationError
    try:
        try:
            raise CommunicationError(code)
        except Exception:
            raise SendError("Max retries reached")
    except SendError as exc:
        return exc


def test_rscp_ursache_nennt_den_e3dc_fehlercode():
    """Bis 09.11.2026 stand in Log und Alarm nur "Max retries reached" - ob die
    Verbindung riss oder der E3DC ablehnte, war nicht zu erkennen."""
    from ems.rscp import rscp_ursache
    assert rscp_ursache(_max_retries()) == \
        "Max retries reached <- CommunicationError: RSCP_ERR_AGAIN"
    # Netzfehler: pye3dc macht daraus eine CommunicationError ohne Text
    from e3dc._e3dc_rscp_local import CommunicationError
    try:
        try:
            raise TimeoutError("timed out")
        except Exception:
            raise CommunicationError
    except CommunicationError as exc:
        assert rscp_ursache(exc) == "CommunicationError <- TimeoutError: timed out"
    assert rscp_ursache(RuntimeError("kaputt")) == "kaputt"


def test_watchdog_panne_im_anlauf_ist_kein_alarm_danach_mit_ursache():
    """09.11.2026, 00:46: Netzladen 165 W bei SoC 0 %. Der Akku stand noch 60 s
    bei -12 W, schwankte dann bis ~170 s und lud danach gleichmaessig. Die
    Watchdog-Pannen nach 73, 123 und 154 s loesten einen FEHLERalarm aus."""
    cfg, link = _link(control_enabled=True)
    alarme = []
    link.set_alarm_callback(lambda level, text: alarme.append((level, text)))

    def lehnt_ab(mode, value):
        raise _max_retries()
    link._set_power = lehnt_ab
    link.read_live = lambda force=False: {"battery_w": -12.0}   # noch kein Laden

    for sekunden in (73, 123, 154):
        link._watchdog_senden(4, 165, float(sekunden))
    assert alarme == [] and not link._watchdog_failed

    # Nach der Anlaufzeit, Akku folgt weiter nicht: echter Ausfall, mit Ursache.
    link._watchdog_senden(4, 165, 300.0)
    assert link._watchdog_failed
    (level, text), = alarme
    assert level == "error"
    assert "RSCP_ERR_AGAIN" in text
    assert link._last_control_status["state"] == "watchdog_failed"
    link.close()


def test_wirkungspruefung_mittelt_den_akkufluss():
    """Bei 165 W Soll lud der Akku am 09.11. im Mittel mit ~140 W, einzelne
    5-s-Werte lagen bei 72 W - unter der halben Sollleistung."""
    import time as _t
    cfg, link = _link()
    link.read_live = lambda force=False: {"battery_w": 72.0}
    jetzt = _t.monotonic()
    for i, w in enumerate([120, 126, 180, 201, 78, 147, 120, 126]):
        link._merke_akkufluss(w, jetzt=jetzt - 40 + 5 * i)
    assert link._mode_effective(4, 165) is True

    # Unruhige Anlaufphase (00:48): im Mittel kein Laden -> nicht bestaetigt.
    cfg, link = _link()
    link.read_live = lambda force=False: {"battery_w": 99.0}
    for i, w in enumerate([-171, -12, -12, 78, -285, -306, -165, 99]):
        link._merke_akkufluss(w, jetzt=jetzt - 40 + 5 * i)
    assert link._mode_effective(4, 165) is False

    # Werte aelter als das Fenster zaehlen nicht mit.
    cfg, link = _link()
    link.read_live = lambda force=False: {"battery_w": 150.0}
    link._merke_akkufluss(-900.0, jetzt=jetzt - 300)
    assert link._mode_effective(4, 165) is True


def test_read_live_merkt_den_akkufluss():
    cfg, link = _link()
    link.read_live(force=True)
    assert link._mittlerer_akkufluss() == 900.0


def test_langsam_hochfahrendes_netzladen_gilt_als_wirksam():
    """10.11.2026 02:50 und 11.11. 06:05: Netzladen mit 5319 bzw. 5754 W, der
    E3DC fuhr mit ~1 kW/min hoch. 4 min nach dem Befehl lud der Akku erst mit
    2,5 bzw. 3,0 kW - unter der halben Sollleistung -, eine einzelne Sendung
    scheiterte mit RSCP_ERR_ALREADY_IN_USE, und es ging ein FEHLERalarm raus."""
    import time as _t
    cfg, link = _link(control_enabled=True)
    alarme = []
    link.set_alarm_callback(lambda level, text: alarme.append((level, text)))

    def lehnt_ab(mode, value):
        raise _max_retries("RSCP_ERR_ALREADY_IN_USE")
    link._set_power = lehnt_ab

    def besetzt(force=False):
        raise ConnectionError("E3DC beschaeftigt")
    link.read_live = besetzt                # auch die Lesung danach scheitert
    jetzt = _t.monotonic()
    rampe = [1431, 1440, 1620, 1809, 1900, 1983, 2080, 2172, 2260, 2343, 2420, 2487]
    for i, w in enumerate(rampe):           # echte 5-s-Werte, 01:49-01:50 UTC
        link._merke_akkufluss(w, jetzt=jetzt - 58 + 5 * i)
    assert link._mode_effective(4, 5319) is True
    link._watchdog_senden(4, 5319, 241.0)
    assert alarme == [] and not link._watchdog_failed

    # Echter Ausfall: E3DC zurueck im Automatikmodus, nachts entlaedt der Akku.
    cfg, link = _link(control_enabled=True)
    link.read_live = lambda force=False: {"battery_w": -420.0}
    for i in range(12):
        link._merke_akkufluss(-420.0, jetzt=jetzt - 58 + 5 * i)
    assert link._mode_effective(4, 5319) is False
    # Ohne jede Lesung bleibt es unbestaetigt.
    cfg, link = _link(control_enabled=True)
    link.read_live = besetzt
    assert link._mode_effective(4, 5319) is False
