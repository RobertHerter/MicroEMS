"""Der E3DC merkt sich Limits und PV-Grenze dauerhaft - das EMS muss sie auch
dann wieder loswerden, wenn es ihren Zustand nicht sicher kennt.

Funde der Pruefung vom 09.12.2026: ``_limits_active`` und
``_curtailment_active`` folgten nur ERFOLGREICHEN Schreibvorgaengen. Nach
einem Befehl, der trotz Fehlermeldung wirkte, nach einer gescheiterten
Freigabe oder nach einem harten Prozessende blieb die Grenze am Geraet stehen,
und weder Befehlsablauf noch ``close()`` sahen sie.
"""
from __future__ import annotations

import time

from tests.test_rscp import _link


def _limit_zeile(hb, entladen=0.0):
    return {"batt_charge_limit_w": hb.max_dc_charge_w,
            "batt_discharge_limit_w": entladen,
            "batt_grid_charge_w": 0, "batt_grid_discharge_w": 0}


def _wirkt_und_meldet_fehler(fake):
    """set_power_limits uebernimmt den Wert und wirft danach - wie "Max
    retries reached" bei einem Befehl, der am Geraet laengst angekommen ist."""
    echt = fake.set_power_limits

    def kaputt(**kw):
        echt(**kw)
        raise RuntimeError("Max retries reached")
    fake.set_power_limits = kaputt
    return echt


# ---- Limits ------------------------------------------------------------ #
def test_limit_das_trotz_fehlermeldung_wirkt_wird_beim_beenden_freigegeben():
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    echt = _wirkt_und_meldet_fehler(fake)
    status = link.apply_control(_limit_zeile(cfg.house_battery))
    assert status["state"] == "write_failed"
    assert fake.limits["enable"] is True          # am Geraet: Akku halten
    fake.set_power_limits = echt
    link.close()
    assert fake.limits["enable"] is False


def test_gescheiterter_limit_befehl_verfaellt_trotzdem():
    """Ohne Frist blieb ein so gesetztes Limit stehen, solange die folgenden
    Zyklen nicht bis zur Steuerung kamen (Plan unzulaessig, Zyklus scheitert)."""
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    echt = _wirkt_und_meldet_fehler(fake)
    try:
        link.apply_control(_limit_zeile(cfg.house_battery))
        assert link._befehl_bis is not None
        fake.set_power_limits = echt
        spaeter = time.monotonic() + link._befehl_gueltigkeit_s() + 1.0
        assert link._pruefe_ablauf(spaeter) == "command"
        assert fake.limits["enable"] is False
    finally:
        link.close()


def test_gescheiterter_befehl_verlaengert_eine_laufende_frist_nicht():
    """Die Frist zaehlt ab dem letzten GELUNGENEN Befehl - ein Fehlschlag darf
    sie nicht immer wieder nach hinten schieben."""
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    try:
        link.apply_control(_limit_zeile(cfg.house_battery))
        erste = link._befehl_bis
        assert erste is not None
        _wirkt_und_meldet_fehler(fake)
        time.sleep(0.01)
        link.apply_control(_limit_zeile(cfg.house_battery))
        assert link._befehl_bis == erste
    finally:
        fake.set_power_limits = lambda **kw: 0
        link.close()


def test_befehlsablauf_wiederholt_eine_gescheiterte_freigabe():
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    meldungen = []
    link.set_alarm_callback(lambda stufe, text: meldungen.append((stufe, text)))
    try:
        link.apply_control(_limit_zeile(cfg.house_battery))
        assert fake.limits["enable"] is True
        echt = fake.set_power_limits

        def einmal_kaputt(**kw):
            fake.set_power_limits = echt
            raise RuntimeError("Max retries reached")
        fake.set_power_limits = einmal_kaputt
        spaeter = time.monotonic() + link._befehl_gueltigkeit_s() + 1.0
        assert link._pruefe_ablauf(spaeter) == "command"
        assert fake.limits["enable"] is True      # Freigabe kam nicht an
        # Die Meldung darf nicht behaupten, der Speicher sei frei.
        assert meldungen and "nicht freigegeben" in meldungen[-1][1]
        assert link._befehl_bis is not None       # es wird erneut versucht
        assert link._pruefe_ablauf(link._befehl_bis + 1.0) == "command"
        assert fake.limits["enable"] is False
        assert link._befehl_bis is None
        assert link._pruefe_ablauf(spaeter + 1e6) is None
    finally:
        link.close()


def test_abgelehnte_freigabe_beim_ablauf_wird_ebenfalls_wiederholt():
    """pye3dc meldet eine Ablehnung als Rueckgabewert -1, nicht als Fehler."""
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    try:
        link.apply_control(_limit_zeile(cfg.house_battery))
        fake.limits_rc = -1
        spaeter = time.monotonic() + link._befehl_gueltigkeit_s() + 1.0
        assert link._pruefe_ablauf(spaeter) == "command"
        assert link._befehl_bis is not None
        fake.limits_rc = 0
        assert link._pruefe_ablauf(link._befehl_bis + 1.0) == "command"
        assert link._limits_active is False
    finally:
        link.close()


def test_start_gibt_limits_eines_abgebrochenen_vorgaengers_frei():
    """Nach SIGKILL oder Stromausfall stehen die Limits des alten Prozesses
    noch am Geraet; der neue kennt sie nicht (``_limits_active`` = False)."""
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    fake.limits = {"enable": True, "max_charge": 12480, "max_discharge": 0}
    ergebnis = link.release_stale_limits()
    assert ergebnis["found"] is True and ergebnis["released"] is True
    assert fake.limits["enable"] is False
    assert link._limits_active is False


def test_start_laesst_ein_freies_geraet_in_ruhe():
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    ergebnis = link.release_stale_limits()
    assert ergebnis["found"] is False
    assert fake.limit_calls == []                 # nichts geschrieben


def test_start_fasst_das_geraet_ohne_steuerung_nicht_an():
    cfg, link = _link(control_enabled=False)
    fake = link._e3dc
    fake.limits = {"enable": True, "max_charge": 3000, "max_discharge": 3000}
    ergebnis = link.release_stale_limits()
    assert ergebnis["found"] is None
    assert fake.limits["enable"] is True


def test_start_merkt_sich_limits_die_sich_nicht_freigeben_lassen():
    """Dann muessen Befehlsablauf und close() es spaeter erneut versuchen."""
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    fake.limits = {"enable": True, "max_charge": 12480, "max_discharge": 0}
    fake.limits_rc = -1
    try:
        ergebnis = link.release_stale_limits()
        assert ergebnis["found"] is True and ergebnis["released"] is False
        assert link._limits_active is True
        assert link._befehl_bis is not None
    finally:
        fake.limits_rc = 0
        link.close()


# ---- Beenden ----------------------------------------------------------- #
def test_close_nimmt_dem_watchdog_den_modus_bevor_auto_gesendet_wird():
    """Wie in set_control_enabled: ein Watchdog-Durchlauf, der den Modus schon
    gelesen hat, sendete ihn sonst NACH dem Auto-Befehl noch einmal."""
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    link.apply_control({"batt_grid_charge_w": 5000.0, "batt_dc_charge_w": 0.0})
    assert link._wd_mode == 4
    gesehen = []

    class Faden:
        def join(self, timeout=None):
            gesehen.append(link._wd_mode)

        def is_alive(self):
            return False
    link._wd_stop.set()
    link._wd_thread.join(timeout=2)
    link._wd_thread = Faden()
    link.close()
    assert gesehen == [0]
    assert fake.power_calls[-1] == (0, 0)


# ---- Steuerung abgeschaltet, waehrend ein Zyklus laeuft ------------------ #
class _SchaltetBeimWartenAb:
    """Sperre, die das Abschalten der Steuerung durch einen zweiten Thread
    nachstellt: es wird fertig, waehrend der Zyklus auf die Sperre wartet."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __enter__(self):
        self.cfg.e3dc_rscp.control_enabled = False
        return self

    def __exit__(self, *exc):
        return False


def test_abschalten_waehrend_des_wartens_auf_die_sperre_wird_beachtet():
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    link._manual_lock = _SchaltetBeimWartenAb(cfg)
    status = link.apply_control(
        {"batt_grid_charge_w": 3000.0, "batt_dc_charge_w": 0.0})
    assert status["state"] == "disabled"
    assert fake.power_calls == []                 # kein Mode 4 mehr gesendet
    assert link._wd_mode == 0


def test_abregelung_wird_nach_dem_abschalten_nicht_mehr_gesetzt():
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    fake = link._e3dc
    link._manual_lock = _SchaltetBeimWartenAb(cfg)
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    assert status["state"] == "disabled"
    assert fake.derate_percent == 1.0


# ---- PV-Abregelung ------------------------------------------------------ #
def _abgeregelt(link):
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    assert status["ok"] is True and link._e3dc.derate_percent == 0.25


def test_gescheitertes_aufheben_der_abregelung_wird_nachgeholt():
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    fake = link._e3dc
    _abgeregelt(link)
    fake.derate_write_error = RuntimeError("Max retries reached")
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 0.0})
    assert status["ok"] is False
    assert fake.derate_percent == 0.25            # Grenze steht noch
    fake.derate_write_error = None
    # Naechster Zyklus ohne Abregelwunsch: jetzt muss sie weg.
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 0.0})
    assert status["ok"] is True
    assert fake.derate_percent == 1.0
    assert link._curtailment_active is False


def test_abregelung_wird_beim_beenden_auch_nach_einem_fehler_aufgehoben():
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    fake = link._e3dc
    _abgeregelt(link)
    fake.derate_write_error = RuntimeError("Max retries reached")
    link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 0.0})
    fake.derate_write_error = None
    link.close()
    assert fake.derate_percent == 1.0


def test_gescheiterte_ruecklesung_laesst_die_abregelung_nicht_vergessen():
    """Der Schreibbefehl kam an, die Kontroll-Lesung danach scheiterte."""
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    fake = link._e3dc
    echt = fake.sendRequestTag
    lesungen = {"n": 0}

    def zweite_lesung_scheitert(tag, retries=3, keepAlive=False):
        lesungen["n"] += 1
        if lesungen["n"] > 4:                     # 4 Tags je read_curtailment
            raise RuntimeError("Max retries reached")
        return echt(tag, retries=retries, keepAlive=keepAlive)
    fake.sendRequestTag = zweite_lesung_scheitert
    status = link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    assert status["ok"] is False
    assert fake.derate_percent == 0.25            # am Geraet gesetzt
    fake.sendRequestTag = echt
    link.close()
    assert fake.derate_percent == 1.0


def test_abschalten_mit_gescheiterter_freigabe_versucht_es_weiter():
    """Frueher gab erst close() die Limits frei - also beim naechsten
    Dienstende, womoeglich Wochen spaeter."""
    cfg, link = _link(control_enabled=True)
    fake = link._e3dc
    try:
        link.apply_control(_limit_zeile(cfg.house_battery))
        echt = fake.set_power_limits
        fake.set_power_limits = lambda **kw: -1     # E3DC lehnt ab, Limit bleibt
        ergebnis = link.set_control_enabled(False)
        assert ergebnis["verified"] is False
        assert link._limits_active is True and link._befehl_bis is not None
        fake.set_power_limits = echt
        assert link._pruefe_ablauf(link._befehl_bis + 1.0) == "command"
        assert fake.limits["enable"] is False
        assert link._limits_active is False
    finally:
        link.close()


# ---- Offener Punkt 17: Abregelung nach hartem Prozessende ----------------- #
def _hart_beendet(tmp_path):
    """Ein Prozess regelt ab und stirbt dann hart (kein close())."""
    merker = str(tmp_path / "e3dc_abregelung.json")
    cfg, alt = _link(control_enabled=True, curtailment_control_enabled=True,
                     curtailment_state_path=merker)
    status = alt.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    assert status["state"] == "curtailment_confirmed"
    geraet = alt._e3dc
    assert geraet.derate_percent == 0.25
    # hartes Ende nachstellen: Watchdog anhalten, OHNE die Grenze zu loesen
    alt._curtailment_active = False
    alt._e3dc = None
    alt.close()
    return merker, geraet


def _neuer_prozess(merker, geraet):
    cfg, neu = _link(control_enabled=True, curtailment_control_enabled=True,
                     curtailment_state_path=merker)
    neu._e3dc = geraet
    return neu


def test_abregelung_des_vorgaengers_wird_nach_hartem_ende_aufgehoben(tmp_path):
    """Der neue Prozess begann mit _curtailment_active = False und merkte sich
    die liegengebliebenen 25 % sogar als "Normalwert" - die PV blieb fuer
    immer gedrosselt."""
    merker, geraet = _hart_beendet(tmp_path)
    neu = _neuer_prozess(merker, geraet)
    try:
        befund = neu.adopt_stale_curtailment()
        assert befund["found"] is True
        assert neu._curtailment_active is True
        neu.apply_pv_curtailment({"pv_w": 0.0, "pv_curtail_w": 0.0})
        assert geraet.derate_percent == 1.0
    finally:
        neu.close()


def test_fremde_pv_grenze_ohne_merker_bleibt_unangetastet(tmp_path):
    """Eine vom Installateur gesetzte Grenze (70-%-Regel) ist am Geraet nicht
    von einem Rest des EMS zu unterscheiden - nur der Merker sagt es."""
    merker = str(tmp_path / "e3dc_abregelung.json")
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True,
                      curtailment_state_path=merker)
    link._e3dc.derate_percent = 0.7
    try:
        assert link.adopt_stale_curtailment()["found"] is False
        assert link._curtailment_active is False
        link.apply_pv_curtailment({"pv_w": 0.0, "pv_curtail_w": 0.0})
        assert link._e3dc.derate_percent == 0.7
    finally:
        link.close()


def test_merker_ist_nach_dem_aufheben_geloescht(tmp_path):
    merker = str(tmp_path / "e3dc_abregelung.json")
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True,
                      curtailment_state_path=merker)
    geraet = link._e3dc
    link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 0.0})
    link.close()
    neu = _neuer_prozess(merker, geraet)
    try:
        assert neu.adopt_stale_curtailment()["found"] is False
    finally:
        neu.close()


def test_ohne_merkerpfad_wird_nichts_geschrieben(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg, link = _link(control_enabled=True, curtailment_control_enabled=True)
    link.apply_pv_curtailment({"pv_w": 8200, "pv_curtail_w": 4100})
    link.close()
    assert list(tmp_path.iterdir()) == []
    assert link.adopt_stale_curtailment()["found"] is None


def test_konfiguration_legt_den_merker_neben_die_historie(tmp_path):
    import pathlib
    import shutil
    from ems.config import load_config
    wurzel = pathlib.Path(__file__).resolve().parents[1]
    shutil.copy(wurzel / "config.example.yaml", tmp_path / "config.yaml")
    c = load_config(str(tmp_path / "config.yaml"))
    hist = pathlib.Path(c.e3dc_rscp.history_db_path)
    assert pathlib.Path(c.e3dc_rscp.curtailment_state_path) == (
        hist.parent / "e3dc_abregelung.json")
