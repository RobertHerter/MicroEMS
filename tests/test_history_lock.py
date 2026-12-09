"""Ein gescheiterter Schreibvorgang darf die Historie nicht gesperrt lassen.

Fund der Pruefung vom 09.12.2026: die Schreibfunktionen in local_history
folgten dem Muster ``con = _con(path); con.execute(...); con.commit();
con.close()`` ohne try/finally. Warf eine Anweisung, nachdem die Transaktion
die Schreibsperre hatte, blieb die Verbindung offen - gehalten vom Traceback -
und JEDER Prozess scheiterte danach mit "database is locked", bis der
Garbage Collector sie zufaellig abraeumte.
"""
from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from ems import local_history as lh

T1 = "2026-07-11T10:00:00+00:00"
T2 = "2026-07-11T10:15:00+00:00"


def _schreibbar(db) -> bool:
    con = sqlite3.connect(db, timeout=0.3)
    try:
        con.execute("BEGIN IMMEDIATE")
        con.rollback()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        con.close()


@pytest.mark.parametrize("schreiben", [
    lambda db: lh.write_house_load(db, {T1: 500.0, T2: float("nan")}),
    lambda db: lh.write_spot(db, {T1: 30.0, T2: float("nan")}),
    lambda db: lh.write_temperature(db, {T1: 5.0, T2: float("nan")}),
], ids=["house_load", "spot", "temperature"])
def test_gescheiterter_schreibvorgang_gibt_die_sperre_frei(tmp_path, schreiben):
    db = str(tmp_path / "h.sqlite")
    lh.write_spot(db, {T1: 1.0})                  # Schema anlegen
    # NaN bindet SQLite als NULL; die Spalten sind NOT NULL.
    with pytest.raises(sqlite3.IntegrityError) as fehler:
        schreiben(db)
    assert fehler.value is not None               # Traceback lebt noch
    assert _schreibbar(db)


def test_gescheiterter_schreibvorgang_hinterlaesst_keine_halben_daten(tmp_path):
    db = str(tmp_path / "h.sqlite")
    lh.write_spot(db, {T1: 1.0})
    with pytest.raises(sqlite3.IntegrityError):
        lh.write_spot(db, {T1: 99.0, T2: float("nan")})
    start, ende = pd.Timestamp(T1), pd.Timestamp(T2) + pd.Timedelta(minutes=15)
    con = sqlite3.connect(db)
    try:
        werte = dict(con.execute("SELECT ts, ct FROM spot_price").fetchall())
    finally:
        con.close()
    assert list(werte.values()) == [1.0], (werte, start, ende)


def test_alle_verbindungen_der_historie_werden_im_finally_geschlossen():
    """Strukturpruefung: jede ``con = _con(...)``-Zuweisung steht direkt vor
    einem ``try`` - sonst kommt das Muster mit der naechsten Funktion wieder."""
    import inspect
    from ems import archive_thinning
    for modul in (lh, archive_thinning):
        zeilen = inspect.getsource(modul).splitlines()
        offen = []
        for i, zeile in enumerate(zeilen):
            if zeile.strip().startswith("con = _con("):
                danach = next((z.strip() for z in zeilen[i + 1:] if z.strip()), "")
                if danach != "try:":
                    offen.append(f"{modul.__name__}:{i + 1}")
        assert not offen, offen
