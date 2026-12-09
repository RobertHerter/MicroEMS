"""Steuerbare/verschiebbare Lasten für den MILP-Optimierer.

Zwei Typen:
  * "deferrable": muss `runtime_minutes` im Zeitfenster laufen (Leistung konstant
    oder als 15-min-Kurve als Startzyklus). Interruptierbar bei konstanter Leistung.
  * "thermal": thermischer Speicher (z.B. Pool) mit Temperatur als MILP-Zustand,
    geheizt über `stages` (on/off, ggf. gekoppelt), gehalten im Band [min_c, max_c];
    Wärmeverlust ~ k·(T − T_außen). Der Optimierer legt die Laufzeit in die
    günstigsten/PV-reichsten Slots.

`add_controllable_loads` erzeugt die Variablen/Nebenbedingungen und liefert:
  cl_power[t]  – elektrische Gesamtlast (W) der steuerbaren Lasten je Slot (in die
                 AC-Bilanz einzuhängen),
  cost_terms   – Zusatz-Zielterme (Schalt-Malus, Komfort-Slack),
  outputs      – {Spaltenname: [Ausdruck je Slot]} für die Ergebnistabelle,
  mqtt_map     – [(topic, Spaltenname)] für die Sollwert-Ausgabe.
Bei leerer/deaktivierter Liste: alles leer -> Optimierer unverändert.
"""
from __future__ import annotations

# Buchhaltungsspalte, KEINE zusaetzliche Last: ``load_<Last>_grid_w`` ist der
# Schlupf "Netzbezug trotz no_grid_import" und beziffert, welcher Anteil der
# ohnehin gezaehlten Stufenleistung aus dem Netz kommt. Wer sie zur Summe der
# steuerbaren Lasten addiert, zaehlt sie doppelt - genau das hat die
# AC-Knotenbilanz in der Nacht vom 15.08.2026 als Fehler gemeldet (40 W).
_ACCOUNTING_SUFFIX = "_grid_w"


def load_power_columns(columns) -> list:
    """Spalten mit der ELEKTRISCHEN Leistung steuerbarer Lasten.

    ``load_<Last>_temp_c`` ist eine Temperatur, ``load_<Last>_grid_w`` eine
    Herkunftsaufteilung - beide gehoeren nicht in eine Leistungssumme."""
    return [str(c) for c in columns
            if str(c).startswith("load_") and str(c).endswith("_w")
            and not str(c).endswith(_ACCOUNTING_SUFFIX)]


import re

import numpy as np
import pandas as pd
import pulp

from .lp_compat import lp_var

# Komfort-Malus je K·Slot Bandverletzung. GRÖSSENORDNUNG MIT BEDACHT: 1 K eine
# Stunde lang verfehlt = 4*50 = 200 ct - mehr, als das Nachheizen von 1 K je
# kostet (~2-3 kWh_el ~ 60-90 ct) -> Komfort dominiert die Energie-Ökonomie und
# das Band wird gehalten. Aber NICHT mehr um Größenordnungen darüber (früher
# 1000 ct/K·Slot): sonst sind Milli-Kelvin dem Solver Cent-Beträge "wert" und
# er tauscht innerhalb der MIP-Toleranz echtes Geld gegen unfühlbare
# Temperatur-Differenzen (Cash-Verschwendung bei Status "Optimal").
_COMFORT_PEN = 50.0
_RUNTIME_PEN = 1000.0     # ct je fehlendem Laufzeit-Slot


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or "load"


def _md(s: str):
    m, d = s.split("-")
    return int(m), int(d)


def in_season(load, ts) -> bool:
    """Ist der Zeitstempel in der Saison der Last? (season_from/to MM-DD, Wrap ok)"""
    if not (load.season_from and load.season_to):
        return True
    lo, hi = _md(load.season_from), _md(load.season_to)
    cur = (ts.month, ts.day)
    return (lo <= cur <= hi) if lo <= hi else (cur >= lo or cur <= hi)


def _season_mask(load, md_list) -> np.ndarray:
    """Bool je Slot: ist die Last in Saison? (season_from/to als MM-DD, Wrap ok)."""
    n = len(md_list)
    if not (load.season_from and load.season_to):
        return np.ones(n, dtype=bool)
    lo, hi = _md(load.season_from), _md(load.season_to)
    out = np.empty(n, dtype=bool)
    for i, cur in enumerate(md_list):
        out[i] = (lo <= cur <= hi) if lo <= hi else (cur >= lo or cur <= hi)
    return out


def _decision_block_positions(index, decision_minutes: int) -> list[int]:
    """Blocknummer je Slot, an festen UTC-Wandzeitgrenzen ausgerichtet.

    Damit bleibt beispielsweise der 08:00-09:00-Block auch im Folgelauf um
    08:15 derselbe Zeitraum, statt als neuer 08:15-09:15-Block zu starten.
    """
    period_ns = max(1, int(decision_minutes)) * 60 * 1_000_000_000
    keys, positions, by_key = [], [], {}
    for raw in index:
        ts = pd.Timestamp(raw)
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC")
        keys.append(int(ts.value // period_ns))
    for key in keys:
        if key not in by_key:
            by_key[key] = len(by_key)
        positions.append(by_key[key])
    return positions


def _switch_penalty(prob, on, N, pen_ct, cost_terms, tag, initial_on=None):
    """Malus je Schaltvorgang (Anti-Takten).

    Innerhalb des Plans wird nur das EINSCHALTEN bestraft - Ausschalten am Ende
    einer Laufzeit ist der Normalfall und soll nichts kosten.

    Am Slot 0 gilt das nicht: dort wird gegen den TATSÄCHLICHEN Zustand
    verglichen, und die Abweichung kostet in BEIDE Richtungen. Grund ist die
    Neuplanung alle 15 Minuten. Ohne den Rückwärts-Malus war es gratis, eine
    LAUFENDE Heizphase abzubrechen - der Optimierer plante am 01.08.2026 abends
    fünfmal eine Stunde Laufzeit und verwarf sie jeweils nach 30 Minuten:

        Lauf 19:00  AN AN AN AN
        Lauf 19:15  AN AN AN AN
        Lauf 19:30   .  .  .  .

    Der Plan wollte also nie kurze Läufe. Vier von zehn Einschaltungen dauerten
    trotzdem höchstens eine halbe Stunde. Der Malus bremste das Anfangen, nicht
    das Aufgeben.
    """
    if pen_ct <= 0:
        return
    if initial_on is not None and N:
        sw = lp_var(prob, f"{tag}_sw_0", 0)
        prob += sw >= on[0] - int(bool(initial_on))
        prob += sw >= int(bool(initial_on)) - on[0]
        cost_terms.append(pen_ct * sw)
    for t in range(1, N):
        sw = lp_var(prob, f"{tag}_sw_{t}", 0)
        prob += sw >= on[t] - on[t - 1]
        cost_terms.append(pen_ct * sw)


def add_controllable_loads(prob, config, inp, N, dt, g_imp=None,
                           budget_power=None):
    """``budget_power`` (Liste je Slot) sammelt die Leistung der Lasten mit
    ``solar_surplus_only = "spare_budget"``. Der Optimierer bildet daraus das
    kumulative Budget gegen Einspeisung + Abregelung - er kennt g_exp und curt,
    diese Funktion nicht."""
    cl_power = [pulp.lpSum([]) for _ in range(N)]
    cost_terms: list = []
    outputs: dict = {}
    mqtt_map: list = []
    loads = [ld for ld in getattr(config, "controllable_loads", []) if ld.enabled]
    if not loads or N == 0:
        return cl_power, cost_terms, outputs, mqtt_map

    tz = config.general.timezone
    local = inp.index.tz_convert(tz)
    hours = np.array([t.hour for t in local])
    md_list = [(t.month, t.day) for t in local]
    amb = (np.asarray(inp.ambient_temp_c, dtype=float)
           if inp.ambient_temp_c is not None else None)
    solar = (np.asarray(inp.solar_w_m2, dtype=float)
            if inp.solar_w_m2 is not None else None)
    # Wetter ist optional. Rest-NaN dürfen niemals als PuLP-Konstanten enden:
    # ohne vollständige Temperatur neutral am Zielwert rechnen, fehlende
    # Strahlung konservativ als 0 (keinen solaren Wärmeeintrag erfinden).
    if amb is not None and (len(amb) != N or not np.all(np.isfinite(amb))):
        amb = None
    if solar is not None:
        if len(solar) != N:
            solar = None
        else:
            solar = np.nan_to_num(solar, nan=0.0, posinf=0.0, neginf=0.0)
    state = inp.load_state or {}
    on_by_key: dict = {}          # für `requires`-Kopplung

    for ld in loads:
        active = _season_mask(ld, md_list)
        if ld.type == "thermal":
            _add_thermal(prob, ld, inp, N, dt, cl_power, cost_terms, outputs,
                         mqtt_map, amb, solar, state, active, on_by_key, g_imp,
                         config, budget_power=budget_power)
        else:
            _add_deferrable(prob, ld, inp, N, dt, cl_power, cost_terms, outputs,
                            mqtt_map, hours, active, on_by_key)
    return cl_power, cost_terms, outputs, mqtt_map


def _add_deferrable(prob, ld, inp, N, dt, cl_power, cost_terms, outputs, mqtt_map,
                    hours, active, on_by_key):
    sg = _slug(ld.name)
    prof = np.asarray(ld.power_profile_w, dtype=float) if ld.power_profile_w else None
    on = [lp_var(prob, f"cl_{sg}_{t}", cat="Binary") for t in range(N)]
    on_by_key[ld.name] = on

    # Deadline: die Laufzeit muss innerhalb von deadline_hours ab JETZT (Slot 0)
    # abgeschlossen sein - sonst schiebt der Optimierer den Lauf für Cent-
    # Bruchteile ans Horizontende ("Waschmaschine erst übermorgen"). Slots
    # jenseits der Deadline sind gesperrt; wäre dadurch GAR KEIN Start mehr
    # möglich (z.B. sehr enge Fenster), wird die Deadline ignoriert statt das
    # Problem unlösbar zu machen.
    ddl = float(ld.deadline_hours or 0.0)

    if prof is not None:
        # Startzyklus: 'on' markiert Startslot; Profil läuft ab da (nicht unterbr.).
        L = len(prof)
        ok = [bool(active[t] and ld.window_from_hour <= hours[t] < ld.window_to_hour
                   and t + L <= N) for t in range(N)]
        if ddl > 0:
            within = [ok[t] and (t + L) * dt <= ddl for t in range(N)]
            if any(within):
                ok = within
        for t in range(N):
            if not ok[t]:
                prob += on[t] == 0
        runs = max(1, int(round(ld.runtime_minutes / (dt * 60 * L)))) if ld.runtime_minutes else 1
        # Nie mehr Starts fordern, als Start-Slots existieren (sonst wird das
        # GANZE MILP unlösbar, z.B. außerhalb der Saison: alle on==0 erzwungen,
        # aber sum(on)==1 gefordert -> Infeasible).
        prob += pulp.lpSum(on) == min(runs, sum(ok))
        for t in range(N):
            # Leistung im Slot t = Summe der Starts, deren Profil hier hinreicht
            expr = pulp.lpSum(prof[t - s] * on[s]
                              for s in range(max(0, t - L + 1), t + 1))
            cl_power[t] = cl_power[t] + expr
            outputs.setdefault(f"load_{sg}_w", [None] * N)[t] = expr
    else:
        ok = [bool(active[t] and ld.window_from_hour <= hours[t] < ld.window_to_hour)
              for t in range(N)]
        if ddl > 0:
            req_slots_ddl = int(np.ceil(ld.runtime_minutes / (dt * 60.0)))
            within = [ok[t] and (t + 1) * dt <= ddl for t in range(N)]
            if sum(within) >= req_slots_ddl > 0 or (ld.runtime_minutes <= 0 and any(within)):
                ok = within
        for t in range(N):
            if not ok[t]:
                prob += on[t] == 0
            cl_power[t] = cl_power[t] + ld.power_w * on[t]
            outputs.setdefault(f"load_{sg}_w", [None] * N)[t] = ld.power_w * on[t]
        req_slots = ld.runtime_minutes / (dt * 60.0)
        if req_slots > 0:
            short = lp_var(prob, f"cl_{sg}_short", 0)
            prob += pulp.lpSum(on) + short >= req_slots
            cost_terms.append(_RUNTIME_PEN * short)

    if ld.requires and ld.requires in on_by_key:
        req_on = on_by_key[ld.requires]
        for t in range(N):
            prob += on[t] <= req_on[t]
    _switch_penalty(prob, on, N, ld.switch_penalty_ct, cost_terms, f"cl_{sg}")
    mqtt_map.append({"label": ld.name, "column": f"load_{sg}_w",
                     "topic": ld.control_topic})


def _add_thermal(prob, ld, inp, N, dt, cl_power, cost_terms, outputs, mqtt_map,
                 amb, solar, state, active, on_by_key, g_imp=None, config=None,
                 budget_power=None):
    sg = _slug(ld.name)
    C = ld.capacity_wh_per_k
    if C <= 0 or not ld.stages:
        return
    T0 = float(state.get(ld.name, ld.target_c))
    T0 = min(max(T0, ld.min_c - 5.0), ld.max_c + 5.0)
    feedback = inp.load_feedback or {}
    run_state = inp.load_run_state or {}
    running = any(
        bool(feedback.get(f"{ld.name}/{st.name}"))
        or bool((run_state.get(f"{ld.name}/{st.name}") or {}).get("on"))
        for st in ld.stages)
    # Thermische Hysterese: Unter min_c beginnt eine Heizphase; solange sie
    # laeuft und target_c noch nicht erreicht ist, wird target_c als weiches
    # Komfortziel verwendet. no_grid_import bleibt hoeher priorisiert, weil die
    # Zielverletzung weich ist. Ohne laufende Phase gilt weiter nur min_c.
    target = min(max(float(ld.target_c), float(ld.min_c)), float(ld.max_c))
    heat_floor = target if (T0 < ld.min_c or (running and T0 < target)) \
        else float(ld.min_c)
    Tamb = amb if amb is not None else np.full(N, ld.target_c)
    # Solar-Einstrahlung (W/m²) -> Wärmeeintrag = Fläche * Wirkungsgrad * Strahlung.
    # surface_m2=0 (Default) -> Term entfällt, unverändertes Verhalten wie bisher.
    Solar = solar if solar is not None else np.zeros(N)
    solar_gain = ld.surface_m2 * ld.solar_absorption

    # Freilauf-Trajektorien (DETERMINISTISCH, da die Stufen nur heizen können):
    # T_off = minimal erreichbare Temperatur (alle Stufen AUS),
    # T_on  = maximal erreichbare Temperatur (alle Stufen AN, wo aktiv).
    # Daraus folgt die UNVERMEIDBARE Bandverletzung: liegt schon T_off über
    # max_c (heißes Wasser, Solar) bzw. T_on unter min_c (tiefer Winter), kann
    # KEINE Entscheidung sie verhindern.
    def _free_run(heat_on_w: np.ndarray) -> np.ndarray:
        traj = np.empty(N + 1)
        traj[0] = T0
        for t in range(N):
            heat = float(heat_on_w[t]) + solar_gain * float(Solar[t])
            loss = ld.loss_w_per_k * (traj[t] - float(Tamb[t]))
            traj[t + 1] = traj[t] + (heat - loss) * dt / C
        return traj
    all_heat = float(sum(st.heat_w for st in ld.stages))
    T_off = _free_run(np.zeros(N))
    # Maximal erreichbar: alle Stufen an, wo aktiv. (Bei no_grid_import kann
    # Heizen in seltenen Fällen zusätzlich unmöglich sein - trübe Tage MIT
    # leerem Akku; das hängt aber von Akku-Entscheidungen ab und ist nicht
    # deterministisch vorhersagbar. T_on überschätzt dann das Erreichbare
    # leicht -> unavoid_lo wird UNTERschätzt, der Slack-Offset bleibt >= 0,
    # nur ein kleiner konstanter Rest verbleibt im Ziel. Sichere Richtung.)
    heat_ok = np.asarray(active, dtype=bool)
    T_on = _free_run(np.where(heat_ok, all_heat, 0.0))
    # Komfort-Obergrenze getrennt von der Heizgrenze: max_c sagt, bis wohin
    # GEHEIZT werden darf; comfort_max_c, ab wann es stoert. Fallen sie zusammen,
    # bestraft das Modell auch Waerme, die es gar nicht eingebracht hat.
    komfort_max = float(ld.comfort_max_c
                        if ld.comfort_max_c is not None else ld.max_c)
    unavoid_hi = float(np.clip(T_off - komfort_max, 0.0, None).sum())
    unavoid_lo = float(np.clip(heat_floor - T_on, 0.0, None).sum())

    # Temperatur darf das Band nach OBEN verlassen: die Stufen können nur HEIZEN,
    # nicht kühlen. An heißen Tagen (Tamb > T) gewinnt der Pool auch mit allen WP
    # aus passiv Wärme -> ein hartes max_c wäre dann UNLÖSBAR. Deshalb weiches Band
    # in beide Richtungen (Über-/Unterschreitung mit Komfort-Malus), Var-Grenzen nur
    # als weiter Sicherheitsrahmen (an die physikalisch erreichbaren Trajektorien
    # angepasst, sonst würde z.B. starker Solar-Eintrag die Obergrenze sprengen).
    t_lb = min(ld.min_c - 10.0, float(T_off.min()) - 1.0)
    t_ub = max(max(ld.max_c, komfort_max) + 10.0, float(T_on.max()) + 1.0)
    T = [lp_var(prob, f"clT_{sg}_{t}", t_lb, t_ub) for t in range(N + 1)]
    prob += T[0] == T0
    slack = [lp_var(prob, f"clSlo_{sg}_{t}", 0) for t in range(N + 1)]    # unter min_c
    slack_hi = [lp_var(prob, f"clShi_{sg}_{t}", 0) for t in range(N + 1)]  # über max_c

    # Entscheidungsraster: ein träger thermischer Speicher braucht keine 15-min-
    # Schaltentscheidungen. Eine Binärvariable je BLOCK (Default 60 min) statt je
    # Slot viertelt die Binärvariablen - der Unterschied zwischen "Solver findet
    # das Optimum in Sekunden" und "läuft ins Zeitlimit und liefert grobe
    # Zwischenstände (seltsame Sperren)". Schont zudem die WP-Kompressoren.
    dm = ld.decision_minutes or 60
    blk = max(1, int(round(dm / (dt * 60.0))))
    block_pos = _decision_block_positions(inp.index[:N], dm)
    n_blocks = max(block_pos, default=-1) + 1
    binary_h = max(0.0, float(getattr(ld, "binary_horizon_hours", 12.0)))
    binary_blocks = (n_blocks if binary_h <= 0.0 else min(
        n_blocks, int(np.ceil(binary_h / (blk * dt)))))
    stage_on: dict = {}
    for st in ld.stages:
        ssg = _slug(st.name)
        # Rolling Horizon: Nur zeitnah auszuführende Blöcke müssen diskret sein.
        # Fernere Blöcke als Duty-Cycle halten die thermische Energiebilanz und
        # Kostenwirkung, ohne den Branch-and-Bound-Baum über mehrere Tage zu
        # vervielfachen. Bevor sie real geschaltet werden, rücken sie in einem
        # Folgelauf automatisch in den binären Bereich.
        blk_var = [lp_var(prob, 
            f"cl_{sg}_{ssg}_b{b}", 0, 1,
            cat="Binary" if b < binary_blocks else "Continuous")
            for b in range(n_blocks)]
        on = [blk_var[block_pos[t]] for t in range(N)]
        stage_on[st.name] = on
        on_by_key[f"{ld.name}/{st.name}"] = on
        for t in range(N):
            if not active[t]:
                prob += on[t] == 0

    # Echte Mindestlauf-/Stillstandszeit ueber Neuplanungen hinweg. Der Zustand
    # stammt aus der persistenten Historie der tatsaechlich publizierten
    # Befehle. Die Heiz-Obergrenze bleibt ein harter Sicherheitsvorrang.
    slot_minutes = dt * 60.0
    for st in ld.stages:
        label = f"{ld.name}/{st.name}"
        previous = run_state.get(label) or {}
        if "on" not in previous:
            continue
        was_on = bool(previous["on"])
        minimum = float(ld.min_on_minutes if was_on else ld.min_off_minutes)
        elapsed = max(0.0, float(previous.get("minutes", 0.0) or 0.0))
        remaining = max(0.0, minimum - elapsed)
        if remaining <= 0.0 or (was_on and T0 >= ld.max_c):
            continue
        lock_slots = min(N, int(np.ceil(remaining / slot_minutes)))
        ssg = _slug(st.name)
        for t in range(lock_slots):
            if not active[t]:
                continue
            # WEICH, nicht hart. Als harte Bedingung widersprach die Sperre der
            # ebenfalls harten Heiz-Obergrenze weiter unten: laeuft die Stufe,
            # muss T <= max_c gelten. Steigt die Temperatur WAEHREND der Sperre
            # darueber - am 07.08.2026 trieb die Sonne den Pool von 28,1 ueber
            # 28,5 Grad -, sind beide unerfuellbar und der GESAMTE Plan kippt.
            # Die Pruefung "T0 >= max_c" oben sieht nur den Startwert.
            #
            # Die Rangfolge ist eindeutig: die Mindestlaufzeit schont den
            # Verdichter, die Obergrenze ist Physik (darueber heizt das Geraet
            # ohnehin nicht). Also weicht die Vorgabe, nicht der Plan. Dieselbe
            # Bauart wie die Laufzeit der verschiebbaren Lasten weiter oben.
            fehlt = lp_var(prob, f"cl_{sg}_{ssg}_lock_{t}", 0)
            if was_on:
                prob += stage_on[st.name][t] + fehlt >= 1
            else:
                prob += stage_on[st.name][t] - fehlt <= 0
            cost_terms.append(_RUNTIME_PEN * fehlt)

    # Oberhalb von max_c wird nie geheizt - hart, nicht nur ueber den Malus.
    # max_c ist die Temperatur, bis zu der diese Last geheizt werden kann und
    # soll: bei einem Geraet mit eigenem Thermostat der Punkt, an dem es selbst
    # abschaltet, sonst der Punkt, an dem das EMS abschaltet. Ohne diese
    # Schranke plante das Modell Heizen ein, das physisch nicht stattfindet -
    # real gemessen 660 W bei 29,5 °C Pooltemperatur, waehrend die Pumpe 3 W
    # Standby zog und der Plan 1,65 kWh PV-Aufnahme einrechnete, die es nicht
    # gab. Der weiche Malus (slack_hi) bleibt fuer den PASSIVEN Pfad: die Sonne
    # kann den Pool ueber max_c treiben, dagegen hilft keine Entscheidung.
    spanne = max(0.0, t_ub - float(ld.max_c))
    for st in ld.stages:
        for t in range(N):
            # Big-M ueber die verbleibende Temperaturspanne: laeuft die Stufe,
            # muss T am Slotbeginn unter max_c liegen.
            prob += T[t] <= ld.max_c + spanne * (1 - stage_on[st.name][t])

    for st in ld.stages:                       # Kopplung (z.B. groß nur mit klein)
        if st.requires and st.requires in stage_on:
            for t in range(N):
                prob += stage_on[st.name][t] <= stage_on[st.requires][t]

    # Heizen ohne Netzbezug: läuft eine Stufe im Slot, soll der Netzbezug dort
    # 0 sein - PV-Überschuss UND Akku dürfen die WP decken, Netzstrom nie.
    # WEICH mit sehr hoher Strafe (statt hart): eine harte Kopplung konnte den
    # GESAMTEN Plan infeasible machen (leerer Akku pre-dawn + Pool über Band),
    # der dann komplett auf 'auto' zurückfiel. Der Slack lässt den Pool im echten
    # Notfall minimal Netz ziehen (teuer bestraft + als Spalte sichtbar), statt
    # den Plan kippen zu lassen. Big-M je Stufe an g_imp; mit dem Stunden-
    # Entscheidungsraster gilt das für JEDEN Slot des Blocks.
    if ld.no_grid_import and g_imp is not None and config is not None:
        M_imp = (float(np.max(np.maximum(inp.house_load_w, 0.0)) if N else 0.0)
                 + config.house_battery.max_ac_charge_w
                 + (config.vehicle.max_charge_w if config.vehicle.enabled else 0.0)
                 + sum(st.power_w for st in ld.stages) + 1000.0)
        ng_slack = [lp_var(prob, f"clNG_{sg}_{t}", 0) for t in range(N)]
        for t in range(N):
            for st in ld.stages:
                prob += g_imp[t] <= M_imp * (1 - stage_on[st.name][t]) + ng_slack[t]
        ng_pen = max(0.0, float(getattr(
            config.optimization, "no_grid_import_penalty_ct_kwh", 5000.0)))
        cost_terms.append(ng_pen * pulp.lpSum(ng_slack) * dt / 1000.0)
        outputs[f"load_{sg}_grid_w"] = list(ng_slack)   # Netzbezug trotz "kein Netz"

    # Strengere Variante: je Slot nur soviel Stufenleistung, wie die PV
    # GLEICHZEITIG ueber der Grundlast liefert. Harte Schranke mit konstanter
    # rechter Seite - immer erfuellbar (alle Stufen aus), also kein Slack und
    # keine Infeasibility. Damit fliesst keine SPEICHERenergie in die Last, und
    # genau das ist die Bedingung dafuer, dass sie keinen spaeteren Netzbezug
    # verursachen kann. Ein Deckel auf die Gesamtmenge oder die Gesamtkosten
    # taugt dafuer nicht (81d7c79 und fcb2878, zurueckgenommen in 38d3180):
    # er laesst den Optimierer den Preis an anderer Stelle zahlen.
    # Regelvarianten, die der Anforderung "nie Netzbezug in Folge" dienen.
    # "surplus_slot"  - nur gleichzeitiger PV-Ueberschuss (schliesst den Akku
    #                   aus; gemessen sauber, aber nicht gewollt)
    # "spare_budget"  - kumulatives Budget aus dem, was bis dahin tatsaechlich
    #                   uebrig war (Einspeisung + Abregelung). Der Akku bleibt
    #                   erlaubt: was der Tag uebrig liess, darf nachts ausgeben
    #                   werden, aber nicht mehr. Das Budget wird im Optimierer
    #                   gebildet, der g_exp und curt kennt; hier wird nur die
    #                   Leistung eingesammelt.
    modus = str(getattr(ld, "solar_surplus_only", "off") or "off").lower()
    if modus in ("expected", "p10", "surplus_slot"):
        pv_ref = np.asarray(inp.pv_w, dtype=float)
        if modus == "p10" and getattr(inp, "pv10_w", None) is not None:
            # Luecken auffuellen wie der Optimierer fuer seine eigene Kopie:
            # ein einzelnes NaN (real: letzter Nacht-Slot) ergab sonst eine
            # NaN-Schranke, PuLP warf, und der Zyklus blieb ohne Plan.
            from .optimizer import _complete_pv10
            p10, _fehlend, _faktor = _complete_pv10(inp.pv10_w, inp.pv_w)
            pv_ref = np.minimum(pv_ref, p10)
        grundlast = np.asarray(inp.house_load_w, dtype=float)
        ueberschuss = np.maximum(pv_ref[:N] - grundlast[:N], 0.0)
        for t in range(N):
            prob += pulp.lpSum(st.power_w * stage_on[st.name][t]
                               for st in ld.stages) <= float(ueberschuss[t])
    elif modus == "spare_budget" and budget_power is not None:
        for t in range(N):
            budget_power[t] = budget_power[t] + pulp.lpSum(
                st.power_w * stage_on[st.name][t] for st in ld.stages)

    for t in range(N):
        heat = (pulp.lpSum(st.heat_w * stage_on[st.name][t] for st in ld.stages)
                + solar_gain * float(Solar[t]))
        elec = pulp.lpSum(st.power_w * stage_on[st.name][t] for st in ld.stages)
        cl_power[t] = cl_power[t] + elec
        loss = ld.loss_w_per_k * (T[t] - float(Tamb[t]))
        prob += T[t + 1] == T[t] + (heat - loss) * dt / C
        prob += T[t] + slack[t] >= heat_floor
        prob += T[t] - slack_hi[t] <= komfort_max
    prob += T[N] + slack[N] >= heat_floor
    prob += T[N] - slack_hi[N] <= komfort_max
    # Komfort-Malus NUR auf den VERMEIDBAREN Teil der Bandverletzung: die
    # unvermeidbare Verletzung (Wasser wärmer als max_c und nicht kühlbar, bzw.
    # selbst Volllast-Heizen erreicht min_c nicht) wird als Konstante abgezogen.
    # Ohne den Abzug bläht z.B. 1,5 K Dauer-Überschreitung das Solver-Ziel um
    # tausende Euro auf - und die RELATIVE MIP-Gap (1 %) erlaubt dann real um
    # zig Euro schlechtere Pläne ("Optimal" mit Entladesperren/econ-Lücke).
    # Der Abzug ist eine Konstante -> ändert KEINE Entscheidung, nur die Skala.
    # Je Last einstellbar: was 1 K Bandverletzung je Slot wert ist. Der
    # Vorgabewert _COMFORT_PEN liegt hoeher als jeder Strompreis, deshalb gewinnt
    # die Grenze dort immer - beim Pool hiess das Heizen aus dem Akku mitten in
    # der Nacht (17.08.2026). Kleiner = der Preis entscheidet.
    komfort_pen = ld.comfort_penalty_ct_per_k_slot
    komfort_pen = (_COMFORT_PEN if komfort_pen is None
                   else max(0.0, float(komfort_pen)))
    cost_terms.append(komfort_pen * (pulp.lpSum(slack) - unavoid_lo))
    cost_terms.append(komfort_pen * (pulp.lpSum(slack_hi) - unavoid_hi))

    for st in ld.stages:
        ssg = _slug(st.name)
        feedback = inp.load_feedback or {}
        initial = feedback.get(f"{ld.name}/{st.name}")
        _switch_penalty(prob, stage_on[st.name], N, ld.switch_penalty_ct,
                        cost_terms, f"cl_{sg}_{ssg}", initial_on=initial)
        col = f"load_{sg}_{ssg}_w"
        outputs[col] = [st.power_w * stage_on[st.name][t] for t in range(N)]
        mqtt_map.append({"label": f"{ld.name}/{st.name}", "column": col,
                         "topic": st.control_topic})
    outputs[f"load_{sg}_temp_c"] = [T[t] for t in range(N)]
