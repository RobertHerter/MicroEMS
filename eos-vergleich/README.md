# EOS-Vergleich mit MicroEMS

Dieser Ordner ist die versionierte Quelle des Vergleichsaufbaus. Betrieben wird
er aus einem Klon von [Akkudoktor-EOS/EOS](https://github.com/Akkudoktor-EOS/EOS)
unter `/opt/eos`; `./install.sh` spielt die Dateien dorthin ein (ohne Daten,
ohne Neustart). Die Units aus `systemd/` gehören nach `/etc/systemd/system` –
siehe [Einrichtung](#einrichtung) am Ende.
Alle Pfade (`/opt/ems`, `/opt/eos`) und die Anlagenwerte im Text beziehen sich
auf die Anlage, für die der Vergleich gebaut wurde.

Dieser Stack ist bewusst **read-only gegenüber dem E3DC**. EOS erhält nur
historische/aktuelle Messwerte aus `/opt/ems/e3dc_history.sqlite`; weder der
Exporter noch der Container enthalten RSCP-Zugangsdaten oder Steuerlogik.

Start/Status:

```bash
cd /opt/eos
docker compose -f docker-compose.yaml -f compose.local.yaml up -d
docker compose -f docker-compose.yaml -f compose.local.yaml ps
```

Die EOS-API und das alte EOSdash sind ausschließlich lokal auf homePi unter
`127.0.0.1:8513/8514` erreichbar. Der gemeinsame, read-only Vergleichsleitstand
ist ohne Reverse Proxy unter `http://<homePi-IP>:8530` im lokalen Netz erreichbar.

`scripts/e3dc_to_eos.py` überträgt alle verfügbaren 15-Minuten-Slots aus der
lokalen MicroEMS-Historie nach EOS. Hauslast, PV sowie Netzbezug/-einspeisung
werden dabei in die von EOS erwarteten kumulativen Energie-Zähler (kWh)
integriert; Batterie-Leistung und Batterie-SoC bleiben direkte Messkanäle.
MicroEMS zählt Batterieladen positiv, EOS Entladen positiv, daher wird die
Batterieleistung beim Export negiert.

Zusätzlich wird bei jedem Lauf der jüngste unveränderliche MicroEMS-
Optimierer-Snapshot übernommen: Hauslast, PV, Endkunden-Bezugspreis,
Einspeisevergütung, Außentemperatur und Globalstrahlung. Die Übergabe enthält
echte Zeitstempel und `interval: 15 minutes`. EOS nutzt dafür seine fünf
Import-Provider; Zugangsdaten externer Dienste werden nicht in EOS dupliziert.

`scripts/configure_from_microems.py` übernimmt die nicht geheimen Anlagenwerte
aus `/opt/ems/config.yaml`: Standort, 2 × 8,2 kWp Ost/West bei 20°, Systemverlust,
E3DC-Akku und -Wechselrichter, Prognose-/Optimierungshorizonte sowie Tarif- und
Einspeiseparameter. Für beide PV-Flächen ist in EOS jeweils die gemeinsame
Wechselrichterleistung von 12 kW hinterlegt.

EOS kann diese Messwerte mit `interval=15 minutes` abfragen. Der aktuelle
GENETIC-Optimizer von EOS arbeitet jedoch laut eigener Dokumentation weiterhin
in festen 1-Stunden-Schritten. Deshalb ist der Vergleich derzeit: gleiche
E3DC-Quelle und 15-Minuten-Rohdaten, EOS-Plan stündlich gegenüber MicroEMS-Plan
mit 15 Minuten. EOS-Automatik bleibt deaktiviert, damit keine Steuerbefehle
entstehen.

## Drei Vergleichssysteme

1. MicroEMS: eigene Prognosen und 15-Minuten-MILP.
2. `microems-eos` (lokal Ports 8513/8514): EOS-Optimizer mit exakt importierten
   MicroEMS-Prognosen.
3. `native-eos` (lokal Ports 8523/8524): EOS mit `LoadAkkudoktorAdjusted`,
   `PVForecastForecastSolar`, `ElecPriceEnergyCharts` und `OpenMeteo`.

Die native Instanz rechnet reproduzierbar mit Seed 42 und 1200 GENETIC-
Generationen. Gegenüber dem vorherigen 400-Generationen-Lauf reduziert dies im
ersten Vergleich den 48-Stunden-Netzbezug von 2,148 auf 0,937 kWh.

Die native Instanz bekommt nur dieselben E3DC-Messwerte. Ihr Lastmodell wird
mit dem gemessenen Jahresverbrauch skaliert und anhand der letzten E3DC-Woche
nachgeführt. Beim Strompreis nutzt EOS den konstanten Grundanteil aus Aufschlag,
Abgaben und Standard-Netzentgelt plus MwSt.; die §14a-Zeitfenster kann sein
nativer Provider nicht abbilden. Beide EOS-Instanzen bleiben ohne Steuerwirkung.

## Vergleichsleitstand

`comparison/server.py` normalisiert den jüngsten MicroEMS-Lauf und die beiden
EOS-Optimierungslösungen auf einen 48-Stunden-Vergleich. Gezeigt werden Kosten,
Netzbezug/-einspeisung, PV, Last, Netzfahrplan, SOC, Batterieabsicht und die
Zeitpunkte mit der größten Abweichung. EOS-Stundenwerte werden für die synchrone
Darstellung auf dem 15-Minuten-Raster gehalten und entsprechend gekennzeichnet;
es findet keine künstliche Interpolation statt. Die Bilanz summiert alle Systeme
über dieselben, allen gemeinsamen Zeitpunkte; der SOC steht bei allen am Beginn
des Zeitschritts.

Die Netzkurve zeigt die physikalisch relevante Nettoleistung als Bruttobezug
minus Bruttoeinspeisung. Da das EOS-Modell beide Bruttoflüsse in derselben
Stunde ausgeben kann, unterscheidet das Steuerband zwischen `Netzladen`,
`AC-Laden + Einspeisen` und `AC-Ladebefehl · ohne Bezug`.

Der Dienst `ems-comparison-dashboard.service` schreibt nur lokale EOS-Snapshots
nach `/opt/eos/comparison/snapshots`. Die Browseroberfläche erhält weder
Konfigurationsgeheimnisse noch Schreib- oder Steuerendpunkte. Aus `/opt/ems`
liest der Leitstand nur `last_run_debug.json`; die MicroEMS-Historie öffnet er
nicht (sie läuft im WAL-Modus, und ohne Schreibrecht im Verzeichnis lässt sie
sich nicht einmal lesen). Istwerte und Fahrpläne kommen aus dem
Vergleichsarchiv, das der Export füllt.

Beantwortet werden nur Anfragen, deren `Host`-Name eine IP-Adresse, ein
einteiliger Name, der eigene Rechnername oder ein Name mit lokaler Endung
(`.local`, `.fritz.box`, `.lan` …) ist – Schutz gegen DNS-Rebinding, dieselbe
Regel wie im MicroEMS-Dashboard. Weitere Namen erlaubt
`Environment=EMS_COMPARE_ALLOWED_HOSTS=name1,name2` in der Unit (`*` = alle).
Die Vergleichsdaten werden höchstens einmal je 60 Sekunden neu berechnet.

Der Abschnitt **Mitternachtsfahrplan** bewertet die für den Optimierervergleich
entscheidenden Ausgangsgrößen gegen die E3DC-Istwerte: Brutto-Netzbezug und
Batterie-SOC. Für jeden abgeschlossenen lokalen Tag wird ausschließlich der
erste Fahrplan zwischen 00:00 und 00:30 Uhr verwendet. Alle drei Systeme werden
auf dasselbe Stundenraster gebracht. Angezeigt werden der Bezugs-MAE in kW und
der SOC-MAE in Prozentpunkten. Das Fenster umfasst 10 Tage – so weit reichen die
von MicroEMS aufbewahrten Fahrpläne. Kann der Dienst Historie oder Archiv nicht
lesen, steht das im Abschnitt und in der Fehlerliste, statt wie „noch keine
Daten“ auszusehen.

Für die Rangfolge wird der Bezugs-MAE auf die gemeinsame 12-kW-Leistungsreferenz
normiert und gleichgewichtet mit dem SOC-MAE gemittelt. Ein Sieger wird nur aus
Tagen bestimmt, für die alle drei Mitternachtsfahrpläne und vollständige
Istwerte vorliegen. Damit kann ein System weder durch fehlende Historie noch
durch einen einfacheren Tag einen künstlich besseren Wert erhalten.

EOS-Fahrpläne sind nicht seriös aus den Eingangsprognosen rekonstruierbar. Die
beiden Exportdienste archivieren deshalb nach jedem Lauf Bruttobezug,
Einspeisung und SOC-Plan kompakt in `comparison/forecast_history.sqlite`
(120 Tage Aufbewahrung). Für beide EOS-Instanzen erscheint erst nach dem ersten
vollständig abgeschlossenen Tag mit archiviertem Mitternachtsstand ein
belastbarer Vergleich; fehlende Historie wird nicht als Nullfehler gewertet.

In dasselbe Archiv legt jeder Exportlauf ab, was der Leitstand aus der
MicroEMS-Historie braucht:

| Tabelle | Inhalt |
| --- | --- |
| `forecast_snapshots(system_id, issue_ts, payload)` | EOS-Stände je Lauf (wie bisher) |
| `micro_actuals(ts, grid_w, soc)` | Istwerte der letzten 14 Tage, `ts` unverändert aus der Historie (UTC). Jeder Lauf ersetzt das ganze Fenster, weil MicroEMS die Leistung eines Slots noch auf das Slotmittel nachzieht. |
| `micro_midnight_plans(day, generated, payload)` | Je lokalem Kalendertag der erste optimale MicroEMS-Lauf zwischen 00:00 und 00:30. Einmal abgelegt, nie überschrieben. `payload` ist zlib-komprimiertes JSON mit `timestamps`, `grid_import_w`, `grid_export_w`, `house_soc_percent` (SOC am Ende des Slots, wie in MicroEMS). |

Beim ersten Lauf werden die Fahrpläne nachgetragen, die MicroEMS noch hat (rund
zehn Tage). Zeilen jenseits der Aufbewahrung (`--archive-retention-days`)
werden entfernt. Abgelegt wird nur bei Läufen mit `--archive-system`, also bei
den beiden Units; ein Handaufruf ohne diese Angabe schreibt nichts ins Archiv.

Die beiden 15-Minuten-Exportdienste erzeugen nach dem Datenimport jeweils eine
frische Optimierungslösung. Während des Laufs wird EOS vorübergehend auf
`OPTIMIZATION` mit 60 Sekunden Prüfintervall gesetzt und anschließend auch bei
Fehler, Timeout oder SIGTERM (Stop durch systemd) wieder auf `DISABLED`/900
Sekunden zurückgestellt. Ein gemeinsames Lock
(`/opt/eos/comparison/optimization.lock`) serialisiert Import-EOS und natives
EOS, damit die genetischen Optimierungen nicht parallel um CPU konkurrieren;
das Warten auf das Lock zählt gegen dasselbe Budget (`--optimization-timeout`).

Ist der jüngste MicroEMS-Snapshot älter als 60 Minuten
(`--max-forecast-age-minutes`, 0 schaltet die Prüfung ab), endet der Import-Lauf
nach der Messwertübergabe mit Fehler, statt auf der alten Prognose weiter zu
optimieren. Fehlende Wetterreihen im Snapshot sind kein Fehler; `WeatherImport`
erhält dann nur die vorhandenen.

Der zuerst konfigurierte Provider `PVForecastAkkudoktor` wurde am 03.08.2026
nicht eingesetzt, weil dessen öffentlicher Forecast-Endpunkt für die gültige
Ostflächen-Anfrage reproduzierbar HTTP 500 lieferte. Forecast.Solar ist der in
EOS vorhandene schlüssellose Fallback und nutzt dieselben Flächenparameter.

## Einrichtung

Alle drei Dienste laufen ohne root, mit `NoNewPrivileges`,
`ProtectSystem=strict`, `ProtectHome` und `PrivateTmp`. Der Export läuft als
Dienstbenutzer des EMS (`ems`), der Leitstand als eigener Systembenutzer
(`eos-leitstand`):

| Unit | Benutzer | darf schreiben | Bemerkung |
| --- | --- | --- | --- |
| `eos-e3dc-export.service`, `eos-native-e3dc-export.service` | `ems` | `/opt/ems`, `/opt/eos/comparison` | `/opt/ems` nur, weil SQLite für die WAL-Historie die `-shm`-Datei neben der Datenbank anlegen muss – auch zum Lesen. `UMask=0022`, damit das Archiv für den Leitstand lesbar entsteht. |
| `ems-comparison-dashboard.service` | `eos-leitstand` | `/opt/eos/comparison/snapshots` | liest sonst nur das Vergleichsarchiv und `/opt/ems/last_run_debug.json` |

**Warum ein eigener Benutzer:** `/opt/ems/config.yaml` mit den Zugangsdaten ist
`600 ems:ems`. Der Leitstand ist ohne Anmeldung im Netz erreichbar; als
`eos-leitstand` kann er die Datei schon der Dateirechte wegen nicht lesen.
`InaccessiblePaths=` steht zusätzlich in allen drei Units, ist aber nur die
zweite Schicht: MicroEMS ersetzt `config.yaml` und `config_overrides.yaml` beim
Speichern (`os.replace`), und die neue Datei ist in einem bereits laufenden
Dienst danach wieder sichtbar, bis er neu gestartet wird. Was der Leitstand
braucht, ist für andere lesbar: `/opt/ems` und `/opt/eos` (755),
`/opt/ems/last_run_debug.json` (644), das Vergleichsarchiv (644).

**Leitstand und SQLite:** Er öffnet `forecast_history.sqlite` nur lesend
(`mode=ro`), ohne Schreibrecht auf Datei und Verzeichnis. Das geht, weil der
Export das Archiv mit Rollback-Journal anlegt (SQLite-Vorgabe; durch Tests
festgehalten). Im WAL-Modus müsste auch ein Leser die `-shm`-Datei anlegen –
`journal_mode=WAL` deshalb nie auf dieses Archiv setzen. Verhalten neben dem
schreibenden Export (gemessen mit SQLite 3.46.1, `tests/test_leitstand_fremdleser.py`):

| Zustand | Abruf des Leitstands |
| --- | --- |
| Export sammelt Zeilen (offene Transaktion) | liest den Stand vor dem Lauf |
| Export schreibt gerade fest (Commit, Millisekunden) | wartet bis zu 5 s (`ARCHIVE_BUSY_TIMEOUT_S`), danach für diesen Abruf „… nicht lesbar (… database is locked)“; der nächste liest wieder |
| Export wurde mitten im Schreiben hart beendet (SIGKILL, Strom weg) | „… nicht lesbar (… attempt to write a readonly database)“, bis der nächste Exportlauf das liegen gebliebene Journal zurückrollt – spätestens nach 15 Minuten |

Eine Meldung bleibt wegen des Zwischenspeichers bis zu 60 Sekunden stehen.

`./install.sh` (als root) setzt dazu Eigentümer und Rechte im Klon:

- Code (`scripts/`, `comparison/server.py`, `comparison/static/`, Tests, Units)
  gehört root und ist für alle lesbar (755/644) – kein Dienst kann sein eigenes
  Programm umschreiben.
- Daten des Exports gehören `ems`: `comparison/` selbst (755; SQLite legt seine
  Journaldatei neben das Archiv, dort liegt auch die Sperrdatei),
  `forecast_history.sqlite` samt einer vorhandenen Journaldatei (für andere
  lesbar, nicht schreibbar) und eine vorhandene `optimization.lock`.
- Daten des Leitstands gehören `eos-leitstand`: `comparison/snapshots/` samt
  Inhalt.
- Den Benutzer `eos-leitstand` legt das Skript nicht an. Fehlt er, bricht es
  ab, bevor etwas kopiert ist, und nennt den `useradd`-Befehl.
- Andere Benutzer: `SERVICE_USER=name DASHBOARD_USER=name ./install.sh` – dann
  auch `User=`/`Group=` in den Units anpassen. `/opt/eos` selbst muss für beide
  betretbar sein (`namei -l /opt/eos/scripts/e3dc_to_eos.py`).

`install.sh` kopiert keine Units nach `/etc/systemd/system` und startet nichts
neu. Von Hand, als root, in dieser Reihenfolge:

1. Benutzer für den Leitstand anlegen (einmalig):
   ```bash
   useradd --system --no-create-home --shell /usr/sbin/nologin eos-leitstand
   ```
2. Abwarten, bis kein Export läuft (die Läufe starten zu :00/:01, :15/:16 … und
   brauchen einige Minuten), dann die Timer anhalten:
   ```bash
   systemctl is-active eos-e3dc-export.service eos-native-e3dc-export.service   # zweimal "inactive"
   systemctl stop eos-e3dc-export.timer eos-native-e3dc-export.timer
   systemctl is-active eos-e3dc-export.service eos-native-e3dc-export.service   # noch einmal prüfen
   ```
   Erst danach weiter: `install.sh` ändert den Eigentümer des Archivs, in das
   ein laufender Export schreibt.
3. Dateien einspielen: `./install.sh` (aus diesem Ordner).
4. Prüfen, dass jeder Benutzer an das Seine herankommt – und der Leitstand an
   nichts sonst:
   ```bash
   sudo -u ems test -r /opt/eos/scripts/e3dc_to_eos.py && \
   sudo -u ems test -w /opt/eos/comparison && echo "Export ok"
   sudo -u eos-leitstand test -r /opt/eos/comparison/server.py && \
   sudo -u eos-leitstand test -r /opt/eos/comparison/forecast_history.sqlite && \
   sudo -u eos-leitstand test -r /opt/ems/last_run_debug.json && \
   sudo -u eos-leitstand test -w /opt/eos/comparison/snapshots && echo "Leitstand ok"
   sudo -u eos-leitstand test -r /opt/ems/config.yaml          || echo "Konfiguration geschützt"
   sudo -u eos-leitstand test -w /opt/eos/comparison           || echo "Archivverzeichnis geschützt"
   od -An -tx1 -j18 -N2 /opt/eos/comparison/forecast_history.sqlite   # " 01 01" = Rollback-Journal
   ```
   Alle fünf Zeilen müssen erscheinen. Steht bei `od` ` 02 02`, läuft das
   Archiv im WAL-Modus und der Leitstand kann es nicht lesen; dann bei
   angehaltenen Timern einmal umstellen:
   `sudo -u ems sqlite3 /opt/eos/comparison/forecast_history.sqlite 'PRAGMA journal_mode=DELETE'`.
5. Units übernehmen (vorher mit `diff` gegen die installierten vergleichen,
   falls dort von Hand etwas eingetragen wurde, etwa
   `EMS_COMPARE_ALLOWED_HOSTS`):
   ```bash
   install -m 644 /opt/eos/eos-e3dc-export.service /opt/eos/eos-native-e3dc-export.service \
       /opt/eos/comparison/ems-comparison-dashboard.service /etc/systemd/system/
   systemctl daemon-reload
   ```
6. Alte Sperrdatei entfernen – sie gehört root und wird nicht mehr benutzt:
   `rm -f /run/lock/eos-comparison-optimization.lock`
7. Leitstand neu starten und prüfen:
   ```bash
   systemctl restart ems-comparison-dashboard.service
   systemctl is-active ems-comparison-dashboard.service
   systemctl show -p User ems-comparison-dashboard.service     # User=eos-leitstand
   curl -s http://127.0.0.1:8530/health
   ```
8. Einen Exportlauf von Hand abwarten und ins Journal sehen, dann die Timer
   wieder starten:
   ```bash
   systemctl start eos-e3dc-export.service        # kehrt erst nach dem Lauf zurück
   journalctl -u eos-e3dc-export.service -n 20 --no-pager
   systemctl start eos-e3dc-export.timer eos-native-e3dc-export.timer
   ```
   Im Journal steht `Archived … MicroEMS actual rows and … new midnight plan(s)`.
   Danach zeigt der Abschnitt Mitternachtsfahrplan wieder Tage; die Meldung
   „MicroEMS-Istwerte nicht lesbar“ ist weg.

Zwischen Schritt 3 und 7 gehört `comparison/snapshots/` schon `eos-leitstand`:
ein Leitstand, der bis dahin noch als `ems` läuft, kann in dieser Zeit keine
Snapshots ablegen (als root laufend merkt er nichts davon). Die Schritte
deshalb zügig nacheinander ausführen.

Läuft zwischen Schritt 3 und 5 doch noch eine alte root-Unit mit dem neuen
Skript, legt sie `comparison/optimization.lock` als root an. Das stört nicht
(zum Sperren genügt Lesezugriff); `./install.sh` übergibt die Datei beim
nächsten Einspielen dem Export-Benutzer.
