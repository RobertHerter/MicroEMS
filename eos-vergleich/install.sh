#!/bin/sh
# Spielt die versionierten Dateien des EOS-Vergleichs in den EOS-Klon ein.
# Quelle der Wahrheit ist dieser Ordner; /opt/eos (Klon von Akkudoktor-EOS/EOS)
# erhaelt nur Kopien. Daten (data/, data-native/, comparison/snapshots,
# comparison/forecast_history.sqlite) bleiben inhaltlich unberuehrt.
#
#   ./install.sh            nach /opt/eos, Export als ems, Leitstand als
#                           eos-leitstand
#   EOS_DIR=/pfad SERVICE_USER=name DASHBOARD_USER=name ./install.sh
#
# Die systemd-Units werden nach $EOS_DIR abgelegt, aber NICHT nach
# /etc/systemd/system kopiert und nichts wird neu gestartet. Container nie
# mitten in einem Exportlauf (:00/:01, :15/:16 ...) neu anlegen - und dieses
# Skript ebenso wenig dann ausfuehren: es aendert den Eigentuemer des Archivs,
# in das ein laufender Export gerade schreibt.
set -eu
SRC=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
EOS_DIR=${EOS_DIR:-/opt/eos}
# Benutzer der beiden Export-Units (User=/Group= in systemd/eos-*.service):
# ihm gehoert auch /opt/ems samt Historie und Interpreter.
SERVICE_USER=${SERVICE_USER:-ems}
# Benutzer des Leitstands (systemd/ems-comparison-dashboard.service). Ein
# EIGENER Benutzer: /opt/ems/config.yaml mit den Zugangsdaten ist 600 und
# gehoert dem Export-Benutzer - der im Netz erreichbare Leitstand soll sie
# schon der Dateirechte wegen nicht lesen koennen.
DASHBOARD_USER=${DASHBOARD_USER:-eos-leitstand}
[ -d "$EOS_DIR" ] || { echo "EOS-Verzeichnis $EOS_DIR fehlt" >&2; exit 1; }

# Beides VOR dem ersten Kopieren pruefen: sonst scheitert erst das chown am
# Ende, und der Klon bleibt mit halb gesetzten Rechten zurueck.
SERVICE_GROUP=$(id -gn "$SERVICE_USER" 2>/dev/null) || {
    echo "Dienstbenutzer $SERVICE_USER gibt es nicht (SERVICE_USER=...)" >&2
    exit 1
}
# Angelegt wird der Benutzer hier bewusst nicht: ein Konto auf dem System ist
# eine Entscheidung des Betreibers, kein Nebeneffekt des Einspielens.
DASHBOARD_GROUP=$(id -gn "$DASHBOARD_USER" 2>/dev/null) || {
    echo "Leitstand-Benutzer $DASHBOARD_USER gibt es nicht. Erst anlegen:" >&2
    echo "  useradd --system --no-create-home --shell /usr/sbin/nologin $DASHBOARD_USER" >&2
    echo "(oder einen vorhandenen Benutzer mit DASHBOARD_USER=... angeben)" >&2
    exit 1
}
if [ "$(id -u)" -ne 0 ]; then
    for owner in "$SERVICE_USER" "$DASHBOARD_USER"; do
        if [ "$(id -un)" != "$owner" ]; then
            echo "Nur root kann die Daten an $owner uebergeben - als root ausfuehren" >&2
            exit 1
        fi
    done
fi

# comparison/snapshots steht als ReadWritePaths in der Leitstand-Unit: fehlt
# das Verzeichnis, bricht systemd mit 226/NAMESPACE ab, bevor server.py es
# selbst anlegen kann. Vorhandene Snapshots bleiben unberuehrt.
mkdir -p "$EOS_DIR/scripts" "$EOS_DIR/tests" \
         "$EOS_DIR/comparison/static" "$EOS_DIR/comparison/tests" \
         "$EOS_DIR/comparison/snapshots"

# CODE: fuer den Dienstbenutzer lesbar, aber nicht sein Eigentum - sonst
# koennte der Dienst sein eigenes Programm umschreiben. Die Verzeichnisse
# waren root 700, die Dateien 600: damit kam ems nicht einmal bis zum Skript.
# "install" legt die Dateien neu an (Eigentuemer = Aufrufer, Rechte 644);
# "cp" behielte Eigentuemer und Rechte einer schon vorhandenen Datei.
chmod 755 "$EOS_DIR/scripts" "$EOS_DIR/tests" "$EOS_DIR/comparison" \
          "$EOS_DIR/comparison/static" "$EOS_DIR/comparison/tests"
if [ "$(id -u)" -eq 0 ]; then
    chown 0:0 "$EOS_DIR/scripts" "$EOS_DIR/tests" \
              "$EOS_DIR/comparison/static" "$EOS_DIR/comparison/tests"
fi
install -m 644 "$SRC"/scripts/*.py "$EOS_DIR/scripts/"
install -m 644 "$SRC"/tests/*.py "$EOS_DIR/tests/"
install -m 644 "$SRC"/compose.local.yaml "$SRC"/compose.native.yaml "$EOS_DIR/"
install -m 644 "$SRC"/README.md "$EOS_DIR/README-MicroEMS.md"
install -m 644 "$SRC"/systemd/eos-*.service "$SRC"/systemd/eos-*.timer "$EOS_DIR/"
install -m 644 "$SRC"/systemd/ems-comparison-dashboard.service "$EOS_DIR/comparison/"
install -m 644 "$SRC"/comparison/server.py "$EOS_DIR/comparison/"
install -m 644 "$SRC"/comparison/static/* "$EOS_DIR/comparison/static/"
install -m 644 "$SRC"/comparison/tests/*.py "$EOS_DIR/comparison/tests/"

# DATEN DES EXPORTS: comparison/ selbst, weil SQLite seine Journaldatei neben
# forecast_history.sqlite anlegt und der Export dort auch die gemeinsame
# Sperrdatei haelt. Die Sperrdatei kann von einem Lauf der alten root-Units
# stammen. Der Leitstand darf das Verzeichnis nur betreten (755, oben gesetzt).
chown "$SERVICE_USER:$SERVICE_GROUP" "$EOS_DIR/comparison"
for data in forecast_history.sqlite forecast_history.sqlite-journal optimization.lock; do
    if [ -e "$EOS_DIR/comparison/$data" ]; then
        chown "$SERVICE_USER:$SERVICE_GROUP" "$EOS_DIR/comparison/$data"
    fi
done
# Archiv UND Journal muessen fuer den Leitstand lesbar sein: SQLite prueft
# beim Oeffnen eine vorhandene Journaldatei, und an einer unlesbaren scheitert
# schon das Lesen. Schreiben darf er beides nicht. Neue Dateien legt der
# Export passend an (UMask=0022 in den Units; das Journal erbt die Rechte des
# Archivs). Die Sperrdatei braucht der Leitstand nicht.
for data in forecast_history.sqlite forecast_history.sqlite-journal; do
    if [ -e "$EOS_DIR/comparison/$data" ]; then
        chmod u+rw,go+r,go-w "$EOS_DIR/comparison/$data"
    fi
done

# DATEN DES LEITSTANDS: snapshots/ ist das Einzige, was er schreibt.
chown -R "$DASHBOARD_USER:$DASHBOARD_GROUP" "$EOS_DIR/comparison/snapshots"

echo "EOS-Vergleich nach $EOS_DIR eingespielt (Export: $SERVICE_USER, Leitstand: $DASHBOARD_USER)."
echo "Units und Neustarts bleiben Handarbeit: siehe README, Abschnitt Einrichtung."
