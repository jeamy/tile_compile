# PI Workflow in GUI3

Stand: 2026-12-20

Dieses Dokument beschreibt, wie eine Config-Änderung mit Hilfe der eingebauten KI entsteht und
was von PI (Parameter Intelligence) in der Oberfläche zu sehen ist. Die Bedienung der KI steht
im [Benutzerhandbuch, Abschnitt 9](../gui3_user_guide_de.md#9-ki-mcp), die Festlegungen stehen im
[Vertrag KI & MCP](../api/ki_mcp_contract_de.md).

Entfernt sind die Seite „AI Empfehlung“ mit Scan-Analyse, `PI Preview` und `PI anwenden`,
die Karte „AI & API“ (entfernt mit dem Sidecar), Jev und der Run-Chat (beide entfernt).

## Vom Vorschlag bis zur gespeicherten Config

1. Unter **Tools → KI & MCP** die Rechte auf **schreiben** stellen und ein Angebot mit Modell
   wählen. Im Modus **lesen** erklärt die KI nur.
2. Das Chatfenster öffnen (**KI** in der Kopfzeile oder Alt+K) und die Frage stellen, oder mit dem
   Zeige-Werkzeug (**Zeigen**, Alt+Z) auf einen Parameter oder einen Scan-Wert klicken.
3. Schlägt die KI eine Änderung vor, erscheint im Chat eine Karte mit dem Unterschied Zeile für
   Zeile.
4. **Anwenden** speichert die Änderung als neue Config-Revision. **Verwerfen** schließt die Karte
   ohne Wirkung.

Die KI schreibt nicht direkt. Ein Vorschlag wird als Action-Plan angelegt, gegen das Schema
geprüft und als Vorschau gespeichert; erst der Klick auf **Anwenden** löst die Vorschau ein. Eine
Karte gilt 30 Minuten und verfällt, wenn die Config inzwischen anders gespeichert wurde. Eine so
entstandene Revision trägt die Herkunft `ki`, über einen MCP-Client `mcp`.

## Run-Lerndaten

Unter **History → Run History** steht die Karte **Erhaltene Run-Lerndaten**. Sie zeigt je Lauf die
gesicherten Daten (Config, Herkunft, Kennzahlen), auch wenn die Lauf-Dateien gelöscht sind. Dort
lässt sich ein Lauf vom Lernen ausschließen und einem verschobenen Lauf-Ordner neu zuordnen.
Einzelheiten: [Run-Lernarchiv](DECISIONTRACE/pi_run_learning_archive_de.md).

## Memories und Audit

Für die Verwaltung der Memories (Review, Export, Import, Dedupe) und für die Audit-Liste gibt es
keine Oberfläche mehr. Die Routen `/api/pi/memories*` und `/api/pi/audit` bestehen weiter.
Jeden Werkzeugaufruf der KI und über MCP schreibt das Backend mit; lesen lässt sich das Protokoll
über `GET /api/ki/ereignisse`.

## PI-Speicherort

Die Karte **PI-Speicherort** auf der Seite **KI & MCP** legt den Ordner für PI-Memories,
Run-Lerndaten und weitere PI-Daten fest. Dort liegen auch die Gespräche der KI und das
Verbrauchsprotokoll.

## Sicherheit

- Ein Vorschlag der KI muss das Schema und die Prüfung der Config bestehen, bevor eine Karte
  entsteht.
- Die KI kann eine Karte nicht selbst bestätigen.
- Im Modus **aus** geht keine Anfrage an einen Anbieter und `/mcp` ist nicht erreichbar.
