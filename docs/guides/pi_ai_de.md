# KI & MCP

tile_compile hat eine eingebaute KI-Schicht im Backend und einen MCP-Server. Ein zusätzliches
Programm (der frühere Node-Sidecar `agent_service`) wird nicht mehr gestartet, und Node.js wird
zum Betrieb nicht mehr gebraucht. Ohne KI arbeitet das Programm unverändert.

Die Bedienung in der Weboberfläche steht im [Benutzerhandbuch, Abschnitt 10](../ui_user_guide_de.md#10-ki):
Anmelden, Fragen per Klick, Kosten und Vorschläge. Diese Seite fasst zusammen, was es gibt, mit den
Namen der [alten Oberfläche (v3)](../gui3_user_guide_de.md#9-ki-mcp).

## Was es gibt

- **Seite Tools → KI & MCP:** Rechte (**aus**, **lesen**, **schreiben**; Vorgabe lesen), Angebote
  (Anthropic oder OpenAI-kompatibel, auch ein lokaler Modellserver), Key je Angebot, Modellwahl,
  Monatsbudget, Verbrauch des Monats und die Karte **PI-Speicherort**.
- **Chatfenster:** Knopf **KI** in der Kopfzeile, der Griff am linken Rand oder Alt+K. Ist die KI aus oder kein Angebot mit Modell nutzbar, zeigen die KI-Knöpfe stattdessen einen Hinweis mit **Abbrechen** und **Zu den Einstellungen**. Es ist eine Spalte am linken Rand, die sich die Breite mit der Seite teilt (nichts wird überdeckt; auf schmalen Bildschirmen liegt sie über der Seite), auch neben dem Live Image Editor. Ist der Editor offen, geht sein Bild als Bezug mit, und die KI kann die Sitzung lesen, im Modus schreiben bearbeiten und einen Befehl des Editors samt Dialog öffnen. Es bleibt beim Wechsel der Seiten
  offen.
- **Zeige-Werkzeug:** Knopf **Zeigen** oder Alt+Z, dann ein Klick auf einen Parameter, einen Lauf,
  eine Phase, eine Logzeile, ein Artefakt oder einen Scan-Wert. Die Frage bezieht sich auf genau
  diese Stelle.
- **Karten:** Im Modus schreiben schlägt die KI Änderungen vor (Config, Lauf starten, fortsetzen
  oder stoppen, Export im Live Editor). Jede erscheint als Karte, die du mit **Anwenden**
  bestätigst oder mit **Verwerfen** schließt.
- **MCP-Server:** `http://127.0.0.1:8080/mcp` für einen eigenen KI-Client auf demselben Rechner,
  dazu die stdio-Brücke `tile_compile_mcp`. Ein MCP-Client bekommt dieselben Werkzeuge wie das
  Chatfenster.
- **Live Image Editor:** Er hat kein eigenes Eingabefeld; Fragen und Aufträge gehen in das Chatfenster
  (im Modus lesen schlägt die KI nur vor, im Modus schreiben bearbeitet sie die Sitzung). Siehe
  [Live Image Editor](live_image_editor_de.md#verwendung-der-ki).

## Keys

Ein Key wird auf der Seite **KI & MCP** je Angebot gesetzt (**Key setzen**) und liegt dann in
einer Datei deines Benutzerkontos (`ki_keys.json` im Konfigurationsverzeichnis von tile_compile,
unter Linux `$XDG_CONFIG_HOME/tile_compile`). Alternativ kommt er aus der Umgebung:
`ANTHROPIC_API_KEY` für ein Anthropic-Angebot, `TILE_COMPILE_KI_<NAME>_KEY` für jedes Angebot
(`<NAME>` ist die Kennung des Angebots in Großbuchstaben). Eine gesetzte Umgebungsvariable hat
Vorrang vor dem gespeicherten Key. Die Seite zeigt nur, ob ein Key vorhanden ist, nie den Key.

In der Weboberfläche gibt es zwei weitere Wege, beide nur am Rechner selbst: die Anmeldung mit einem
**ChatGPT-Abo** (Go, Plus, Pro; zählt zum Abo, ohne Preis und Budget) und mit **OpenRouter** (ergibt
einen eigenen Key, die Preise werden eingetragen). Die Zugangsdaten liegen in derselben Datei und
werden nie gezeigt. [Vertrag](../api/ki_konto_v1_de.md).

Anfragen an einen Anbieter kosten Geld und schicken die Inhalte, auf die sich die Frage bezieht
(Logzeilen, Config, verkleinerte Bilder), an diesen Anbieter.

## Was es nicht mehr gibt

- Entfernt: die Ansicht „AI Empfehlung“ auf der Parameter-Seite und die KI-Analyse nach dem Lauf im Run Monitor. Stattdessen fragt man im Chatfenster; ein MCP-Client kann dafür die Vorlagen `config_fuer_scan` und `lauf_analysieren` des Servers nutzen.
- Entfernt ohne Ersatz: Jev (Seiten, Einstellungen, Hinweise nach dem Lauf).
- Entfernt: der Run-Chat und das Assistenten-Dock. Stattdessen gibt es das Chatfenster mit einem Lauf als Bezug.
- Entfernt: die Karte „AI & API“. Stattdessen gibt es die Seite **KI & MCP**.
- Entfernt ohne Ersatz: die Oberfläche für die Verwaltung der Memories und für die Audit-Liste. Die Routen `/api/pi/memories*` und `/api/pi/audit` bestehen weiter.

## Weiter

- [Vertrag KI & MCP](../api/ki_mcp_contract_de.md): Werkzeuge, Routen, Speicherorte, Grenzen
- [PI Workflow in GUI3](../PI/pi_workflow_gui3.md)
- [Docker](../reference/docker.md#ki-and-mcp-in-the-container): KI und MCP im Container
