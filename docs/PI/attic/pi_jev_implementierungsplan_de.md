> Abgelöst durch [docs/api/ki_mcp_contract_de.md](../../api/ki_mcp_contract_de.md), 2026-12-20. Die hier beschriebene Integration ist entfernt.

# PI Jev — Detaillierter Implementierungsplan

> **Stand:** 2026-10-25.
> **Status:** M0-M4, M5.1 und die M6-Implementierung sind umgesetzt. M5-Screening für zwei experimentelle Kandidaten bestanden, reguläre Freigabe offen. M6 erzeugt und konsumiert Post-Run-Befunde; ein allgemeines Endbild-Qualitätsurteil bleibt absichtlich `not_measured`, und Downstream-Vorschläge bleiben an einen künftig nach M5 freigegebenen Kandidaten gebunden. M7-Paketierung und Bundle-Smoke-Tests werden durch `.github/workflows/release-tile-compile-gui3.yml` abgedeckt.
> **Verbindliche Reihenfolge:** Pre-Run-Beratung zuerst, Post-Run-Beratung danach.
> **Lieferumfang:** Vorschläge; kein automatischer Run/Resume und kein zweiter Bildeditor.

Grundlagen: [Zielbild](pi_jev_decisions_plan_de.md), [korrigierter Regelkatalog](../pi_scan_pre_rules_de.md), [lokaler Lernplan](../pi_local_learning_plan_de.md), [M0-Feld-Inventar](pi_jev_m0_field_inventory_de.md), [M0-Provider-Protokoll](pi_jev_m0_provider_protocol_de.md), [M0-HARD-RULE-Review](pi_jev_m0_hard_rule_review_de.md).

## 1. Abgrenzung und Abhängigkeiten

M0 -> M1 -> M2 -> M3 -> M4 ergibt eine vollständige, zunächst experimentelle Pre-Run-Beratung. M5 entscheidet über die Freigabe einzelner Kandidaten für reguläre Vorschläge. M6 ergänzt Post-Run. M7 schließt Integration, Betriebsdokumentation und Regression ab.

M3 kann nach eingefrorenem M0-Vertrag unabhängig von der internen Implementierung des Builders entwickelt werden; die Integration wartet auf M2. Alle neuen Dateien und Schnittstellen unten sind geplant, sofern nicht ausdrücklich als bestehend bezeichnet.

Keine Veränderung der Rekonstruktionsmethode, keine neue Runner-Netzwerkabhängigkeit, kein Training eines neuen numerischen Optimierers. kNN bleibt Shadow. Live Image Chat und GUI-Kurven bleiben im bisherigen PI-Pfad.

## 2. Konkrete Eingriffspunkte

| Bestehende Datei/Komponente | Aufgabe in dieser Umsetzung |
|---|---|
| `web_backend_cpp/src/routes/ai_routes.cpp` | Vorhandene Scan-Analyse/Apply- und Completion-Analyse-Flows anbinden; Jev-Services aufrufen, keine neue Entscheidungslogik im Routenmonolith |
| `web_backend_cpp/src/routes/scan_routes.cpp` | Vorhandene Scan-Resultate/IDs als Quellen; keine zweite Scan-Ausführung durch Beratung |
| `web_backend_cpp/src/services/pi/pi_feature_vector.cpp` | Bestehenden kNN-Vertrag bewahren; Messquellen für neuen Builder wiederverwenden |
| `web_backend_cpp/src/services/pi/pi_recommendation_validator.cpp` | Expliziten atomaren Validierungspfad ergänzen, Legacy-Teilpatchverhalten nicht versehentlich global ändern |
| `web_backend_cpp/src/services/pi/pi_parameter_catalog.cpp` | Metadaten referenzieren; keine automatische Freigabe aus Description/Enum |
| `web_backend_cpp/src/services/pi/pi_action_plan.cpp` und `pi_action_validator.cpp` | Jev-Vorschlag ohne Ausführungsaktion darstellen; Kandidaten-/Evidenzbindung prüfen |
| `web_backend_cpp/src/services/pi/pi_storage_paths.cpp` | Persistenz unter bestehendem Backend-State-Root; keine impliziten Writes in fremde Runs |
| `web_backend_cpp/src/services/pi/pi_outcome_recorder.cpp` | **Nicht ändern** (Entscheidung 2026-09-23, [Feld-Inventar §4](pi_jev_m0_field_inventory_de.md#4-entschieden-verh%C3%A4ltnis-zum-lokalen-lernsystem-2026-09-23)). Jev-Outcomes laufen über `pi_decision_outcome`; `runs_routes.cpp` ruft beide Recorder unabhängig bei erfolgreichem Run-Ende und beim Statusabruf auf, nicht beim Run-Delete |
| `web_backend_cpp/src/services/config_revisions.cpp`, `run_inspector.cpp`, `routes/runs_routes.cpp` | Aktuelle Config und bestehende Resume-Machbarkeit wiederverwenden |
| `agent_service/src/config.ts`, `types.ts`, `server.ts` | Optionalen Decisions-Adapter konfigurieren und anbieten; nutzt den bereits vorhandenen `.env`-Key `JEV_OPENROUTER_API_KEY`, siehe 2.1 |
| `agent_service/src/services/frameAnalysisService.ts` | Bestehende PI-Beratung als unabhängige Vergleichs-/Fallback-Option erhalten |
| `web_frontend_v3/js/pages/input-scan.js`, `js/state/scan-state.js` | Vorschläge, Status, Wiederherstellung und atomare Übernahme |
| `web_frontend_v3/js/pages/tools.js`, `js/pages/ai-empfehlung.js` | Neue, eigenständige Jev-Konfigurationskarte neben der bestehenden AI-&-API-Karte (siehe 2.1); kein zusätzlicher Eintrag im bestehenden Provider-Dropdown |
| `web_frontend_v3/js/pages/parameter.js` | Dritten Sub-Tab „Jev-Empfehlungen“ neben `Parameter`/`AI Empfehlung` ergänzen (bestehendes `switchView`-Muster) |
| `web_frontend_v3/js/pages/run-monitor.js` | Später Post-Run-Befunde und geprüfte Resume-Vorbereitung |
| `web_frontend_v3/i18n/de.json`, `en.json` | Alle neuen Nutzertexte in beiden Sprachen |
| `web_backend_cpp/CMakeLists.txt`, `agent_service/package.json` | Neue Quellen und passende Tests registrieren |

Neue Backend-Module jeweils mit Header unter `include/services/pi/` und Implementierung unter `src/services/pi/`:

- `pi_decision_state`: Quellenvalidierung und kanonischer State.
- `pi_pre_rules`: Voraussetzungen, Befunde, freigegebene Kandidaten.
- `pi_decision_policy`: Allowlist, Locks, Auswahl-/Enthaltungsprüfung, atomare Validierung.
- `pi_decision_service`: Orchestrierung, Sidecar-Aufruf, Status und Persistenz.
- `pi_decision_outcome`: `record_jev_outcome_if_needed()` — Run -> Jev-Vorschlag, eigener Marker, eigener Fehlerpfad (siehe 3.6).
- `pi_post_run_advisor`: erst M6; Zwischenstandsdiagnose und Resume-Vorschlag.

Adapter neu: `agent_service/src/services/decisionsService.ts`. Versionierte Anwendungsschemas und Kandidaten-/Fragenkataloge neu unter `web_backend_cpp/config/pi_decisions/`. Diese sind Source-Artefakte; Laufzeitantworten gehören nicht in diesen Ordner.

### 2.1 Eigenständige Jev-Konfigurationsoberfläche (Nutzerentscheidung 2026-09-22)

Jev wird als zweite, parallele, von der bestehenden PI-Beratung unabhängige Quelle implementiert — nicht als weitere Option in deren bestehendem Auswahlpfad. Grund: `web_frontend_v3/js/pages/ai-empfehlung.js` (Karte unter Tools -> AI & API) verwaltet heute genau **einen** globalen Provider/Modell/Key-Slot (`persistAiProviderModelConfig()` patcht `API_ENDPOINTS.ai.config`, kein Rollen-/Zweck-Feld). Ein zusätzlicher Eintrag im dortigen Provider-Dropdown würde PI und Jev gegenseitig exklusiv machen, statt beide gleichzeitig aktiv zu halten — das widerspricht dem Unabhängigkeitsziel aus Abschnitt 1 direkt.

Konsequenzen für die Umsetzung:

- **Tools -> AI & API**: eine zweite, eigenständige Karte „Jev (Decisions API)“ neben der bestehenden AI-&-API-Karte, mit eigenem `PI_DECISIONS_MODE`-Schalter (`off|shadow|suggest`), eigenem Modellfeld (gepinnte Kennung, Abschnitt 7/M3) und eigenem API-Key-Feld. Eigener Backend-Endpoint statt Wiederverwendung von `ai.config`, damit Umschalten der bestehenden PI-Provider-Auswahl den Jev-Zustand nicht mitbewegt.
- **Key-Namensraum**: Jev läuft über OpenRouters Alpha-Decisions-Endpunkt (empirisch verifiziert, [M0 Provider-Protokoll](pi_jev_m0_provider_protocol_de.md)), Modell-ID `typesafe/jev-1.13`. `.env` enthält dafür bereits einen eigenständigen, vom generischen `OPENROUTER_API_KEY` getrennten Key `JEV_OPENROUTER_API_KEY` — `agent_service/src/config.ts` braucht einen entsprechenden `jev_openrouter`-Allowlist-Eintrag (oder passende Umbenennung), nicht den bestehenden `openrouter`-Eintrag. Die Karten-Trennung aus 2.1 (eigene Jev-Karte statt Dropdown-Eintrag in der bestehenden AI-&-API-Karte) bleibt nötig, weil diese Karte weiterhin nur einen einzigen aktiven Provider/Modell-Slot verwaltet und ein zusätzlicher Dropdown-Eintrag Jev und die bestehende PI-Beratung gegenseitig exklusiv machen würde.
- **Parameter-Tab**: `web_frontend_v3/js/pages/parameter.js` hat heute exakt zwei Sub-Tabs (`Parameter`, `AI Empfehlung`) über ein einfaches `switchView(view, page, paramTab, aiTab)`-Muster (Klassen-/Sichtbarkeits-Toggle, lazy gemountete Containerseite). Ein dritter Tab „Jev-Empfehlungen“ ist eine direkte Erweiterung desselben Musters (neuer Button + neuer lazy gemounteter Container + zusätzlicher `switchView`-Zweig), keine strukturelle Änderung nötig.
- Über diese drei Stellen hinaus (Jev-Karte unter Tools, dritter Parameter-Tab, spätere Run-Monitor-Anbindung in M6) wird kein weiterer UI-Einstiegspunkt ergänzt, um den in Abschnitt 1 festgelegten Scope nicht zu überschreiten.

## 3. Daten- und Schnittstellenverträge

### 3.1 State: `pi.decision-state.v1`

```json
{
  "schema_version": "pi.decision-state.v1",
  "domain": "pre_run",
  "identity": {
    "dataset_fingerprint": "sha256:...",
    "scan_id": "...",
    "scan_hash": "sha256:...",
    "config_hash": "sha256:...",
    "locks_hash": "sha256:...",
    "software_version": "..."
  },
  "measurement_contract": {
    "method_version": "scan-metrics:...",
    "pixel_grid": "source",
    "calibration_state": "unknown"
  },
  "coverage": {"detected": 120, "measured": 120, "read_ok": 118},
  "groups": [],
  "session_facts": {},
  "capabilities": {},
  "base_config": {},
  "locked_paths": [],
  "blocking_findings": []
}
```

Beispiel ist eine Formskizze, kein vollständiger zulässiger Beratungsfall. Schema fordert verwendete Gruppenmetriken und alle kandidatenabhängigen Pflichtfelder.

Messwertvertrag: `{value, status, unit, source_ref, method_version, valid_count, total_count}`. `status` ist `valid|missing|invalid|not_applicable`; bei nicht gültigem Status ist `value=null`. Rohdaten, Diagnosewerte und daraus abgeleitete Quotienten getrennt benennen.

Dataset-Identität: kanonisch sortiertes Manifest der tatsächlich selektierten Inputs einschließlich relativer ID, Größe, mtime und verfügbarem Inhaltsdigest plus Ausschlussliste. Ist kein Inhaltsdigest vorhanden, kennzeichnet `identity_strength=metadata` die Grenze: keine Behauptung inhaltlicher Identität. Vor Apply Manifest/Scan-Revision erneut prüfen; für wissenschaftliche Paarvergleiche Inhaltsidentität nachweisen. Absolute Quellpfade bleiben lokal.

JSON-Kanonisierung fest definieren: sortierte Objektkeys, stabile Arrayreihenfolge, keine NaN/Infinity, keine volatil generierten Zeitfelder im semantischen Hash. Sampling-/Detektor- und Gruppierungsrevision gehören in den Hash.

### 3.2 Kandidaten- und Fragenkatalog

Katalogversion enthält exakte Pfade/Werte, atomare Gruppe, Preconditions, Evidenzreferenzen, Textschlüssel, erwarteten Mechanismus, Risiko und Freigabestatus. Erste Kandidaten: `keep_current`, `insufficient_evidence`, `enable_adaptive_weights` gemäß Regelkatalog.

`decision_questions.yaml` enthält Anwendungsspezifikation, keine ungeprüft direkt weitergeleiteten Provider-Objekte. Der Adapter übersetzt explizit in den getesteten Provider-Vertrag. Fragen werden nicht blind aus Parameterbeschreibungen erzeugt.

Keine freien Config-Werte in der Modellantwort. Auswahl einer ID, deren Voraussetzungen nicht erfüllt sind, ergibt `invalid_response`. Unabhängige Szenariofragen dürfen nur bei vorhandener Evidenz gestellt werden und sind nicht Voraussetzung für den ersten Kandidaten.

### 3.3 Interner Sidecar-Vertrag

Geplant: `POST /decisions` im vorhandenen Sidecar, nur durch Backend benutzt.

Request: `pi.decisions.request.v1` mit `request_id`, `state_hash`, `question_set_version`, providergeeigneter State-Projektion und zulässigen Fragen/Kandidaten. Kein Client-seitig vorgegebener Ziel-URL oder API-Key.

Response: `pi.decisions.response.v1` mit gebundenen IDs/Hashes, `status`, normalisierten Antworten, angefragter Modellkennung und tatsächlich vom Provider gelieferter Modellkennung, falls vorhanden. Fehlende Provider-Version bleibt ausdrücklich unbekannt. `status=ok|unavailable|invalid_response`.

Normalisierte Antwort enthält Auswahl und getrennte Rohwahrscheinlichkeiten. Keine erfundene `confidence`, falls der Provider sie nicht so liefert; Ableitungen wie Maximum/Marge werden als solche benannt.

### 3.4 Vorschlag: `pi.config-proposal.v1`

Pflichtfelder: `proposal_id`, `domain`, Identitätsblock, `state_hash`, `candidate_id/version`, `question_set_version`, `policy_version`, `model`, `status`, `updates`, `evidence_refs`, `reason_codes`, `review_required`, `validation`, `created_at`. Nach exaktem Config-Speichern kommt optional `saved_revision_ids` hinzu.

`updates` enthält `path`, `old_value`, `value`, `group_id`. Leere Updates bei `no_change`, `abstain`, `blocked`, `unavailable` oder `stale`. Die Anwendung darf diese Zustände nicht als leere erfolgreiche Mutation verbuchen.

Validierungsstatus enthält separat Schema-, Policy-, Evidenz- und Gesamtconfig-Prüfung. Modell-Confidence wird nicht als Validierungsstatus missbraucht.

### 3.5 Backend-API und vorhandener Apply-Pfad

Geplante neue Beratungsschnittstellen:

- `POST /api/scan/decisions`: vorhandene Scan-ID, aktueller Config-Entwurf und Locks -> asynchroner Beratungsjob/ID; kein Scan- oder Runner-Start.
- `GET /api/scan/decisions/<proposal_id>`: persistierter Status und Ergebnis; bestehende Auth-/Scope-Regeln übernehmen.
- `POST /api/scan/decisions/<proposal_id>/apply` und `POST /api/scan/decisions/apply-batch`: dedizierte Jev-Apply-Routen anhand `proposal_id(s)` mit erwarteten Dataset-/Scan-/Config-/Lock-Hashes (eigenständig statt im bestehenden `/api/scan/analysis/apply`, damit PI-Aufrufer komplett unberührt bleiben). Nur ganze Kandidatengruppe übernehmen.

State wird serverseitig aus den Scanquellen rekonstruiert. Browser liefert keine autoritativen Messwerte. Bei veraltetem Entwurf `409 PROPOSAL_STALE`; bei Policy-/Config-Fehler strukturierte Ablehnung; keine Rückkehr auf eine alte vollständige Config.

Apply vergleicht den vom Browser erneut gesendeten Entwurf mit den gespeicherten Scan-, Dataset-, Config- und Lock-Hashes und validiert unmittelbar vor der Rückgabe des gepatchten Entwurfs. Der Backend-Service besitzt keine serverseitige Entwurfsrevision; dies ist deshalb kein Compare-and-swap über einen zentral gespeicherten Entwurf. Eine Wiederholung akzeptiert nur denselben gepatchten Entwurf und dieselbe Datengrundlage. Eine Revision entsteht erst beim separaten Config-Speichern. Kein Job vom Typ Run/Resume wird erzeugt.

### 3.6 Persistenz und Replay

Unter Backend-State-Root in der zentralen SQLite-Datenbank `pi_store_v2.sqlite` über `PiJevStore` (`jev_documents` mit `part` ∈ `status|state|source|candidates|request|response|proposal|outcome|run_marker` sowie append-only `jev_events`; eine optionale lokale `policy_override.json` liegt unter `pi_decisions/`). Transaktionale SQLite-Aktualisierung für Status und Dokumente; Replay braucht gespeicherten State, Kandidaten- und Policy-Version, nicht einen neuen Modellcall (`evaluate_pi_decisions.py` liest `pi_store_v2.sqlite` read-only mit Fallback auf einen exportierten JSON-Baum).

Große Rohantworten nur größenbegrenzt und ohne Secrets speichern. Request-Hash umfasst State, Modellkennung, Fragen- und Kandidatenkatalog. Gleichzeitige gleiche Anfragen deduplizieren; Cache nicht über Versionen hinweg verwenden.

Run-Outcomes referenzieren später `proposal_id` und die tatsächlich gestartete Config. Vorhandene Runs bei Beratung nicht umschreiben. Für neue Runs darf die normale Run-Erzeugung eine Referenz übernehmen; nachträgliche Beratungsdaten bleiben im Backend-State-Store.

**Outcome-Vertrag (Entscheidung 2026-09-23, Begründung und Codebefunde in [Feld-Inventar §4](pi_jev_m0_field_inventory_de.md#4-entschieden-verh%C3%A4ltnis-zum-lokalen-lernsystem-2026-09-23)):**

- Jev schreibt **nie** in den `PiMemoryStore` (weder Kandidat noch Outcome, d. h. nicht in `memories`/`memory_outcomes`). Vorschläge und Outcomes liegen ausschließlich in den eigenen `PiJevStore`-Tabellen (`jev_documents` mit `part = 'outcome'`). Dadurch können Auto-Promotion-Zähler und der kNN-Retrain-Export Jev strukturell nicht sehen; `pi_outcome_recorder.cpp`/`PiMemoryStore` bleiben unverändert.
- `record_jev_outcome_if_needed(decisions_dir, run_id, run_dir)` liest `pi_run_provenance.json` und die `config.yaml` des Runs **read-only**. Nur die beim Run-Start explizit geprüfte `jev_proposal_id` wird zugeordnet; vorgeschlagene Pfadwerte werden nochmals geprüft. Der idempotente Marker liegt im `PiJevStore` (`jev_documents` unter `(run_id, 'run_marker')`), nicht im Run. Beide Recorder werden bei erfolgreichem Run-Ende und beim Statusabruf unabhängig aufgerufen; Run-Delete erfasst kein Outcome nachträglich.
- Verknüpfung über Werteprüfung, nicht über Config-Hash-Gleichheit (Serializer nicht garantiert byte-gleich). `attribution` ∈ `paths_present | paths_partial | paths_absent` (letzteres erzeugt keinen Eintrag). Outcome trägt kein `quality_delta` und keine Verbesserungsaussage (`comparison_kind: "unpaired"`); auch `paths_present` bleibt konfundiert. Kausale Aussagen erst über den gepaarten Vergleich in M5.
- Übernahme in den Entwurf speichert `applied_at`, `updates[]`, `config_hash_before/after`, erzeugt aber noch keine Revision. `/api/config/current` liefert den SHA-256-Fingerprint des geladenen Datei-Inhalts. `/api/config/save` verlangt bei expliziter `jev_proposal_id` den passenden `expected_source_sha256` und lehnt eine fehlende oder veraltete Basis vor dem Schreiben mit `CONFIG_SOURCE_CHANGED` (409) ab. Check und Save sind gegenüber den Config-Schreibpfaden desselben Backend-Prozesses serialisiert; direkt schreibende externe Prozesse teilen diese Sperre nicht. Erst ein Save mit exakt passender Config erzeugt eine Revision mit Autor `jev_proposal` und persistiert deren ID im Vorschlag. Direkte Runs prüfen Eingabeordner, FITS-Dateimetadaten und effektive Patch-Werte vor dem Start; eine nicht mehr passende explizite ID blockiert mit `JEV_PROPOSAL_STALE` (409). Queue-Runs mit Jev-ID sind nur bei identischer vollständiger Scan-Datenmenge je Item zulässig: Vor dem Queue-Start werden Quellordner, Manifest, Config und Filtermuster geprüft; nach der Materialisierung werden Quell- und Staging-Manifest unmittelbar vor jedem Item erneut geprüft. Ein Muster, das gemessene FITS-Dateien ausschließt, liefert `JEV_PROPOSAL_UNSUPPORTED` (409). Eine Änderung während der Queue stoppt das betroffene Item vor dessen Runner-Start; vorherige Items können bereits abgeschlossen sein. Kopier-Fallbacks mit abweichender mtime werden konservativ abgelehnt. Geänderte Configs werden normal gespeichert, ohne Jev-Zuordnung. Die Prüfung über Name/Größe/mtime ist ausdrücklich kein Inhaltsnachweis.
- Wechselwirkung mit dem lokalen Lernsystem nur offline (M5-Replay liest beide Speicher read-only); Jev trainiert keine lokalen Modelle und wird von ihnen nicht verändert.

## 4. M0 — Verträge, Quellen und Testgrundlage einfrieren

**Status:** inhaltlich abgeschlossen (2026-09-22). **Abhängigkeit:** keine.

Arbeit:

- [x] Aktuelle Scan-JSONs, Feature-Vektor, Schema und ausführbare Validatoren inventarisieren; Herkunft jedes State-Feldes tabellarisch hinterlegen. -> [Feld-Inventar](pi_jev_m0_field_inventory_de.md), gegen `cli_main.cpp`/`metrics.cpp`/`pi_feature_vector.cpp` verifiziert.
- [x] Geschützte Pfade, Nutzer-Locks und erste Kandidaten-Allowlist im maschinenlesbaren Katalog definieren. -> `web_backend_cpp/config/pi_decisions/protected_paths_v1.json`, `candidates_v1.json`.
- [x] Anwendungsschemas für State, Vorschlag, Adapter und Katalog erstellen; Status-/Fehlercodes festlegen. -> `web_backend_cpp/config/pi_decisions/schemas/pi.decision-state.v1.schema.json`, `pi.config-proposal.v1.schema.json`, `pi.decisions.request.v1.schema.json`, `pi.decisions.response.v1.schema.json` (JSON Schema draft-07, wie `tile_compile.schema.json`).
- [x] Provider-Protokoll aus offiziellen Quellen verifizieren; redigierte Request-/Response-/Fehlerfixtures erstellen. Live-Verifikation ausdrücklich von Mock-Tests unterscheiden. -> [M0 Provider-Protokoll](pi_jev_m0_provider_protocol_de.md), per echtem Aufruf gegen `openrouter.ai/api/alpha/decisions` mit dem vorhandenen `JEV_OPENROUTER_API_KEY` verifiziert (2026-09-22); Wire-Schemas `schemas/openrouter.decisions.request.v1`/`.response.v1`, Fixtures unter `fixtures/`. Eine erste, rein dokumentbasierte Fassung dieses Punkts kam fälschlich zu "läuft nicht über OpenRouter" — per echtem API-Aufruf widerlegt und korrigiert; SDK-Frage per §5 des Provider-Protokolls entschieden (eigener HTTP-Client, kein Fremd-SDK für den Alpha-Endpunkt).
- [x] Review der alten „HARD RULE“-Texte: tatsächliche Enforcement-Stelle oder offene Policy markieren. Keine implizite Änderung von Pipeline-Defaults. Pre-Run bereits in `pi_scan_pre_rules_de.md` erledigt; Post-Run-Teil jetzt in [M0 HARD-RULE-Review](pi_jev_m0_hard_rule_review_de.md) — fand `docs/PI/attic/pi_run_chat_empfehlungs_chat_datenplan.md` (nie implementiert, reiner Prompt-Text) und den realen M42-Vorfall, der die bestehenden M6-Guards begründet; empfiehlt `min_resume_phase` als neues Feld für M6 (siehe dortige Checkliste).
- [x] Lokale Fixtures aus synthetischen Daten oder freigegebenen anonymisierten Scans anlegen; bestehende Run-Dateien nicht verändern. -> `web_backend_cpp/config/pi_decisions/fixtures/scan_metrics_synthetic.json`, rein synthetisch, Aggregatwerte gegenrechnet; plus die Provider-Fixtures aus dem vorigen Punkt.

**Abnahme:** Jedes verwendete Feld hat Quelle, Einheit, Fehlend-Verhalten und Testfixture; jede als hart deklarierte Bedingung besitzt eine geplante ausführbare Prüfung. Unbekannte Provider-Details blockieren Adapter-Freigabe, nicht State-/Policy-Arbeit. **M0 ist damit inhaltlich vollständig** (Katalog, Schemas, Provider-Vertrag, HARD-RULE-Review, Fixtures); es existiert noch kein Backend-/Frontend-Code. M1 (State-Builder) kann auf Basis der vorliegenden Schemas/Fixtures beginnen; M3 (Adapter) kann auf Basis des verifizierten Provider-Vertrags beginnen, sobald die offene SDK-Entscheidung (Provider-Protokoll §5) getroffen ist.

## 5. M1 — State-Builder und Gruppenstatistik

**Status:** umgesetzt und getestet (2026-09-23), noch nirgends in Routen/UI verdrahtet (das ist M4). **Abhängigkeit:** M0.

Umgesetzte API (`web_backend_cpp/include/services/pi/pi_decision_state.hpp`, `src/services/pi/pi_decision_state.cpp`): `build_pre_run_decision_state(PreRunDecisionInputs)` -> `PreRunDecisionResult{state, findings, state_hash, provider_projection}`. Rein funktional: kein I/O, keine Uhr, keine Modellaufrufe; keine `AppState`-Abhängigkeit. Zusätzlich exportiert: `canonical_json_dump`, `sha256_prefixed`, `axis_asymmetry`.

- [x] Gruppen nach kompatiblen Aufnahmebedingungen (Kamera, Filter, Belichtung, Gain) bilden; ein unbekannter (fehlender/leerer) Headerwert ist ein eigener Bucket und wird nie einem bekannten gleichgesetzt. Farbmodus/Bayer sind Session-Fakten aus dem Scan-Ergebnis (nicht pro Frame gemessen).
- [x] Messabdeckung pro Metrik/Gruppe: `valid_count`/`total_count` je Messwert plus `metric_coverage{missing, invalid}`; nicht lesbare Frames zählen als `frames_read_failed`, nie als Messwert 0. `fwhm`/`roundness` <= 0 (Scan-Sentinel -1) gelten als ungültig, wie in `cli_main.cpp`.
- [x] Vergleichbare Spreads deterministisch (`median`, `p10`, `p90`, `mad`, `relative_spread`) je Gruppe aus den Frame-Werten, nicht aus dem globalen Scan-Aggregat. Nullnenner -> `invalid`/`zero_denominator`; unter `policy.min_valid_for_spread` gültigen Frames -> `not_applicable`/`insufficient_sample`. **Der Default 5 ist ein Platzhalter, keine Freigabepolicy** (bleibt M5-Thema); er steht im State (`policy`) und damit im Hash.
- [x] Symmetrische Achsenabweichung `abs(ln(roundness))` pro Frame, danach aggregiert (gegenläufige Elongationen verdecken sich nicht: Test mit 0.5/2 -> Median der Rohrundheit 1.25, Median der Achsenabweichung ln 2); Roh-`roundness` bleibt unverändert im State.
- [x] Session-Schätzungen (`field_rotation_deg`, als `kind=estimate`) getrennt von Nutzerangaben (`user_stated`, nur mit `source=user`, sonst Finding `session_context_ignored`). Keine Montierung/Objektklasse abgeleitet.
- [x] State-/Dataset-/Config-/Lock-Hashes (kanonisches JSON: sortierte Keys, `3` == `3.0`, Frame-Reihenfolge und flüchtige Zeitstempel nicht semantisch, NaN/Infinity -> `invalid_argument` im Kanonisierer bzw. Finding `non_finite_input` im Builder) und Provider-Allowlist-Projektion (kein Kamera-/Zielname, keine Scan-ID/Pfade/Secrets, Filter und Nutzerfakten nur als kurze Klartext-Token, Capabilities nur Booleans; danach defensive Leak-Prüfung). Projizierte Config-Pfade sind bis M2 eine Konstante (`global_metrics.adaptive_weights`).
- [x] Bestehendes `pi.feature-vector.v1`/kNN unberührt: `pi_feature_vector.*` und `pi_param_model.*` nicht angefasst, `web_backend_cpp_pi_param_model` läuft unverändert grün.

Blockierende Befunde (Codes in `state.blocking_findings`): `color_mode_unresolved`, `bayer_pattern_missing` (OSC), `scan_errors_present`, `no_readable_frames`, `metrics_missing`, `base_config_invalid`. Nicht blockierend (`findings`): `mixed_acquisition_groups`, `coverage_partial`, `identity_strength_metadata`, `scan_id_unspecified`, `non_finite_input`, Scan-Warnungen, ignorierte/zurückgehaltene Eingaben.

Schema-Anpassungen gegenüber M0 (`pi.decision-state.v1.schema.json`): Gruppen erhielten `gain`, `frames_read_failed`, `metric_coverage`; `metrics` ist je Metrik eine `metricSummary`; `measurement` hat ein optionales `reason`; neuer Top-Level-Block `policy`; `session_facts` ist `{measured, user_stated}`.

Tests: `tests/test_pi_decision_state.cpp` (CMake-Target `web_backend_cpp_pi_decision_state`). Enthält einen kleinen Draft-07-Teilprüfer, der den Builder-Output gegen das committete Schema prüft, damit Code und Schema nicht auseinanderlaufen. Abgedeckt: vollständig (synthetisches Scan-Fixture), leer, einzelne Metrik fehlend, NaN/Infinity/falscher Typ, Nullnenner, gemischte Filter/Belichtungen inkl. unbekanntem Bucket, OSC/MONO/UNKNOWN/unbekannter String, Roundness 0.5/1/2, gegenläufige Elongationen, Hash-Stabilität und -Änderung (Sperren, Config, Metrik, Policy, Digest-Stärke), Projektion ohne Geheimnisse/Pfade.

**Abnahme:** Gleiche semantische Inputs ergeben denselben State-Hash (getestet: Key-/Frame-/Lock-Reihenfolge, 100 vs 100.0, Zeitstempel). Unzureichende Inputs erzeugen nur blockierende Befunde bzw. `missing`/`not_applicable`-Messwerte, keinen scheinbar gültigen Wert. Nicht Teil dieser Abnahme: Verdrahtung in Routen (M4), Kandidatenbildung (M2).

## 6. M2 — Pre-Rules, Kandidaten und atomare Validierung

**Status:** umgesetzt und getestet (2026-09-23); nicht in Routen verdrahtet (M4), der Produktions-`ConfigValidator` (`validate-config`-CLI) folgt mit M4. **Abhängigkeit:** M1.

Umgesetzt (alle rein funktional, ohne `AppState`, ohne Uhr, ohne I/O außer dem Outcome-Modul):

- `pi_decision_policy` (`load_decision_catalog`, `validate_decision_candidate`, `resolve_decision`, `stale_reasons`, Pfad-/Lock-/Config-Helfer),
- `pi_pre_rules` (`build_pre_run_candidates`),
- `pi_decision_outcome` (`record_jev_outcome_if_needed`, Outcome-Vertrag aus 3.6).

Entscheidungen der Umsetzung:

- **Ein Codepfad für "angeboten" und "akzeptiert":** `build_pre_run_candidates` ruft für jeden Kandidaten `validate_decision_candidate` auf; `resolve_decision` validiert die Modellwahl erneut, genau so. Ein angebotener Kandidat kann später nicht aus einem schon bekannten Grund scheitern (Test).
- **Atomar, ohne Kurzschluss:** Alle Probleme werden gesammelt (sortiert, eindeutig), der Kandidat wird als Ganzes verworfen, nichts wird gerettet (`updates` leer, `merged_config` null). Dadurch kann die Regelreihenfolge das Ergebnis nicht ändern (Test mit umgekehrtem Katalog).
- **Allowlist statt Vertrauen:** Ein Kandidat aus Modell/Client zählt nur mit `candidate_id` + Version; Pfad/Wert müssen dem Katalogeintrag **exakt** entsprechen (`path_not_allowlisted`, `value_not_allowlisted`, `incomplete_group`, `candidate_version_mismatch`). Der Katalog selbst wird beim Laden abgelehnt, wenn ein Kandidat einen geschützten Pfad trifft, wenn `keep_current`/`insufficient_evidence` fehlen oder die Schutzliste leer ist (fail closed).
- **Geschützte Pfade und Locks mit Präfixgrenzen:** `bge.method` ist geschützt, `bge.methodology` nicht; ein Elternpfad-Lock sperrt Kindpfade, ein Schreibzugriff auf einen Elternpfad, der ein gesperrtes Blatt überschreiben würde, ebenfalls.
- **Keine erfundenen Vorregel-Schwellen:** `DecisionPolicy.min_measurement_coverage`/`min_metric_agreement` sind `optional`; ohne eingefrorenen Wert ist der Kandidat unanwendbar (`policy_thresholds_not_frozen`). Produktiv ist daher nur `keep_current`/`insufficient_evidence` anwendbar. Die numerischen M5-**Release**-Grenzen sind davon getrennt: die vorhandenen vier Paare zeigen keinen Nutzen selbst bei hoher `metric_agreement`, daher wurde aus ihnen kein prädiktiver Vorregel-Cutoff abgeleitet. Experimentelle Kandidaten zusätzlich nur mit `allow_experimental`.
- **Evidenz aus demselben State:** `measurement_coverage` = `read_ok/measured`; `metric_agreement` = Median der drei paarweisen Spearman-Rangkorrelationen von `background`, `noise` und `fwhm` (je Gruppe im State unter `metric_agreement`, nur Frames mit allen drei gültigen Werten; ab M5 statt der früheren relativen Streuung `quality_spread`, die den Effekt nicht vorhersagt) **einer einzigen** lesbaren Gruppe (mehrere lesbare Gruppen -> `mixed_groups_no_single_evidence`, nie gepoolt). Sie zeigt, dass die adaptive Gewichtung wirkt, nicht dass die Wirkung gut ist; Kandidat `enable_adaptive_weights` ist deshalb auf Version 2 angehoben. Belegreferenzen (`evidence_refs`) zeigen auf die State-Felder; die Begründung ist ein Textschlüssel plus gemessene Zahlen (`rationale`), kein LLM-Text.
- **Modell-Wahrscheinlichkeit ist nie ein Gate:** Eine niedrige Wahrscheinlichkeit verhindert einen ansonsten gültigen Kandidaten nicht, eine hohe rettet keinen ungültigen (Test).
- **Statuswerte des Vorschlags:** `validated`, `no_change`, `abstain`, `unavailable`, `rejected` (+ `presented`, `applied_to_draft`, `stale` für spätere Stufen); `pi.config-proposal.v1` um `validated`/`presented` sowie optionales `applied_at`, `config_hash_before/after` erweitert. Bereits aktive adaptive Gewichtung erzeugt keinen Patch, sondern `already_active`.
- **Outcome-Marker im Backend-State, nicht im Run:** Der Idempotenz-Marker liegt im `PiJevStore` (`jev_documents` mit `part = 'run_marker'` in `pi_store_v2.sqlite`); das Modul schreibt nie in ein Run-Verzeichnis (Test: Run byte-identisch), berührt den `PiMemoryStore` nicht (Test: Sentinel-Dateien/Tabellen unverändert) und behandelt Lesefehler als wiederholbar. Default-Loader liest die `config.yaml` des Runs mit yaml-cpp (Typen bleiben erhalten, quotierte Skalare bleiben Strings).

- [x] Erste Kandidaten aus Abschnitt 3.2; bereits aktive adaptive Gewichtung ergibt keinen Änderungs-Patch.
- [x] Experimentelle Zulässigkeit und reguläre Freigabe getrennt; keine Confidence-Schwellen als Defaults.
- [x] Exakte Allowlist und geschützte Pfade werden vor der Config-Validierung geprüft; die Config-Validierung läuft nur, wenn nichts Strukturelles fehlschlug.
- [x] Vollständiger Kandidat wird auf die Ausgangsconfig angewandt und über einen injizierten `ConfigValidator` geprüft; ohne Validator fail closed (`config_validator_missing`). Produktions-Validator über die bestehende `validate-config`-CLI in M4 verdrahtet (`validate_config_via_cli`).
- [x] Locks, Evidenz-Referenzen, `old_value`, Versionen und Vorbedingungen (unbekannte Vorbedingung -> fail closed).
- [x] Legacy-Validator (`pi_recommendation_validator.cpp`) unverändert; der atomare Pfad ist ein eigenes Modul statt eines Modus im Legacy-Validator, damit dessen Teilpatch-Vertrag für PI unangetastet bleibt.
- [x] Begründung aus versionierten Textschlüsseln und echten Messwerten; i18n-Texte folgen mit M4.
- [x] `pi_decision_outcome` mit Tests (`paths_present`/`paths_partial`/`paths_absent`, Marker-Idempotenz, kein Schreibzugriff auf den Run, kein `PiMemoryStore`-Zugriff, retryable Fehler, ungültige Run-ID).

Tests: `test_pi_decision_policy.cpp`, `test_pi_pre_rules.cpp`, `test_pi_decision_outcome.cpp` (CMake-Targets `web_backend_cpp_pi_decision_policy`, `..._pi_pre_rules`, `..._pi_decision_outcome`); gemeinsame Helfer `tests/pi_decision_test_support.hpp` und `tests/pi_json_schema_check.hpp` (Draft-07-Teilprüfer, prüft Proposal und State gegen die committeten Schemas). Bestehende PI-Tests (`pi_param_model`, `pi_action_plan`, `pi_memory_store`, `pi_decision_state`) unverändert grün. `test_ai_routes.cpp` wurde nicht berührt (keine Routen geändert).

**Abnahme:** Kein Modellresultat kann einen neuen Pfad/Wert einschleusen (Tests: injizierter geschützter Pfad, neuer Pfad, geänderter Wert, Teilgruppe, unbekannte ID). `keep_current` und Enthaltung sind auch bei blockiertem State darstellbar. Die aktuelle Config bleibt bei jeder Ablehnung unverändert (Test: Eingabe-Config nach Validierung unverändert, `merged_config` nur bei Erfolg).

## 7. M3 — Jev-Adapter, Fehlerbehandlung und Betriebsmodus

**Status:** Adapter, Sidecar-Route und Fehlermatrix umgesetzt und getestet; der reale Provider-Smoke wurde am 2026-10-23 über den laufenden Sidecar wiederholt. **Abhängigkeit:** M0-Vertrag, für Integration M2.

Umgesetzt: `agent_service/src/services/decisionsService.ts` (eigener, injizierbarer HTTP-Client, keine Abhängigkeit von `@earendil-works/pi-ai`, siehe Provider-Protokoll §5), Route `POST /decisions` und `GET /decisions/status` in `server.ts`, Test `agent_service/tests/decisionsService.test.ts` (44 Fälle, `npm test`).

- [x] `decisionsService.ts` mit injizierbarem Transport, Sleep, Key-Resolver und Logger; Endpoint/Modell aus `PI_DECISIONS_*` (Default `https://openrouter.ai/api/alpha/decisions`, `typesafe/jev-1.13`). Nicht-https-Endpoints nur für Loopback (Tests).
- [x] `PI_DECISIONS_MODE=off|shadow|suggest`, Default `off`: `off` und fehlender Key senden **null** Requests (getestet). `shadow`/`suggest` unterscheiden sich im Sidecar nicht; dass `shadow` keine anwendbaren UI-Patches erzeugt, setzt der Backend-Service in M4 durch. Key nur aus `JEV_OPENROUTER_API_KEY` (Env); ein in der Jev-Karte gespeicherter Key braucht einen Speicherpfad und ist M4.
- [x] `allow_experimental_suggestions` (`PI_DECISIONS_ALLOW_EXPERIMENTAL`, Default false) wird gelesen und über `/decisions/status` gemeldet; die Wirkung (nur in `suggest`, Kandidaten sichtbar experimentell) erzwingt der Backend-Service (M4), nicht der Sidecar.
- [x] Gepinnte Modellkennung erzwungen: Aliase (`*-latest`, `*-preview`) und unversionierte Kennungen lassen den Service gar nicht erst starten. Die vom Provider gemeldete Kennung muss zum gepinnten Modell gehören (`typesafe/jev-1.13` oder `typesafe/jev-1.13-<Datum>`), sonst `model_version_mismatch`; sie wird als `model_reported` protokolliert.
- [x] Strikte Antwortprüfung gegen `openrouter.decisions.response.v1`: unbekannte Kandidaten-ID, Wahrscheinlichkeit nicht endlich oder außerhalb [0,1], falscher Antworttyp, zusätzliches Feld, fehlende `usage`/`id`, ungültiges JSON, Nicht-Objekt, übergroße Antwort führen zu `invalid_response` — ganz oder gar nicht, nie repariert oder geklemmt. Die Provider-`confidence` wird nur als `provider_confidence` weitergereicht (nie Gate).
- [x] Anfrage lokal geprüft, bevor irgendetwas das Netz erreicht: bekannte `question_set_version`, gültige/duplikatfreie IDs inkl. beider Baselines, Größenlimit, und ein Leak-Scan des State (Pfade, URLs, `sk-or-`, `api_key`) — Verstoß ist ein `DecisionsRequestError` (HTTP 400), kein Providerergebnis.
- [x] Gesamtdeadline (Default 30 s) für den ganzen Aufruf inkl. Retry; Antwortgrößenlimit (Default 256 KiB); höchstens ein Retry bei 429/5xx/Netzfehler; keiner bei 401/403/400/422; `Retry-After` wird nur befolgt, wenn es in das Restbudget passt.
- [x] Abbruch über den Verbindungsabbruch des Aufrufers, Deduplizierung gleicher gleichzeitiger Entscheidungen (ein Provideraufruf, jeder Aufrufer behält seine `request_id`, kein Ergebnis-Cache), begrenzte Parallelität mit begrenzter Warteschlange (`busy` statt Blockieren).
- [x] Stabile Anwendungscodes (Liste in `pi.decisions.response.v1`); der Traffic-Log erhält pro Aufruf nur eine Zeile (`request_id`, `state_hash`, Anzahl Kandidaten, Status, Code, Dauer, Kosten) — nie State, Body oder Key. Zusätzlich fängt `redactTrafficLogText` jetzt `JEV_*_API_KEY=` und rohe `sk-or-…`-Token ab (Lücke: das `\b` der bisherigen Anbieterliste griff bei `JEV_OPENROUTER_API_KEY` nicht).
- [x] `pi_decision_service` (Orchestrierung, Persistenz, Verwerfen verspäteter Antworten) — Backend-Teil von M4, der Sidecar-Route, `ConfigValidator` und Speicherung verbindet.

Tests (`npm test`, `node --test` über `tsx`, Fake-Transport): Modus/Key ohne Request, Wire-Body gegen das echte Request-Fixture, lokale Request-Ablehnung (12 Fälle), Antwortprüfung mit den erfassten Fixtures plus 15 feindlichen Varianten, alle HTTP-Fehler (400/401/403/422/429/5xx/404), Retry-Logik mit Sleep-Aufzeichnung, Retry-After über Budget, Timeout, Abbruch, Deduplizierung, Parallelitäts-/Queue-Grenze, Geheimnisfreiheit, Schemakonformität jedes möglichen Ausgangs. Mutationsprobe: das Entfernen der Wahrscheinlichkeitsgrenze, der Modellprüfung bzw. der Retry-Budgetprüfung lässt jeweils Tests fehlschlagen.

**Live-Smoke 2026-10-23:** `/decisions/status` meldete `suggest`, `typesafe/jev-1.13` und einen verfügbaren OpenRouter-Zugang. Ein erster synthetischer `decision-questions.v2`-Aufruf endete nach zwei Transportfehlern mit `network_error`; der anschließende `/decisions/test` und dieselbe v2-Frage als neuer Request waren erfolgreich. Der Provider meldete `typesafe/jev-1.13-20260917`, die Antwort bestand die Sidecar-Prüfung. Die Auswahl `set_clip_sigmas` aus synthetischen Fakten ist nur ein Protokolltest, keine fachliche Freigabe. Unverifiziert bleiben die echten 401/429/5xx- und `noul`-Fehlerformen (Provider-Protokoll §6); `*_assumed.json` sind weiter Annahmen.

**Abnahme:** `off` erzeugt null Requests (getestet); ein Providerausfall verändert keine Config (der Sidecar kennt keine Config). Mock-Vertrag und erfolgreicher realer Provider-Smoke sind getrennt ausgewiesen; ein vollständiger Fehlerklassen-Live-Test ist offen.

## 8. M4 — Vollständiger Pre-Run-Workflow

**Status:** Backend, Sidecar-Einstellungen und Frontend umgesetzt (2026-09-23); Backend-Service und Sidecar getestet; Routen und UI live geprüft (manuell) (Live-Prüfung am 2026-09-23 in isolierter Instanz, siehe unten). Erste Auswertung an M31/M42: [Evaluation](pi_jev_m4_evaluation_m31_m42_de.md) — **keine verwertbare Empfehlung mit solider Basis**. **Abhängigkeit:** M1–M3.

Umgesetzt:

- `pi_decision_service` (`DecisionService`): State (M1) -> Kandidaten (M2) -> optionaler Sidecar-Aufruf -> `resolve_decision` -> Persistenz über `PiJevStore` in `pi_store_v2.sqlite` (`jev_documents` für `status`, `state`, `source`, `candidates`, `request`, `response`, `proposal` sowie `jev_events`). Kein Provider-Aufruf, wenn nur Baselines anwendbar sind (nichts zu entscheiden; nichts wird dem Modell zugeschrieben); aus, kein Key und nicht erreichbarer Sidecar werden zu ehrlichen `unavailable`-Vorschlägen. Shadow speichert den vollständigen Vorschlag, zeigt aber nie einen anwendbaren Patch und verweigert Apply (403). Schwellen lassen sich nur über eine lokale `policy_override.json` unter `pi_decisions/` einfrieren (fließt versioniert in `policy_version`).
- Apply (`DecisionService::apply` / `apply_many`): leitet den State aus dem mitgesendeten Entwurf neu ab, prüft ihn gegen den gespeicherten Vorschlag und validiert erneut inklusive `old_value`. Die Wiederholung verlangt den exakten gepatchten Config-Hash sowie unveränderte übrige State-Felder (Scan, Dataset, Locks). Apply schreibt nur in den `PiJevStore`, keine Config-Datei, und startet keinen Run. Fehlercodes: 404, 409 `NOT_READY`/`NOT_APPLICABLE`/`PROPOSAL_STALE`/`DRAFT_CHANGED`, 403 `SHADOW_MODE`, 422 `VALIDATION_FAILED`.
- Routen (`pi_decision_routes`): `POST /api/scan/decisions` (202, asynchron), `GET /api/scan/decisions/<id>`, `POST /api/scan/decisions/<id>/apply` und `POST /api/scan/decisions/apply-batch` (liefern den Entwurf als YAML), `GET /api/pi/decisions/status`, `POST /api/pi/decisions/settings`, `POST /api/pi/decisions/test`, `GET /api/pi/decisions/log`. Scan und Scan-Metriken werden serverseitig rekonstruiert (Browser liefert nur Entwurf und Sperren). Der Produktions-`ConfigValidator` ist die bestehende `validate-config`-CLI. Apply ist eine eigene Route statt eines Zweigs in `/api/scan/analysis/apply`; dadurch bleibt der PI-Apply unberührt.
- Sidecar: `POST /decisions/settings` und `decisionsSettings.ts` (Modus, Experimental-Flag, schreibgeschützter API-Key in `jev_decisions_settings.json`, Modus 0600, getrennt von PIs Provider-Speicher; der Key wird nie zurückgegeben, geloggt oder im Status gezeigt). Ein gespeicherter Key hat Vorrang vor der Umgebung.
- Frontend: eigene Karte „Jev (Decisions API)“ unter Tools -> AI & API (`jev-empfehlung.js`, getrennt von der PI-Karte), dritter Parameter-Sub-Tab „Jev-Empfehlungen“ (bestehendes `switchView`-Muster), Ergebnisdarstellung mit Vergleich Aktuell/Vorgeschlagen, gemessenen Belegen, Ausschlussgründen, Experimentell-Kennzeichnung und „In Entwurf übernehmen“ (ändert nur den Entwurf); Wiederherstellung über die gemerkte Vorschlags-ID nach Reload; DE/EN-Texte (56 Schlüssel je Sprache) und `API_ENDPOINTS.decisions`.

- [x] Asynchrone Beratungsroute und Statusabruf; vorhandene Scan-Ergebnisse werden wiederverwendet.
- [x] Zustände: anfordern, läuft, Vorschlag, keine Änderung, Enthaltung, nicht verfügbar, verworfen, veraltet, übernommen.
- [x] Tabelle alt/neu mit Belegen und experimentellem Status; keine Formulierung „verbessert“.
- [x] Ganze Kandidatengruppe (keine Einzel-Checkboxen); Übernahme nur in den Entwurf; tatsächliche Jev-Revision erst beim getrennten Speichern exakt passender YAML erzeugt.
- [x] Persistierter Status nach Reload/Neustart (Backend), Wiederherstellung im UI über die gemerkte ID.
- [x] DE/EN-Texte, bestehende Styles wiederverwendet (`tc-frame-table`, `tc-badge-*`, `tc-tab`).
- [x] Bestehende PI-Beratung bleibt unverändert und getrennt.
- [x] **Live geprüft (2026-09-23)** in isolierter Instanz (Sidecar :3011 bzw. Fake-Sidecar :3012, Backend mit temporärem PI-Speicher, echte `validate-config`-CLI, echte M31-Daten, headless Chromium per DevTools-Protokoll): Einstellungen (0600-Datei, ungültiger Modus/Key mit 400, Status ohne Key), alle Fehlercodes der Routen, Beratung mit echtem Jev (`keep_current`, gleiche Wahrscheinlichkeiten wie in der Offline-Auswertung), Shadow (kein anwendbarer Patch), Suggest-Pfad mit Fake-Sidecar: `validated` -> Apply -> 409 bei editiertem Entwurf -> 200 -> idempotent -> `DRAFT_CHANGED`, UI-Ablauf inkl. Übernahme in den Entwurf (`dirty`, Wert `true`) und Wiederherstellung nach Reload; Desktop 1440 px und Mobil 390 px ohne horizontales Überlaufen.
- Beim Live-Test gefunden und behoben: (1) die Beratungsroute fand zwischengespeicherte Scan-Metriken nicht (nur Job-Store, nicht der Disk-Cache) -> `NO_SCAN_METRICS` trotz vorhandener Metriken; die Cache-Suche liegt jetzt in `services/scan_metrics_cache` und wird von `scan_routes.cpp` und der Jev-Route gemeinsam genutzt; (2) Text in den Jev-Ansichten brach mitten im Wort um (globales `word-break: break-all` der `.tc-card`) und die Key-Zeile war auf Mobil zu schmal -> `.tc-jev`/`.tc-jev-row` in `pages.css`.
- [x] Automatisiert geprüft: die Pre-Run- und Post-Run-HTTP-Routen (`/api/scan/decisions`, `/api/scan/decisions/<id>`, `/api/scan/decisions/<id>/apply`, `/api/scan/decisions/apply-batch`, `/api/pi/decisions/status|settings|test|log`, `/api/pi/post-run/advice|dismissal`) sind über `BackendHarness` in `tests/test_pi_routes.cpp` (`web_backend_cpp_pi_routes`) getestet, und die Jev-UI-Ansichten (`jev-empfehlung.js`, `post-run-advice.js`) werden in `web_frontend_v3/tests/jev_ui.test.mjs` automatisiert geprüft.
- [x] Sperren (`locked_paths`): im Jev-Tab können Config-Pfade zeilenweise eingegeben werden; dieselbe normalisierte Sperrliste wird an Beratung und Apply gesendet und bei Änderungen als veralteter State abgewiesen.
- [x] FITS-Metadatenmanifest bei Anfrage und Apply aus den gemessenen Dateinamen neu gelesen; bei abweichender Dateimenge `SCAN_INPUT_CHANGED`. Ein Inhaltsdigest wird dabei nicht berechnet.
- [x] Gespeicherte Jev-Revision mit Run-Provenienz verbunden: direkte Runs und Queue-Items mit vollständiger identischer FITS-Auswahl prüfen eine explizite Vorschlags-ID, Eingabeordner, Manifest und effektive Patch-Werte vor dem Start. Der Outcome-Recorder schreibt nur für diese ID unter `pi_decisions/`; sichere verschachtelte Queue-Run-IDs erhalten eigene Marker, vorhandene Runs werden nicht nachträglich geändert. Der positive Queue-Pfad ist mit einem Fake-Runner-Fixture getestet, nicht mit einem wissenschaftlichen Bildlauf.
- Hinweis zum Betrieb: Das UI nimmt den Port 8080 an (`api.setBase`, sobald der Port abweicht); ein Backend auf anderem Port ruft das UI nicht an.

Tests: `test_pi_decision_service.cpp` (Modus aus, nur Baselines, Sidecar aus/kein Key/ungültige und eingeschleuste Antworten, Shadow, vollständiger Suggest-Pfad mit Staleness, Apply, Idempotenz, Neustart, Validator-Veto, nur `pi_decisions/` beschrieben, keine Pfade/Geheimnisse in der Provider-Anfrage) und drei neue Sidecar-Tests für die Einstellungen (`npm test`, jetzt 47).

**Abnahme (funktional):** Eine synthetische geeignete Eingabe führt über Service und Apply bis in den Entwurf (getestet); ein ungeeigneter Fall bleibt unverändert mit Grund (getestet). Das ist keine Qualitätsabnahme: die Auswertung an M31/M42 zeigt, dass die damalige Evidenz (`quality_spread`, ab M5 durch `metric_agreement` ersetzt) den Effekt der adaptiven Gewichtung nicht vorhersagt und Jev in 20 von 20 Aufrufen `keep_current` wählt — Evidenz und Nutzennachweis sind M5.

## 8.1 M5.1 — Katalog v2: Wertegitter, Objektklasse, Schutzliste (Entscheidungen 2026-09-24)

**Status:** einschließlich Mehrfachfragen umgesetzt (2026-09-26). **Abhängigkeit:** M4, Nutzerentscheidungen in [pi_jev_decisions_plan_de.md](pi_jev_decisions_plan_de.md) 1.1.
Ziel: die Infrastruktur, damit weitere Kandidaten einzeln aufgenommen werden können; `set_pixfrac` und `set_clip_sigmas` bleiben experimentell.

- [x] Katalog: Kandidaten-Vorlage mit `value_grid` (`levels` oder `min`/`max`/`step`, `unit` und `basis` Pflicht, höchstens 32 Stufen,
  `integer` optional). Beim Laden wird je Stufe ein normaler Kandidat `<id>__<label>` erzeugt (Stufen auf 9 signifikante Stellen
  gerundet, Vorlage nicht wählbar, Kennung nur `[a-z0-9_]`, weil der Sidecar genau dieses Alphabet annimmt); Gitter auf
  geschütztem Pfad, ungültige Gitter und ein Gitterpfad zusätzlich in `updates` werden abgelehnt. Ein Wert neben dem Gitter
  ergibt `value_not_allowlisted` (Stufen-ID mit falschem Wert) oder `unknown_candidate` (Stufe existiert nicht); die Stufe,
  die dem aktuellen Wert entspricht, ist ein No-op (`already_active`). Tests: `test_pi_decision_policy` (mit Mutationsprüfung).
- [x] Mehrere unabhängige Fragen je Beratung (eine Provider-Anfrage je Kandidatengruppe); jede Antwort wird einzeln aufgelöst, keine automatische Kombination mehrerer Gruppen. Details zu Apply-Batch und Speicherung stehen in Abschnitt 9.1.
- [x] State: geprüfte Nutzerangabe `session_context.object_class` (`compact`/`diffuse`/`star_field`, Herkunft `user`; alles andere
  ergibt Finding `object_class_invalid`); Teil des State-Hashs und der Provider-Projektion. Evidenz `object_class` mit optionaler
  Kandidatenliste `object_classes`; ohne Angabe `evidence_unavailable:object_class`, falsche Klasse
  `evidence_below_threshold:object_class`. UI-Auswahl in der Jev-Ansicht (DE/EN), wird bei Anfrage und Übernahme mitgesendet.
- [x] Schutzliste überarbeitet (Schema `pi.protected-paths.v2`, Stufen `hard`/`user_domain`, `released_for_candidates` mit
  Bedingung je Pfad; Lader lehnt fehlende Stufe, altes Schema und einen zugleich geschützten und freigegebenen Pfad ab).
  Tests für beide Richtungen: `test_pi_decision_policy`.
- [x] Aufbewahrungsregel für Nachweisläufe: `tile_compile_cpp/scripts/prune_evaluation_run.py` (Trockenlauf als Standard;
  entfernt nur `cache/` und `outputs/calibrated/` eines erfolgreich beendeten Runs; lehnt fremde Ordner, unfertige oder
  fehlgeschlagene Runs und symbolische Links ab).

**Abnahme:** bestehende Tests grün; neue Tests für Gitter (auf/neben/außerhalb, Rundung, Typ), mehrere Fragen je Beratung,
Objektklasse (gesetzt/fehlt), Schutzliste (erreichbar mit/ohne Katalogeintrag).

### 8.2 Erste Kandidatengruppe A1 und Anfrageinhalt (2026-09-24)

- [x] Kandidat `set_sensor_profile_dwarf_ii` (tabellengetrieben): Kamera-Header nach fester Normalisierung (Großbuchstaben, nur Buchstaben und
  Ziffern) gegen `camera_aliases` des Katalogeintrags; kein Teilstring-Abgleich; beide real beobachteten Schreibweisen `DWARFII` und `DWARF II`.
  Mehrdeutige Alias-Tabellen werden beim Laden abgelehnt. Experimentell, `requires_review`; auf allen echten DWARF-II-Configs No-op
  (`already_active`), weil dort das Profil schon gesetzt ist.
- [x] Beschreibung und geprüfte Fakten je Änderungskandidat kommen aus dem Backend (`provider_description` im Katalog, 1..240 Zeichen
  druckbares ASCII ohne Pfad/URL/Schlüssel; Fakten = aufgelöste Evidenz als einfache Skalare, nie Kamera- oder Pfadnamen) und werden in
  `candidate_descriptions`/`candidate_facts` der Anfrage an den Sidecar übergeben; dieser schreibt die Fakten in `state.candidate_facts`.
  Fragen-Set `decision-questions.v2`; ein neuer Katalogeintrag braucht keine Sidecar-Änderung mehr. Befund: ohne Beschreibung und Fakt
  gab Jev dem Kandidaten P=0,01 (Kamera unsichtbar, Text `null`), mit beidem 5 von 5 Mal P=0,94 (M31, Entwurf mit `rec709`).
- [x] Jev-Protokoll: `agent_service/src/services/decisionsLog.ts` schreibt je Anfrage die tatsächlich gesendete Wire-Anfrage, die rohe
  Provider-Antwort und das normalisierte Ergebnis als eine JSON-Zeile in `runs/.pi_memory/jev_decisions.log` (Pfad überschreibbar mit
  `JEV_DECISIONS_LOG_PATH`, abschaltbar mit `JEV_LOG=off`). Sidecar und Auswertungsskript schreiben in dieselbe Datei (Feld `source`).
  Nie enthalten: API-Key und Header; zusätzlich Schwärzung wie im Traffic-Log.

## 9. M5 — Evaluation und Freigabe pro Kandidat

**Status:** Replay/Datentrennung implementiert, reguläre Kandidatenfreigabe
weiter gesperrt. Details und reproduzierbarer Ist-Befund:
`pi_jev_m5_evaluation_de.md`. **Abhängigkeit:** M4; Bildqualitätsfreigabe
benötigt unabhängige reale Vergleichsevidenz.

Arbeit:

- [x] Neues Replay-Werkzeug `web_backend_cpp/scripts/evaluate_pi_decisions.py` und maschinenlesbaren Evaluationsbericht mit State-/Policy-/Modelldigests erstellen; Vorschlagsauswertung ohne Runner-Start ermöglichen. Das Werkzeug liest `pi_decisions/` und (falls vorhanden) den `PiMemoryStore` **nur lesend**; es schreibt in keinen von beiden.
- [x] Retrospektives Datensatzregister mit Session-, Geräte-, Filter- und Qualitätsgruppen aufbauen; unbekannte Strata bleiben `unknown`. Kalibrierung und Test auf Sessionebene trennen; gleiche Frame-Hashes nicht in beide Mengen aufnehmen. Dieser Split ist kein prospektiver Holdout.
- [x] Vier Baselines protokollieren: aktuelle Config (`current_config`), Regeln allein (`rules_only`), bestehende PI-Beratung (`existing_pi_advice`), Regeln plus Jev (`rules_plus_jev`). kNN (`knn_optional`) separat ausgewiesen (`compute_baselines` in `evaluate_pi_decisions.py`, getestet in `test_evaluate_pi_decisions.py`).
- [x] Nutzerannahme, angewendete Config und Qualitätslabel im Replay getrennt ausweisen; fehlende Qualitätslabel bleiben `null`. Abgebrochene/fehlgeschlagene Runs nicht als negative Bildqualität ohne Ursache etikettieren.
- [x] Für Qualitätsnachweise gepaarte Ergebnisse derselben Inputs und vergleichbarer Ausgabezustände verwenden (`matched_pair_metrics.py` sowie `release_policy_v1.json`/`release_policy_v2.json`- und Session-Bootstrap-Auswertung in `evaluate_pi_decisions.py`); die vorhandenen retrospektiven Paare ohne prospektiven Holdout oder ohne gematchte Sternmetriken bleiben fail-closed gesperrt. Zusätzliche Runs ausschließlich nach ausdrücklichem Auftrag.
- [x] Messkanäle vor künftiger Evaluation versioniert festhalten: Sternform an gematchten Positionen, Rauschen auf gültigen vergleichbaren Flächen, Signalerhaltung, Abdeckung und bestehende Gate-Entscheidungen. Numerische Grenzen sind in `release_policy_v1.json` für neue unabhängige Tests fixiert.
- [x] Numerische Nichtunterlegenheits-/Verbesserungsgrenzen, Stichprobenanforderungen und Auswahl-/Enthaltungsschwellen pro Kandidat in einer versionierten Freigabepolicy für künftige unabhängige Tests festlegen. Retrospektive Runs qualifizieren nicht; die operative Qualitätsprüfung und damit reguläre Freigabe bleiben offen.
- [x] Rate ungültiger Vorschläge, Enthaltungsrate, Kandidaten-Coverage und Wilson-Intervalle getrennt berichten; Kalibrierung/Qualitätsdeltas explizit `null` mit Grund. Agreement ist nur Diagnose.

**Abnahme:** Null verbotene/ungültige anwendbare Patches in der festgelegten Testsuite; keine Verletzung bestehender Qualitätsgates. Reguläre Freigabe nur bei erfüllter vorab definierter Qualitäts- und Coverage-Policy auf getrennten Testdaten. Fehlender Mehrwert hält Kandidaten im Shadow-/explizit experimentellen Modus.

Ein erster Kandidat kann häufig `keep_current` liefern. Das rechtfertigt keine Absenkung der Freigabegrenzen; zusätzliche sinnvolle Kandidaten werden nach dem Erweiterungsverfahren des Regelkatalogs einzeln eingeführt.

### 9.1 M5, Fortsetzung (2026-09-26)

- [x] Messwerkzeug für gematchte Sterne (`matched_pair_metrics.py`) und Screening-Werkzeuge (`web_backend_cpp/scripts/jev_screening/`, mit README und 20 Tests).
- [x] `enable_adaptive_weights` im Katalog verworfen (`applicability: rejected`); Policy und Lader unterstützen den Status; Begründung in `pi_jev_m5_evaluation_de.md`.
- [x] `release_policy_v2.json` vorab festgelegt (Paarungsregeln, Futility, Endpunkte für `set_pixfrac` und `set_clip_sigmas`).
- [x] Bestätigung von `set_pixfrac` und `set_clip_sigmas` auf M104, M31, M42, IC5070 und M66: Endpunkte und Sicherheitsgrenzen der Policy v2 gelten ([Bestätigung](../pi_jev_bestaetigung_pixfrac_clip_20260926_de.md)). Aufnahme als Katalogkandidaten (`experimental_only`, `requires_review`): `set_pixfrac` (Raster mit dem einzigen getesteten Level 1,0; nur ab Kontrollstufe 0,8) und `set_clip_sigmas` (atomares Paar 5/5; nur ab 4/4). Neue Vorbedingung `config_equals:<pfad>=<json>` (fail-closed, getestet). Konsequenz: Configs mit Clipping 2/4 (M42/IC5070/M66-Produktionsprofil) bekommen `set_clip_sigmas` nicht angeboten, weil dieser Kontrast nicht vorab registriert war. Die 2/4-Stufe kostete auf IC4605 und M104 etwa 48 % mehr Rauschen; das ist eine Frage des Pipeline-Defaults, nicht der Jev-Empfehlung.
- [x] Mehrfachfragen je Anfrage (2026-09-26, ersetzt die frühere Entscheidung "bewusst nicht gebaut"): Der Provider-Vertrag bleibt eine `choice` je Frage; die Anfrage stellt jetzt EINE Frage je Kandidatengruppe mit anwendbarer Änderung (`groups_for`, `run(..., group)`), jede als eigenes Proposal mit eigener Provider-Anfrage im Jev-Protokoll. Die Jev-Seite zeigt Empfehlungen als auswählbare Karten und wendet "Ausgewählte" oder "Alle" gemeinsam auf den Entwurf an (`POST /api/scan/decisions/apply-batch`, `apply_many`): alles oder nichts, jedes Proposal wird gegen den unveränderten Entwurf auf Veraltung geprüft, keine zwei Proposals dürfen denselben Pfad ändern, jedes wird gegen den laufenden Merge neu validiert. Beim Speichern wird die gespeicherte Config-Revision auf alle Mitglieder des Batches verknüpft; Runstart und Outcome prüfen und protokollieren jedes Batchmitglied. Gruppen werden nacheinander befragt (eine Anfrage je Gruppe, Kosten und Protokolleinträge wachsen mit der Gruppenzahl).

## 10. M6 — Post-Run-Beratung und PI-Übergabe

**Status:** M6-Implementierung abgeschlossen: deterministischer Kern, PI-Thread-Übergabe, optionale Post-Run-Modellberatung und beschreibende BGE-, HMS- sowie gepaarte Sternform-Diagnostik sind verdrahtet und getestet. Ein allgemeines Endbild-Qualitätsurteil wird fail-closed als `not_measured` ausgewiesen. `suggest_downstream` ist implementiert, wird aber erst erreichbar, wenn M5 mindestens einen Downstream-Kandidaten anhand einer vorab eingefrorenen Policy freigibt; derzeit gibt es keinen solchen Kandidaten. Das sind evidenzgebundene Freigabegrenzen, keine fehlenden M6-Codepfade. **Auslösung:** Beratung nur auf Nutzerwunsch; die Messung wird am Ende des normalen erfolgreichen Downstream-Pfads ohne Modellaufruf erzeugt. **Abhängigkeit:** M4; für jede neue Empfehlung M5.

Zunächst die tatsächlichen Producer/Consumer von Qualitätsartefakten inventarisieren. Ein Reader für `pi_run_quality.json` beweist weder vollständige Erzeugung noch Verfügbarkeit der benötigten Zwischenstandsmetriken. Vorhandenen Completion-Analyse-Pfad nutzen; keine parallele konkurrierende Ergebniswahrheit.

- [x] `pi.post-run-decision-state.v1` definieren: Run-/Config-/Artefaktidentität, ausgeführte Phasen, Raw/Uniform/Multiband/selected, Gate-Ergebnisse und gültige Zwischenstände.
- [x] Fehlende Messungen explizit abbilden; keine Modellcalls im Runner. Die vorhandenen HMS-Kurven-Clippingwerte werden aus dem Phasenereignis gelesen; belastbare Endbildqualitätsmetriken bleiben offen.
- [x] Deterministischen `pi_post_run_advisor` mit den vier Ergebnisformen `no_change`, `diagnose`, `suggest_downstream`, `suggest_reconstruction` implementieren; `suggest_downstream` ist mit dem aktuellen Katalog nicht erreichbar.
- [x] Erster diagnostischer Fall: den vom AutoBGE-Producer gespeicherten `coarse_background_plane_slope`-Messwert vor/nach BGE pro angewendetem RGB-Kanal aus `artifacts/bge.json` übernehmen. `bge_method` muss `autobge` sein; beide Werte müssen endlich sein; die Guard-Messung muss angefordert, erfolgreich und nicht verworfen sein. Der Befund benennt Stufen, Maske, Quelle, Delta und Einheit; er ist rein beschreibend, setzt keinen neuen Grenzwert und erzeugt keine Empfehlung.
- [x] Zweiter diagnostischer Fall: `black_clip_percent` und `white_clip_percent` aus dem letzten erfolgreichen `HYPERMETRIC_STRETCH`-Phasenereignis übernehmen. Werte müssen endlich und in `[0,100]` liegen; die Stufe ist ausdrücklich `hypermetric_stretch.curve_output` (vor nachgelagerter Farb-/Kontrastkorrektur). Nur Informationsbefund, kein Grenzwert und kein Qualitätsurteil; die tatsächliche Endbildqualität bleibt `not_measured`.
- [x] Gepaarte Sternform-Diagnostik als normales Run-Artefakt `artifacts/pi_post_run_star_shape.json` erzeugen: Kontrollsterne nur auf der ausgewählten Rekonstruktion detektieren, exakt dieselben Pixelkoordinaten, gemeinsame Canvas-Maske sowie denselben 21×21-Ausschnitt, Annulus-Hintergrund und Moment-Aperturschätzer (Radius 6 px) für Rekonstruktion und finales HMS-G verwenden. Der Schätzer entspricht der bestehenden M5-Paarmetrik. Mindestens 20 gültige Paare sind nur die Anwendbarkeitsgrenze. Median, P90 und deterministisches Stern-Bootstrap-95%-KI sind rein deskriptiv; keine Qualitätsgrenze und kein Auswahl-Gate. Bei fehlender HMS-Ausgabe, Raster-/Maskenproblemen oder zu wenigen Paaren fail-closed `not_applicable`.
- [x] Pipelineparameter und sichtbare PI-Bildoperationen getrennt halten. `predict_param_nn()` akzeptiert ausschließlich `scan`/`live_edit`, sichere Zielpfade sowie übereinstimmende Domänen in Query-Features, Modellmetadaten und allen Referenzpunkten; inkonsistente oder gemischte Daten scheitern geschlossen. Regressionstests decken Domain-Mismatch, Metadaten-Mismatch, gemischte Referenzen und Traversal ab.
- [x] `min_resume_phase` serverseitig aus der Pfad-Phase-Zuordnung berechnen; keinen Modell-Phasennamen übernehmen. Die tatsächliche Resume-Machbarkeit bleibt einer separaten Dry-Run-Prüfung vorbehalten.
- [x] Ablehnungshistorie in der Anfrage berücksichtigen; ein verworfener Kandidat wird nicht erneut angeboten. Dauerhafte Verknüpfung mit früherer Patch-ID erfolgt über die im Runstart gespeicherte Jev-Proposal-ID.
- [x] Read-only-Befund im Run-Monitor auf Anforderung anzeigen; Vorschläge können explizit als Action-Card geprüft und in den Entwurf übernommen werden. Start bleibt separate Aktion.
- [x] Strukturierte Post-Run-Ergebnisse idempotent im gemeinsamen PI-Assistant-Thread speichern und im Dock anzeigen (`PiAssistantEventStore`, `/api/pi/assistant/thread`). PI bleibt für Nutzerentscheidung und weitere Chat-Aktionen zuständig.

Tests: fehlendes `canvas_mask.fits`, fehlende Vorgängercaches, falsche Provenienz, nur finale gestreckte Metrik, ungültige Sternpopulation, abgelehnter Multiband-Kandidat, unbekannte PCC-Ursache, falsche Resume-Phase, keine Änderung und wiederholter Vorschlag. Bestehende Run-Artefakte bleiben bei Beratung unverändert.

**Abnahme:** Ohne benötigte Evidenz keine scheinpräzise Reparatur. Kein Jev-Score überschreibt Gates. Resume-Machbarkeit ist vor einer Übernahme separat zu prüfen; kein automatischer Runstart.

### 10.1 M6 Umsetzungsstand (2026-09-26)

Inventar: `pi_run_quality.json` wird vom Runner nur im Legacy-Pfad (`runner_pipeline.cpp`) erwähnt und von `pi_outcome_recorder.cpp` gelesen; der Forward-Drizzle-Lauf erzeugt es nicht. Verlässliche Producer im aktuellen Pfad sind `artifacts/run_provenance.json`, `artifacts/forward_drizzle.json` (gewählter Kandidat, Auswahlgrund, Validierungsmetriken je Raw/Uniform/Multiband, `commit_complete`) und `logs/run_events.jsonl`. Darauf beruht der State; nichts wird neu gemessen.

- [x] `pi.post-run-decision-state.v1` (`pi_post_run.cpp`, `build_post_run_state`): Run-Identität, abgeschlossene Phasen, Terminalereignis, Kandidatenmetriken (nicht anwendbare Metriken ohne Wert, nie 0), Artefakt-/Cache-Präsenz, `missing`, `not_measured`, Hash. Tolerant gegenüber abgeschnittener Logzeile; das letzte `run_end` gilt.
- [x] `advise_post_run`: deterministische Backend-Regeln bleiben autoritativ; optionaler Sidecar-Aufruf wählt nur aus `keep_current`, `insufficient_evidence` oder den bereits backendvalidierten Vorschlägen. Keine Modellfreitextausgabe, keine zusätzliche Kandidatenerzeugung, keine Änderung/Run-Aktion. Ergebnisse `no_change`, `diagnose`, `suggest_downstream`, `suggest_reconstruction`. Fehlende Evidenz, fehlgeschlagener Lauf oder durchgefallene Numerik des gewählten Kandidaten führen zu `diagnose`, nie zu einer Reparatur. Ein per Gate abgelehnter Multiband-Kandidat ist nur eine Information.
- [x] `min_resume_phase` serverseitig aus der einen Tabelle `pi_resume_scope.cpp` (die `runs_routes.cpp` jetzt ebenfalls nutzt; keine zweite Kopie im Backend). Bedeutung: späteste legale Resume-Startphase; `reconstruction.*` hat keine, also `resume_mode: full_run`. Sie sagt nichts über Machbarkeit; die bestehende Resume-Dry-Run-Route bleibt die Instanz dafür (`feasibility: not_checked_use_resume_dry_run`).
- [x] Dauerhafte rungebundene Ablehnung/Wiederherstellung über `POST /api/pi/post-run/dismissal`; unveränderliche PI-Assistant-Ereignisse werden über die Advice-Karte referenziert und nicht als Chatkarten angezeigt. Wiederholte Beratung schließt aktive Ablehnungen aus und liefert sie für die Wiederherstellung zurück. `source_patch_id` übernimmt, falls vorhanden, die beim Runstart gebundene `jev_proposal_id`; die Route akzeptiert nur Kandidaten aus der referenzierten Advice-Karte (beim Wiederherstellen aus deren Ablehnungsliste).
- [x] Gemessene BGE-Vorher/Nachher-Steigungen und HMS-Schwarz-/Weiß-Clipping-Prozente mit Stufen und Einheiten in der Advice-Karte (DE/EN) anzeigen; die Anzeige bleibt als Diagnose markiert, nicht als Qualitätsurteil.
- [x] Optionale Post-Run-Modellwahl nur auf Nutzeranforderung: eigener Fragensatz `post-run-decisions.v1`, pfadfreie Run-Projektion und ausschließlich `keep_current`, `insufficient_evidence` sowie bereits backendvalidierte Vorschläge. In `suggest` wird nur die Modellauswahl markiert; `shadow` beeinflusst die Karte nicht. Ohne geeignete Vorschläge, aktivierten experimentellen Scope oder Providerverfügbarkeit bleibt die Regelberatung unverändert. Wiederholte Requests mit derselben ID liefern das gespeicherte Ergebnis.
- [x] Route `POST /api/pi/post-run/advice` (nur auf Anforderung; liest Run-Artefakte, protokolliert eine Assistant-Karte und kann eine beschränkte Sidecar-Auswahl anfordern) und Karte "Jev-Nachbetrachtung" im Run-Monitor (DE/EN). Übernahme in einen Entwurf und Start sind nicht Teil dieser Karte.
- [x] Qualitätslabel und Evidenzgrenze: Ohne eingefrorenen, mehrdimensionalen Messvertrag und unabhängige gepaarte Endbild-Evaluation bleibt `final_stretched_image_quality` explizit `not_measured`. HMS-Clipping und gepaarte Sternform sind getrennte beschreibende Befunde, keine Stellvertreter für Bildqualität.
- [x] Downstream-Auswahl fail-closed: `suggest_downstream` wird nur bei einem bereits backendvalidierten und nach M5 freigegebenen Downstream-Kandidaten erzeugt. Der aktuelle Katalog enthält keinen solchen Kandidaten; deshalb wird keiner vorgetäuscht. Eine Modellauswahl unter Reconstruction-Vorschlägen ist keine Messung des Endbilds.
- Messpfad-Audit 2026-10-24 (Stand vor dem Run-Producer): `screen_downstream.py` konnte in einer Lab-Kopie den vorhandenen finalen Output gegen Downstream-Varianten mit `matched_pair_metrics.compare_images` auswerten; Sternpositionen wurden einmal im Kontrollbild gewählt und in beiden Bildern gemessen. Das war kein Producer für normale Run-Artefakte. Eine read-only IC4605-Lab-Paarung (ausgewählte Raw-G-Rekonstruktion gegen finales HMS-G) hatte identisches Raster und 368 gematchte Sterne; die beobachteten Medianverhältnisse FWHM 0,9904 und Elongation 0,9963 sind wegen unterschiedlicher linearer/nichtlinearer Stufen und nur eines retrospektiven Runs keine Qualitätsfreigabe und begründen keinen Grenzwert. Der neue Producer ergänzt nun das normale Run-Artefakt; diese Einzelpaarung bleibt nur retrospektiver Kontext.
- [x] Domänentrennung der lokalen PI-Lernmodelle gegen versehentliches Cross-Training abgesichert: Modellabfrage und alle geladenen Referenzpunkte müssen dieselbe unterstützte Domäne ausweisen; `target_path` kann den Modellroot nicht verlassen. Gezielte Param-Modelltests nach Änderung erfolgreich.
- Verifikation 2026-10-24: `web_backend_cpp_pi_post_run` baut und besteht gezielt; Fixture prüft benannte BGE-Stufen, Delta/Einheit sowie den Ausschluss verworfener und nicht endlicher Messungen. Backend-Run-Chat wurde nach Neustart live mit GPT-6 Luna und echtem Run-Kontext/Bildvorschau erfolgreich getestet; der PI-Thread-Eintrag wurde per GET verifiziert. Die separate `/api/pi/post-run/advice`-Route wurde in diesem Live-Check nicht erneut ausgeführt.
- Verifikation 2026-10-24: `web_backend_cpp_pi_post_run` baut; fokussierter CTest besteht. Fixture prüft HMS-Clipping aus einem erfolgreichen Phasenereignis sowie fail-closed Verhalten bei Werten außerhalb `[0,100]`; Advice enthält den Wert als `info`-Befund. Endbildqualität und Sternform werden weiterhin nicht behauptet.
- Verifikation 2026-10-24: Backend und `web_backend_cpp_pi_routes` bauen; fokussierte Route-/Event-Store-Tests bestehen. Ablehnen, Wiederherstellen, Ablehnungsliste nach erneutem Advice, Run-UID-Bindung, Advice-Kandidatenprüfung, Patch-Verknüpfung und Ausblenden der Audit-Ereignisse aus dem Assistant-Thread sind abgedeckt.
- Verifikation 2026-10-24: Frontend-JS Syntaxprüfung, DE/EN-JSON-Parsing, Formatter-Smoke-Test mit der echten Backend-Evidenzform und Backend-Build bestehen. Der Formatter-Smoke-Test deckt je einen BGE-Befund mit einzelnem `evidence`-Vergleich sowie HMS-Stufe, Prozentwerte und Einheit ab. Browser-Layout ohne horizontales Überlaufen bei 1280 px und 390 px geprüft; eine Post-Run-Karte mit Messwerten war im ausgewählten Live-Run nicht vorhanden.
- Verifikation 2026-10-24: Post-Run-Fragensatz mit Sidecar-Fixture getestet (61/61 Decisions-Service-Tests); Backend gebaut und PI-Routentest mit Fixture-Sockets bestanden. Der Routentest bestätigt, dass ohne geprüfte Änderungskandidaten kein Provideraufruf erfolgt und `evaluation_method` bei `backend_rules` bleibt. Es wurde kein Live-Provideraufruf ausgeführt.
- 2026-10-24: Nach dem damaligen Messpfad-Audit wurde der normale Run-Producer ergänzt. Die hier dokumentierte Verifikation umfasst jetzt gezielte synthetische C++-Messung, fail-closed Backend-Validierung und Anzeigeformatierung; sie ersetzt weder die frühere retrospektive Beobachtung noch stellt sie ein Qualitätsakzeptanzkriterium dar.
- Verifikation 2026-10-25: `tile_compile_runner` und `tests` bauen; synthetischer Messkern und FITS-zu-Run-Artefakt-Producer bestehen (13 Assertions). `web_backend_cpp_pi_post_run` baut und besteht (1/1); ungültige/untersampelte Artefakte bleiben `not_measured`.
- Live-Resume mit aktuellem Build 2026-10-25: vollständige, unabhängige Kopie des abgeschlossenen 344-Frame-IC4605-Laufs unter `/media/data/tile_compile_cache/jev-test/m6_starshape_current_copy_20261025_3c76fb20`; `tile_compile_runner` aus Commit `3c76fb20` beendet `resume-reconstruction --from-phase HYPERMETRIC_STRETCH` erfolgreich (`run_end.success=true`) und schreibt das normale Run-Artefakt. Ergebnis: 61 Kontrollpunkte, 59 gepaarte Messungen, Median FWHM-Verhältnis 1,0914, P90 1,1382, sternbasiertes Bootstrap-95%-KI [1,0750; 1,0976]. Die Paarung vergleicht lineare ausgewählte Rekonstruktion mit nichtlinear finalem HMS-G und bleibt rein deskriptive Producer-/Resume-Evidenz.
- Separater 120-Frame-Neuaufbau 2026-10-25: Rekonstruktion, Gate-Auswahl und BGE endeten erfolgreich; der Run scheiterte anschließend am PCC-Fit (7 gematchte Katalogsterne, 0 verwendete Sterne, degenerierter adaptiver Verhältnisfaktor). Dieser Lauf ist kein erfolgreicher M6-End-to-End-Nachweis und wird nicht als solcher gewertet.
- `tile_compile_runner` wurde aus dem aktuellen Commit `3c76fb20` gebaut; C++-Messkern/FITS-Producer (13 Assertions), Backend-Validierung (CTest 1/1) sowie die zuvor dokumentierten Frontend- und Routeprüfungen bestehen. Der erfolgreiche Live-Resume auf vollständig rekonstruierten Daten belegt den aktuellen Downstream-Pfad. Der separate frische 120-Frame-Run scheiterte vor HMS am PCC-Fit und wurde nicht als erfolgreiche M6-Abnahme gewertet.


## 11. M7 — Integration, Dokumentation und Regression

**Status:** GUI3-Release-Integration ist durch den GitHub-Workflow `.github/workflows/release-tile-compile-gui3.yml` abgedeckt; für ein Release muss der Workflow für den Release-Tag erfolgreich enden. **Abhängigkeit:** freizugebender Produktabschnitt.

Der Workflow baut Release-Bundles mit `BUILD_TESTS=OFF`; Backend-/Sidecar-Unit- und Regressionstests bleiben deshalb separate Implementierungsprüfungen und werden nicht als Workflow-Testlauf behauptet.

- [x] GUI3-Bundle für Linux (ZIP/AppImage), macOS (Apple Silicon/Intel) und Windows aus Runner, Backend, Frontend, Beispielen/Schemas und optionalem PI-Sidecar bauen und ausliefern.
- [x] Paketstart und Backend-Erreichbarkeit im Release-Workflow smoke-testen; das Linux-Bundle prüft zusätzlich Config-Validation, Linux-AppImage sowie macOS/Windows haben eigene Smoke-Schritte.
- [x] Sidecar-Konfiguration, Modi, Fehlercodes und Datenübermittlung in den PI-/Jev-Dokumenten festhalten; DE/EN-UI-Texte und API-Verträge gehören zu den bestehenden Implementierungschecks.
- [x] Bei tatsächlicher Änderung eines Pipelineparameters die lokale Skill-Anweisung `.devin/skills/update-param-doc/SKILL.md` anwenden: Structs, Parser, Schemas, Beispiele und DE/EN-Referenzen gemeinsam aktualisieren. Dieser Plan selbst ändert keine Pipelineparameter (n/a).
- [x] Bekannte Grenzen dokumentieren: begrenzte Kandidatenabdeckung, Messproxies, fehlende Evidenz und separate empirische Freigabe.
- [x] Release-Artefakte und Checksummen durch den Workflow erstellen; M5-Evaluation und fachliche Qualitätsfreigabe bleiben separate Evidenz und werden nicht durch Packaging-Smokes ersetzt.

Prüfreihenfolge während der Umsetzung:

1. Neue State-/Policy-/Adapter-Tests gezielt ausführen.
2. Backend-Testtargets und Backend ausführbar bauen; betroffene Route-/Action-/Resume-Verträge testen.
3. `agent_service`: TypeScript-Build und neue Tests; keine unbeabsichtigten Dependency-Upgrades.
4. Frontend statisch und an Fixtures bzw. vorhandenem Dienst bei Desktop/Mobil prüfen; kein npm-Build für v3 erfinden.
5. Falls `tile_compile_cpp/apps/` oder Messcode geändert wird: Runner und relevante C++-Tests bauen, danach vollständige Suite soweit praktisch; CUDA nur bei tatsächlicher CUDA-Änderung.
6. JSON/YAML, Dokumentationslinks und `git diff --check` prüfen.

Alle Terminalausgaben nach `/tmp/out_<zweck>.txt` umleiten und separat lesen. Tests dürfen isolierte Backend-Fixtures verwenden; keine persistenten Backend-/Sidecar-Prozesse ohne Auftrag starten. Keine Bildverarbeitungsruns als impliziten Test beginnen. Vor Abschluss müssen gestartete Test-/Build-Sessions beendet sein.

**Integrationsprüfung 2026-10-24:** Die 2026-10-23-Prüfung bleibt der Beleg für Build/Suite/isolierte UI-Fixtures. Ergänzend wurde nach Backend-Neustart `openai/gpt-6-luna` im aktiven Backend konfiguriert und der PI-Run-Chat mit echtem IC434-Run-Kontext samt Bildvorschau live über Backend und Sidecar ausgeführt. Die strukturierte Antwort war gültig, `action_plan_validation.valid=true`, ohne Vorschläge/Aktionen oder Warnungen; der Testturn wurde dauerhaft im PI-Thread gespeichert und per GET verifiziert. Kein Bildverarbeitungslauf wurde gestartet. Der Release-Packaging- und Smoke-Test-Gate ist der oben genannte GUI3-Workflow; M5-Qualitätsfreigabe und offene M6-Funktionen bleiben davon getrennt.

## 12. Abnahmematrix und offene fachliche Entscheidungen

| Gate | Nachweis | Blockiert |
|---|---|---|
| G0 Vertragsklarheit | Quellen, Einheiten, Status, Schemas und Provider-Fixtures | Adapterintegration |
| G1 Zulässigkeit | Negative State-/Lock-/Gate-/Atomizitätstests | Jede anwendbare Empfehlung |
| G2 Funktionaler Pre-Run-Pfad | Scan -> Vorschlag -> Entwurf; kein Runstart; Reload/Race-Tests | Experimentelle UI-Freigabe |
| G3 Empirischer Nutzen | Vorab definierte Policy und getrennte gepaarte Evaluation | Reguläre Kandidatenfreigabe |
| G4 Post-Run-Evidenz | Zwischenstände, Gate-Herkunft, gültige Metriken | Konkreter Post-Run-Patch |
| G5 Resume-Vertrag | Vorgänger, Cache, Maske, Scope, Provenienz | Resume-Empfehlung |
| G6 Auslieferung | Build, Tests, Ressourcen, DE/EN-Dokumentation | Release |

Evidenzgebundene fachliche Grenzen (im Code fail-closed abgesichert):

- Der Sidecar-Adapter (`decisionsService.ts`) wertet 401/403/429/5xx rein über den HTTP-Statuscode aus (unabhängig vom Fehlerbody) und weist `noul`-Antworten fail-closed ab, da produktiv ausschließlich `type: "choice"` verwendet wird; Erfolgsvertrag und gepinnte Modellkennung sind live geprüft.
- Neue Evidenz, falls der verworfene Kandidat `enable_adaptive_weights` je wieder geöffnet werden soll (M5); die bisherigen Vorregel-Cutoffs bleiben bewusst ungefroren.
- Unabhängige, prospektiv verblindete Qualitäts- und Entscheidungsevidenz gegen die fixierten M5-Grenzen (`release_policy_v1.json` / `release_policy_v2.json`), bevor Kandidaten von `experimental_only` auf `regular` angehoben werden.
- Eingefrorener mehrdimensionaler Endbild-Qualitätsvertrag für `final_stretched_image_quality` und nachgelagerte M6-Downstream-Kandidaten (`suggest_downstream` bleibt bis dahin fail-closed unerreichbar).

Diese offenen Fachwerte sind keine Erlaubnis zu geraten. Technische Implementierung, funktionale Tests, Provider-Smoke und wissenschaftliche Qualitätsfreigabe werden jeweils separat als bestanden, offen oder fehlgeschlagen ausgewiesen.
