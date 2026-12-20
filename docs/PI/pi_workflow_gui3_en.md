# PI Workflow in GUI3

Status: 2026-12-20

This document describes how a configuration change comes about with the help of the built-in AI
and what is visible of PI (Parameter Intelligence) in the interface. How to operate the AI is in
the [user guide, section 9](../gui3_user_guide_en.md#9-ai-mcp); the specification is the
[KI & MCP contract](../api/ki_mcp_contract_de.md) (German).

Removed are the "AI Recommendations" page with scan analysis, `PI Preview` and `Apply PI`,
the "AI & API" card (removed with the sidecar), Jev and the run chat (both removed).

## From proposal to saved configuration

1. Under **Tools → AI & MCP** set the permissions to **write** and choose an offering with a
   model. In **read** mode the AI only explains.
2. Open the chat window (**AI** in the header or Alt+K) and ask, or use the pointing tool
   (**Point**, Alt+Z) and click a parameter or a scan value.
3. When the AI proposes a change, a card appears in the chat with the difference line by line.
4. **Apply** saves the change as a new config revision. **Dismiss** closes the card without
   effect.

The AI never writes directly. A proposal is created as an action plan, checked against the schema
and stored as a preview; only the click on **Apply** redeems the preview. A card is valid for
30 minutes and expires when the configuration has been saved differently in the meantime. A
revision created this way carries the origin `ki`, through an MCP client `mcp`.

## Run learning data

Under **History → Run History** there is the card **Retained run learning data**. For each run it
shows the saved data (config, origin, metrics), even when the run files have been deleted. There a
run can be excluded from learning and re-linked to a run folder that was moved. Details:
[run learning archive](DECISIONTRACE/pi_run_learning_archive_de.md) (German).

## Memories and audit

There is no longer an interface for managing memories (review, export, import, dedupe) or for the
audit list. The routes `/api/pi/memories*` and `/api/pi/audit` still exist. The backend records
every tool call by the AI and over MCP; the log can be read with `GET /api/ki/ereignisse`.

## PI storage location

The card **PI storage location** on the page **AI & MCP** sets the folder for PI memories, run
learning data and other PI data. The AI's conversations and the usage log are stored there too.

## Safety

- A proposal by the AI must pass the schema and the configuration check before a card is created.
- The AI cannot confirm a card itself.
- In **off** mode no request goes to a provider and `/mcp` is not reachable.
