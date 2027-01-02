# AI & MCP

tile_compile has a built-in AI layer in the backend and an MCP server. No additional program is
started any more (the former Node sidecar `agent_service` is gone), and Node.js is no longer
needed to run the application. Without AI the program works as before.

How to use it in the web interface is in the [user guide, section 10](../ui_user_guide_en.md#10-ai):
signing in, asking by a click, costs and proposals. This page summarises what exists, with the names
of the [old interface (v3)](../gui3_user_guide_en.md#9-ai-mcp).

## What exists

- **Page Tools → AI & MCP:** permissions (**off**, **read**, **write**; default read), offerings
  (Anthropic or OpenAI-compatible, including a local model server), a key per offering, model
  choice, monthly budget, the month's usage and the card **PI storage location**.
- **Chat window:** the **AI** button in the header, the handle at the left edge or Alt+K. When the AI is off or no offering with a model is usable, the AI buttons show a hint with **Cancel** and **To the settings** instead. It is a column at the left edge that shares the width with the page (nothing is covered; on narrow screens it lies above the page), also beside the Live Image Editor. While the editor is open its image goes along as the reference, and the AI can read the session, edit it in write mode and open one of the editor's commands with its dialog. It stays open when you change pages.
- **Pointing tool:** the **Point** button or Alt+Z, then a click on a parameter, a run, a phase,
  a log line, an artifact or a scan value. The question refers to exactly that place.
- **Cards:** in write mode the AI proposes changes (config, starting, resuming or stopping a run,
  export in the Live Editor). Each one appears as a card that you confirm with **Apply** or close
  with **Dismiss**.
- **MCP server:** `http://127.0.0.1:8080/mcp` for your own AI client on the same computer, plus
  the stdio bridge `tile_compile_mcp`. An MCP client gets the same tools as the chat window.
- **Live Image Editor:** it has no input field of its own; questions and requests go to the chat window
  (in read mode the AI only proposes, in write mode it edits the session). See
  [Live Image Editor](live_image_editor_en.md#ai-use).

## Keys

A key is set per offering on the page **AI & MCP** (**Set key**) and is then stored in a file of
your user account (`ki_keys.json` in tile_compile's configuration directory, on Linux
`$XDG_CONFIG_HOME/tile_compile`). Alternatively it comes from the environment:
`ANTHROPIC_API_KEY` for an Anthropic offering, `TILE_COMPILE_KI_<NAME>_KEY` for any offering
(`<NAME>` is the offering's identifier in capitals). An environment variable that is set takes
precedence over the stored key. The page only shows whether a key is present, never the key.

In the web interface there are two more ways, both only on the computer itself: signing in with a
**ChatGPT plan** (Go, Plus, Pro; counts towards the plan, without price or budget) and with
**OpenRouter** (gives a key of its own, prices are filled in). Their access data is in the same file
and never shown. [Contract](../api/ki_konto_v1_de.md) (German).

Requests to a provider cost money and send the content the question refers to (log lines, config,
downscaled images) to that provider.

## What no longer exists

- Removed: the "AI Recommendations" view on the Parameter page and the AI analysis after a run in the Run Monitor. Instead you ask in the chat window; an MCP client can use the server's prompts `config_fuer_scan` and `lauf_analysieren` for this.
- Removed without replacement: Jev (pages, settings, advice after a run).
- Removed: the run chat and the assistant dock. Instead there is the chat window with a run as its reference.
- Removed: the "AI & API" card. Instead there is the page **AI & MCP**.
- Removed without replacement: the interface for managing memories and for the audit list. The routes `/api/pi/memories*` and `/api/pi/audit` still exist.

## Further reading

- [KI & MCP contract](../api/ki_mcp_contract_de.md) (German): tools, routes, storage locations,
  limits
- [PI Workflow in GUI3](../PI/pi_workflow_gui3_en.md)
- [Docker](../reference/docker.md#ki-and-mcp-in-the-container): AI and MCP in the container
