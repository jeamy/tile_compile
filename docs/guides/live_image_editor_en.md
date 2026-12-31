# Live Image Editor

The Live Image Editor is a non-destructive editor for the latest FITS result of a run. It is opened from the **Live Editor** button in the **Latest image** panel or by clicking the preview.

## Working image and persistence

The source FITS remains unchanged. The editor keeps its current working state in:

```text
runs/<run-id>/outputs/live_edit.fits
```

This file contains the current linear float image. It is written after every successful operation, undo, redo, repeat, and reset. The active operation history is stored separately from a complete edit timeline in the PI runtime data for the run; the timeline includes explicit undo and redo actions.

The source FITS is the result the run itself names: the output of the last image phase that ended well in the run log (`HYPERMETRIC_STRETCH`, `PCC`, `BGE` or `STACKING`), without such entries `final_output` in `artifacts/forward_drizzle_checkpoint.json`, otherwise the file with the fixed name of the furthest phase. Single channel files such as `pcc_R.fit` are not taken as the result of a run that names an image. When the result is not certain the editor opens nothing and names the files: `RESULT_AMBIGUOUS` after a resume that did not finish, or with several files and nothing that tells; `RESULT_MISSING` when the named result is not there. The answer of `create` names the opened file in `result_file` and what named it in `result_source` (`events`, `checkpoint`, `name`); `state` names `result_file`.

`live_edit.fits`, exports and presets are written beside the existing file, checked, and only then put in its place. When that fails, for example on a full disk, the working copy and the saved steps both stay as they were. The answer then has `"persisted": false` and a warning with the reason (`LIVE_EDIT_WRITE_FAILED`, `LIVE_SESSION_PERSIST_FAILED`), and the editor shows it. The step counts in the open session; saving is tried again with the next step and on closing. For the exchange `outputs/` briefly needs the space of a second working copy. Before a file takes the place of the old one, the disk has to have taken it in (`fsync`), so that a loss of power leaves the old or the new version.

### Which result and which steps a working copy belongs to

The list of steps holds what they were made on (`source`: file, size, time, SHA-256) and a `revision` with a random `revision_id`; the working copy has the same in its header (`TCLEREV`, `TCLEID`, `TCLESRC`). All steps are saved, also beyond the 100 that can be taken back one by one.

When `create` finds a working copy that is not known to be of the run's present result, it opens nothing and answers `409 LIVE_EDIT_CHOICE_REQUIRED`. `details.reason` is

- `source_changed`: the run's result has another content since;
- `unknown_origin`: nothing tells what the copy was made of, as with every copy of a version before this one;
- `copy_and_steps_differ`: copy and list are of different states and it can't be told which counts;
- `other_folder`: the saved steps belong to another run with the same id.

`details` also has the saved steps (`operations`), whether they are complete (`steps_complete`), `can_rebuild`, `can_keep`, `failed_step` and a `choice_token`. The same call with this `choice_token` and a `choice` goes on; it counts only for the state that was shown:

- `rebuild` applies all steps to the present result. A step it can't take is told, none is left out.
- `keep` goes on with the older picture. Its earlier steps are part of it and can't be taken back one by one; the answers have `kept_copy: true`. This is asked again only when the result changes once more. Reset leads to the present result.
- `fresh` begins with the present result without steps.

With each of them the earlier copy stays as `outputs/live_edit.fits.<time>.old`. These files are never removed by the editor.

A copy that can't be read or is not there, or that is one state behind its list after a crash, is made anew from the steps when they are of the present result. The editor says so (`LIVE_EDIT_REBUILT` with `reason` `unreadable`, `missing` or `interrupted`); an unreadable copy is kept as an `.old` file too. When the result is written again while the editor is open, every answer has the warning `LIVE_EDIT_SOURCE_CHANGED`.

### Several editors

A run can be open in several editors. Changes to one run happen one after the other. An editor that is behind, because another one has saved since, gets `409 LIVE_SESSION_OUTDATED`: nothing is applied, and it has to be opened again. It can still show and export its picture, and `close` writes nothing then. Only when its last steps could never be saved does `close` refuse as well, until it is sent `"discard": true`.

### Large pictures, memory and earlier copies

A saved working copy is shown as it is: its steps are not computed again when the editor opens. The picture before a step is made of the source and the steps when it is first taken back, which takes as long as those steps; the pictures before the last 6 steps are then held. Each session computes by itself, without keeping other runs' editors waiting.

A session with steps that could not be saved is not dropped for its age or because more than five are open. Every opening of an editor tries to save it once more. When that still fails, `create` warns with `LIVE_SESSION_UNSAVED` for the same run, and refuses with `503 LIVE_EDIT_MEMORY` when there is too little memory beside such sessions (six times the result's size has to be available).

`create` names the earlier copies kept as `.old` in `old_copies` (`file`, `bytes`, `modified`, `in_use`), as does `GET /api/pi/live-image-chat/old-copies?run_id=…&run_dir=…`. `POST /api/pi/live-image-chat/old-copies/delete` with `run_id`, `run_dir` and `file` deletes one; the copy the steps are made on is refused with `OLD_COPY_IN_USE`. The editor shows their number and size, each with a button to delete it.

What a crash left half written (`.live_edit.fits.<process>-<number>.part` and the like) is removed when the editor opens, if its process is gone and neither an editor nor a computation of the run is open.

Reset restores the immutable source FITS, replaces `live_edit.fits`, clears undo/redo and chat history, and refreshes the run preview. Old derived `live_edit` PNG/JPEG files are removed so they cannot be mistaken for the current FITS.

## Preview and FITS values

The editor preview is generated from the current in-memory float image. It does not run another image operation. Linear values are mapped directly from `[0, 1]` to 8-bit for the browser preview; no histogram stretch or gamma correction is applied. The FITS remains the authoritative data representation. JPEG encoding can introduce small compression differences, but not an additional brightness or contrast adjustment.

Each successful operation keeps the previous preview. Clicking the image or the **Previous/Current** badge toggles between the state before and after the operation.

## Controls and parameter dialogs

Operations with editable parameters open a shared dialog above the image view. The dialog can be dragged by its header and remains constrained to the visible browser area.

Changing a slider or selection generates a debounced live preview. The preview is calculated on a copy of the current working image and does not modify `live_edit.fits`, history, or undo/redo.

The **Before/Current view** checkbox at the lower left controls the display:

- enabled: the live preview with the selected parameters is shown;
- disabled: the unchanged current working state is shown.

**Apply** executes and stores the operation with the visible parameters. **Cancel** discards timers and pending preview responses, restores the canonical current image, and writes nothing to history.

Slider limits match backend validation. Examples include `0.5…5` for sharpening radius, `0.5…10` for local-contrast radius, `0.1…5` for levels gamma, and `0…1` for strength and protection values. Related controls such as black and white points are additionally constrained so the black point remains below the white point.

## Operations

The editor supports brightness, contrast, saturation, sharpening, denoising, bilateral filtering, green removal, CLAHE/local detail, levels, shadow recovery, highlight recovery, color balance, local contrast, chroma denoise, curves, crop, inversion, reset, vibrance, color temperature, purple-fringe removal, banding reduction, star desaturation, and dehaze. Parameters are validated and clamped by the backend before the operation is applied.

Crop is a purely deterministic operation.

Signed operations such as brightness, contrast, saturation, vibrance, and color temperature can expose `+/-` adjustment controls. Non-invertible or one-sided operations do not use `+/-`.

**Apply again** repeats the last non-adjustable operation with exactly the same parameters. It calls the backend repeat endpoint directly and does not invoke a model. The repeated operation is added to undo/redo and operation history.

Sharpening uses an unsharp-mask style operation (Gaussian blur plus weighted subtraction). Denoising uses OpenCV non-local means; its float image is temporarily converted to 8-bit and converted back. These operations are deterministic for the same input and parameters.

Levels, shadow recovery, highlight recovery, color balance, local contrast, and chroma denoise are executed locally and deterministically. When the chat's text parser recognises one of these operations, it only proposes initial values and does not yet apply them to the working image. The parameter editor displays the proposal as a non-persistent preview and provides fine-tuning controls. Only **Apply** changes `live_edit.fits` and history; **Cancel** leaves the state from before the proposal completely unchanged. When the AI is working (see below), it applies such an operation with its values directly; the step can be taken back with undo. Local contrast has strength and radius, chroma denoise has strength, structure protection, and soft/strong mode. Color balance supports global RGB values plus separate shadow, midtone, and highlight corrections.

Curves are edited in the graphical curve editor. The initial curve is diagonal. Clicking the graph adds a control point, dragging moves it, and double-click or right-click removes an internal point. Endpoints remain available. The display and image operation use the same clamped Catmull-Rom spline. Curves also supports live preview, Before/Current view, Apply, and Cancel.

## Chat, history, and repeating

Chat entries containing executed operations are clickable. After confirming **Apply this command again?**, the stored operation is executed locally with exactly the same parameters; no model is invoked.

Operations from the chat, GUI adjustments, curves, repeated operations, and preset operations use the same structured operation format:

- `operation_history` contains the currently effective operation sequence and reconstructs the current image;
- `edit_history` contains the complete timeline including apply, undo, and redo;
- `chat_history` contains visible messages and their associated operations.

A live preview alone is not recorded in any history. Only **Apply** creates a history and undo entry.

## AI use

The editor no longer has an input field of its own. Questions and requests go to the **AI chat**, the column at the left edge (button **AI**, the handle at the left or Alt+K); it stands beside the editor. What the AI may do depends on the settings under **Tools → AI & MCP** (see the [user guide, section 9](../gui3_user_guide_en.md#9-ai-mcp)):

- **The AI**, when it is not switched off and the chosen offering is usable (a model is chosen, a key is present or not needed). With the permissions set to **read** it changes nothing: it proposes operations and values in text, and you apply them yourself. With the permissions set to **write** it works on the editor's session with one tool: it sets an operation with values, undoes or redoes steps and reads the steps so far. The C++ backend validates every operation, applies it locally and persists `live_edit.fits`; the AI never writes the FITS file directly. When it is done, the editor reloads image and undo state. While the editor is open its image goes along with every question as the reference. When you state a value (for example "black point 0.03, gamma 0.9") it sets it; on request it opens a command's dialog with live preview, also with proposed values.
- **Steps and pointing:** the list of applied steps is shown above the chat. With **✦ Point** in the editor's header (or Alt+Z) and a click on a step, a window opens in which you ask the AI about exactly that step. The list **Commands** (it replaces the former dropdown) runs a command with a click; with the pointing tool on, a click on a command asks about that command, a click on the image about the image with all its steps (also when no step has been applied yet).
- **Without a usable model** the AI chat answers only with what the program itself knows. You then edit the image through the list **Commands**; no model and no network connection is needed for that.

The commands of the drop-down list and all parameter dialogs are structured operations. They work without a model and are not sent to the AI.

Editing steps by the AI take effect immediately because they can be undone. An export (PNG or FITS) is proposed by the AI as a card that you confirm with **Apply**.

Keys are set per offering on the page **AI & MCP** or come from the environment. They are not written to `tile_compile.yaml`, configuration revisions, run data, image files, operation history, or FITS headers.

The former PI sidecar and the "AI & API" card no longer exist.

## Timeline presets

The current effective operation sequence can be stored as a preset and applied to another run. The preset area provides **Save as**, **Save**, a dropdown, and **Apply**.

**Save as** asks for a name and creates a new JSON preset. **Save** overwrites the selected preset only after confirmation. The file stores the active operations (the exact effective image state) and the complete timeline for traceability. Presets are global and stored in `.pi_memory/presets`, so they can be used for any run. Applying a preset executes the operations sequentially on the current image without a model; each applied operation is then available in the normal undo stack.

## Exports

The **Export PNG** and **Export FITS** actions write explicit export files to:

```text
runs/<run-id>/outputs/live_image_export_<session-id>.png
runs/<run-id>/outputs/live_image_export_<session-id>.fits
```

These exports are separate from the canonical `live_edit.fits` working file.
