# User Guide

tile_compile is operated in the browser, on computer, tablet and phone. This guide goes through the whole work once: from a folder of frames to the finished, edited picture.

Deutsch: [Benutzerhandbuch](ui_user_guide_de.md). The [old interface](gui3_user_guide_en.md) is at `/v3/`.

Labels are in **bold** here and written as they appear in the interface.

## 1. Starting and opening

### On the computer

| Installation | Start with | Reachable |
|---|---|---|
| Release package | `start_gui.sh` (Linux), `start_gui.command` (macOS), `start_gui.bat` (Windows) | on this computer only |
| Source | `./start_backend.sh` | in your own network |
| Docker | `./start_gui_docker.sh` | on this computer only |

Then open `http://127.0.0.1:8080/ui/` in the browser. The release package opens the page by itself. How to install tile_compile: see [Installation](getting_started/installation.md).

### On a phone or tablet

1. The backend has to be reachable in the network. From source it is from the start. Start the release package like this:

    ```bash
    ./start_gui.sh --host 0.0.0.0
    ```

    On macOS `./start_gui.command --host 0.0.0.0`, on Windows `start_gui.bat --host 0.0.0.0`.

2. As it starts, the backend lists below "Open:" all addresses it can be reached at, for example `http://192.168.1.20:8080/ui/`.
3. Bring the phone or tablet into the same Wi-Fi and open that address in its browser.

Good to know:

- **Away from home:** use a VPN into your own network. Then the VPN address from the same list applies.
- **No login:** whoever is in the network and knows the address can start and delete runs. Open the backend only in a network you trust, and never forward the port on the router to the internet. The backend refuses requests from public addresses.
- **For this computer only**, start the source version with `./start_backend.sh --host 127.0.0.1`.
- **Docker:** `./start_gui_docker.sh --bind 0.0.0.0` opens the port to the network. The AI is switched off then.
- If the page doesn't load, the computer's firewall often blocks port 8080.

### Icon on the home screen

- **iPhone, iPad (Safari):** Share, then "Add to Home Screen".
- **Android (Chrome):** menu, then "Add to Home screen". Without HTTPS it becomes a plain shortcut.

Without a running backend the page shows nothing; it stores no data for use on the way.

### Look and language

The gear at the top right (**Look and language**) sets **Light** or **Dark** and **Deutsch** or **English**. The choice counts for this device alone. **As on this device** follows the device's own settings.

![The table in its dark look](assets/ui/table_dark_en.webp)

## 2. Overview

### Help: the question mark

The **?** at the top turns on the help. Whatever you click or tap then is only explained and does nothing: buttons, fields, measurements, phases. On a phone the explanation shows at the bottom. **End help** or Esc turns it off again. Questions that open have a **?** too.

![Help: the dark scaling is explained](assets/ui/help_en.webp)

### The ten steps

| Step | What for |
|---|---|
| **Lights** | choose the folder, scan, filters and several folders |
| **Calibration** | bias, dark and flat |
| **Parameters** | look at the config, change, check and save it |
| **Run monitor** | start, follow, stop, resume and delete a run |
| **Log** | errors, warnings and course of a run |
| **Runs** | all runs, choose one to look at or two to compare |
| **Statistics** | evaluation, checks, comparison, files |
| **Live editor** | edit and export the result picture |
| **Tools** | astrometry, PCC, raw stack |
| **AI** | questions about config, runs and pictures |

All devices work on the same state: what you choose or change on the computer shows on the phone too.

### On the computer: the table

The **Table** shows all steps as tiles, connected by wires.

When first opened it is tidied up and fitted into the window.

- **Move the view:** drag the background or use the mouse wheel. With Ctrl (Mac: Cmd) the wheel zooms.
- **Move a tile:** drag it by its head. **Tidy up** puts all of them in order again.
- **Open large:** the button in the corner, a double click on the head, or the bar at the top. **Back to the table** closes the large view.
- **Show all** fits the table into the window.
- **Wires** show what flows between two tiles. A click on one tells what went over it last. A dashed wire has nothing new. Wires never start or save anything.

A tile shows what matters most. The large view has all settings.

![The table with all steps as tiles](assets/ui/table_en.webp)

### On a phone

At the bottom are five groups: **Overview**, **Prepare**, **Run**, **Result** and **AI**.

- **Overview** shows the **Flow**: all steps one below the other, each with a coloured dot for how it stands. At the very top stands what makes sense next, with a button. It only leads there and starts nothing.
- At the top you can switch from **Flow** to **Table**.
- Within a step all ten steps stand in one line that can be pushed sideways.
- The main button of a step stays at the lower edge.

| Gesture | Effect |
|---|---|
| one finger on the table | move the view |
| two fingers on the table or a picture | zoom |
| tap a tile | open the step |
| tap twice beside the tiles | show all |
| tap the result picture | picture over the whole page |

| | | |
|---|---|---|
| ![Overview with the flow](assets/ui/phone_flow_en.webp) | ![Run monitor](assets/ui/phone_monitor_en.webp) | ![Statistics](assets/ui/phone_result_en.webp) |
| Overview with the flow | Run monitor | Statistics |
| ![Preview with an exclusion area](assets/ui/phone_draw_en.webp) | ![Live editor](assets/ui/phone_editor_en.webp) | ![Dark look](assets/ui/phone_dark_en.webp) |
| Preview with an exclusion area | Live editor | Dark look |

### On a tablet

The table stays in sight. The open step stands beside it or, held upright, is a sheet at the lower edge that a finger pulls up and closes.

## 3. A whole pass

### Step 1: choose and scan the lights

1. Open **Lights** and press **Choose** at **Input folder**. Go to the folder, then **Take this folder**.
2. Fill in if you like:
    - **Object**: a free name, for example M42.
    - **Colour mode**: **Colour camera (OSC)** or **Filter images (MONO)**.
    - **Minimum number of frames**: below it the scan reports an error.
    - **Output folder** (large view): empty means the backend's own. Runs in another folder don't appear in the list of **Runs**.
    - **Run name** (large view): the backend adds date and time.
3. Press **Scan**. The scan only reads the headers and changes no file.

The result tells the number of frames, exposure, gain, sensor temperature, image size, Bayer pattern and camera. **Show the files** lists the frames; those out of line are marked, and **Only marked ones** shows just these.

If it says **Scan result of another folder than the one chosen**, scan the folder again.

![Lights with the scan result and the list of files](assets/ui/lights_en.webp)

### Step 2: calibration

**Dark**, **Bias** and **Flat** each have a switch and a source:

- **Single frames, by folder**: a folder of calibration frames.
- **Master file**: a finished master.

After a scan the page compares the dark with the lights by exposure, gain and sensor temperature. Each value is **within tolerance** or **outside tolerance**. What neither the headers nor the file name tell is shown as **not specified** and isn't guessed.

If the temperature differs or is unknown, the page suggests **Dark scaling**. It counts only after **Apply**.

![Calibration: the dark fits the lights](assets/ui/calibration_en.webp)

### Step 3: parameters and situations

For a first run the defaults will do. There are three ways to change something:

- **Situation**: press what applies: **Alt/Az**, **Rotation**, **Bright stars**, **Few frames**, **Gradient**, **Dithered**, **Weak signal**, **Wide field**. Where two contradict each other, both values are offered.
- **Presets** (large view): **Choose a preset**, then **Load as changes**.
- **Single parameters**: by the search or the groups **Key parameters**, **Differing from default** and **Open changes**. Each parameter has an explanation, its allowed range and suggested values.

Everything is collected first as **Open changes** in a draft. Each can be undone alone with **Take back**.

![Parameters with two open changes from the situation Gradient](assets/ui/parameters_en.webp)

**Check and save** has the backend check the draft and shows each value before and after. Only **Save** writes the shared config for all future runs. For a single run saving isn't needed: it can be started with open changes too.

All parameters: [Configuration Reference](configuration_reference_en.md).

### Step 4: start a new run

1. Press **New run** in the **Run monitor**. A check opens; nothing is started yet.
2. Read what it says: folder and number of files, calibration, output, values that differ from the last run over the same folder, hints and obstacles.
3. With open changes, choose **With … open changes** or **Saved config without the open changes**.
4. At **Check: start possible.** press **Start …** and then **Start now**.

If something is being computed already, the page asks whether the run is to start beside it. Both share processor, memory and disk.

Below **Output**, **Free space** says how much the run needs at least and how much is free. If that isn't enough, the run can't be started, as it would end right at the beginning. Make room then, or choose another output folder. Several runs one after the other all keep their files; the page warns if it gets tight for all of them together.

![New run: folder, config and check before the start](assets/ui/start_en.webp)

### Step 5: run monitor and log

The **Run monitor** shows each phase with its progress and duration, and the progress overall. You can close the page, change the device or put the phone away: the run goes on in the backend.

![Run monitor during a run](assets/ui/monitor_en.webp)

- **Stop run** ends it after a question. Results of the phase in progress are lost.
- **Log** shows **Errors**, **Warnings** and the **Course**. Equal messages are grouped, **Raw data** shows an entry as it was written.
- **Compute device** says whether the processor or the graphics card did the most demanding phase; until that phase is done it says what is planned. If the graphics card has too little free memory, tile_compile first computes in smaller pieces there and goes to the processor only if that doesn't fit either. Both are warnings in the **Log**. Closing programs that use the graphics card before a run helps.
- **All lines** opens the whole log, **Save log** saves it as a file, for a bug report for example.

If a run ends without a result, the top says how and why, with the phase, the time and the source of that statement. A button there goes on from the phase the run was in, see [section 4](#a-run-that-was-stopped-or-broke-off). If it failed after the stacked picture was ready, it says so too, with what is missing and how to go on.

### Step 6: result and statistics

Open **Statistics**, in the tile with **Open the evaluation**. It has three parts.

**Summary:** the result picture, the **Key figures** beside those of a comparison run, the **Checks** and the **Candidates**. A check says **worth a look** when a value is beyond its limit. That is a hint to have a look, no verdict on the picture, and it names no cause.

![Statistics: key figures, result picture and checks](assets/ui/statistics_en.webp)

| Check | Says "worth a look" when |
|---|---|
| **Frames left out** | more than 10 % of the frames are missing |
| **Alignment of the frames** | the stars are off by more than one pixel at the median, and more than half of the used frames weigh less for it |
| **PCC** | fewer stars are in the fit, or the remaining error of the colours is higher, than the backend's defaults allow |
| **Choice of the candidate** | the choice doesn't follow the threshold in the config, or **Uniform** was chosen |
| **Used frames with a high FWHM** | blurred frames hold more than 1 % of the weight |
| **Phases with an error or broken off** | there is such a phase |
| **FWHM measurement** | the median is at the ceiling of the measurement (shown only then) |

**Frame metrics:** FWHM, background, stars detected, correlation and weight of every frame as curves. Mouse, finger or arrow keys choose a frame. Frames not used are marked, with the reason.

![Frame metrics with the frames not used marked](assets/ui/frames_en.webp)

**Pipeline phases:** duration and result of each phase.

Further down in the summary:

- **Files of the run**: **Show files**, then **Open** or **Save**, up to 512 MB.
- **Create HTML report** and **Open the HTML report**: the backend's report. On top are the picture, one sentence and the facts, then what stood out and what to do. Technical figures are folded under *For experts*.

Missing measurements are shown as **not measured** or **not available**, never as 0.

## 4. Resuming from a phase

A finished or stopped run can be computed again from a later phase with other values. That saves the long phases before it.

> **Careful:** a resume replaces result files in the run's folder, and they are not backed up. Copy the folder first if you want to keep the old result.

1. Press the phase in the **Run monitor**, or **Resume the run with these …** in the **Parameters** when there are open changes.
2. Tick below **Open changes** what is to count. Each says from which phase on it is effective. What stands below **Needs a new run** has no effect on a resume.
3. Choose the phase below **Entry**. The page shows what is computed again and which files are replaced.
4. At **Check: resume possible.** press **Resume from … …** and then **Resume now**.

### A run that was stopped or broke off

It can go on from the phase it ended in. The button is at the top of the **Run monitor**, and on a phone in the **Overview**. With the same values the picture becomes the same as without the break. If nothing is left of the run to go on from, **Begin anew with the same frames and config** starts a new one in a folder of its own.

### Possible entries

Possible entries are `NORMALIZATION`, `REGISTRATION`, `NORMALIZED_CACHE`, `SAMPLING_GEOMETRY`, `SOURCE_QUALITY_MAPS`, `GLOBAL_QUALITY`, `FORWARD_DRIZZLE`, `ASTROMETRY`, `BGE`, `PCC` and `HYPERMETRIC_STRETCH`, each where what it needs is still there. A phase that can't be entered says what is missing. `REGISTRATION` and `NORMALIZED_CACHE` need a run computed with v0.8.0 or later.

![Resume from BGE: what is computed again and what is kept](assets/ui/resume_en.webp)

If you prefer the config as text: **Write the run's config yourself**. There you can also **begin from a version of the run**. **Check this text** shows what it changes.

### Preview of background extraction and stretch

The entries `BGE` and `HYPERMETRIC_STRETCH`, and the parameters that belong to them, have a button **Preview**. It lets you try values without changing the run.

1. Press **Compute preview**. After that each further change is computed by itself, unless a run is being computed.
2. Switch between **Before**, **After**, **Split** and, for the background, **Background model**. In **Split** drag the dividing line.
3. The **Histogram** shows red, green and blue with the shares of black and white.
4. **Take into the draft**, then **Go to resume from …**.

The preview computes a picture of at most 1600 pixels a side. What can differ from the run because of that stands below **Differences from the run**. For the background there is a preview only with the AutoBGE method (`bge.method` set to `autobge` or `auto`).

### Drawing on the preview

On the preview of the background you can draw on the picture:

- **Exclusion area**: each press sets a corner, a press on the first one closes the area. No background is sampled in it. That helps with large nebulae.
- **Sample point**: each press sets a point of your own, in addition to the automatic ones.
- **Move**: moves the picture without drawing.

Corners and points can be dragged and deleted, **Undo** takes back the last step.

![Preview with an exclusion area around the nebula and three sample points](assets/ui/draw_en.webp)

## 5. Live editor

The **Live editor** edits the result picture of the run shown. The run's result files stay as they are; each step is kept in a copy beside them (`outputs/live_edit.fits`).

1. Press **Edit the result of …**.
2. Choose one of the **Commands**, for example **Brightness**, **Curves**, **Reduce noise** or **Crop**.
3. Set the sliders. The **Preview** shows the effect. **Values from the picture** suggests fitting values for black point and levels.
4. Only **Apply** makes a step of it.

![Live editor with the command Contrast in the preview](assets/ui/editor_en.webp)

- **Before / after** parts the picture by a line you can drag. Hold the picture to see it unedited.
- **Undo** and **Redo** go step by step. **Take back all steps …** takes all of them back once you confirm it; they are remembered.
- **Presets** keep a series of steps for other pictures.
- **Close editing (steps are kept)** frees the memory. The steps are remembered, **Go on editing** brings them back.

![Before / after with a dividing line](assets/ui/editor_split_en.webp)

All commands in detail: [Live Image Editor](guides/live_image_editor_en.md) (as operated in the old interface; the operations are the same).

### Exporting

Below **Export** press **PNG** (8 bits a channel) or **FITS** (floating-point values). The page names the file first, **Write the file** writes it. The file is in the run's `outputs` folder; to get it onto a phone use **Statistics**, **Files of the run**, **Save**.

### Two devices

Only one device edits at a time, the other looks on. It says **Being edited elsewhere**, and each change shows by itself. **Go on editing here** takes the picture over. No step is lost.

### When the run was computed anew

After a resume there is a new result. The editor says so and offers:

- **Take my … steps over to the new picture**
- **Begin with the new picture without steps**
- **Stay with the picture as it is**

Earlier pictures that were kept are listed in the editor with their number and size; each can be deleted there.

## 6. Comparing and deleting runs

**Look at one:** press a run in **Runs**. All steps show that one then. **Always show the newest** ends the choice.

**Compare:** tick two runs, then **Compare the chosen ones**. You see key figures, state, the **Differences in the config** and, with **Compare the pictures**, both result pictures with a dividing line. The pictures aren't aligned with each other.

![Two runs compared, with the differences in the config](assets/ui/compare_en.webp)

**Delete:** press **Delete run …** in the **Run monitor** (large view). The page shows the folder, its size and files no run creates itself. Type the run's name to confirm, then **Delete for good**. There is no backup. If lights or calibration files are in the run's folder, it isn't deleted.

A run marked **AI** or **MCP** was started or changed by the AI or an MCP client, always after a confirmation.

## 7. Several folders and filters

Several runs can be computed one after the other as a **Queue**. They are entered in the large view of the **Lights**.

### Frames taken with filters (MONO)

1. Set the **Colour mode** to MONO.
2. For each filter press **Add a filter** and give its name, folder or pattern. An empty folder means the input folder. A pattern like `Ha_*.fits` picks the matching files in it.
3. With flats switched on, each filter needs its own: **Folder of its own**, **Master file** or a **Pattern of the flats**.

There is one run and one picture per filter. tile_compile doesn't combine them into a colour picture.

![Lights in colour mode MONO with one row per filter](assets/ui/filters_en.webp)

### Several folders (OSC)

Tick **Several folders, one run each** and enter them with **Add a folder**, for example several nights or objects. With flats each folder needs its own here too.

### Starting and stopping the queue

- The tick **Compute** switches a row off without removing it.
- When starting, choose **All … as a queue, one after the other** or **… alone, as a run of its own**.
- The run monitor shows the state of each run. It goes on to the next by itself as long as nobody looks at another run.
- If a run fails, the queue ends there.
- **Stop queue** ends the run in progress and all that wait.

## 8. Older config versions and templates

In the large view of the **Parameters**, below **Presets**:

- **Older versions**: **Show versions**, then **Load as changes**. That brings an earlier state back into the draft. It is saved only with **Save**.
- **Reset all to defaults** sets all values back, as changes too.
- **Save as template** keeps the draft under a name of your own. It stands among the presets afterwards.
- **Load the shown run's config as changes** takes over the values of a run that went well.

If someone else saved the config meanwhile, nothing is written over: the page shows both values and lets you choose for each.

## 9. Tools

The tools work on single pictures, independent of a run. Before each order a page shows which files are written or replaced.

### Astrometry

Finds out where in the sky the picture is.

1. The first time, on the computer: **Install ASTAP** and **Download** a star catalog. **Look for ASTAP** finds an existing installation. If it is somewhere else, press **Choose another place** and give the program and the folder of the star catalogs.
2. Choose a picture, **Solve picture**. The result names centre, scale, rotation and field of view.
3. Save the solved picture if you like.

### PCC

Fits the colours to catalog stars. The picture has to be solved before. Check the **Siril catalog** and **Download missing parts** (on the computer), or give its folder with **Choose another place**. Then **Calibrate colours**.

### Raw Stack

A simple stack of its own without tile_compile's reconstruction, useful for a quick comparison. Choose the folder, **Scan lights**, change parameters if needed, **Start raw stack**. The result goes into a new folder. More: [Raw Stack](raw_stack_gui_en.md).

## 10. AI

The AI answers questions about parameters, runs, the log and pictures. It is optional; nothing is missing without it.

### Setting it up

Only on the computer itself, in **AI**, **Settings**:

First choose the **Rights of the AI**: **Off**, **Read** or **Propose**. Then choose a way below **How should the AI sign in?**:

| Way | What it is |
|---|---|
| **With your ChatGPT plan** | for ChatGPT Go, Plus and Pro. Questions count towards what the plan includes; no key, no price and no budget here. Press **Continue with ChatGPT**. |
| **With OpenRouter** | one account for models of many providers, paid per question from credit you load there. Press **Continue with OpenRouter**, or **Sign in with a code** if the page can't come back by itself, as with Docker. The prices are filled in. |
| **Enter an API key** | a key of a provider, or a model of your own on this computer. Add the provider, **Save**, then **Set the key**, and enter the model and its **Prices**. |
| **Claude plan, over Claude Code or Claude Desktop** | you ask in that program, see [Use your subscription](#use-your-subscription). |

Signing in opens the provider's page in a new tab. You type your password only there; tile_compile doesn't see it. Afterwards **Use this model** takes the suggested model. The sign-in then counts for all devices, until you press **Sign out**.

![Settings of the AI with the four ways to sign in](assets/ui/signin_en.webp)

With OpenRouter or a key, set the **Budget per month in USD**. Without prices the backend can't keep to it.

Without a key or a model tile_compile answers from its own data as far as it can. That costs nothing.

### Asking

- **AI chat** opens the conversation beside the step you are in. On a phone it fills the page.
- **Click something and ask:** turn on the sign with the stars at the top, then click what it is about, or draw a frame on a picture. A window opens beside it with ready questions and a field for your own. The click alone sends nothing; a question costs like any other. **Go on in the AI chat** opens it in the conversation.
- **Ask the AI** stands beside parameters, checks, frames, phases, log entries, comparisons and files. It takes that as a reference into the question and sends nothing yet.
- **Ready questions** write a fitting question into the field.
- In the chat only **Send** sends. In the window beside what you clicked, pressing a ready question sends it.

### Costs

What the month has cost always shows, and each answer tells its cost. Over a ChatGPT plan there is a link to ChatGPT's own usage page instead. If the budget doesn't cover the next request, nothing is sent. **Stop** ends an answer; what was asked until then is charged all the same.

### Proposals

With the right **Propose** the AI makes cards. Nothing of them happens without you:

- **Config values** are taken into the draft by you, one by one.
- **Starting, resuming or stopping a run** opens the normal check, filled in.
- **Exporting a picture** opens the live editor's export.

The live editor is the exception: if you ask for it, the AI applies steps there itself. Each is marked **AI** and can be taken back alone. It exports and deletes nothing.

### Use your subscription

A ChatGPT plan can be used right here, see [Setting it up](#setting-it-up). With Claude Pro or Max, or with Codex, you ask in that program instead, without a key, and it looks things up in tile_compile. There is no sign-in button for Claude, because [Anthropic doesn't allow other programs](https://code.claude.com/docs/en/legal-and-compliance) to offer signing in with a Claude account.

You need tile_compile running, the other program **on the same computer**, and the **Rights of the AI** on **Read** or **Propose**. The steps, with a button to copy and the right address, are in **AI**, **Settings**, **Use your subscription**. With the usual port 8080:

**Claude Code**, in a terminal; start `claude` afterwards. `/mcp` shows there whether it is connected.

```bash
claude mcp add --scope user --transport http tile-compile http://127.0.0.1:8080/mcp
```

**Claude Desktop:** in its settings go to Developer, "Edit Config", and add this to `claude_desktop_config.json`, with your own folder in the place of `/PATH/TO`. Then quit Claude Desktop completely and start it again.

```json
{
  "mcpServers": {
    "tile-compile": {
      "command": "/PATH/TO/web_backend_cpp/build/tile_compile_mcp",
      "args": ["--port", "8080"]
    }
  }
}
```

On Windows the program is called `tile_compile_mcp.exe`, and each `\` in the path is written twice. The Docker image doesn't have it.

**Codex and ChatGPT for the desktop:** both share the entry. Without a terminal use Settings, "MCP servers", "Add server", "Streamable HTTP" in the ChatGPT app.

```bash
codex mcp add tile-compile --url http://127.0.0.1:8080/mcp
```

Afterwards the program can explain runs and suggest values. With the right **Propose** it can also change values and start runs; that is confirmed over there, not in tile_compile, so allow such steps one at a time. For the live editor, share the open picture in the AI chat with **Let an MCP client read it**.

Claude Max, Ultra and Team also include [monthly credit for the API](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans). With it you can create a normal API key and enter it as above; you then ask right here. Claude Pro doesn't include it.

For Docker with a token: [Docker](reference/docker.md#ki-and-mcp-in-the-container). More on providers, rights and MCP: [AI & MCP](guides/pi_ai.md).

## 11. What works on the computer itself only

Some things decide what the computer runs, shares or pays for. They work only in a browser on the computer the backend runs on:

- allow folders, and open a run's folder in the file manager
- install ASTAP, download star catalogs and the Siril catalog
- change program paths such as `astrometry.astap_bin`
- signing in to ChatGPT or OpenRouter, providers, keys, choice of the model, prices, budget and rights of the AI
- connect AI clients of your own over MCP

On other devices it says: **Only on the machine the backend runs on: open this page there.** Everything else, starting, stopping and deleting too, works from any device in the network.

## 12. Frequent questions

### "This run was computed anew …"

The run has a newer result than the picture you edited in the live editor, mostly after a resume. Your steps are remembered. Choose one of the three ways in [section 5](#when-the-run-was-computed-anew).

### "1 order with an unknown end"

The backend ended while it carried out an order, such as a start. Whether it had its effect isn't known, and it isn't repeated by itself. Look in **Runs** whether the run is there, then close the entry with **Release**. Releasing sends nothing again.

If only the answer to a start or a resume stayed out, the page looks for it by itself. If it finds nothing, **Show what is known** tells what the backend is doing, and **Allow sending again** clears the way. Make sure first that really nothing is being computed.

### "Being edited elsewhere"

Another device or window edits this picture. Look on, or take it over with **Go on editing here**.

### "The backend may not read this folder"

The backend reads allowed folders only. On the computer itself press **Allow a folder …** in the folder dialog, **Check where it leads**, then **Allow permanently**. It can be withdrawn by hand only: remove the line from the file `.allowed_roots` in the project folder and restart the backend.

### "Backend can't be reached"

The backend isn't running, or the device isn't in the same network. The page shows the last state known and tries again by itself; **Try now** does so at once. A run in progress isn't affected as long as the computer is on.

### The phone doesn't find the address

Without `--host 0.0.0.0` the release package is reachable on its own computer only. Otherwise check: same Wi-Fi (no guest network), port 8080 open in the firewall, the address with `http://` and `:8080/ui/`.

### My run is missing in the list

The list shows only runs from the backend's own output folder, not from an **Output folder** of your own.

### "Config saved from elsewhere since this draft was begun"

Someone has saved the config elsewhere in the meantime, on another device for example. Choose **Own value** or **Value from elsewhere** for each, then **Continue on the new version**.

### "Only to look at"

The running backend is older than the page needs. Update tile_compile and restart the backend.
