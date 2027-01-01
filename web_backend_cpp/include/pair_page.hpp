#pragma once
// The pairing page (/pair/): all that a device sees before it is paired, so it stands alone and says little.
// At the computer itself it makes the codes and lists the devices, for as long as no other interface does.

inline constexpr const char* kPairHtml = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>Tile Compile</title>
<link rel="stylesheet" href="pair.css">
<script type="module" src="pair.js"></script>
</head>
<body>
<main id="main"></main>
</body>
</html>
)HTML";

inline constexpr const char* kPairCss = R"CSS(:root { color-scheme: dark light; --line: light-dark(#c9ced8, #3b4252); --accent: light-dark(#1f5fbf, #7fb2ff); --bad: light-dark(#b3261e, #ff8a80); }
* { box-sizing: border-box; }
body { margin: 0; font: 1rem/1.5 system-ui, sans-serif; background: light-dark(#f5f6f8, #14171d); color: light-dark(#1a1d23, #e6e9ef); }
main { max-width: 34rem; margin: 0 auto; padding: 1.5rem 1rem 3rem; }
h1 { font-size: 1.4rem; margin: 0 0 1rem; }
h2 { font-size: 1.1rem; margin: 2rem 0 .5rem; }
label { display: block; margin: 1rem 0 .25rem; }
label.check { display: flex; gap: .6rem; align-items: center; min-height: 2.75rem; margin: .5rem 0 0; }
label.check input { width: 1.3rem; height: 1.3rem; }
input:not([type=checkbox]), select, button { width: 100%; min-height: 2.75rem; padding: .5rem .75rem; font: inherit; color: inherit; background: light-dark(#fff, #1d2129); border: 1px solid var(--line); border-radius: .5rem; }
button, a.button { cursor: pointer; margin-top: 1rem; }
button.main { background: var(--accent); border-color: var(--accent); color: light-dark(#fff, #10131a); font-weight: 600; }
button:disabled { opacity: .6; cursor: default; }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
.code { font: 600 2rem/1.3 ui-monospace, monospace; letter-spacing: .1em; }
.url { overflow-wrap: anywhere; font-family: ui-monospace, monospace; }
.error { color: var(--bad); min-height: 1.5rem; margin: 1rem 0 0; }
.soft { opacity: .75; font-size: .9rem; }
ul { list-style: none; margin: 0; padding: 0; }
li { display: flex; gap: 1rem; align-items: center; justify-content: space-between; padding: .6rem 0; border-top: 1px solid var(--line); overflow-wrap: anywhere; }
li button { width: auto; margin: 0; flex: none; }
)CSS";

inline constexpr const char* kPairJs = R"JS(const de = (navigator.language || "").toLowerCase().startsWith("de");
const t = (german, english) => (de ? german : english);
document.documentElement.lang = de ? "de" : "en";
const main = document.getElementById("main");

function el(name, props = {}, ...children) {
  const node = Object.assign(document.createElement(name), props);
  node.append(...children);
  return node;
}

const words = {
  CODE_INVALID: t("Der Code stimmt nicht, ist verbraucht oder zu alt.", "The code is wrong, used or too old."),
  TOO_MANY_ATTEMPTS: t("Zu viele Versuche. Bitte in einigen Minuten noch einmal.", "Too many attempts. Please try again in some minutes."),
  TOO_MANY_DEVICES: t("Es sind schon zu viele Geräte gekoppelt.", "Too many devices are paired already."),
  ACCESS_NOT_SAVED: t("Das ließ sich nicht speichern. Ist die Platte voll?", "This could not be saved. Is the disk full?"),
  NETWORK_OFF: t("Der Netzzugang ist aus. Das Backend mit TILE_COMPILE_NETWORK=1 starten (start_backend.sh --network).", "The access from the network is off. Start the backend with TILE_COMPILE_NETWORK=1 (start_backend.sh --network)."),
};

async function ask(method, path, body) {
  let response;
  try {
    response = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body && JSON.stringify(body) });
  } catch {
    throw new Error(t("Der Rechner antwortet nicht.", "The computer doesn't answer."));
  }
  const answer = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(words[answer.error?.code] ?? answer.error?.message ?? String(response.status));
  return answer;
}

/** Runs `work` once at a time for a button and says what went wrong. */
function doing(button, error, work) {
  return async (event) => {
    event?.preventDefault();
    button.disabled = true;
    error.textContent = "";
    try {
      await work();
    } catch (failure) {
      error.textContent = failure.message;
    } finally {
      button.disabled = false;
    }
  };
}

const errorLine = () => {
  const node = el("p", { className: "error" });
  node.setAttribute("role", "alert");
  return node;
};
const levels = { view: t("ansehen", "look"), operate: t("bedienen", "operate") };

async function goOn() {
  const v4 = await fetch("/v4/", { method: "HEAD" }).catch(() => undefined);
  location.replace(v4?.ok ? "/v4/" : "/ui/");
}

function showPairing(code) {
  const codeInput = el("input", { id: "code", value: code, autocomplete: "one-time-code", autocapitalize: "characters", spellcheck: false, required: true, placeholder: "XXXX-XXXX" });
  const nameInput = el("input", { id: "name", maxLength: 40, required: true, autocomplete: "off", placeholder: t("zum Beispiel Telefon", "for example phone") });
  const button = el("button", { className: "main", type: "submit" }, t("Koppeln", "Pair"));
  const error = errorLine();
  const form = el("form", {},
    el("label", { htmlFor: "code" }, t("Code vom Rechner", "Code from the computer")), codeInput,
    el("label", { htmlFor: "name" }, t("Name für dieses Gerät", "Name for this device")), nameInput, button, error);
  form.addEventListener("submit", doing(button, error, async () => {
    await ask("POST", "/api/access/pair", { code: codeInput.value, name: nameInput.value });
    await goOn();
  }));
  main.replaceChildren(el("h1", {}, t("Dieses Gerät koppeln", "Pair this device")), form);
  (code ? nameInput : codeInput).focus();
}

function showDevice(me) {
  const open = el("button", { className: "main" }, t("Öffnen", "Open"));
  const leave = el("button", {}, t("Dieses Gerät abmelden", "Unpair this device"));
  const error = errorLine();
  open.addEventListener("click", goOn);
  leave.addEventListener("click", doing(leave, error, async () => {
    await ask("POST", "/api/access/leave");
    showPairing("");
  }));
  main.replaceChildren(el("h1", {}, me.device.name), el("p", {}, t("Gekoppelt, darf ", "Paired, may ") + levels[me.level] + "."), open, leave, error);
}

async function showComputer(me) {
  const heading = el("h1", {}, t("Telefon oder Tablet koppeln", "Pair a phone or tablet"));
  if (!me.network) return main.replaceChildren(heading, el("p", {}, words.NETWORK_OFF));
  const { items } = await ask("GET", "/api/access/addresses");
  const home = t("zu Hause", "at home");
  const kinds = { vpn: t("VPN: zu Hause und unterwegs", "VPN: at home and away"), wifi: t("WLAN: ", "Wi-Fi: ") + home, lan: t("Heimnetz: ", "home network: ") + home, tls: "https", other: "" };
  const address = el("select", { id: "address" }, ...items.map((one) => el("option", { value: one.address }, [kinds[one.kind], one.address, one.interface].filter(Boolean).join(" · "))));
  const level = el("select", { id: "level" }, el("option", { value: "view" }, levels.view), el("option", { value: "operate" }, levels.operate));
  const ki = el("input", { type: "checkbox", checked: true });
  const kiLabel = el("label", { className: "check", hidden: true }, ki, t("darf die KI fragen (kostet dein Guthaben)", "may ask the AI (spends your credit)"));
  level.addEventListener("change", () => (kiLabel.hidden = level.value !== "operate"));
  kiLabel.hidden = true;
  const button = el("button", { className: "main" }, t("Code erzeugen", "Make a code"));
  const error = errorLine();
  const shown = el("div", {});
  const list = el("ul", {});
  const listError = errorLine();
  const refresh = async () => {
    const devices = (await ask("GET", "/api/access/devices")).items;
    list.replaceChildren(...devices.map((one) => {
      const revoke = el("button", {}, t("Widerrufen", "Revoke"));
      revoke.addEventListener("click", doing(revoke, listError, async () => {
        await ask("DELETE", `/api/access/devices/${one.id}`);
        await refresh();
      }));
      const seen = new Date(one.last_seen_at).toLocaleString();
      return el("li", {}, el("span", {}, one.name, el("br"), el("span", { className: "soft" }, `${levels[one.level]}${one.ki ? " + KI" : ""} · ${seen}`)), revoke);
    }));
    if (!devices.length) list.replaceChildren(el("li", { className: "soft" }, t("Noch keine.", "None yet.")));
  };
  button.addEventListener("click", doing(button, error, async () => {
    const made = await ask("POST", "/api/access/codes", { level: level.value, address: address.value, ki: ki.checked });
    const note = el("p", { className: "soft" }, t("Gilt einmal und 5 Minuten. Auf dem Gerät öffnen:", "Good once and for 5 minutes. Open on the device:"));
    shown.replaceChildren(el("p", { className: "code" }, made.code), note, el("p", { className: "url" }, made.url));
  }));
  main.replaceChildren(heading,
    ...(items.length ? [] : [el("p", { className: "error" }, t("Keine Adresse gefunden. TILE_COMPILE_PUBLIC_ADDRESSES setzen.", "No address found. Set TILE_COMPILE_PUBLIC_ADDRESSES."))]),
    el("label", { htmlFor: "address" }, t("Adresse", "Address")), address, el("label", { htmlFor: "level" }, t("Das Gerät darf", "The device may")), level, kiLabel, button, error, shown,
    el("h2", {}, t("Gekoppelte Geräte", "Paired devices")), list, listError);
  button.disabled = !items.length;
  await refresh();
  setInterval(() => refresh().catch(() => {}), 5000);
}

async function start() {
  // What stands behind the # never leaves the browser, and doesn't stay in its history.
  const hash = new URLSearchParams(location.hash.slice(1));
  history.replaceState(null, "", location.pathname);
  try {
    if (hash.get("owner")) await ask("POST", "/api/access/owner", { key: hash.get("owner") });
    const me = await ask("GET", "/api/access/me");
    if (me.level === "local") await showComputer(me);
    else if (me.device && !hash.get("code")) showDevice(me);
    else showPairing(hash.get("code") ?? "");
  } catch (failure) {
    const error = errorLine();
    error.textContent = failure.message;
    main.replaceChildren(el("h1", {}, "Tile Compile"), error);
  }
}
addEventListener("hashchange", () => location.hash && start());
start();
)JS";
