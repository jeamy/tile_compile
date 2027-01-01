// js/api/client.js – ApiClient (aus GUI2 migriert, 1:1)

import { t } from "../i18n/i18n.js";

/** What a paired phone or tablet may not do, in the words of the person; "" for any other answer (docs/api/v4_access_de.md). */
export function accessMessage(payload) {
  const error = payload?.error;
  if (error?.code === "ACCESS_LEVEL" && error.details?.needed === "operate") {
    return t("ui.error.access_operate", "Dieses Gerät darf nur ansehen. Zum Bedienen am Rechner selbst unter /pair/ mit „bedienen“ neu koppeln.");
  }
  if (error?.code === "ACCESS_LEVEL") return t("ui.error.access_local", "Das geht nur am Rechner selbst, nicht von einem gekoppelten Gerät.");
  if (error?.code === "ACCESS_KI") return t("ui.error.access_ki", "Dieses Gerät darf die KI nicht benutzen. Das lässt sich am Rechner selbst einschalten.");
  if (error?.code === "PROGRAM_PATH_LOCAL_ONLY") {
    return t("ui.error.access_program", "Welche Programme laufen, lässt sich nur am Rechner selbst ändern. Nichts wurde gespeichert oder gestartet.");
  }
  if (error?.code === "ACCESS_REQUIRED") return t("ui.error.access_required", "Dieses Gerät ist nicht mehr gekoppelt. Bitte unter /pair/ neu koppeln.");
  return "";
}

class ApiClient {
  constructor(baseUrl = "/") {
    this.setBase(baseUrl);
  }

  setBase(baseUrl) {
    const raw = String(baseUrl || "/").trim();
    this.baseUrl = raw.endsWith("/") ? raw.slice(0, -1) : raw;
    if (this.baseUrl === "") this.baseUrl = "";
  }

  async get(path, opts) {
    return this._request("GET", path, undefined, opts);
  }

  async post(path, body, opts) {
    return this._request("POST", path, body, opts);
  }

  async patch(path, body) {
    return this._request("PATCH", path, body);
  }

  ws(path, onEvent, onError) {
    const wsUrl = this._toWsUrl(path);
    const socket = new WebSocket(wsUrl);
    socket.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        onEvent(data);
      } catch (err) {
        onError?.(err);
      }
    };
    socket.onerror = (ev) => onError?.(ev);
    return socket;
  }

  httpUrl(path) {
    return this._toHttpUrl(path);
  }

  wsUrl(path) {
    return this._toWsUrl(path);
  }

  async _request(method, path, body, opts = {}) {
    const url = this._toHttpUrl(path);
    const controller = new AbortController();
    let timeoutId = null;
    if (opts.timeoutMs) {
      timeoutId = setTimeout(() => controller.abort(), opts.timeoutMs);
    }
    try {
      const resp = await fetch(url, {
        method,
        headers: { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: opts.timeoutMs ? controller.signal : undefined,
      });

      let payload = null;
      const txt = await resp.text();
      if (txt) {
        try {
          payload = JSON.parse(txt);
        } catch {
          payload = { raw: txt };
        }
      }

      if (!resp.ok) {
        const access = accessMessage(payload);
        const message = access || payload?.message || payload?.error?.message || payload?.detail?.error?.message || `HTTP ${resp.status}`;
        const e = new Error(message);
        e.status = resp.status;
        // Pages that read the answer themselves find the same words there.
        if (access) payload.error.message = access;
        e.payload = payload;
        throw e;
      }
      return payload;
    } finally {
      if (timeoutId) clearTimeout(timeoutId);
    }
  }

  _toHttpUrl(path) {
    const p = path.startsWith("/") ? path : `/${path}`;
    if (this.baseUrl === "") return p;
    return `${this.baseUrl}${p}`;
  }

  _toWsUrl(path) {
    const http = this._toHttpUrl(path);
    if (http.startsWith("http://")) return `ws://${http.slice(7)}`;
    if (http.startsWith("https://")) return `wss://${http.slice(8)}`;
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    return `${proto}://${window.location.host}${http}`;
  }
}

export const api = new ApiClient();

// The backend serves this page below /ui/, on whatever port (--port, HOST_PORT of Docker): then it is the same
// origin. Elsewhere, from a local dev server over plain HTTP, the backend is taken to be on 8080; it lets that
// page in only with TILE_COMPILE_ALLOWED_ORIGINS. HTTPS pages (workspace gateway) must stay same-origin, since
// an http:// API call is blocked as mixed content.
const servedByBackend = /^\/ui(\/|$)/.test(window.location.pathname || "");
if (!servedByBackend && window.location.protocol === "http:" && window.location.port && window.location.port !== "8080") {
  api.setBase(`http://${window.location.hostname}:8080`);
}
