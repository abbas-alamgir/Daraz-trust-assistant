/* Background logic (service worker): talks to the local API on behalf of the content script.
 * SECURITY: only local servers are allowed (127.0.0.1 / localhost); only messages from this extension are answered;
 * responses are size-limited and shape-checked before they reach the page. */
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  root.DarazTrust = Object.assign(root.DarazTrust || {}, api);
})(typeof self !== "undefined" ? self : globalThis, function (root) {
  const DEFAULTS = { backendUrl: "http://127.0.0.1:8000", rememberReviewers: true, useRelatedPrices: false };
  const LOCAL_HOSTS = new Set(["127.0.0.1", "localhost"]);
  const MAX_RESPONSE_CHARS = 2000000;
  const TIMEOUT_MS = 25000;

  /** Returns the clean origin ("http://127.0.0.1:8000") or null if the address is not an allowed local server. */
  function validBackend(value) {
    try {
      const u = new URL(String(value).trim());
      if (!["http:", "https:"].includes(u.protocol) || !LOCAL_HOSTS.has(u.hostname) || u.username || u.password) return null;
      return u.origin;
    } catch (e) { return null; }
  }

  function explain(status, bodyText) {
    if (status === 400) return "The server refused the request (host not allowed).";
    if (status === 413) return "Too much data for the server (request too large).";
    if (status === 422) return "The server rejected the data it was sent: " + String(bodyText || "").replace(/\s+/g, " ").slice(0, 200);
    if (status >= 500) return "The server failed while analyzing (error " + status + "). See its console for details.";
    return "The server answered with error " + status + ".";
  }

  async function callApi(fetchImpl, origin, path, init) {
    const ctl = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = ctl ? setTimeout(() => ctl.abort(), TIMEOUT_MS) : null;
    try {
      const res = await fetchImpl(origin + path, Object.assign({ signal: ctl && ctl.signal, credentials: "omit", cache: "no-store" }, init));
      const text = await res.text();
      if (text.length > MAX_RESPONSE_CHARS) return { ok: false, error: "The server's answer was unexpectedly large and was ignored." };
      if (!res.ok) return { ok: false, error: explain(res.status, text) };
      try { return { ok: true, json: JSON.parse(text) }; } catch (e) { return { ok: false, error: "The server's answer was not valid JSON." }; }
    } catch (e) {
      const aborted = e && e.name === "AbortError";
      return { ok: false, error: aborted ? "The server took too long to answer." : `Cannot reach the local server at ${origin}. Is it running? (start it with scripts\\run_backend.ps1)` };
    } finally { if (timer) clearTimeout(timer); }
  }

  const looksLikeReport = (r) => !!r && typeof r === "object" && typeof r.assessment === "string" && Array.isArray(r.module_contributions);

  /** Handles one message; returns the response object. */
  async function handle(message, deps) {
    const settings = Object.assign({}, DEFAULTS, await deps.getSettings());
    const origin = validBackend(settings.backendUrl);
    if (!origin) return { ok: false, error: "The server address in the options is not allowed: only http://127.0.0.1 or http://localhost addresses can be used." };
    if (!message || typeof message !== "object") return { ok: false, error: "Bad message." };

    if (message.type === "HEALTH") {
      const r = await callApi(deps.fetch, origin, "/api/v1/health", { method: "GET" });
      return r.ok ? { ok: true, status: r.json && r.json.status === "ok" ? "ok" : "unexpected", origin } : r;
    }
    if (message.type === "ANALYZE") {
      if (!message.payload || typeof message.payload !== "object" || !message.payload.product) return { ok: false, error: "Nothing to analyze." };
      const body = JSON.stringify(message.payload);
      if (body.length > 2500000) return { ok: false, error: "The page data is too large to send." };
      const r = await callApi(deps.fetch, origin, "/api/v1/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body });
      if (!r.ok) return r;
      return looksLikeReport(r.json) ? { ok: true, report: r.json } : { ok: false, error: "Unexpected answer from the server (is it the Daraz Trust Assistant?)." };
    }
    return { ok: false, error: "Unknown request." };
  }

  /** Wires the handler into chrome.runtime (used by background.js). */
  function register(chromeApi) {
    chromeApi.runtime.onMessage.addListener((message, sender, sendResponse) => {
      if (!sender || sender.id !== chromeApi.runtime.id) return false; // ignore other extensions and web pages
      handle(message, {
        fetch: (...a) => fetch(...a),
        getSettings: () => new Promise((res) => chromeApi.storage.local.get(DEFAULTS, res)),
      }).then(sendResponse, (e) => sendResponse({ ok: false, error: "Internal error: " + (e && e.message) }));
      return true; // answer asynchronously
    });
  }

  return { DEFAULTS, validBackend, handle, register };
});
