/* The in-page panel (button + report card). Rendered inside a closed Shadow DOM so the page's CSS and scripts cannot touch it.
 * SECURITY: every string from the server or the page is inserted with textContent. There is NO innerHTML anywhere. */
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  root.DarazTrust = Object.assign(root.DarazTrust || {}, api);
})(typeof self !== "undefined" ? self : globalThis, function (root) {
  const CSS = `
:host { all: initial; }
* { box-sizing: border-box; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.fab { background: #1a56db; color: #fff; border: 0; border-radius: 22px; padding: 10px 16px; font-size: 14px; font-weight: 600; cursor: pointer; box-shadow: 0 2px 10px rgba(0,0,0,.3); }
.fab:hover { background: #1647b4; }
.card { width: 372px; max-height: 80vh; overflow: auto; background: #fff; color: #1f2937; border-radius: 12px; box-shadow: 0 6px 28px rgba(0,0,0,.35); font-size: 13px; line-height: 1.4; }
.head { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; background: #1a56db; color: #fff; border-radius: 12px 12px 0 0; font-weight: 600; }
.head button { background: none; border: 0; color: #fff; font-size: 20px; cursor: pointer; line-height: 1; }
.body { padding: 12px 14px; }
.muted { color: #6b7280; font-size: 12px; }
.row { margin: 8px 0; }
label { display: block; font-size: 12px; color: #374151; margin-bottom: 3px; }
input[type=text] { width: 100%; padding: 6px 8px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 13px; }
.primary { width: 100%; background: #1a56db; color: #fff; border: 0; border-radius: 8px; padding: 9px; font-size: 14px; font-weight: 600; cursor: pointer; }
.primary:disabled { background: #9ca3af; cursor: wait; }
.err { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; border-radius: 8px; padding: 8px 10px; margin: 8px 0; }
.badge { border-radius: 10px; padding: 10px 12px; color: #fff; font-weight: 700; font-size: 16px; }
.badge small { display: block; font-weight: 400; font-size: 12px; opacity: .92; margin-top: 2px; }
.lvl-low { background: #15803d; } .lvl-moderate { background: #b45309; } .lvl-high { background: #c2410c; }
.lvl-veryhigh { background: #b91c1c; } .lvl-insufficient { background: #4b5563; }
.mod { margin: 7px 0; } .mod .top { display: flex; justify-content: space-between; font-size: 12px; }
.bar { height: 7px; background: #e5e7eb; border-radius: 4px; overflow: hidden; margin-top: 3px; } .bar > div { height: 100%; background: #1a56db; }
.bar.high > div { background: #b91c1c; } .bar.mid > div { background: #b45309; }
.ev { margin: 6px 0; padding: 6px 8px; border-left: 4px solid #9ca3af; background: #f9fafb; border-radius: 4px; }
.ev.high { border-color: #b91c1c; } .ev.medium { border-color: #b45309; } .ev.low { border-color: #9ca3af; }
.tag { font-size: 10px; text-transform: uppercase; letter-spacing: .04em; color: #6b7280; margin-right: 6px; }
h4 { margin: 12px 0 4px; font-size: 13px; }
details { margin-top: 10px; } summary { cursor: pointer; font-weight: 600; font-size: 12px; }
ul { margin: 4px 0 0 16px; padding: 0; } li { margin: 2px 0; }
.ok { color: #15803d; } .no { color: #b91c1c; }
`;
  const MODULE_NAMES = { seller: "Seller", reviews: "Reviews", product: "Listing", graph: "Reviewer network" };
  const TAGS = /^\[(observed|model-derived|data gap|engine)\]\s*/i;

  function el(doc, tag, cls, text) {
    const e = doc.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = String(text);
    return e;
  }
  const clip = (s, n) => { s = String(s == null ? "" : s); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
  const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);

  function levelClass(assessment) {
    const a = String(assessment || "").toLowerCase();
    return a.startsWith("very high") ? "lvl-veryhigh" : a.startsWith("high") ? "lvl-high" : a.startsWith("moderate") ? "lvl-moderate"
      : a.startsWith("low") ? "lvl-low" : "lvl-insufficient";
  }

  /** Why a module was not assessed: first data-gap line or first limitation of that module's result. */
  function reasonFor(report, key) {
    const m = report && report[key];
    if (!m) return "no result";
    const gap = (m.evidence || []).find((e) => e && /\[data gap\]/.test(e.description || ""));
    if (gap) return clip(String(gap.description).replace(TAGS, ""), 160);
    if (m.limitations && m.limitations[0]) return clip(m.limitations[0], 160);
    return "not enough data on this page";
  }

  /** Fills `box` with the report. Safe against missing fields and hostile strings. */
  function renderReport(doc, box, report) {
    box.textContent = "";
    if (!report || typeof report !== "object") { box.appendChild(el(doc, "div", "err", "The server sent an unreadable answer.")); return; }

    const badge = el(doc, "div", "badge " + levelClass(report.assessment), clip(report.assessment || "No assessment", 80));
    const score = num(report.overall_risk_score), info = num(report.information_completeness);
    badge.appendChild(el(doc, "small", "", (score != null ? `Score ${score.toFixed(2)} (0 = unremarkable, 1 = very unusual)` : "No score") +
      (info != null ? ` · information available ${Math.round(info * 100)}%` : "")));
    box.appendChild(badge);
    if (report.summary) box.appendChild(el(doc, "p", "", clip(report.summary, 700)));

    box.appendChild(el(doc, "h4", "", "How each check contributed"));
    (Array.isArray(report.module_contributions) ? report.module_contributions : []).forEach((c) => {
      if (!c || typeof c !== "object") return;
      const row = el(doc, "div", "mod");
      const top = el(doc, "div", "top");
      top.appendChild(el(doc, "span", "", MODULE_NAMES[c.module] || clip(c.module, 30)));
      const concern = num(c.concern);
      top.appendChild(el(doc, "span", "muted", c.available && concern != null ? `concern ${concern.toFixed(2)} · weight ${Math.round((num(c.weight) || 0) * 100)}%` : "not assessed"));
      row.appendChild(top);
      if (c.available && concern != null) {
        const bar = el(doc, "div", "bar " + (concern >= 0.75 ? "high" : concern >= 0.4 ? "mid" : ""));
        const fill = el(doc, "div");
        fill.style.width = Math.max(0, Math.min(100, concern * 100)) + "%";
        bar.appendChild(fill);
        row.appendChild(bar);
      } else {
        row.appendChild(el(doc, "div", "muted", reasonFor(report, c.module) + " (not treated as low risk)"));
      }
      box.appendChild(row);
    });

    const evs = (Array.isArray(report.evidence) ? report.evidence : []).filter((e) => e && typeof e === "object").slice(0, 8);
    if (evs.length) {
      box.appendChild(el(doc, "h4", "", "Why"));
      evs.forEach((e) => {
        const sev = ["high", "medium", "low"].includes(e.severity) ? e.severity : "low";
        const d = String(e.description || "");
        const tag = d.match(TAGS);
        const item = el(doc, "div", "ev " + sev);
        if (tag) item.appendChild(el(doc, "span", "tag", tag[1]));
        item.appendChild(doc.createTextNode(clip(d.replace(TAGS, ""), 320)));
        box.appendChild(item);
      });
    }
    if (Array.isArray(report.limitations) && report.limitations.length) {
      const det = el(doc, "details");
      det.appendChild(el(doc, "summary", "", "Limitations of this assessment"));
      const ul = el(doc, "ul");
      report.limitations.slice(0, 8).forEach((l) => ul.appendChild(el(doc, "li", "", clip(l, 400))));
      det.appendChild(ul);
      box.appendChild(det);
    }
    box.appendChild(el(doc, "p", "muted", "Unusual patterns are not proof of fraud. Always use your own judgement."));
  }

  function renderDiagnostics(doc, box, diagnostics) {
    box.textContent = "";
    (Array.isArray(diagnostics) ? diagnostics : []).forEach((d) => {
      const li = el(doc, "li");
      li.appendChild(el(doc, "span", d.found ? "ok" : "no", d.found ? "✓ " : "✗ "));
      li.appendChild(doc.createTextNode(`${clip(d.field, 40)} · ${clip(d.via, 60)}${d.detail ? " · " + clip(d.detail, 120) : ""}`));
      box.appendChild(li);
    });
  }

  /** handlers: { onAnalyze(comparablesText) }.  opts: { backendLabel }  Returns a controller. */
  function createPanel(doc, handlers, opts) {
    opts = opts || {};
    const host = doc.createElement("div");
    host.id = "daraz-trust-host";
    host.style.cssText = "all: initial; position: fixed; right: 16px; bottom: 16px; z-index: 2147483647;";
    const shadow = host.attachShadow({ mode: "closed" });
    try {
      const sheet = new root.CSSStyleSheet();
      sheet.replaceSync(CSS);
      shadow.adoptedStyleSheets = [sheet]; // constructed stylesheets are not blocked by a page's style CSP
    } catch (e) {
      const st = doc.createElement("style");
      st.textContent = CSS;
      shadow.appendChild(st);
    }

    const fab = el(doc, "button", "fab", "Trust check");
    fab.type = "button";
    const card = el(doc, "div", "card");
    card.hidden = true;
    const head = el(doc, "div", "head");
    head.appendChild(el(doc, "span", "", "Daraz Trust Assistant"));
    const close = el(doc, "button", "", "×");
    close.type = "button"; close.setAttribute("aria-label", "Close");
    head.appendChild(close);
    const body = el(doc, "div", "body");
    const status = el(doc, "div", "muted", "Nothing has been sent yet. Click Analyze to check this product.");
    const readCount = el(doc, "div", "muted", "Reviews read on this page: 0");
    const rowC = el(doc, "div", "row");
    rowC.appendChild(el(doc, "label", "", "Prices of 4+ similar listings (optional, improves the price check)"));
    const comps = el(doc, "input"); comps.type = "text"; comps.placeholder = "e.g. 2300 2500 2700 2600";
    comps.setAttribute("aria-label", "Prices of similar listings");
    rowC.appendChild(comps);
    const go = el(doc, "button", "primary", "Analyze this product"); go.type = "button";
    const err = el(doc, "div", "err"); err.hidden = true;
    const out = el(doc, "div");
    const det = el(doc, "details");
    det.appendChild(el(doc, "summary", "", "What was read from this page"));
    const diagList = el(doc, "ul");
    det.appendChild(diagList);
    const foot = el(doc, "p", "muted", `Sent only to ${opts.backendLabel || "your local server"} when you click Analyze. Reviewer names are hashed in your browser.`);
    [status, readCount, rowC, go, err, out, det, foot].forEach((n) => body.appendChild(n));
    card.appendChild(head); card.appendChild(body);
    shadow.appendChild(fab); shadow.appendChild(card);

    const open = () => { card.hidden = false; fab.hidden = true; };
    const closeFn = () => { card.hidden = true; fab.hidden = false; };
    fab.addEventListener("click", open);
    close.addEventListener("click", closeFn);
    go.addEventListener("click", () => handlers.onAnalyze(comps.value));

    return {
      host, shadow, open, close: closeFn,
      isOpen: () => !card.hidden,
      setStatus: (t) => { status.textContent = String(t); },
      setReviewCount: (n) => { readCount.textContent = `Reviews read on this page: ${n}`; },
      setBusy: (b) => { go.disabled = !!b; go.textContent = b ? "Analyzing…" : "Analyze this product"; },
      showError: (m) => { err.textContent = clip(m, 400); err.hidden = !m; },
      showReport: (r) => { err.hidden = true; renderReport(doc, out, r); },
      clearReport: () => { out.textContent = ""; },
      setDiagnostics: (d) => renderDiagnostics(doc, diagList, d),
      setBackendLabel: (t) => { foot.textContent = `Sent only to ${t} when you click Analyze. Reviewer names are hashed in your browser.`; },
      destroy: () => host.remove(),
    };
  }

  return { createPanel, renderReport, renderDiagnostics };
});
