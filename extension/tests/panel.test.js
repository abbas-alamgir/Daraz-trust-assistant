const test = require("node:test");
const assert = require("node:assert");
const { JSDOM } = require("jsdom");
const Panel = require("../src/panel.js");
const { report } = require("./helpers.js");

const doc = () => new JSDOM("<!doctype html><body></body>").window.document;
const render = (rep) => { const d = doc(); const box = d.createElement("div"); Panel.renderReport(d, box, rep); return box; };

test("a real suspicious report is shown with level, summary, modules and evidence", () => {
  const box = render(report("suspicious_everything"));
  assert.match(box.textContent, /Very high risk/);
  assert.ok(box.querySelector(".badge.lvl-veryhigh"));
  assert.strictEqual(box.querySelectorAll(".mod").length, 4);
  assert.ok(box.querySelectorAll(".ev").length >= 3);
  assert.match(box.textContent, /not proof of fraud/i);
  assert.ok(box.querySelector("details")); // limitations
});

test("a clean report is green; a thin one says it was not assessed and is not low risk", () => {
  assert.ok(render(report("clean")).querySelector(".badge.lvl-low"));
  const thin = render(report("product_page_only"));
  assert.ok(thin.querySelector(".badge.lvl-insufficient"));
  assert.match(thin.textContent, /not assessed/);
  assert.match(thin.textContent, /not treated as low risk/);
});

test("hostile strings from the server are text, never markup", () => {
  const evil = '<img src=x onerror="alert(1)"><script>alert(2)</script>';
  const box = render({ assessment: evil, overall_risk_score: 0.5, information_completeness: 1, summary: evil,
    module_contributions: [{ module: evil, available: true, concern: 0.5, weight: 1 }],
    evidence: [{ severity: evil, description: "[observed] " + evil }], limitations: [evil] });
  assert.strictEqual(box.querySelectorAll("img, script, iframe, a").length, 0);
  assert.ok(box.textContent.includes("<img src=x"));
  assert.ok(box.querySelector(".ev.low")); // unknown severity falls back to low
});

test("missing or wrong-typed fields never throw", () => {
  for (const rep of [null, undefined, {}, [], "text", { assessment: 5, module_contributions: "x", evidence: 3, limitations: {} },
    { module_contributions: [null, 3, { module: "seller" }], evidence: [null, "x", {}] }]) {
    assert.doesNotThrow(() => render(rep));
  }
  assert.match(render(null).textContent, /unreadable/);
});

test("the concern bar is clamped to 0-100%", () => {
  const box = render({ assessment: "x", module_contributions: [{ module: "seller", available: true, concern: 9, weight: 0.3 }, { module: "reviews", available: true, concern: -4, weight: 0.3 }] });
  const widths = Array.from(box.querySelectorAll(".bar > div")).map((e) => e.style.width);
  assert.deepStrictEqual(widths, ["100%", "0%"]);
});

test("createPanel builds a closed shadow root with a button and a card, and wires the handlers", () => {
  const d = doc();
  let got = null;
  const c = Panel.createPanel(d, { onAnalyze: (t) => { got = t; } }, { backendLabel: "http://127.0.0.1:8000" });
  d.body.appendChild(c.host);
  assert.strictEqual(c.host.shadowRoot, null); // closed: the page cannot reach into it
  assert.ok(c.shadow.querySelector(".fab") && c.shadow.querySelector(".card"));
  assert.strictEqual(c.isOpen(), false);
  c.open();
  assert.strictEqual(c.isOpen(), true);
  c.shadow.querySelector("input").value = "2300 2500";
  c.shadow.querySelector(".primary").click();
  assert.strictEqual(got, "2300 2500");
  c.setReviewCount(7); c.showError("boom"); c.setBusy(true);
  assert.match(c.shadow.textContent, /Reviews read on this page: 7/);
  assert.match(c.shadow.textContent, /boom/);
  assert.ok(c.shadow.querySelector(".primary").disabled);
  c.setDiagnostics([{ field: "price", found: true, via: "selector x", detail: "2499" }, { field: "specs", found: false, via: "not found" }]);
  assert.strictEqual(c.shadow.querySelectorAll("details ul li").length, 2);
  c.destroy();
  assert.strictEqual(d.getElementById("daraz-trust-host"), null);
});
