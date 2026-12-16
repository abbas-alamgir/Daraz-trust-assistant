// Manual check against a RUNNING server (start it with scripts\run_backend.ps1):   node tests/live_smoke.js
// Sends the fixture page's request through the same background code the extension uses.
const B = require("../src/background_core.js");
const E = require("../src/extract.js");
const R = require("../src/request.js");
const { loadDoc, PRODUCT_URL } = require("./helpers.js");

(async () => {
  const deps = { fetch: (...a) => fetch(...a), getSettings: async () => B.DEFAULTS };
  const health = await B.handle({ type: "HEALTH" }, deps);
  console.log("health  :", JSON.stringify(health));
  if (!health.ok) process.exit(1);
  const payload = await R.buildRequest(E.extractAll(loadDoc("product_page.html"), null, PRODUCT_URL), { manualComparables: [2300, 2500, 2700, 2600], rememberReviewers: false });
  const r = await B.handle({ type: "ANALYZE", payload }, deps);
  if (!r.ok) { console.log("analyze :", r.error); process.exit(1); }
  console.log("analyze :", r.report.assessment, "| score", r.report.overall_risk_score, "| information", r.report.information_completeness);
  console.log(r.report.module_contributions.map((m) => `${m.module}: ${m.available ? "concern " + m.concern : "not assessed"}`).join(" | "));
})();
