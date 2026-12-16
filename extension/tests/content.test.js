// End-to-end run of the content script in jsdom with a mocked chrome.* API.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { webcrypto } = require("node:crypto");
const { JSDOM } = require("jsdom");
const { readFixture, report } = require("./helpers.js");

const SRC = path.join(__dirname, "..", "src");
const SCRIPTS = ["config.js", "parse.js", "extract.js", "request.js", "panel.js", "content.js"];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

const open = [];
test.afterEach(() => { while (open.length) open.pop().close(); });

function boot(url, htmlName, sendMessage, settings) {
  const dom = new JSDOM(readFixture(htmlName), { url, runScripts: "outside-only", pretendToBeVisual: true });
  const w = dom.window;
  open.push(w);
  Object.defineProperty(w, "crypto", { value: webcrypto, configurable: true });
  w.TextEncoder = TextEncoder;
  w.__DARAZ_TRUST_TEST__ = true;
  const sent = [];
  w.chrome = {
    runtime: { lastError: null, sendMessage: (m, cb) => { sent.push(m); Promise.resolve(sendMessage(m)).then(cb); } },
    storage: { local: { get: (d, cb) => cb(Object.assign({}, d, settings || {})) } },
  };
  SCRIPTS.forEach((f) => w.eval(fs.readFileSync(path.join(SRC, f), "utf8")));
  return { w, sent };
}

test("product page: nothing is sent until the user clicks; then the report is shown", async () => {
  const { w, sent } = boot("https://www.daraz.pk/products/leather-bag-i555-s9.html?token=SECRET", "product_page.html", async () => ({ ok: true, report: report("clean") }));
  await wait(50);
  const panel = w.__darazTrustPanel;
  assert.ok(panel, "panel was mounted on a product page");
  assert.strictEqual(sent.length, 0, "no message before the click");

  panel.open();
  panel.shadow.querySelector("input").value = "2300 2500 2700 2600";
  panel.shadow.querySelector(".primary").click();
  await wait(300);

  assert.strictEqual(sent.length, 1);
  const msg = sent[0];
  assert.strictEqual(msg.type, "ANALYZE");
  const body = JSON.stringify(msg.payload);
  for (const secret of ["Mu***d", "SECRET", "token="]) assert.ok(!body.includes(secret), secret);
  assert.strictEqual(msg.payload.product.price, 2499);
  assert.deepStrictEqual(JSON.parse(JSON.stringify(msg.payload.product.comparable_prices)), [2300, 2500, 2700, 2600]); // JSON: arrays made inside jsdom have a different prototype
  assert.strictEqual(msg.payload.reviews.length, 3);
  assert.match(panel.shadow.textContent, /Low risk/);
  assert.match(panel.shadow.textContent, /Reviews read on this page: 3/);
  assert.ok(panel.shadow.querySelectorAll("details ul li").length >= 10, "diagnostics listed");
  assert.ok(!panel.shadow.querySelector(".primary").disabled);
});

test("a server error is shown as a message, not as a crash", async () => {
  const { w } = boot("https://www.daraz.pk/products/leather-bag-i555.html", "product_page.html", async () => ({ ok: false, error: "Cannot reach the local server at http://127.0.0.1:8000." }));
  await wait(50);
  const panel = w.__darazTrustPanel;
  panel.open(); panel.shadow.querySelector(".primary").click();
  await wait(300);
  assert.match(panel.shadow.textContent, /Cannot reach the local server/);
  assert.match(panel.shadow.textContent, /Could not analyze/);
});

test("pages that are not product pages are left alone", async () => {
  const { w, sent } = boot("https://www.daraz.pk/shop/good-shop", "product_page.html", async () => ({ ok: true, report: report("clean") }));
  await wait(50);
  assert.strictEqual(w.__darazTrustPanel, undefined);
  assert.strictEqual(w.document.getElementById("daraz-trust-host"), null);
  assert.strictEqual(sent.length, 0);
});

test("the user's settings reach the request", async () => {
  const { w, sent } = boot("https://www.daraz.pk/products/leather-bag-i555.html", "product_page.html", async () => ({ ok: true, report: report("clean") }), { rememberReviewers: false });
  await wait(50);
  w.__darazTrustPanel.open(); w.__darazTrustPanel.shadow.querySelector(".primary").click();
  await wait(300);
  assert.strictEqual(sent[0].payload.remember_reviewers, false);
});
