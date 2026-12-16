const test = require("node:test");
const assert = require("node:assert");
const B = require("../src/background_core.js");
const { report } = require("./helpers.js");

const settings = (over) => async () => Object.assign({}, B.DEFAULTS, over || {});
const resp = (status, body) => ({ ok: status >= 200 && status < 300, status, text: async () => (typeof body === "string" ? body : JSON.stringify(body)) });
const deps = (fetchImpl, over) => ({ fetch: fetchImpl, getSettings: settings(over) });
const PAYLOAD = { product: { name: "p", url: "https://www.daraz.pk/products/a-i1.html" }, reviews: [] };

test("validBackend accepts only local servers", () => {
  assert.strictEqual(B.validBackend("http://127.0.0.1:8000"), "http://127.0.0.1:8000");
  assert.strictEqual(B.validBackend("http://localhost:9000/some/path"), "http://localhost:9000");
  assert.strictEqual(B.validBackend("https://localhost:8443"), "https://localhost:8443");
  for (const bad of ["https://evil.example", "http://127.0.0.1.evil.example", "http://evil.example@127.0.0.1", "http://user:pw@127.0.0.1:8000",
    "http://192.168.1.5:8000", "http://10.0.0.1", "javascript:alert(1)", "ftp://127.0.0.1", "", null, "127.0.0.1:8000"]) {
    assert.strictEqual(B.validBackend(bad), null, String(bad));
  }
});

test("ANALYZE returns the report and posts JSON without cookies", async () => {
  let seen;
  const r = await B.handle({ type: "ANALYZE", payload: PAYLOAD }, deps(async (url, init) => { seen = { url, init }; return resp(200, report("clean")); }));
  assert.strictEqual(r.ok, true);
  assert.strictEqual(r.report.assessment, report("clean").assessment);
  assert.strictEqual(seen.url, "http://127.0.0.1:8000/api/v1/analyze");
  assert.strictEqual(seen.init.method, "POST");
  assert.strictEqual(seen.init.credentials, "omit");
  assert.strictEqual(seen.init.headers["Content-Type"], "application/json");
});

test("HEALTH", async () => {
  assert.deepStrictEqual(await B.handle({ type: "HEALTH" }, deps(async () => resp(200, { status: "ok" }))), { ok: true, status: "ok", origin: "http://127.0.0.1:8000" });
  assert.strictEqual((await B.handle({ type: "HEALTH" }, deps(async () => resp(200, { status: "weird" })))).status, "unexpected");
});

test("a non-local server address in the settings is refused before any request", async () => {
  let called = false;
  const r = await B.handle({ type: "ANALYZE", payload: PAYLOAD }, deps(async () => { called = true; return resp(200, {}); }, { backendUrl: "https://evil.example" }));
  assert.strictEqual(r.ok, false);
  assert.match(r.error, /not allowed/);
  assert.strictEqual(called, false);
});

test("errors are turned into readable messages", async () => {
  const msg = async (fetchImpl, message) => (await B.handle(message || { type: "ANALYZE", payload: PAYLOAD }, deps(fetchImpl))).error;
  assert.match(await msg(async () => { throw new TypeError("Failed to fetch"); }), /Cannot reach the local server/);
  assert.match(await msg(async () => { const e = new Error("x"); e.name = "AbortError"; throw e; }), /too long/);
  assert.match(await msg(async () => resp(422, { detail: [{ msg: "bad" }] })), /rejected the data/);
  assert.match(await msg(async () => resp(400, "Invalid host header")), /host not allowed/);
  assert.match(await msg(async () => resp(413, "")), /too large/i);
  assert.match(await msg(async () => resp(500, "boom")), /error 500/);
  assert.match(await msg(async () => resp(200, "<html>not json</html>")), /not valid JSON/);
  assert.match(await msg(async () => resp(200, { hello: "world" })), /Unexpected answer/);
  assert.match(await msg(async () => resp(200, "x".repeat(2000001))), /unexpectedly large/);
});

test("bad messages are refused", async () => {
  const d = deps(async () => resp(200, {}));
  for (const m of [null, "x", { type: "ANALYZE" }, { type: "ANALYZE", payload: {} }, { type: "DELETE_EVERYTHING" }]) assert.strictEqual((await B.handle(m, d)).ok, false);
});

test("a payload that is too large is not sent", async () => {
  let called = false;
  const r = await B.handle({ type: "ANALYZE", payload: { product: { name: "p", url: "u" }, junk: "x".repeat(2600000) } }, deps(async () => { called = true; return resp(200, {}); }));
  assert.strictEqual(r.ok, false); assert.strictEqual(called, false);
});

test("register answers only messages from this extension", async () => {
  let listener;
  const chromeApi = { runtime: { id: "me", onMessage: { addListener: (f) => { listener = f; } } }, storage: { local: { get: (d, cb) => cb(d) } } };
  B.register(chromeApi);
  let answered = false;
  assert.strictEqual(listener({ type: "HEALTH" }, { id: "someone-else" }, () => { answered = true; }), false);
  assert.strictEqual(listener({ type: "HEALTH" }, undefined, () => { answered = true; }), false);
  assert.strictEqual(answered, false);
  assert.strictEqual(listener({ type: "HEALTH" }, { id: "me" }, () => {}), true); // will answer asynchronously
});
