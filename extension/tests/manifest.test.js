// Static security audit of the extension package.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, "manifest.json"), "utf8"));
const read = (f) => fs.readFileSync(path.join(ROOT, f), "utf8");
const SOURCES = ["background.js", "popup.js", "options.js", ...fs.readdirSync(path.join(ROOT, "src")).map((f) => "src/" + f)];

test("Manifest V3 with the smallest useful permissions", () => {
  assert.strictEqual(manifest.manifest_version, 3);
  assert.deepStrictEqual(manifest.permissions, ["storage"]);
  assert.deepStrictEqual(manifest.host_permissions, ["http://127.0.0.1/*", "http://localhost/*"]);
  assert.deepStrictEqual(manifest.content_scripts.map((c) => c.matches), [["https://*.daraz.pk/*"]]);
  for (const bad of ["<all_urls>", "tabs", "webRequest", "cookies", "history", "downloads", "scripting", "activeTab"]) {
    assert.ok(!JSON.stringify(manifest).includes(`"${bad}"`), bad);
  }
  for (const key of ["externally_connectable", "web_accessible_resources", "content_security_policy", "optional_permissions", "optional_host_permissions"]) assert.ok(!(key in manifest), key);
  assert.strictEqual(manifest.content_scripts[0].all_frames, false);
});

test("every file the manifest names exists", () => {
  const files = [...manifest.content_scripts[0].js, manifest.background.service_worker, manifest.action.default_popup, manifest.options_page, ...Object.values(manifest.icons)];
  files.forEach((f) => assert.ok(fs.existsSync(path.join(ROOT, f)), f));
});

test("no dynamic code execution and no HTML injection anywhere", () => {
  for (const f of SOURCES) {
    const code = read(f);
    for (const bad of [/\beval\s*\(/, /new\s+Function\s*\(/, /\.innerHTML/, /\.outerHTML/, /insertAdjacentHTML/, /document\.write/, /setTimeout\s*\(\s*["'`]/, /importScripts\s*\(\s*["']https?:/]) {
      assert.ok(!bad.test(code), `${f} matches ${bad}`);
    }
  }
});

test("HTML pages load only local scripts and contain no inline script or handler", () => {
  for (const f of ["popup.html", "options.html"]) {
    const html = read(f);
    for (const m of html.matchAll(/<script\b([^>]*)>/gi)) assert.match(m[1], /src="(?!https?:|\/\/)[^"]+"/, f);
    assert.ok(!/<script\b[^>]*>[^<]+<\/script>/i.test(html.replace(/<script\b[^>]*src=[^>]*><\/script>/gi, "")), "inline script in " + f);
    assert.ok(!/\son[a-z]+\s*=/i.test(html), "inline event handler in " + f);
    assert.ok(!/(href|src)="https?:/i.test(html), "remote resource in " + f);
  }
});

test("the only network call is the fetch to the validated local server", () => {
  const calls = SOURCES.filter((f) => /\bfetch\s*\(|XMLHttpRequest|WebSocket|sendBeacon/.test(read(f)));
  assert.deepStrictEqual(calls, ["src/background_core.js"]);
});
