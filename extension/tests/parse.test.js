const test = require("node:test");
const assert = require("node:assert");
const P = require("../src/parse.js");

test("parsePrice", () => {
  assert.strictEqual(P.parsePrice("Rs. 1,299"), 1299);
  assert.strictEqual(P.parsePrice("PKR 12,500.50"), 12500.5);
  assert.strictEqual(P.parsePrice("Rs. 500 - Rs. 900"), 500);
  for (const bad of ["free", "", null, undefined]) assert.strictEqual(P.parsePrice(bad), null);
});

test("parsePriceList treats a comma before exactly three digits as a thousands separator", () => {
  assert.deepStrictEqual(P.parsePriceList("2,300 2500; 3100"), [2300, 2500, 3100]);
  assert.deepStrictEqual(P.parsePriceList("2300,2500,2700"), [2300, 2500, 2700]);
  assert.deepStrictEqual(P.parsePriceList("abc"), []);
  assert.deepStrictEqual(P.parsePriceList("0"), []);
});

test("parseCount and parsePercent", () => {
  assert.strictEqual(P.parseCount("1.2K"), 1200);
  assert.strictEqual(P.parseCount("3,456"), 3456);
  assert.strictEqual(P.parseCount("2M"), 2000000);
  assert.strictEqual(P.parseCount("(25)"), 25);
  assert.strictEqual(P.parseCount("x"), null);
  assert.strictEqual(P.parsePercent("88%"), 88);
  assert.strictEqual(P.parsePercent("Positive 99.5 %"), 99.5);
  assert.strictEqual(P.parsePercent("120%"), null);
  assert.strictEqual(P.parsePercent("none"), null);
});

test("parseDate accepts exact dates only", () => {
  const want = "2025-11-19T00:00:00";
  for (const t of ["19 Nov 2025", "19 November 2025", "Nov 19, 2025", "2025-11-19", "19/11/2025"]) assert.strictEqual(P.parseDate(t), want, t);
  for (const t of ["31 Feb 2025", "3 weeks ago", "yesterday", "", null]) assert.strictEqual(P.parseDate(t), null, String(t));
});

test("itemIdFromUrl and canonicalUrl", () => {
  assert.strictEqual(P.itemIdFromUrl("https://www.daraz.pk/products/x-i123-s9.html?a=1"), "daraz:i123");
  assert.strictEqual(P.itemIdFromUrl("https://www.daraz.pk/shop/abc"), null);
  assert.strictEqual(P.canonicalUrl("https://www.daraz.pk/products/x-i1.html?token=SECRET&spm=1#frag"), "https://www.daraz.pk/products/x-i1.html");
  assert.strictEqual(P.canonicalUrl("not a url"), null);
});

test("sha256Hex matches the known vector", async () => {
  assert.strictEqual(await P.sha256Hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
});

test("reviewerId is stable, case-insensitive, short and hides the name", async () => {
  const a = await P.reviewerId("by Mu***d"), b = await P.reviewerId("  mu***D ");
  assert.strictEqual(a, b);
  assert.match(a, /^[0-9a-f]{32}$/);
  assert.ok(!a.includes("mu"));
  assert.notStrictEqual(a, await P.reviewerId("Al***i"));
  assert.strictEqual(await P.reviewerId(""), null);
  assert.strictEqual(await P.reviewerId(null), null);
});

test("cleanText collapses whitespace and caps length", () => {
  assert.strictEqual(P.cleanText("  a \n\t b  "), "a b");
  assert.strictEqual(P.cleanText("abcdef", 3), "abc");
  assert.strictEqual(P.cleanText(null), "");
});
