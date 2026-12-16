const test = require("node:test");
const assert = require("node:assert");
const { JSDOM } = require("jsdom");
const E = require("../src/extract.js");
const { CONFIG } = require("../src/config.js");
const { loadDoc, PRODUCT_URL } = require("./helpers.js");

const diag = (r, field) => r.diagnostics.find((d) => d.field === field);

test("class-based product page: product fields", () => {
  const r = E.extractAll(loadDoc("product_page.html"), null, PRODUCT_URL);
  const p = r.product;
  assert.strictEqual(p.name, "Leather Laptop Bag - 14 inch");
  assert.strictEqual(p.price, 2499);
  assert.strictEqual(p.original_price, 4999);
  assert.strictEqual(p.spec_count, 4);
  assert.match(p.description, /padded laptop sleeve/);
  assert.deepStrictEqual(p.image_urls, ["https://img.example/a.jpg", "https://img.example/b.jpg", "https://img.example/c.jpg"]);
  assert.strictEqual(p.category, "Home > Bags > Laptop Bags");
  assert.strictEqual(p.external_id, "daraz:i555");
  assert.strictEqual(p.url, "https://www.daraz.pk/products/leather-bag-i555-s9.html"); // query and fragment removed
});

test("seller name and positive rating", () => {
  const r = E.extractAll(loadDoc("product_page.html"), null, PRODUCT_URL);
  assert.deepStrictEqual(r.seller, { name: "Good Shop PK", positive_rating_pct: 88 });
});

test("reviews: star images, exact dates only, unreadable ratings skipped", () => {
  const r = E.extractAll(loadDoc("product_page.html"), null, PRODUCT_URL);
  assert.deepStrictEqual(r.reviews.map((x) => x.rating), [4, 1, 5]);
  assert.deepStrictEqual(r.reviews.map((x) => x.timestamp), ["2025-11-19T00:00:00", null, "2025-12-02T00:00:00"]);
  assert.strictEqual(r.reviews[0].name, "by Mu***d");
  assert.match(diag(r, "reviews").detail, /3 read, 1 skipped/);
  assert.match(diag(r, "review dates").detail, /2 of 3/);
});

test("hostile review text stays plain text", () => {
  const r = E.extractAll(loadDoc("product_page.html"), null, PRODUCT_URL);
  assert.match(r.reviews[2].text, /<img src=x onerror=alert\(1\)>/);
});

test("JSON-LD fallback when no class names match", () => {
  const url = "https://www.daraz.pk/products/case-i77.html";
  const r = E.extractAll(loadDoc("jsonld_only.html", url), null, url);
  assert.strictEqual(r.product.name, "Phone Case iPhone 13");
  assert.strictEqual(r.product.price, 799);
  assert.strictEqual(r.product.rating, 4.6);
  assert.strictEqual(r.product.category, "Phone Accessories");
  assert.strictEqual(r.product.image_urls.length, 2);
  assert.match(r.product.description, /Shock proof/);
  assert.strictEqual(diag(r, "product name").via, "json-ld");
  assert.strictEqual(r.seller, null);
  assert.strictEqual(r.reviews.length, 0);
  assert.strictEqual(diag(r, "reviews").found, false);
});

test("an unrecognised page never throws and says what is missing", () => {
  const url = "https://www.daraz.pk/products/x-i1.html";
  const r = E.extractAll(loadDoc("unknown_page.html", url), null, url);
  assert.strictEqual(r.product.price, null);
  assert.strictEqual(r.product.spec_count, null);
  assert.strictEqual(r.product.original_price, null);
  assert.strictEqual(r.seller, null);
  assert.deepStrictEqual(r.reviews, []);
  assert.ok(r.diagnostics.filter((d) => !d.found).length >= 6);
});

test("a 'was' price that is not higher than the price is ignored", () => {
  const dom = new JSDOM('<h1>x</h1><span class="pdp-price_type_normal">Rs. 100</span><span class="pdp-price_type_deleted">Rs. 90</span>', { url: PRODUCT_URL });
  assert.strictEqual(E.extractAll(dom.window.document, null, PRODUCT_URL).product.original_price, null);
});

test("an invalid CSS selector in the config does not break extraction", () => {
  const cfg = JSON.parse(JSON.stringify(CONFIG, (k, v) => (v instanceof RegExp ? { __re: v.source, f: v.flags } : v)), (k, v) => (v && v.__re ? new RegExp(v.__re, v.f) : v));
  cfg.product.price.unshift("!!!bad(selector");
  const r = E.extractAll(loadDoc("product_page.html"), cfg, PRODUCT_URL);
  assert.strictEqual(r.product.price, 2499);
});

test("related-item prices are used only when the user opted in", () => {
  const html = '<h1>x</h1><div class="card-item"><span class="price">Rs. 100</span></div><div class="card-item"><span class="price">Rs. 200</span></div><div class="card-item"><span class="price">Rs. 300</span></div>';
  const doc = () => new JSDOM(html, { url: PRODUCT_URL }).window.document;
  assert.deepStrictEqual(E.extractAll(doc(), null, PRODUCT_URL).product.comparable_prices, []);
  assert.deepStrictEqual(E.extractAll(doc(), null, PRODUCT_URL, { useRelatedPrices: true }).product.comparable_prices, [100, 200, 300]);
});

test("isProductPage", () => {
  assert.ok(E.isProductPage("https://www.daraz.pk/products/some-name-i123456789-s987654321.html"));
  assert.ok(E.isProductPage("https://www.daraz.pk/products/some-name-i123456789.html?spm=a"));
  assert.ok(!E.isProductPage("https://www.daraz.pk/shop/good-shop"));
  assert.ok(!E.isProductPage("https://www.daraz.pk/"));
  assert.ok(!E.isProductPage("not a url"));
});
