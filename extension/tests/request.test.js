const test = require("node:test");
const assert = require("node:assert");
const E = require("../src/extract.js");
const R = require("../src/request.js");
const { loadDoc, PRODUCT_URL } = require("./helpers.js");

const fromFixture = () => E.extractAll(loadDoc("product_page.html"), null, PRODUCT_URL);

test("payload for the fixture page", async () => {
  const b = await R.buildRequest(fromFixture(), { manualComparables: [2300, 2500, 2700, 2600] });
  assert.strictEqual(b.product.name, "Leather Laptop Bag - 14 inch");
  assert.strictEqual(b.product.url, "https://www.daraz.pk/products/leather-bag-i555-s9.html");
  assert.strictEqual(b.product.marketplace, "daraz");
  assert.deepStrictEqual(b.product.comparable_prices, [2300, 2500, 2700, 2600]);
  assert.deepStrictEqual(b.seller, { name: "Good Shop PK", positive_rating_pct: 88 });
  assert.strictEqual(b.reviews.length, 3);
  assert.strictEqual(b.remember_reviewers, true);
  b.reviews.forEach((r) => assert.match(r.reviewer_id, /^[0-9a-f]{32}$/));
  assert.strictEqual(b.reviews[1].timestamp, undefined); // unknown date is omitted, not invented
});

test("nothing identifying leaves the browser: no names, no query string, no fragment", async () => {
  const json = JSON.stringify(await R.buildRequest(fromFixture(), {}));
  for (const secret of ["Mu***d", "Al***i", "Sa***a", "SECRET", "frag", "token="]) assert.ok(!json.includes(secret), secret);
});

test("remember_reviewers follows the setting", async () => {
  assert.strictEqual((await R.buildRequest(fromFixture(), { rememberReviewers: false })).remember_reviewers, false);
});

test("limits of the API are enforced", async () => {
  const many = Array.from({ length: 250 }, (_, i) => ({ rating: 5, text: "t" + i, name: "n" + i, timestamp: null }));
  const long = [{ rating: 4, text: "x".repeat(5000), name: "a", timestamp: null }];
  const b1 = await R.buildRequest({ product: { name: "p", url: "https://www.daraz.pk/products/a-i1.html" }, reviews: many }, {});
  assert.strictEqual(b1.reviews.length, 100);
  const b2 = await R.buildRequest({ product: { name: "p".repeat(900), url: "u".repeat(3000), description: "d".repeat(20000), image_urls: Array(50).fill("https://i/x.jpg") }, reviews: long }, { manualComparables: Array(300).fill(5) });
  assert.strictEqual(b2.reviews[0].text.length, 3000);
  assert.strictEqual(b2.product.name.length, 500);
  assert.strictEqual(b2.product.url.length, 1000);
  assert.strictEqual(b2.product.description.length, 10000);
  assert.strictEqual(b2.product.image_urls.length, 20);
  assert.strictEqual(b2.product.comparable_prices.length, 100);
});

test("invalid values are dropped, not sent", async () => {
  const b = await R.buildRequest({ product: { name: "p", url: "https://x", price: -5, original_price: NaN, rating: 9, spec_count: -1 },
    reviews: [{ rating: 7, text: "bad rating", name: "a" }, { rating: 3.5, text: "fractional", name: "b" }, { rating: 4, text: "ok", name: "c" }] }, { manualComparables: [NaN, -1, 0, 100] });
  assert.deepStrictEqual(Object.keys(b.product).sort(), ["comparable_prices", "image_urls", "marketplace", "name", "url"].sort());
  assert.deepStrictEqual(b.product.comparable_prices, [100]);
  assert.strictEqual(b.reviews.length, 1);
});

test("duplicate reviews are sent once; a missing title gets a placeholder", async () => {
  const r = { rating: 5, text: "same", name: "a", timestamp: null };
  const b = await R.buildRequest({ product: { url: "https://x" }, reviews: [r, r, r] }, {});
  assert.strictEqual(b.reviews.length, 1);
  assert.strictEqual(b.product.name, "Unknown product");
});

test("seller without a name is not sent", async () => {
  assert.strictEqual((await R.buildRequest({ product: { name: "p", url: "https://x" }, reviews: [], seller: { positive_rating_pct: 90 } }, {})).seller, undefined);
});
