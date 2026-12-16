/* Builds the JSON body for POST /api/v1/analyze from what was read on the page.
 * Enforces the API's limits (backend/app/schemas.py) and removes anything the API does not need:
 *   - reviewer names are replaced by a hash computed HERE (the displayed name never leaves the browser);
 *   - the page URL is cut to scheme + host + path (no query string or fragment: they can hold tracking ids or tokens);
 *   - review text is capped, at most 100 reviews are sent. */
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  root.DarazTrust = Object.assign(root.DarazTrust || {}, api);
})(typeof self !== "undefined" ? self : globalThis, function (root) {
  const P = typeof require === "function" ? require("./parse.js") : root.DarazTrust;
  const DEFAULT_CONFIG = typeof require === "function" ? require("./config.js").CONFIG : root.DarazTrust.CONFIG;

  const num = (v, min, max) => (typeof v === "number" && Number.isFinite(v) && v >= min && v <= max ? v : null);
  const drop = (obj) => { Object.keys(obj).forEach((k) => (obj[k] == null || (Array.isArray(obj[k]) && !obj[k].length && k !== "image_urls" && k !== "comparable_prices")) && delete obj[k]); return obj; };

  /** @param extracted result of extractAll(); @param opts {manualComparables: number[], rememberReviewers: boolean, cfg} */
  async function buildRequest(extracted, opts) {
    opts = opts || {};
    const lim = (opts.cfg || DEFAULT_CONFIG).limits;
    const p = extracted.product || {};

    const comparables = [].concat(opts.manualComparables || [], p.comparable_prices || [])
      .filter((x) => typeof x === "number" && Number.isFinite(x) && x > 0).slice(0, lim.comparables);

    const product = drop({
      marketplace: "daraz",
      external_id: p.external_id ? String(p.external_id).slice(0, 100) : null,
      name: P.cleanText(p.name || "Unknown product", lim.name) || "Unknown product",
      url: (p.url || "https://www.daraz.pk/").slice(0, lim.url),
      price: num(p.price, 0, 1e9),
      original_price: num(p.original_price, 0, 1e9),
      rating: num(p.rating, 0, 5),
      spec_count: Number.isInteger(p.spec_count) && p.spec_count >= 0 ? p.spec_count : null,
      description: p.description ? String(p.description).slice(0, lim.description) : null,
      category: p.category ? String(p.category).slice(0, lim.category) : null,
      image_urls: (p.image_urls || []).slice(0, lim.images),
      comparable_prices: comparables,
    });

    const reviews = [];
    const seen = new Set();
    for (const r of (extracted.reviews || []).slice(0, lim.reviews)) {
      const rating = Number.isInteger(r.rating) && r.rating >= 1 && r.rating <= 5 ? r.rating : null;
      if (rating == null) continue;
      const id = await P.reviewerId(r.name);
      const item = drop({ rating, text: P.cleanText(r.text, lim.reviewText), timestamp: r.timestamp || null, reviewer_id: id });
      const key = [item.rating, item.timestamp, item.reviewer_id, item.text.slice(0, 80)].join("|");
      if (seen.has(key)) continue;
      seen.add(key);
      reviews.push(item);
    }

    const body = { product, reviews, remember_reviewers: opts.rememberReviewers !== false };
    const s = extracted.seller;
    if (s && s.name) body.seller = drop({ name: P.cleanText(s.name, lim.sellerName), positive_rating_pct: num(s.positive_rating_pct, 0, 100) });
    return body;
  }

  return { buildRequest };
});
