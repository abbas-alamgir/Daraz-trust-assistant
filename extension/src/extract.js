/* Reads product, seller and review data from a Daraz product page (a DOM Document).
 * Several strategies per field (page JSON-LD, meta tags, CSS selectors from config.js); every field also reports HOW it was
 * found (or that it was not), so a wrong selector is easy to spot. Never throws: a missing field is just "not found".
 * SECURITY: this file only READS the page; it never uses innerHTML or evaluates page content. */
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  root.DarazTrust = Object.assign(root.DarazTrust || {}, api);
})(typeof self !== "undefined" ? self : globalThis, function (root) {
  const P = typeof require === "function" ? require("./parse.js") : root.DarazTrust;
  const DEFAULT_CONFIG = typeof require === "function" ? require("./config.js").CONFIG : root.DarazTrust.CONFIG;

  function safeQuery(scope, sel, all) {
    try { return all ? Array.from(scope.querySelectorAll(sel)) : scope.querySelector(sel); } catch (e) { return all ? [] : null; }
  }
  function firstEl(scope, selectors) {
    for (const sel of selectors || []) { const el = safeQuery(scope, sel); if (el) return { el, sel }; }
    return null;
  }
  function firstText(scope, selectors) {
    for (const sel of selectors || []) {
      const el = safeQuery(scope, sel);
      const t = el ? P.cleanText(el.textContent) : "";
      if (t) return { text: t, sel };
    }
    return null;
  }
  function allEls(scope, selectors) {
    for (const sel of selectors || []) { const els = safeQuery(scope, sel, true); if (els.length) return { els, sel }; }
    return null;
  }

  function jsonLdNodes(doc) {
    const out = [];
    const collect = (j) => {
      if (Array.isArray(j)) j.forEach(collect);
      else if (j && typeof j === "object") { out.push(j); if (j["@graph"]) collect(j["@graph"]); }
    };
    safeQuery(doc, 'script[type="application/ld+json"]', true).forEach((s) => { try { collect(JSON.parse(s.textContent)); } catch (e) { /* ignore bad JSON */ } });
    return out;
  }
  function jsonLdProduct(doc) {
    return jsonLdNodes(doc).find((n) => { const t = n["@type"]; return t === "Product" || (Array.isArray(t) && t.includes("Product")); }) || null;
  }
  function meta(doc, key) {
    const el = safeQuery(doc, `meta[property="${key}"], meta[name="${key}"]`);
    return el ? P.cleanText(el.getAttribute("content")) : "";
  }
  function ldOfferPrice(ld) {
    const offers = ld && ld.offers ? (Array.isArray(ld.offers) ? ld.offers[0] : ld.offers) : null;
    if (!offers) return null;
    return P.parsePrice(String(offers.price != null ? offers.price : offers.lowPrice != null ? offers.lowPrice : ""));
  }

  /* ------------------------------------------------------------------ product */
  function extractProduct(doc, cfg, url, opts) {
    const cf = cfg.product, lim = cfg.limits, diag = [];
    const note = (field, found, via, detail) => diag.push({ field, found: !!found, via: found ? via : "not found", detail: detail || "" });
    const ld = jsonLdProduct(doc);
    const out = { external_id: P.itemIdFromUrl(url), url: P.canonicalUrl(url, lim.url) };

    // title
    let title = ld && ld.name ? { text: P.cleanText(ld.name), via: "json-ld" } : null;
    if (!title) { const t = firstText(doc, cf.title); if (t) title = { text: t.text, via: "selector " + t.sel }; }
    if (!title) { const t = meta(doc, "og:title"); if (t) title = { text: t, via: "og:title" }; }
    if (!title && doc.title) title = { text: P.cleanText(doc.title).split(/\s[|\-–]\s/)[0], via: "document title" };
    out.name = title ? P.cleanText(title.text, lim.name) : null;
    note("product name", out.name, title && title.via, out.name);

    // price
    const priceText = firstText(doc, cf.price);
    let price = priceText ? P.parsePrice(priceText.text) : null, priceVia = priceText && price != null ? "selector " + priceText.sel : null;
    if (price == null) { price = ldOfferPrice(ld); if (price != null) priceVia = "json-ld"; }
    if (price == null) { price = P.parsePrice(meta(doc, "product:price:amount") || meta(doc, "og:price:amount")); if (price != null) priceVia = "meta"; }
    out.price = price;
    note("price", price != null, priceVia, price != null ? String(price) : "");

    // original ("was") price: must be higher than the price, otherwise it is not a discount
    const op = firstText(doc, cf.originalPrice);
    let original = op ? P.parsePrice(op.text) : null;
    if (original != null && (price == null || original <= price)) original = null;
    out.original_price = original;
    note("original price", original != null, op && "selector " + op.sel, original != null ? String(original) : "");

    // specification lines
    const specs = allEls(doc, cf.specItems);
    out.spec_count = specs ? Math.min(specs.els.length, 200) : null;
    note("specification lines", specs, specs && "selector " + specs.sel, specs ? String(out.spec_count) : "");

    // description
    const d = firstText(doc, cf.description) || (ld && ld.description ? { text: P.cleanText(ld.description), sel: "json-ld" } : null);
    out.description = d ? P.cleanText(d.text, lim.description) : null;
    note("description", out.description, d && (d.sel === "json-ld" ? "json-ld" : "selector " + d.sel), out.description ? out.description.length + " characters" : "");

    // images
    const urls = [];
    const g = allEls(doc, cf.gallery);
    if (g) g.els.forEach((el) => { const src = el.getAttribute("src") || el.getAttribute("data-src") || (el.getAttribute("srcset") || "").split(" ")[0]; if (src) urls.push(P.absoluteUrl(src, url)); });
    if (ld && ld.image) (Array.isArray(ld.image) ? ld.image : [ld.image]).forEach((i) => urls.push(P.absoluteUrl(typeof i === "string" ? i : i && i.url, url)));
    out.image_urls = Array.from(new Set(urls.filter((u) => u && /^https?:/i.test(u)))).slice(0, lim.images).map((u) => u.slice(0, lim.imageUrl));
    note("images", out.image_urls.length, g ? "selector " + g.sel : "json-ld", String(out.image_urls.length));

    // category
    const bc = allEls(doc, cf.breadcrumb);
    const crumbs = bc ? bc.els.map((e) => P.cleanText(e.textContent)).filter(Boolean) : [];
    out.category = crumbs.length ? P.cleanText(crumbs.slice(0, -1).join(" > ") || crumbs.join(" > "), lim.category) : (ld && ld.category ? P.cleanText(ld.category, lim.category) : null);
    note("category", out.category, bc ? "selector " + bc.sel : "json-ld", out.category || "");

    // rating
    const rv = ld && ld.aggregateRating ? Number(ld.aggregateRating.ratingValue) : NaN;
    out.rating = Number.isFinite(rv) && rv >= 0 && rv <= 5 ? rv : null;
    note("product rating", out.rating != null, "json-ld", out.rating != null ? String(out.rating) : "");

    // comparable prices: only if the user opted in, because "related items" are often different kinds of products
    out.comparable_prices = [];
    if (opts && opts.useRelatedPrices) {
      const cards = allEls(doc, cf.relatedCards);
      if (cards) cards.els.forEach((c) => { const t = firstText(c, cf.relatedPrice); const p = t ? P.parsePrice(t.text) : null; if (p != null && p > 0) out.comparable_prices.push(p); });
      out.comparable_prices = out.comparable_prices.slice(0, lim.comparables);
      note("comparable prices", out.comparable_prices.length >= 3, cards && "related items", out.comparable_prices.length + " found (needs 3+)");
    } else {
      note("comparable prices", false, null, "none yet: type prices of similar listings into the panel, or enable related-item prices in the options");
    }
    return { data: out, diag };
  }

  /* ------------------------------------------------------------------ seller */
  function extractSeller(doc, cfg) {
    const cf = cfg.seller, diag = [];
    const box = firstEl(doc, cf.container);
    const scope = box ? box.el : doc;
    const n = firstText(scope, cf.name) || (box ? null : firstText(doc, cf.name));
    const name = n ? P.cleanText(n.text, cfg.limits.sellerName) : null;
    diag.push({ field: "seller name", found: !!name, via: name ? "selector " + n.sel : "not found", detail: name || "" });

    const text = P.cleanText((box ? box.el : doc.body || doc.documentElement).textContent);
    const label = cf.positiveLabel.source;
    let m = text.match(new RegExp(label + "[^\\d%]{0,40}(\\d{1,3}(?:\\.\\d+)?)\\s*%", "i")) || text.match(new RegExp("(\\d{1,3}(?:\\.\\d+)?)\\s*%[^\\d%]{0,12}" + label, "i"));
    const pct = m ? Number(m[1]) : null;
    const okPct = pct != null && pct >= 0 && pct <= 100 ? pct : null;
    diag.push({ field: "seller positive ratings", found: okPct != null, via: okPct != null ? "text pattern" : "not found", detail: okPct != null ? okPct + "%" : "" });
    return { data: name ? { name, positive_rating_pct: okPct } : null, diag };
  }

  /* ------------------------------------------------------------------ reviews */
  function ratingFromItem(el, cf) {
    const nodes = [el].concat(safeQuery(el, "[data-rating], [aria-label], [title]", true));
    for (const node of nodes) {
      for (const attr of cf.ratingAttrs) {
        const v = node.getAttribute && node.getAttribute(attr);
        if (!v) continue;
        const m = attr === "data-rating" ? v.match(/^\s*([1-5])(?:\.0+)?\s*$/) : v.match(/(\d(?:\.\d)?)\s*(?:out of 5|\/\s*5|stars?)/i);
        if (m && Number(m[1]) >= 1 && Number(m[1]) <= 5) return { rating: Math.round(Number(m[1])), via: "attribute " + attr };
      }
    }
    const imgs = allEls(el, cf.starImages);
    if (imgs) {
      const srcs = imgs.els.map((i) => i.getAttribute("src") || i.getAttribute("data-src") || "");
      const n = srcs.filter((s) => s && s === srcs[0]).length;
      if (srcs[0] && n >= 1 && n <= 5) return { rating: n, via: "star images " + imgs.sel };
    }
    const w = safeQuery(el, "[class*='star'] [style*='width'], [class*='star'][style*='width']");
    const wm = w && (w.getAttribute("style") || "").match(/width:\s*(\d{1,3}(?:\.\d+)?)%/);
    if (wm) { const r = Math.round(Number(wm[1]) / 20); if (r >= 1 && r <= 5) return { rating: r, via: "star width" }; }
    return null;
  }

  function extractReviews(doc, cfg) {
    const cf = cfg.reviews, lim = cfg.limits;
    const els = allEls(doc, cf.item);
    const out = [], via = {};
    let noRating = 0, withDate = 0, withName = 0;
    if (els) {
      for (const el of els.els) {
        const r = ratingFromItem(el, cf);
        if (!r) { noRating++; continue; }
        via[r.via] = (via[r.via] || 0) + 1;
        const t = firstText(el, cf.text);
        const nm = firstText(el, cf.name);
        const dt = firstText(el, cf.date);
        const iso = dt ? P.parseDate(dt.text) : null;
        if (iso) withDate++;
        if (nm) withName++;
        out.push({ rating: r.rating, text: P.cleanText(t ? t.text : "", lim.reviewText), name: nm ? nm.text : "", timestamp: iso });
      }
    }
    const diag = [
      { field: "reviews", found: out.length > 0, via: els ? "selector " + els.sel : "not found", detail: els ? `${out.length} read` + (noRating ? `, ${noRating} skipped (star rating not found)` : "") : "no review elements on this page (scroll to the reviews or open the next review page)" },
      { field: "review star ratings", found: out.length > 0, via: Object.keys(via).join(", ") || "not found", detail: "" },
      { field: "review dates", found: withDate > 0, via: withDate ? "text" : "not found", detail: `${withDate} of ${out.length} exact dates (relative dates like "2 weeks ago" are not used)` },
      { field: "reviewer names", found: withName > 0, via: withName ? "selector" : "not found", detail: `${withName} of ${out.length}` },
    ];
    return { data: out, diag };
  }

  function extractAll(doc, cfg, url, opts) {
    cfg = cfg || DEFAULT_CONFIG;
    url = url || (doc.location && doc.location.href) || "";
    const p = extractProduct(doc, cfg, url, opts), s = extractSeller(doc, cfg), r = extractReviews(doc, cfg);
    return { product: p.data, seller: s.data, reviews: r.data, diagnostics: [].concat(p.diag, s.diag, r.diag) };
  }

  function isProductPage(url, cfg) {
    try { return (cfg || DEFAULT_CONFIG).productUrlPattern.test(new URL(url).pathname); } catch (e) { return false; }
  }

  return { extractAll, extractProduct, extractSeller, extractReviews, isProductPage, jsonLdProduct };
});
