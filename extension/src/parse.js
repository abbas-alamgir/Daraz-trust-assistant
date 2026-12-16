/* Pure helpers: parse prices, counts, dates, ids; hash reviewer names. No DOM access, easy to test. */
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  root.DarazTrust = Object.assign(root.DarazTrust || {}, api);
})(typeof self !== "undefined" ? self : globalThis, function (root) {
  const MONTHS = { jan: 1, feb: 2, mar: 3, apr: 4, may: 5, jun: 6, jul: 7, aug: 8, sep: 9, oct: 10, nov: 11, dec: 12 };

  function cleanText(s, max) {
    const t = String(s == null ? "" : s).replace(/\s+/g, " ").trim();
    return max && t.length > max ? t.slice(0, max) : t;
  }

  function finiteOrNull(n) {
    return typeof n === "number" && Number.isFinite(n) ? n : null;
  }

  /** "Rs. 1,299" -> 1299 ; "PKR 12,500.50" -> 12500.5 ; a range "Rs. 500 - Rs. 900" -> 500 (the first number). */
  function parsePrice(text) {
    const m = String(text == null ? "" : text).match(/\d[\d,]*(?:\.\d+)?/);
    if (!m) return null;
    const n = Number(m[0].replace(/,/g, ""));
    return Number.isFinite(n) && n >= 0 ? n : null;
  }

  /** "1.2K" -> 1200 ; "3,456" -> 3456 ; "2M" -> 2000000 ; "(25)" -> 25 */
  function parseCount(text) {
    const m = String(text == null ? "" : text).match(/(\d[\d,]*(?:\.\d+)?)\s*([kKmM])?/);
    if (!m) return null;
    let n = Number(m[1].replace(/,/g, ""));
    if (m[2]) n *= m[2].toLowerCase() === "k" ? 1e3 : 1e6;
    return Number.isFinite(n) ? Math.round(n) : null;
  }

  /** "2,300 2500; 3100" or "2300,2500" -> [2300, 2500, 3100]. A comma followed by exactly three digits is a thousands separator. */
  function parsePriceList(text) {
    const found = String(text == null ? "" : text).match(/\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?/g) || [];
    return found.map((x) => Number(x.replace(/,/g, ""))).filter((n) => Number.isFinite(n) && n > 0);
  }

  function parsePercent(text) {
    const m = String(text == null ? "" : text).match(/(\d{1,3}(?:\.\d+)?)\s*%/);
    if (!m) return null;
    const n = Number(m[1]);
    return n >= 0 && n <= 100 ? n : null;
  }

  function iso(y, mo, d) {
    if (!(y >= 2000 && y <= 2100 && mo >= 1 && mo <= 12 && d >= 1 && d <= 31)) return null;
    const dt = new Date(Date.UTC(y, mo - 1, d));
    if (dt.getUTCMonth() !== mo - 1) return null; // e.g. 31 Feb
    return `${String(y).padStart(4, "0")}-${String(mo).padStart(2, "0")}-${String(d).padStart(2, "0")}T00:00:00`;
  }

  /** Exact dates only: "19 Nov 2025", "Nov 19, 2025", "2025-11-19", "19/11/2025" (day first). Relative dates ("3 weeks
   *  ago", "yesterday") return null, which the API treats as "date unknown" (not as evidence). */
  function parseDate(text) {
    const t = cleanText(text);
    let m = t.match(/(\d{1,2})\s+([A-Za-z]{3})[a-z]*\.?,?\s+(\d{4})/);
    if (m && MONTHS[m[2].toLowerCase()]) return iso(+m[3], MONTHS[m[2].toLowerCase()], +m[1]);
    m = t.match(/([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})/);
    if (m && MONTHS[m[1].toLowerCase()]) return iso(+m[3], MONTHS[m[1].toLowerCase()], +m[2]);
    m = t.match(/(\d{4})-(\d{2})-(\d{2})/);
    if (m) return iso(+m[1], +m[2], +m[3]);
    m = t.match(/(\d{1,2})[\/.-](\d{1,2})[\/.-](\d{4})/);
    if (m) return iso(+m[3], +m[2], +m[1]);
    return null;
  }

  function itemIdFromUrl(url) {
    const m = String(url || "").match(/-i(\d+)(?:-s\d+)?\.html/i);
    return m ? `daraz:i${m[1]}` : null;
  }

  /** Scheme + host + path only: query strings and fragments can carry tracking ids or session tokens. */
  function canonicalUrl(url, max) {
    try {
      const u = new URL(url);
      return (u.origin + u.pathname).slice(0, max || 1000);
    } catch (e) {
      return null;
    }
  }

  function absoluteUrl(src, base) {
    try {
      return new URL(src, base).href;
    } catch (e) {
      return null;
    }
  }

  function nameKey(name) {
    return cleanText(name).toLowerCase().replace(/^by\s+/, "");
  }

  async function sha256Hex(str) {
    const bytes = new TextEncoder().encode(str);
    const digest = await root.crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest)).map((b) => b.toString(16).padStart(2, "0")).join("");
  }

  /** The displayed (masked) name never leaves the browser: only a hash of it is sent, and the server hashes it again with
   *  a secret key before storing anything. Masked names such as "Mu***d" are NOT unique, so collisions are possible. */
  async function reviewerId(name) {
    const key = nameKey(name);
    return key ? (await sha256Hex("daraz|" + key)).slice(0, 32) : null;
  }

  return { cleanText, finiteOrNull, parsePrice, parsePriceList, parseCount, parsePercent, parseDate, itemIdFromUrl, canonicalUrl, absoluteUrl, nameKey, sha256Hex, reviewerId };
});
