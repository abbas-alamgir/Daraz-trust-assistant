/* Glue between the page and the extension. Runs on daraz.pk pages; does nothing unless the page is a product page.
 * Privacy: NOTHING is sent until the user clicks "Analyze this product". */
(function () {
  const DT = self.DarazTrust;
  if (!DT || self.__darazTrustLoaded) return;
  self.__darazTrustLoaded = true;

  let panel = null;
  let lastUrl = location.href;
  let observer = null;
  let scanTimer = null;
  const reviewsSeen = new Map(); // review key -> review (kept while the page stays open, so paging through reviews accumulates)
  const DEFAULT_SETTINGS = { backendUrl: "http://127.0.0.1:8000", rememberReviewers: true, useRelatedPrices: false };

  const getSettings = () => new Promise((resolve) => {
    try { chrome.storage.local.get(DEFAULT_SETTINGS, (s) => resolve(Object.assign({}, DEFAULT_SETTINGS, s || {}))); } catch (e) { resolve(DEFAULT_SETTINGS); }
  });
  const send = (message) => new Promise((resolve) => {
    try {
      chrome.runtime.sendMessage(message, (resp) => {
        if (chrome.runtime.lastError) resolve({ ok: false, error: "The extension could not reach its background worker. Reload the page." });
        else resolve(resp || { ok: false, error: "No answer from the background worker." });
      });
    } catch (e) { resolve({ ok: false, error: "The extension was updated or reloaded: refresh this page." }); }
  });

  function reviewKey(r) { return [r.rating, r.timestamp, DT.nameKey(r.name), (r.text || "").slice(0, 60)].join("|"); }

  function read(settings) {
    const extracted = DT.extractAll(document, DT.CONFIG, location.href, { useRelatedPrices: settings.useRelatedPrices });
    extracted.reviews.forEach((r) => { const k = reviewKey(r); if (!reviewsSeen.has(k)) reviewsSeen.set(k, r); });
    extracted.reviews = Array.from(reviewsSeen.values());
    return extracted;
  }

  function scheduleScan() {
    clearTimeout(scanTimer);
    scanTimer = setTimeout(() => {
      if (!panel || !panel.isOpen()) return;
      const r = DT.extractReviews(document, DT.CONFIG).data;
      r.forEach((x) => { const k = reviewKey(x); if (!reviewsSeen.has(k)) reviewsSeen.set(k, x); });
      panel.setReviewCount(reviewsSeen.size);
    }, 700);
  }

  async function analyze(comparablesText) {
    panel.setBusy(true); panel.showError(""); panel.setStatus("Reading this page…");
    try {
      const settings = await getSettings();
      const extracted = read(settings);
      panel.setDiagnostics(extracted.diagnostics);
      panel.setReviewCount(extracted.reviews.length);
      const payload = await DT.buildRequest(extracted, {
        manualComparables: DT.parsePriceList(comparablesText),
        rememberReviewers: settings.rememberReviewers,
      });
      panel.setStatus("Sending to your local server…");
      const resp = await send({ type: "ANALYZE", payload });
      if (resp.ok) { panel.setStatus("Done."); panel.showReport(resp.report); } else { panel.setStatus("Could not analyze."); panel.showError(resp.error || "Unknown error."); panel.clearReport(); }
    } catch (e) {
      panel.setStatus("Could not analyze."); panel.showError("Something went wrong while reading the page: " + (e && e.message ? e.message : e));
    } finally { panel.setBusy(false); }
  }

  async function mount() {
    if (panel || !DT.isProductPage(location.href)) return;
    const settings = await getSettings();
    panel = DT.createPanel(document, { onAnalyze: analyze }, { backendLabel: settings.backendUrl });
    document.documentElement.appendChild(panel.host);
    if (self.__DARAZ_TRUST_TEST__) self.__darazTrustPanel = panel; // test hook: the flag exists only in the test harness
    observer = new MutationObserver(scheduleScan);
    observer.observe(document.body || document.documentElement, { childList: true, subtree: true });
  }

  function unmount() {
    if (observer) observer.disconnect();
    observer = null; clearTimeout(scanTimer);
    if (panel) panel.destroy();
    panel = null; reviewsSeen.clear();
  }

  mount();
  // Daraz may change pages without a full reload: watch the address.
  setInterval(() => {
    if (location.href !== lastUrl) { lastUrl = location.href; unmount(); mount(); }
  }, 1500);
})();
