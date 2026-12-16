# Chrome Extension: Presentation Notes

Owner must be able to explain every section without reading it. Tests: `cd extension; npm test` (48 tests, simulated browser),
`python -m pytest backend/tests -q` (77 tests incl. extension contract and API security).
**Honest status: never run in a real browser and never run against daraz.pk (no access). Selectors are unverified defaults.**

## 1. What it is and how data flows
```
Daraz page --(content script reads DOM)--> panel (Shadow DOM)  --click Analyze-->
   builds request (hash names, cut URL, cap sizes) --chrome message--> background worker
   --fetch http://127.0.0.1:8000/api/v1/analyze--> API: modules + trust engine --> TrustReport --> panel
```
Manifest V3: a content script (runs on `https://*.daraz.pk/*`), a service worker (the only code that talks to the server), a popup
(server status) and an options page. The content script cannot call the local server itself (mixed content / CORS), which is why the
worker exists; it also keeps the network permission out of the page's reach.

## 2. Design decisions
1. **Opt-in per click.** Nothing leaves the page until Analyze is clicked. No automatic scraping, no background crawling.
2. **Selectors in one file** (`src/config.js`) with fallbacks (page JSON-LD, meta tags) and a **diagnostics list** that shows, per
   field, how it was found or that it was not. A wrong selector is therefore a 5-minute fix, not a mystery.
3. **Privacy by construction:** names hashed in the browser; URL cut to host + path; text and review count capped; related-item prices
   off by default (they can be different products); "remember reviewers" can be switched off.
4. **Failure is visible:** missing data is "not assessed", never low risk; server errors become readable messages.
5. **Accumulating reviews:** Daraz shows few reviews at once; the content script keeps what it has seen while the page stays open.

## 3. Threat model (what was considered and what stops it)
| Threat | Mitigation | Test |
|---|---|---|
| The visited page tries to read or change the panel | closed Shadow DOM; content script runs in its own JavaScript world | `panel.test.js` |
| Hostile review text (script, `<img onerror>`) | rendered with `textContent` only; no `innerHTML`/`eval` anywhere | `panel.test.js`, `manifest.test.js` |
| Another extension or page messages the worker | worker answers only `sender.id === own id` | `background.test.js` |
| Extension tricked into sending data to an attacker's server | server address must be 127.0.0.1 or localhost, no credentials in the URL | `background.test.js` |
| A website you visit POSTs to the local API (CSRF / data poisoning) | CORS closed; JSON content type required; form posts get 422 | `test_security.py` |
| DNS rebinding (attacker name resolves to 127.0.0.1) | Host-header allow-list on the API | `test_security.py` |
| Oversized or malformed responses/requests | 2 MB response cap, shape check, 3 MB request cap, API limits enforced client side | `background.test.js`, `request.test.js` |
| Tracking ids or tokens in the page URL | query string and fragment removed | `request.test.js` |
| Names stored in the database | client hash + server HMAC with a secret key; checked in the stored file | `test_extension_contract.py` |
| Over-broad permissions / remote code | only `storage`, local hosts, daraz.pk; no remote scripts | `manifest.test.js` |
| SSRF from the API | the server never fetches URLs; image hashing takes bytes only | design |
Not covered: a compromised local machine, a malicious Chrome profile, or a user pointing the options at a hostile local port.

## 4. What the user sees and why it is often "Insufficient evidence"
On a real product page: the listing check works; reviews need 5+ readable ones; the seller check needs data a product page does not
show (only name and positive %), so it is usually "not assessed"; the reviewer network needs earlier analyses. A fixture page with
3 readable reviews gives "Insufficient evidence" (information 25%). This is the engine's design (under 40% of the information: no verdict),
not a bug. To strengthen the demo: page through 5+ reviews, type similar listings' prices, and analyze a few products first so the
reviewer network has data (or `python ml/seed_graph_store.py --demo-ring` with the demo payloads).

## 5. Limitations to state
- Never tested in a real browser or on the real site; selectors, star-image heuristic and date formats are assumptions.
- Reads only visible reviews; masked names collide; seller check mostly unavailable; Chrome family only.
- If Daraz blocks or changes the layout the extension degrades to "not found" fields, it does not break the page.
- Fallback for a live demo if the page cannot be read: use `/docs` with `docs/demo_requests/*.json`.

## 6. Files
`extension/` (see `extension/README.md`), `backend/tests/test_security.py`, `backend/tests/test_extension_contract.py`.
