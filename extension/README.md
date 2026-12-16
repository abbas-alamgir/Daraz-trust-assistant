# Daraz Trust Assistant: Chrome extension

Adds a **Trust check** button to Daraz product pages. When you click **Analyze**, it reads the product, seller and visible
reviews from the page, sends them to **your own local server** (`scripts\run_backend.ps1`), and shows how unusual the listing
looks, with the reasons. It describes unusual patterns, not proof of fraud.

> **Status: written and unit-tested without access to daraz.pk or a real browser.** The parsing, request building, panel,
> background worker and security rules are tested (48 tests in a simulated browser). The CSS selectors that find things on the
> real Daraz page are **unverified defaults**: expect to adjust them once (see "Fixing selectors").

## Install (Chrome, Edge, Brave)
1. Start the server from the project root: `.\scripts\run_backend.ps1`
2. Open `chrome://extensions`, switch on **Developer mode**, click **Load unpacked**, and choose the **`extension` folder** (the one that
   contains `manifest.json`, for example `D:\Projects\Daraz-trust-assistant\extension`), **not** the project folder. Choosing the project
   folder gives "Manifest file is missing or unreadable".
3. Open any Daraz product page (`https://www.daraz.pk/products/...-i123456789-s123456789.html`).
4. Click the blue **Trust check** button (bottom right), optionally type the prices of 4+ similar listings, click **Analyze**.
5. The toolbar icon opens a small popup that shows whether the server answers.

## What you get
Overall level (Low / Moderate / High / Very high / Insufficient evidence) and score, a plain-language summary, how much each
check (seller, reviews, listing, reviewer network) contributed, the main reasons, and the limitations. A check that has too
little data is shown as **not assessed**, never as low risk.

**What a real Daraz page usually allows:** the listing check works from the page; the review check needs **5+ readable reviews**
(Daraz shows only a few at a time: open the reviews and page through them, the panel keeps counting them); the seller check
needs details a product page does not show (only the name and positive rating), so it is usually "not assessed"; the reviewer
network check needs reviewers remembered from other products you analysed. With fewer than two checks the answer is
"Insufficient evidence".

## Fixing selectors (do this once on the real page)
1. Open a product page, click **Trust check**, open **What was read from this page**. Fields with a red cross were not found.
2. Press F12, right-click the missing thing on the page (for example the price), **Inspect**, and note its CSS class.
3. Open `src/config.js`. In the matching list (for example `product.price`) add a selector for that class at the **front**:
   `price: [".the-new-class", ".pdp-price_type_normal", ...]`
4. At `chrome://extensions` click the reload icon on the extension, reload the Daraz page, check again.
Review stars are found by counting star images (filled stars come first); if ratings show "star rating not found", add the star
image selector to `reviews.starImages`.

## Options (right-click the icon, Options)
- **Server address**: only `http://127.0.0.1` or `http://localhost` (any port). Anything else is refused.
- **Remember reviewers**: lets the server link accounts across products (needed for the reviewer-network check). Off = analyze without remembering.
- **Related-item prices**: use prices of other items on the page as "similar listings" (off by default: they can be different kinds of products).

## Privacy and security design
- **Nothing is sent until you click Analyze**, and only to the local server you configured.
- Reviewer names (Daraz shows masked names like `Mu***d`) are **hashed in the browser**; the server hashes again with a secret key before
  saving, and stores only (hashed reviewer, product). No review text, ratings or user data are stored.
- The page address is cut to scheme + host + path (no query string or fragment, which can contain tracking ids or tokens).
- Permissions: only `storage`, access to local servers, and `https://*.daraz.pk/*`. No tabs, cookies, history, downloads, remote code.
- The panel lives in a closed Shadow DOM and is built with `textContent` only (no `innerHTML`), so hostile review text cannot run as code.
- The background worker answers only this extension's own messages, validates the server address, limits response size, and checks the
  response shape. The server side: CORS closed, Host-header allow-list (DNS-rebinding), request size limit.
These properties are enforced by tests (`tests/manifest.test.js`, `tests/panel.test.js`, `tests/background.test.js`, `backend/tests/test_security.py`).

## Tests
```
cd extension
npm install          # once: installs jsdom (only for tests)
npm test             # 48 tests
node tests\live_smoke.js    # with the server running: real request through the extension's background code
```
From the project root, `python -m pytest backend/tests -q` also checks that the extension's request is accepted by the API.

## Manual checklist for the first run in a real browser (not covered by tests)
1. The extension loads without errors at `chrome://extensions` (no red "Errors" button).
2. The popup shows a green dot with the server running and a red dot without it.
3. The blue button appears on a product page and **not** on the Daraz home page or a shop page.
4. After Analyze, the "What was read" list shows ticks for name, price and (hopefully) reviews; fix selectors for crosses.
5. Page through the reviews, reopen the panel: "Reviews read" grows.
6. Stop the server and click Analyze: a clear "Cannot reach the local server" message appears.
7. In Options, try `https://example.com`: it must be refused.
8. With "Remember reviewers" off, `data\processed\graph_store.sqlite3` does not grow.

## Known limitations
- Selectors unverified; Chrome-family browsers only (Manifest V3); never run in a real browser by me.
- Only reviews visible on the page are read (no background crawling, by design).
- Masked reviewer names are not unique: different people can share one hash.
- No seller-page reading yet: the seller check is mostly unavailable from a product page.
- Daraz domains other than daraz.pk need adding to `manifest.json` (`content_scripts.matches`).

## Files
`manifest.json` (permissions) · `background.js` + `src/background_core.js` (talks to the server) · `src/config.js` (selectors) ·
`src/parse.js` (prices, dates, hashing) · `src/extract.js` (reads the page) · `src/request.js` (builds the request, enforces limits) ·
`src/panel.js` (the UI) · `src/content.js` (glue) · `popup.*`, `options.*` · `tests/` (48 tests + fixtures)
