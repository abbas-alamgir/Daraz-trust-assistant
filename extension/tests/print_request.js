// Prints the request the extension builds from the fixture page (used by backend/tests/test_extension_contract.py).
const E = require("../src/extract.js");
const R = require("../src/request.js");
const { loadDoc, PRODUCT_URL } = require("./helpers.js");
R.buildRequest(E.extractAll(loadDoc("product_page.html"), null, PRODUCT_URL), { manualComparables: [2300, 2500, 2700, 2600] })
  .then((b) => process.stdout.write(JSON.stringify(b)));
