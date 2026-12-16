const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");

const FIXTURES = path.join(__dirname, "fixtures");
const PRODUCT_URL = "https://www.daraz.pk/products/leather-bag-i555-s9.html?token=SECRET#frag";

const readFixture = (name) => fs.readFileSync(path.join(FIXTURES, name), "utf8");
const loadDom = (name, url) => new JSDOM(readFixture(name), { url: url || PRODUCT_URL });
const loadDoc = (name, url) => loadDom(name, url).window.document;
const report = (name) => JSON.parse(readFixture(`report_${name}.json`));

module.exports = { FIXTURES, PRODUCT_URL, readFixture, loadDom, loadDoc, report };
